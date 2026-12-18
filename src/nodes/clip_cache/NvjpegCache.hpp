#pragma once

#include "ClipCache.hpp"
#include "../../cuda.hpp"
#include "../../../objs/src/nodes/clip_cache/rgba.ptx.h"
#include <nvjpeg.h>

#include <dlfcn.h>
#include <algorithm>
#include <cstring>
#include <functional>
#include <tuple>

extern "C" {
#include <libavutil/hwcontext.h>
#include <libavutil/hwcontext_cuda.h>
}

namespace avp::clipcache {

/// Device-resident baseline JPEG 4:4:4 plus the original A8 plane when
/// needed. One encoder, decoder and playback pool per CUDA context and size,
/// shared across clips. Never keep a reference to a loader's frame pool.
///
/// Each bitstream leaves the encoder through host memory: the encoder writes
/// it to a pinned staging buffer, the host checks it is one whole JPEG of the
/// frame's size, and an upload on the codec's stream places it in the clip's
/// device memory. The device-to-device retrieve
/// (nvjpegEncodeRetrieveBitstreamDevice) left bitstreams the hardware decoder
/// rejected under GPU load from other processes (~0.4 % of frames); the host
/// path left none. Every stored frame is still decoded once by the playback
/// decoder before the original goes, and a rejection is final: no retry.
///
/// Frames are packed into slabs: whole device allocations, each a multiple of
/// the driver's allocation granule, that one clip owns. Bitstreams and alpha
/// planes fill separate slabs (an A8 plane of 1080x1920 is 2,073,600 bytes:
/// one per 2 MiB page, ~1 % unused). A frame's `bytes` is the slabs it opened,
/// so a clip's bytes are the device memory it holds, not the sum of its payloads.
class NvjpegCache {
    static void check(CUresult r, const char* op) {
        if (r != CUDA_SUCCESS)
            throw Error(std::string("clip_cache: ") + op + ": " + getCudaDrvErrorString(r));
    }
    static void check(nvjpegStatus_t r, const char* op) {
        if (r != NVJPEG_STATUS_SUCCESS)
            throw Error(std::string("clip_cache: ") + op + ": nvJPEG status " + std::to_string(r));
    }
    struct Context {
        explicit Context(CUcontext ctx) { check(cuCtxPushCurrent(ctx), "push context"); }
        ~Context() { CUcontext old; cuCtxPopCurrent(&old); }
    };

public:
    /// cuMemAlloc hands out device memory in pages of this size; a smaller or
    /// unaligned request costs the next multiple (measured: a 2.2 MB payload
    /// takes 4 MiB). Never below the VMM minimum granularity of the device.
    static constexpr size_t kGranule = 2u << 20;
    static constexpr size_t kMaxSlab = 8u << 20;   // bounds the unused tail of a clip's last slab
    static constexpr size_t kAlign = 256;

    /// One device allocation that frames of one clip are packed into. It
    /// holds its device, so the CUDA context outlives it whoever lets go last.
    struct Slab {
        AVBufferRef* device = nullptr;
        CUcontext context = nullptr;
        CUdeviceptr base = 0;
        size_t capacity = 0;
        size_t used = 0;
        ~Slab() {
            if (base && cuCtxPushCurrent(context) == CUDA_SUCCESS) {
                cuMemFree(base);
                CUcontext old;
                cuCtxPopCurrent(&old);
            }
            av_buffer_unref(&device);
        }
    };

    /// Slabs of one kind (bitstreams or alpha planes) being filled; each new
    /// one twice the last, from one granule up to kMaxSlab.
    struct Pool {
        std::shared_ptr<Slab> current;
        size_t next_capacity = 0;
        void reset() { current.reset(); next_capacity = 0; }
    };

    /// The slabs of the clip being loaded. Reset it when that load ends: the
    /// frames keep their slabs alive, the arena only the ones being filled.
    struct Arena {
        Pool jpeg, alpha;
        size_t headroom_bytes = 0;   // free device memory a new slab must leave
        void reset() { jpeg.reset(); alpha.reset(); }
    };

#ifdef AVP_CLIP_CACHE_TEST_HOOKS
    /// Called with the codec's stream, the frame's payload and its size after
    /// the payload is reserved and before anything is written to it.
    static inline std::function<void(CUstream, CUdeviceptr, size_t)> test_before_store;
    /// Returns true to make a successful verify decode report NVJPEG_STATUS_BAD_JPEG.
    static inline std::function<bool()> test_reject;
#endif

private:
    struct Picture final : CompressedFrame {
        std::shared_ptr<NvjpegCache> codec;
        std::shared_ptr<Slab> jpeg_slab, alpha_slab;
        size_t opened_jpeg = 0, opened_alpha = 0;   // slab bytes this frame opened in each pool
        av::VideoFrame props;
        CUdeviceptr data = 0;    // the JPEG, inside slab
        CUdeviceptr alpha = 0;   // the A8 plane inside slab, 0 when opaque
        size_t jpeg = 0;
        Picture(std::shared_ptr<NvjpegCache> owner, const av::VideoFrame& input)
            : CompressedFrame(input.pts()), codec(std::move(owner)) {
            if (av_frame_copy_props(props.raw(), input.raw()) < 0)
                throw Error("clip_cache: copying frame properties");
        }
        av::VideoFrame decode(bool transparent = false) const override {
            return codec->decode(*this, transparent);
        }
    };

    std::mutex mutex_;
    int width_ = 0, height_ = 0;
    CUcontext context_ = nullptr;
    AVBufferRef* device_ = nullptr;
    AVBufferRef* pool_ = nullptr;
    CUstream stream_ = nullptr;
    CUevent ready_ = nullptr;
    CUmodule module_ = nullptr;
    CUfunction split_ = nullptr, merge_ = nullptr;
    CUdeviceptr rgb_ = 0, alpha_ = 0, flags_ = 0;
    void* staging_ = nullptr;   // pinned host memory the encoder writes each bitstream to
    size_t staging_bytes_ = 0;
    size_t granule_ = kGranule;
    nvjpegHandle_t decoder_ = nullptr, encoder_ = nullptr;
    nvjpegJpegState_t state_ = nullptr;
    nvjpegEncoderState_t encode_state_ = nullptr;
    nvjpegEncoderParams_t params_ = nullptr;
    nvjpegImage_t image_{};

    static AVHWFramesContext* frames(const AVFrame* src) {
        if (src->format != AV_PIX_FMT_CUDA || !src->hw_frames_ctx)
            throw Error("clip_cache: nvjpeg requires CUDA frames");
        auto* ctx = reinterpret_cast<AVHWFramesContext*>(src->hw_frames_ctx->data);
        if (ctx->sw_format != AV_PIX_FMT_RGBA || !ctx->device_ctx || !ctx->device_ctx->hwctx)
            throw Error("clip_cache: nvjpeg requires CUDA RGBA");
        return ctx;
    }

    /// The VMM minimum granularity of the context's device, when the driver
    /// reports one larger than kGranule. The loader lacks the VMM API, so the
    /// call and its property struct (CUDA 10.2 ABI) are declared here.
    static size_t deviceGranule() {
        struct Prop {
            int type, handle_types;
            struct { int type, id; } location;
            void* win32;
            struct { unsigned char compression, rdma; unsigned short usage; unsigned char reserved[4]; } flags;
        };
        using Fn = CUresult (*)(size_t*, const Prop*, int);
        static const Fn fn = [] {
            void* lib = dlopen("libcuda.so.1", RTLD_LAZY | RTLD_LOCAL | RTLD_NOLOAD);
            return lib ? reinterpret_cast<Fn>(dlsym(lib, "cuMemGetAllocationGranularity")) : nullptr;
        }();
        CUdevice device;
        if (!fn || cuCtxGetDevice(&device) != CUDA_SUCCESS) return kGranule;
        Prop prop{};
        prop.type = 1;            // CU_MEM_ALLOCATION_TYPE_PINNED
        prop.location = {1, device};   // CU_MEM_LOCATION_TYPE_DEVICE
        size_t granule = 0;
        if (fn(&granule, &prop, 0) != CUDA_SUCCESS || !granule) return kGranule;
        return std::max(kGranule, (granule + kGranule - 1) / kGranule * kGranule);
    }

    void resetDecoder() {
        // A batch of one keeps random access for scrubbing. A failed
        // nvjpegDecodeBatched call requires reinitialization before reuse.
        check(nvjpegDecodeBatchedInitialize(decoder_, state_, 1, 1, NVJPEG_OUTPUT_RGBI), "init decoder");
    }

    void open(AVHWFramesContext* src, int width, int height) {
        if (!cuMemsetD2D32Async) throw Error("clip_cache: CUDA driver lacks cuMemsetD2D32Async");
        auto* cuda = static_cast<AVCUDADeviceContext*>(src->device_ctx->hwctx);
        Context current(cuda->cuda_ctx);
        width_ = width;
        height_ = height;
        context_ = cuda->cuda_ctx;
        device_ = av_buffer_ref(src->device_ref);
        if (!device_) throw Error("clip_cache: referencing the CUDA device");
        granule_ = deviceGranule();
        pool_ = av_hwframe_ctx_alloc(src->device_ref);
        if (!pool_) throw Error("clip_cache: allocating playback pool");
        auto* output = reinterpret_cast<AVHWFramesContext*>(pool_->data);
        output->format = AV_PIX_FMT_CUDA;
        output->sw_format = AV_PIX_FMT_RGBA;
        output->width = width;
        output->height = height;
        if (av_hwframe_ctx_init(pool_) < 0) throw Error("clip_cache: initializing playback pool");

        check(nvjpegCreateEx(NVJPEG_BACKEND_HARDWARE_DEVICE, nullptr, nullptr, 0, &decoder_), "hardware decoder");
        unsigned engines = 0, cores = 0;
        check(nvjpegGetHardwareDecoderInfo(decoder_, &engines, &cores), "hardware query");
        if (!engines || !cores) throw Error("clip_cache: hardware JPEG decoding unavailable");
        check(cuStreamCreate(&stream_, 1), "private stream");
        check(cuEventCreate(&ready_, CU_EVENT_DISABLE_TIMING), "input event");
        check(nvjpegJpegStateCreate(decoder_, &state_), "decoder state");
        resetDecoder();
        check(nvjpegCreateSimple(&encoder_), "encoder");
        check(nvjpegEncoderStateCreate(encoder_, &encode_state_, stream_), "encoder state");
        check(nvjpegEncoderParamsCreate(encoder_, &params_, stream_), "encoder params");
        check(nvjpegEncoderParamsSetQuality(params_, 95, stream_), "quality");
        check(nvjpegEncoderParamsSetSamplingFactors(params_, NVJPEG_CSS_444, stream_), "4:4:4 sampling");

        const std::string binary(avpl_clip_rgba, avpl_clip_rgba + avpl_clip_rgba_len);
        check(cuModuleLoadDataEx(&module_, binary.c_str(), 0, nullptr, nullptr), "load module");
        check(cuModuleGetFunction(&split_, module_, "split_rgba"), "split kernel");
        check(cuModuleGetFunction(&merge_, module_, "merge_rgba"), "merge kernel");
        const size_t pixels = size_t(width) * height;
        check(cuMemAlloc(&rgb_, 3 * pixels), "RGB scratch");
        check(cuMemAlloc(&alpha_, pixels), "alpha scratch");
        check(cuMemAlloc(&flags_, sizeof(unsigned)), "alpha flags");
        image_.channel[0] = reinterpret_cast<uint8_t*>(rgb_);
        image_.pitch[0] = 3 * width;
    }

    void convert(CUfunction kernel, const AVFrame* rgba, CUdeviceptr rgb, CUdeviceptr alpha) {
        auto* pixels = rgba->data[0];
        int pitch = rgba->linesize[0];
        void* args[] = {&pixels, &pitch, &width_, &height_, &rgb, &alpha, &flags_};
        check(cuLaunchKernel(kernel, (width_ + 31) / 32, (height_ + 7) / 8, 1,
                             32, 8, 1, 0, stream_, args, nullptr), "RGBA conversion");
    }

    void sync() { check(cuStreamSynchronize(stream_), "stream completion"); }

    /// Grow-only: a bitstream never needs more than the largest one so far.
    void stage(size_t bytes) {
        if (bytes <= staging_bytes_) return;
        const size_t size = (bytes + (1u << 20) - 1) / (1u << 20) * (1u << 20);
        void* next = nullptr;
        check(cuMemHostAlloc(&next, size, 0), "pinned staging buffer");
        if (staging_) cuMemFreeHost(staging_);
        staging_ = next;
        staging_bytes_ = size;
    }

    /// The staged bitstream is one baseline JPEG of this codec's size: SOI
    /// first, EOI last, three components 4:4:4 of width_ x height_.
    void validate(size_t length) {
        const auto* bytes = static_cast<const unsigned char*>(staging_);
        if (length < 4 || bytes[0] != 0xFF || bytes[1] != 0xD8)
            throw Rejected("clip_cache: encoded bitstream does not start with SOI");
        if (bytes[length - 2] != 0xFF || bytes[length - 1] != 0xD9)
            throw Rejected("clip_cache: encoded bitstream does not end with EOI");
        int components = 0;
        nvjpegChromaSubsampling_t subsampling;
        int widths[NVJPEG_MAX_COMPONENT] = {}, heights[NVJPEG_MAX_COMPONENT] = {};
        const auto status = nvjpegGetImageInfo(decoder_, bytes, length, &components, &subsampling, widths, heights);
        if (status != NVJPEG_STATUS_SUCCESS)
            throw Rejected("clip_cache: encoded bitstream header unreadable, nvJPEG status " + std::to_string(status));
        if (components != 3 || subsampling != NVJPEG_CSS_444 || widths[0] != width_ || heights[0] != height_)
            throw Rejected("clip_cache: encoded bitstream is " + std::to_string(components) + " components " +
                           std::to_string(widths[0]) + "x" + std::to_string(heights[0]) + ", expected 3 4:4:4 " +
                           std::to_string(width_) + "x" + std::to_string(height_));
    }

    /// Reserves *bytes* in *pool*'s slab, opening a new slab when it has no
    /// room. Returns the device address and the bytes a new slab added (0 when
    /// the bytes fit the current one).
    std::pair<CUdeviceptr, size_t> reserve(Pool& pool, size_t headroom, size_t bytes) {
        auto& slab = pool.current;
        if (slab && slab->context == context_ && slab->used + bytes <= slab->capacity) {
            const CUdeviceptr at = slab->base + slab->used;
            slab->used = (slab->used + bytes + kAlign - 1) / kAlign * kAlign;
            return {at, 0};
        }
        if (!pool.next_capacity) pool.next_capacity = granule_;
        const size_t needed = (bytes + granule_ - 1) / granule_ * granule_;
        const size_t capacity = std::max(needed, pool.next_capacity);
        pool.next_capacity = std::min(pool.next_capacity * 2, std::max(kMaxSlab, granule_));
        size_t free = 0, total = 0;
        check(cuMemGetInfo(&free, &total), "free device memory");
        if (capacity > free || free - capacity < headroom)
            throw NoRoom("clip_cache: not enough free VRAM for the cache: " + std::to_string(capacity >> 20) +
                         " MiB needed, " + std::to_string(free >> 20) + " MiB free, " +
                         std::to_string(headroom >> 20) + " MiB to be left");
        auto next = std::make_shared<Slab>();
        next->device = av_buffer_ref(device_);
        if (!next->device) throw Error("clip_cache: referencing the CUDA device");
        next->context = context_;
        const CUresult r = cuMemAlloc(&next->base, capacity);
        if (r == CUDA_ERROR_OUT_OF_MEMORY)
            throw NoRoom("clip_cache: device out of memory for a " + std::to_string(capacity >> 20) + " MiB slab");
        check(r, "cache slab");
        next->capacity = capacity;
        next->used = (bytes + kAlign - 1) / kAlign * kAlign;
        slab = std::move(next);
        return {slab->base, capacity};
    }

    void decodeRgb(const Picture& picture) {
        const auto* bitstream = reinterpret_cast<const uint8_t*>(picture.data);
        auto status = nvjpegDecodeBatched(decoder_, state_, &bitstream, &picture.jpeg, &image_, stream_);
#ifdef AVP_CLIP_CACHE_TEST_HOOKS
        if (status == NVJPEG_STATUS_SUCCESS && test_reject && test_reject()) status = NVJPEG_STATUS_BAD_JPEG;
#endif
        // Never assemble a frame from scratch RGB after a rejected decode.
        if (status == NVJPEG_STATUS_BAD_JPEG || status == NVJPEG_STATUS_INCOMPLETE_BITSTREAM)
            throw Rejected("nvJPEG rejected the cached bitstream, status " + std::to_string(status));
        check(status, "decode");
    }

    av::VideoFrame decode(const Picture& picture, bool transparent) {
        std::lock_guard<std::mutex> lock(mutex_);
        Context current(context_);
        av::VideoFrame out;
        if (av_hwframe_get_buffer(pool_, out.raw(), 0) < 0 ||
            av_frame_copy_props(out.raw(), picture.props.raw()) < 0)
            throw Error("clip_cache: allocating playback frame");
        out.setTimeBase(picture.pts.timebase());
        const bool visible = !transparent && picture.jpeg;
        try {
            if (visible) decodeRgb(picture);
            convert(merge_, out.raw(), visible ? rgb_ : 0, picture.alpha);
            sync();
        } catch (...) {
            cuStreamSynchronize(stream_);
            resetDecoder();
            throw;
        }
        return out;
    }

public:
    using InvalidBitstream = Rejected;

    NvjpegCache() = default;
    NvjpegCache(const NvjpegCache&) = delete;
    NvjpegCache& operator=(const NvjpegCache&) = delete;
    ~NvjpegCache() {
        if (context_ && cuCtxPushCurrent(context_) == CUDA_SUCCESS) {
            if (stream_) cuStreamSynchronize(stream_);
            if (params_) nvjpegEncoderParamsDestroy(params_);
            if (encode_state_) nvjpegEncoderStateDestroy(encode_state_);
            if (encoder_) nvjpegDestroy(encoder_);
            if (state_) nvjpegJpegStateDestroy(state_);
            if (decoder_) nvjpegDestroy(decoder_);
            if (module_) cuModuleUnload(module_);
            if (ready_) cuEventDestroy(ready_);
            if (stream_) cuStreamDestroy(stream_);
            for (auto ptr : {rgb_, alpha_, flags_}) if (ptr) cuMemFree(ptr);
            if (staging_) cuMemFreeHost(staging_);
            CUcontext old;
            cuCtxPopCurrent(&old);
        }
        av_buffer_unref(&pool_);
        av_buffer_unref(&device_);
    }

    /// Compresses *in* into *arena*'s slabs and decodes it once with the
    /// playback decoder. Throws Rejected when that decoder (or the host check
    /// of the bitstream) refuses it, NoRoom when no slab can be had.
    static Frame::Packed pack(std::shared_ptr<NvjpegCache>& codec, const av::VideoFrame& in, Arena& arena) {
        auto* src = frames(in.raw());
        auto* cuda = static_cast<AVCUDADeviceContext*>(src->device_ctx->hwctx);
        if (!codec || codec->context_ != cuda->cuda_ctx ||
            codec->width_ != in.width() || codec->height_ != in.height()) {
            auto next = std::make_shared<NvjpegCache>();
            next->open(src, in.width(), in.height());
            codec = std::move(next);
        }
        auto picture = std::make_shared<Picture>(codec, in);
        try {
            codec->encode(*picture, in.raw(), cuda->stream, arena);
            // Verify each bitstream with the actual decoder before discarding the
            // original. This also pays first-use costs before the first take.
            picture->decode();
        } catch (...) {
            // A slab this frame opened is charged to it alone: never let later
            // frames fill a slab nobody counts.
            if (picture->opened_jpeg) arena.jpeg.reset();
            if (picture->opened_alpha) arena.alpha.reset();
            throw;
        }
        return picture;
    }

private:
    void encode(Picture& picture, const AVFrame* src, CUstream input_stream, Arena& arena) {
        std::lock_guard<std::mutex> lock(mutex_);
        Context current(context_);
        try {
            check(cuEventRecord(ready_, input_stream), "record upload");
            check(cuStreamWaitEvent(stream_, ready_, 0), "wait for upload");
            check(cuMemsetD2D32Async(flags_, sizeof(unsigned), 0, 1, 1, stream_), "reset flags");
            convert(split_, src, rgb_, alpha_);
            sync();
            unsigned flags = 0;
            check(cuMemcpyDtoH(&flags, flags_, sizeof(flags)), "alpha classification");
            if (!(flags & 1)) return;   // transparent: metadata only

            check(nvjpegEncodeImage(encoder_, encode_state_, params_, &image_, NVJPEG_INPUT_RGBI,
                                    width_, height_, stream_), "encode");
            size_t length = 0;
            check(nvjpegEncodeRetrieveBitstream(encoder_, encode_state_, nullptr, &length, stream_), "JPEG size");
            sync();
            if (!length) throw Error("clip_cache: empty JPEG");
            stage(length);
            size_t size = length;
            check(nvjpegEncodeRetrieveBitstream(encoder_, encode_state_, static_cast<unsigned char*>(staging_),
                                                &size, stream_), "retrieve JPEG");
            sync();
            if (size != length) throw Rejected("clip_cache: JPEG length changed from " + std::to_string(length) +
                                               " to " + std::to_string(size));
            validate(size);

            const size_t alpha_bytes = flags & 2 ? size_t(width_) * height_ : 0;
            std::tie(picture.data, picture.opened_jpeg) = reserve(arena.jpeg, arena.headroom_bytes, size);
            picture.jpeg_slab = arena.jpeg.current;
            if (alpha_bytes) {
                std::tie(picture.alpha, picture.opened_alpha) = reserve(arena.alpha, arena.headroom_bytes, alpha_bytes);
                picture.alpha_slab = arena.alpha.current;
            }
            picture.jpeg = size;
            picture.payload = size + alpha_bytes;
            picture.bytes = picture.opened_jpeg + picture.opened_alpha;
#ifdef AVP_CLIP_CACHE_TEST_HOOKS
            if (test_before_store) {
                test_before_store(stream_, picture.data, size);
                if (alpha_bytes) test_before_store(stream_, picture.alpha, alpha_bytes);
            }
#endif
            const CUdeviceptr at = picture.data;
            check(cuMemcpyHtoDAsync(at, staging_, size, stream_), "store JPEG");
            if (alpha_bytes) check(cuMemcpyDtoDAsync(picture.alpha, alpha_, alpha_bytes, stream_), "store alpha");
            sync();
        } catch (...) {
            cuStreamSynchronize(stream_);
            throw;
        }
    }
};

}  // namespace avp::clipcache
