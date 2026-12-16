#pragma once

#include "ClipCache.hpp"
#include "../../cuda.hpp"
#include "../../../objs/src/nodes/clip_cache/rgba.ptx.h"
#include <nvjpeg.h>

extern "C" {
#include <libavutil/hwcontext.h>
#include <libavutil/hwcontext_cuda.h>
}

namespace avp::clipcache {

/// Device-resident baseline JPEG 4:4:4 plus the original A8 plane when
/// needed. One encoder, decoder and playback pool per CUDA context and size,
/// shared across clips. Never keep a reference to a loader's frame pool.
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

    struct Picture final : CompressedFrame {
        std::shared_ptr<NvjpegCache> codec;
        av::VideoFrame props;
        CUdeviceptr data = 0;
        size_t jpeg = 0;
        Picture(std::shared_ptr<NvjpegCache> owner, const av::VideoFrame& input)
            : CompressedFrame(input.pts()), codec(std::move(owner)) {
            if (av_frame_copy_props(props.raw(), input.raw()) < 0)
                throw Error("clip_cache: copying frame properties");
        }
        ~Picture() override {
            if (data && cuCtxPushCurrent(codec->context_) == CUDA_SUCCESS) {
                cuMemFree(data);
                CUcontext old;
                cuCtxPopCurrent(&old);
            }
        }
        av::VideoFrame decode(bool transparent = false) const override {
            return codec->decode(*this, transparent);
        }
    };

    std::mutex mutex_;
    int width_ = 0, height_ = 0;
    CUcontext context_ = nullptr;
    AVBufferRef* pool_ = nullptr;
    CUstream stream_ = nullptr;
    CUevent ready_ = nullptr;
    CUmodule module_ = nullptr;
    CUfunction split_ = nullptr, merge_ = nullptr;
    CUdeviceptr rgb_ = 0, alpha_ = 0, flags_ = 0;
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

    void decodeRgb(const Picture& picture) {
        const auto* bitstream = reinterpret_cast<const uint8_t*>(picture.data);
        // A hardware batch can reject a valid bitstream intermittently. Drain
        // outstanding work and reinitialize before one retry of the same bytes.
        // Never assemble a frame from scratch RGB after a rejected decode.
        for (int attempt = 0; ; ++attempt) {
            const auto status = nvjpegDecodeBatched(decoder_, state_, &bitstream, &picture.jpeg, &image_, stream_);
            if (status != NVJPEG_STATUS_BAD_JPEG && status != NVJPEG_STATUS_INCOMPLETE_BITSTREAM) {
                check(status, "decode");
                return;
            }
            if (attempt) throw InvalidBitstream("nvJPEG rejected the cached bitstream twice, status " +
                                               std::to_string(status));
            sync();
            resetDecoder();
        }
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
            convert(merge_, out.raw(), visible ? rgb_ : 0,
                    picture.bytes > picture.jpeg ? picture.data + picture.jpeg : 0);
            sync();
        } catch (...) {
            cuStreamSynchronize(stream_);
            resetDecoder();
            throw;
        }
        return out;
    }

public:
    struct InvalidBitstream : std::runtime_error {
        using std::runtime_error::runtime_error;
    };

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
            CUcontext old;
            cuCtxPopCurrent(&old);
        }
        av_buffer_unref(&pool_);
    }

    static Frame::Packed pack(std::shared_ptr<NvjpegCache>& codec, const av::VideoFrame& in) {
        auto* src = frames(in.raw());
        auto* cuda = static_cast<AVCUDADeviceContext*>(src->device_ctx->hwctx);
        if (!codec || codec->context_ != cuda->cuda_ctx ||
            codec->width_ != in.width() || codec->height_ != in.height()) {
            auto next = std::make_shared<NvjpegCache>();
            next->open(src, in.width(), in.height());
            codec = std::move(next);
        }
        auto picture = std::make_shared<Picture>(codec, in);
        codec->encode(*picture, in.raw(), cuda->stream);
        // Verify each bitstream with the actual decoder before discarding the
        // original. This also pays first-use costs before the first take.
        picture->decode();
        return picture;
    }

private:
    void encode(Picture& picture, const AVFrame* src, CUstream input_stream) {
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
            if (!(flags & 1)) return;

            check(nvjpegEncodeImage(encoder_, encode_state_, params_, &image_, NVJPEG_INPUT_RGBI,
                                    width_, height_, stream_), "encode");
            check(nvjpegEncodeRetrieveBitstreamDevice(encoder_, encode_state_, nullptr, &picture.jpeg, stream_),
                  "JPEG size");
            sync();
            if (!picture.jpeg) throw Error("clip_cache: empty JPEG");
            const size_t alpha_bytes = flags & 2 ? size_t(width_) * height_ : 0;
            picture.bytes = picture.jpeg + alpha_bytes;
            check(cuMemAlloc(&picture.data, picture.bytes), "cache payload");
            size_t size = picture.jpeg;
            check(nvjpegEncodeRetrieveBitstreamDevice(encoder_, encode_state_,
                    reinterpret_cast<uint8_t*>(picture.data), &size, stream_), "store JPEG");
            if (alpha_bytes)
                check(cuMemcpyDtoDAsync(picture.data + picture.jpeg, alpha_, alpha_bytes, stream_), "store alpha");
            sync();
            if (size != picture.jpeg) throw Error("clip_cache: JPEG length changed");
        } catch (...) {
            cuStreamSynchronize(stream_);
            throw;
        }
    }
};

}  // namespace avp::clipcache
