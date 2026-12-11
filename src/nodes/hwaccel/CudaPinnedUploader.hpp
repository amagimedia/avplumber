#pragma once
// Whole pictures from host memory to CUDA frames with no copy between host buffers: the caller
// writes each picture into the page-locked block this class owns and the device reads it from
// there. For any source that can put its samples where it is told (a file read, a capture SDK
// with a caller's allocator, a packet reassembler). The block holds one picture, or as many as
// the caller wants to keep for showing again.
//
// With a `packed` picture the block holds packed rows (v210, 10-bit 4:2:2; UYVY, 8-bit 4:2:2; or
// 8-bit RGB with a fourth byte; packedStride() bytes each) instead of the planes of the frames' format: the device takes the
// packed picture as it is and unpacks it there into the frame, so the CPU never touches a
// sample after the caller's one write.
//
// Staged: the block holds a picture in any layout libavutil can lay out (a decoder's own planes),
// which goes to the device whole, in one transfer, and a DeviceConvert the caller brings turns it
// into the frame there. The frames may carry extra bytes behind their planes for what the
// conversion adds (an alpha layer's A and Ac planes, yuva_frame.hpp). A staged picture may also
// be read from wherever its planes are (uploadPlanes): no CPU touches it at all when that is
// page-locked memory of the device, as a decoder's frames are with avp::PinnedFrameMemory
// (uploadPicture). Its block is one of that memory's, asked for when a picture is first copied;
// until the memory has it ready (or when its budget is spent) a picture is read from where it is.
//
// The sequence is the one FFmpeg's `hwupload_cuda=pinned=1` uses (deps/ffmpeg): copies run on a
// private stream that first waits for work queued on the device's stream, and finish before the
// frame is handed out.
#include "../../cuda.hpp"
#include "../../hwaccel.hpp"
#include "../../pinned_frame_memory.hpp"
#include "../../util.hpp"
#include "raw_frame_index.hpp"

#include <avcpp/frame.h>

#include <algorithm>
#include <atomic>
#include <chrono>
#include <memory>

#if HAVE_V210_KERNELS
#include "../../../objs/src/nodes/hwaccel/v210_pack.ptx.h"
#endif

extern "C" {
#include <libavutil/hwcontext.h>
#include <libavutil/hwcontext_cuda.h>
#include <libavutil/imgutils.h>
#include <libavutil/pixdesc.h>
}

/// What a staged upload runs on the device once the picture is there.
struct DeviceConvert {
    virtual ~DeviceConvert() = default;
    /// Queue on `stream` the work that makes `frame` of the picture at `staged`, laid out as
    /// `layout`. `extra` is where the frame's extra bytes are, 0 without any. The CUDA context is
    /// current; an Error stops the upload.
    virtual void launch(CUstream stream, CUdeviceptr staged, const RawPictureLayout &layout, AVFrame *frame,
                        CUdeviceptr extra) = 0;
};

/// CUDA frames of one format and size from a pool of this object's own, bounded when asked:
/// FFmpeg's own pool grows to the most frames ever out at once and keeps them for its life, so one
/// stall of the consumers sets the device memory of the source for good. A frame may carry extra
/// bytes behind its planes (an alpha layer's A and Ac planes, yuva_frame.hpp). Frames still out
/// keep the pool's memory alive after this object has gone; the last one back frees it.
///
/// libavutil frees only a pool it made itself (hwframe_ctx_free uninits pool_internal): one a caller
/// puts in AVHWFramesContext::pool is the caller's to uninit, here from the context's free callback.
/// Without that every pool kept each frame it ever made, and a source whose group restarts (a
/// silent NDI sender, every 2 s) left a frame of device memory behind per restart.
class CudaFramePool {
    // The pool's state lives as long as FFmpeg's pool, which outlives this object with its frames.
    struct State {
        CUcontext context;
        int limit;   // 0: no limit
        std::atomic<int> allocated{0};
    };
    State *state_ = nullptr;   // owned by frames_' pool: deleted by forget()
    AVBufferRef *frames_ = nullptr;
    size_t extra_bytes_ = 0, extra_offset_ = 0;   // a frame's extra bytes, behind its planes in the pool buffer
    bool extra_checked_ = false;

    static void forget(void *opaque) { delete static_cast<State *>(opaque); }
    // hwframe_ctx_free calls it once the last frame holding the context is gone: the buffers back in
    // the pool are freed now, and the pool with its State once any buffer still out comes back.
    static void uninitPool(AVHWFramesContext *frames) { av_buffer_pool_uninit(&frames->pool); }
    static AVBufferRef *allocate(void *opaque, size_t size) {
        auto *pool = static_cast<State *>(opaque);
        if (pool->limit > 0 && pool->allocated.load() >= pool->limit) return nullptr;
        CUdeviceptr data = 0;
        if (cuCtxPushCurrent(pool->context) != CUDA_SUCCESS) return nullptr;
        const bool ok = cuMemAlloc(&data, size) == CUDA_SUCCESS;
        CUcontext previous;
        cuCtxPopCurrent(&previous);
        if (!ok) return nullptr;
        AVBufferRef *buffer = av_buffer_create(reinterpret_cast<uint8_t *>(data), size, &CudaFramePool::free, pool, 0);
        if (!buffer) {
            free(pool, reinterpret_cast<uint8_t *>(data));
            return nullptr;
        }
        ++pool->allocated;
        return buffer;
    }
    static void free(void *opaque, uint8_t *data) {
        auto *pool = static_cast<State *>(opaque);
        if (cuCtxPushCurrent(pool->context) == CUDA_SUCCESS) {
            cuMemFree(reinterpret_cast<CUdeviceptr>(data));
            CUcontext previous;
            cuCtxPopCurrent(&previous);
        }
    }

public:
    /// `limit`: at most that many frames, 0 for as many as are ever out at once. `extra_bytes`:
    /// more bytes behind each frame's planes, at extra().
    CudaFramePool(const std::shared_ptr<HWAccelDevice> &device, AVPixelFormat sw_format, int width, int height,
                  size_t extra_bytes = 0, int limit = 0): extra_bytes_(extra_bytes) {
        if (!device || device->hardwarePixelFormat() != AV_PIX_FMT_CUDA) throw Error("CUDA frame pool: a CUDA hwaccel is required");
        auto *cuda = static_cast<AVCUDADeviceContext *>(reinterpret_cast<AVHWDeviceContext *>(device->deviceContext()->data)->hwctx);
        frames_ = av_hwframe_ctx_alloc(device->deviceContext());
        if (!frames_) throw Error("CUDA frame pool: av_hwframe_ctx_alloc failed");
        auto *frames = reinterpret_cast<AVHWFramesContext *>(frames_->data);
        frames->format = AV_PIX_FMT_CUDA;
        frames->sw_format = sw_format;
        frames->width = width;
        frames->height = height;
        // hwcontext_cuda lays the planes out in each pool buffer with the device's texture alignment,
        // doubled for YUV420P; a buffer laid out with twice that alignment is large enough either way.
        int alignment = 0;
        if (cuCtxPushCurrent(cuda->cuda_ctx) == CUDA_SUCCESS) {
            CUdevice id;
            if (cuCtxGetDevice(&id) == CUDA_SUCCESS)
                cuDeviceGetAttribute(&alignment, CU_DEVICE_ATTRIBUTE_TEXTURE_ALIGNMENT, id);
            CUcontext previous;
            cuCtxPopCurrent(&previous);
        }
        const int frame_bytes = alignment > 0 ? av_image_get_buffer_size(sw_format, width, height, 2 * alignment) : -1;
        // The extra bytes start on a texture-aligned address behind every plane hwcontext_cuda lays out.
        extra_offset_ = extra_bytes_ && alignment > 0 ? (size_t(std::max(frame_bytes, 0)) + alignment - 1) / alignment * alignment : 0;
        state_ = new State{cuda->cuda_ctx, limit};
        frames->pool = av_buffer_pool_init2(extra_bytes_ ? extra_offset_ + extra_bytes_ : size_t(std::max(frame_bytes, 0)),
                                            state_, &CudaFramePool::allocate, &CudaFramePool::forget);
        if (!frames->pool) {
            delete state_;
            state_ = nullptr;
        }
        frames->free = &CudaFramePool::uninitPool;   // also on the failed init below
        std::string error;
        if (frame_bytes <= 0 || !frames->pool)
            error = "cannot lay out a frames pool";
        else if (const int r = av_hwframe_ctx_init(frames_); r < 0)
            error = "av_hwframe_ctx_init: " + av::error2string(r);
        if (!error.empty()) {
            av_buffer_unref(&frames_);
            throw Error("CUDA frame pool: " + error);
        }
    }
    CudaFramePool(const CudaFramePool &) = delete;
    CudaFramePool &operator=(const CudaFramePool &) = delete;
    ~CudaFramePool() { av_buffer_unref(&frames_); }

    /// Device frames the pool has made so far.
    int allocated() const { return state_ ? state_->allocated.load() : 0; }

    /// A frame, its pixels undefined. False, and `out` untouched: the device had no memory for one just now.
    bool get(av::VideoFrame &out) {
        av::VideoFrame frame;
        if (const int r = av_hwframe_get_buffer(frames_, frame.raw(), 0); r == AVERROR(ENOMEM))
            return false;
        else if (r < 0)
            throw Error("CUDA frame pool: av_hwframe_get_buffer: " + av::error2string(r));
        out = std::move(frame);
        return true;
    }

    /// Where `frame`'s extra bytes are, 0 for a pool without any.
    CUdeviceptr extra(const AVFrame *frame) {
        if (!extra_bytes_) return 0;
        if (!extra_checked_) {
            // Once: nothing hwcontext_cuda laid out may reach into the extra bytes.
            size_t sizes[4] = {}, planes = 0;
            ptrdiff_t linesizes[4];
            for (int i = 0; i < 4; ++i) linesizes[i] = frame->linesize[i];
            const auto *frames = reinterpret_cast<const AVHWFramesContext *>(frames_->data);
            if (av_image_fill_plane_sizes(sizes, frames->sw_format, frame->height, linesizes) >= 0)
                for (int i = 0; i < 4; ++i)
                    if (sizes[i]) planes = std::max(planes, size_t(frame->data[i] - frame->buf[0]->data) + sizes[i]);
            if (!planes || planes > extra_offset_) throw Error("CUDA frame pool: the frame's planes overlap its extra bytes");
            extra_checked_ = true;
        }
        return reinterpret_cast<CUdeviceptr>(frame->buf[0]->data) + extra_offset_;
    }
};

class CudaPinnedUploader {
    std::shared_ptr<HWAccelDevice> device_;
    AVCUDADeviceContext *cuda_ = nullptr;
    RawPictureLayout layout_;
    std::unique_ptr<CudaFramePool> pool_;
    CUstream stream_ = nullptr;
    CUevent readers_done_ = nullptr;
    // Staged: around the conversion on the stream, which times it on the device without waiting for it.
    CUevent convert_from_ = nullptr, convert_to_ = nullptr;
    void *block_ = nullptr;
    size_t block_bytes_ = 0;
    // Staged: where the block comes from, and what its log calls this uploader.
    std::shared_ptr<avp::PinnedFrameMemory> memory_;
    std::string name_;
    bool wanted_ = false;
    // Staged: pictures in a row that came pageable, and that came page-locked (each counted up to
    // kStagingSwitch).
    int pageable_run_ = 0, locked_run_ = 0;
    // Packed or staged: the picture on the device, and what makes a frame of it there: the kernel
    // that unpacks a packed one, or the caller's conversion.
    CUdeviceptr staged_ = 0;
    DeviceConvert *convert_ = nullptr;
    size_t extra_bytes_ = 0;   // a frame's extra bytes, behind its planes
    int64_t convert_us_ = 0, copy_us_ = 0;
    CUmodule module_ = nullptr;
    CUfunction unpack_ = nullptr;
    int unpack_pixels_ = 0;   // pixels of a row one kernel block covers
    int unpack_rows_ = 0;     // picture rows one kernel block covers
    int interlaced_ = 0;
    int red_shift_ = 0;       // packed RGB: the bit position of red in a pixel
    PackedConversion conversion_;

    static bool failed(CUresult result, const char *call, std::string &error) {
        if (result == CUDA_SUCCESS) return false;
        if (error.empty()) error = std::string(call) + ": " + getCudaDrvErrorString(result);
        return true;
    }
    void release() {
        if (cuda_ && cuCtxPushCurrent(cuda_->cuda_ctx) == CUDA_SUCCESS) {
            if (stream_) cuStreamSynchronize(stream_);
            if (block_ && !memory_) cuMemFreeHost(block_);
            if (staged_) cuMemFree(staged_);
            if (module_) cuModuleUnload(module_);
            for (CUevent event: {readers_done_, convert_from_, convert_to_})
                if (event) cuEventDestroy(event);
            if (stream_) cuStreamDestroy(stream_);
            CUcontext previous;
            cuCtxPopCurrent(&previous);
        }
        pool_.reset();
        if (memory_) {
            if (block_) memory_->give(this, static_cast<uint8_t *>(block_));
            memory_->forget(this);
        }
    }

public:
    /// `write_combined`: the block is write-combined memory. Nothing may ever read it on the
    /// CPU then; whether filling it is cheaper depends on who writes it and is to be measured.
    /// `pictures`: how many pictures the block holds. `pool_frames`: at most that many device
    /// frames, 0 for as many as are ever out at once. `packed`: the block holds pictures packed
    /// so and the frames are `sw_format` unpacked from them (v210 to p210le, p010le, nv16 or nv12,
    /// UYVY and RGB to nv12 or bgra, by `conversion` between RGB and Y'CbCr); `interlaced`: its
    /// rows are two woven fields, so 4:2:0 chroma is taken field by field.
    CudaPinnedUploader(std::shared_ptr<HWAccelDevice> device, AVPixelFormat sw_format, int width, int height,
                       bool write_combined = false, size_t pictures = 1, int pool_frames = 0,
                       PackedPicture packed = PackedPicture::None, bool interlaced = false,
                       PackedConversion conversion = {}):
        device_(std::move(device)),
        layout_(packed == PackedPicture::None ? sw_format : AV_PIX_FMT_GRAY8,
                packed == PackedPicture::None ? width : packedStride(packed, width), height), interlaced_(interlaced),
        red_shift_(packed == PackedPicture::Bgr32 ? 16 : 0), conversion_(conversion) {
        init(sw_format, width, height, write_combined, pictures, pool_frames, packed);
    }
    /// Staged: the block holds one picture of `staged_format`, planes as layout() says, and
    /// `convert` (which outlives this uploader) makes the `sw_format` frames of it on the device.
    /// Each frame has `extra_frame_bytes` more behind its planes, handed to `convert`. The block is
    /// one of `memory`'s (the device's), which its log calls `name`.
    CudaPinnedUploader(std::shared_ptr<HWAccelDevice> device, AVPixelFormat sw_format, int width, int height,
                       AVPixelFormat staged_format, DeviceConvert *convert, std::shared_ptr<avp::PinnedFrameMemory> memory,
                       std::string name, size_t extra_frame_bytes = 0, int pool_frames = 0):
        device_(std::move(device)), layout_(staged_format, width, height), memory_(std::move(memory)), name_(std::move(name)),
        convert_(convert), extra_bytes_(extra_frame_bytes) {
        if (!convert_ || !memory_) throw Error("pinned upload: a staged picture needs its conversion and the device's page-locked memory");
        memory_->attach(device_);
        init(sw_format, width, height, false, 1, pool_frames, PackedPicture::None);
    }
    CudaPinnedUploader(const CudaPinnedUploader &) = delete;
    CudaPinnedUploader &operator=(const CudaPinnedUploader &) = delete;
    ~CudaPinnedUploader() { release(); }

private:
    void init(AVPixelFormat sw_format, int width, int height, bool write_combined, size_t pictures, int pool_frames,
              PackedPicture packed) {
        if (!device_ || device_->hardwarePixelFormat() != AV_PIX_FMT_CUDA)
            throw Error("pinned upload: a CUDA hwaccel is required");
        if (!pictures) throw Error("pinned upload: the block must hold at least one picture");
        block_bytes_ = size_t(layout_.frame_size) * pictures;
        cuda_ = static_cast<AVCUDADeviceContext *>(
            reinterpret_cast<AVHWDeviceContext *>(device_->deviceContext()->data)->hwctx);
        pool_ = std::make_unique<CudaFramePool>(device_, sw_format, width, height, extra_bytes_, pool_frames);
        std::string error;
        if (!failed(cuCtxPushCurrent(cuda_->cuda_ctx), "cuCtxPushCurrent", error)) {
            // The bundled dynamic-loader header omits CU_STREAM_NON_BLOCKING (0x1).
            // A staged picture's block is the memory's, taken once pictures come pageable
            // (uploadPicture()): a caller whose pictures are page-locked where they are never needs it.
            if (!failed(cuStreamCreate(&stream_, 0x1), "cuStreamCreate", error) &&
                !failed(cuEventCreate(&readers_done_, CU_EVENT_DISABLE_TIMING), "cuEventCreate", error) && !convert_)
                allocateBlock(write_combined, error);
            if (convert_ && error.empty() &&
                !failed(cuEventCreate(&convert_from_, CU_EVENT_DEFAULT), "cuEventCreate", error) &&
                !failed(cuEventCreate(&convert_to_, CU_EVENT_DEFAULT), "cuEventCreate", error))
                failed(cuMemAlloc(&staged_, size_t(layout_.frame_size)), "cuMemAlloc", error);
            if (packed != PackedPicture::None && error.empty()) {
#if HAVE_V210_KERNELS
                const bool v210 = packed == PackedPicture::V210;
                const std::string name = std::string(v210 ? "unpack_v210_" : packed == PackedPicture::Uyvy422 ? "unpack_uyvy422_"
                                                     : "unpack_rgb32_") + av_get_pix_fmt_name(sw_format);
                // A kernel block is 32x8 threads; a thread unpacks 12 pixels (v210) or 8 (UYVY, RGB)
                // of one picture row, or of the two a 4:2:0 chroma row spans.
                unpack_pixels_ = 32 * (v210 ? 12 : 8);
                unpack_rows_ = 8 << av_pix_fmt_desc_get(sw_format)->log2_chroma_h;
                const std::string image(avpl_v210_pack_ptx, avpl_v210_pack_ptx + avpl_v210_pack_ptx_len);
                if (!failed(cuMemAlloc(&staged_, size_t(layout_.frame_size)), "cuMemAlloc", error) &&
                    !failed(cuModuleLoadDataEx(&module_, image.c_str(), 0, nullptr, nullptr), "cuModuleLoadDataEx", error) &&
                    failed(cuModuleGetFunction(&unpack_, module_, name.c_str()), "cuModuleGetFunction", error))
                    error += " (v210 unpacks to p210le, p010le, nv16 or nv12, UYVY and RGB to nv12 or bgra)";
#else
                error = "a packed picture needs the CUDA kernels of a HAVE_NVCC=1 build";
#endif
            }
            CUcontext previous;
            cuCtxPopCurrent(&previous);
        }
        if (!error.empty()) {
            release();
            throw Error("pinned upload: " + error);
        }
    }

    // The context is current.
    void allocateBlock(bool write_combined, std::string &error) {
        if (failed(cuMemHostAlloc(&block_, block_bytes_, write_combined ? CU_MEMHOSTALLOC_WRITECOMBINED : 0), "cuMemHostAlloc", error))
            error += " (" + std::to_string(block_bytes_) + " bytes of page-locked memory)";
    }
    // Staged: the block, null until the memory has one ready (asked for on the first call).
    uint8_t *stagingBlock() {
        if (!block_) {
            if (!wanted_) memory_->want(this, block_bytes_, 1, name_);
            wanted_ = true;
            block_ = memory_->take(this, block_bytes_);
        }
        return static_cast<uint8_t *>(block_);
    }
    // Staged: the block back to the memory, for whoever wants one of its size, and not asked for again.
    void returnStagingBlock() {
        if (block_) memory_->give(this, static_cast<uint8_t *>(block_));
        memory_->forget(this);
        block_ = nullptr;
        wanted_ = false;
    }

    /// Planes of a picture in host memory, laid out as layout() but for their strides.
    struct HostPlanes {
        const uint8_t *data[4];
        size_t pitch[4];
    };
    HostPlanes blockPlanes(size_t picture) {
        HostPlanes planes{};
        for (int i = 0; i < 4 && layout_.row_bytes[i]; ++i) {
            planes.data[i] = block(picture) + layout_.plane_offset[i];
            planes.pitch[i] = size_t(layout_.row_bytes[i]);
        }
        return planes;
    }
    // Queues the transfer of every plane from `host` to the device, where plane i is at
    // `device(i)` with rows `device_pitch(i)` apart. True: a call failed.
    template<typename Address, typename Pitch>
    bool transfer(const HostPlanes &host, Address &&device, Pitch &&device_pitch, std::string &error) {
        for (int i = 0; i < 4 && layout_.row_bytes[i]; ++i) {
            CUDA_MEMCPY2D copy{};
            copy.srcMemoryType = CU_MEMORYTYPE_HOST;
            copy.srcHost = host.data[i];
            copy.srcPitch = host.pitch[i];
            copy.dstMemoryType = CU_MEMORYTYPE_DEVICE;
            copy.dstDevice = device(i);
            copy.dstPitch = device_pitch(i);
            copy.WidthInBytes = size_t(layout_.row_bytes[i]);
            copy.Height = size_t(layout_.rows[i]);
            if (failed(cuMemcpy2DAsync(&copy, stream_), "cuMemcpy2DAsync", error)) return true;
        }
        return false;
    }

public:
    /// Staged: how long the device took for the last picture's conversion, its transfer not counted.
    int64_t convertUs() const { return convert_us_; }
    /// Staged: how long the CPU took to copy the last picture into the block, 0 when it was not.
    int64_t copyUs() const { return copy_us_; }
    /// Staged: whether the uploader holds a page-locked block of the memory's, or has asked for one.
    bool staging() const { return wanted_; }

    /// Staged: how many pictures in a row uploadPicture() is to see pageable before it asks the
    /// memory for a block to copy them into, and page-locked before it gives the block back. A
    /// pinned decoder's first frames come pageable while the keeper makes its blocks, paced
    /// (PinnedFrameMemory::kRestAfterGrow: 8 blocks take 0.4 s, 24 frames at 60 fps), and later
    /// a frame now and then while it makes one more: neither is to cost the device a block of
    /// pinned memory for as long as the uploader lives. A source whose pictures are never
    /// page-locked goes up through the driver's own staging for this many before it has one.
    static constexpr int kStagingSwitch = 50;

    /// Device frames the pool has made so far.
    int framesAllocated() const { return pool_ ? pool_->allocated() : 0; }

    /// Where a picture goes: `layout().frame_size` bytes, planes at `layout().plane_offset`.
    /// Free to write whenever upload() is not running.
    uint8_t *block(size_t picture = 0) {
        if (!block_ && !stagingBlock()) throw Error("pinned upload: no page-locked memory for the picture's block");
        return static_cast<uint8_t *>(block_) + picture * size_t(layout_.frame_size);
    }
    const RawPictureLayout &layout() const { return layout_; }

    /// A picture in the block as a CUDA frame from this uploader's pool, its pixels in place.
    /// Timestamps and colour are the caller's to set. False, and `out` untouched: the device
    /// had no memory for a frame just now.
    bool upload(av::VideoFrame &out, size_t picture = 0) {
        av::VideoFrame frame;
        if (!pool_->get(frame)) return false;
        fill(frame, blockPlanes(picture), block(picture));
        out = std::move(frame);
        return true;
    }
    av::VideoFrame upload(size_t picture = 0) {
        av::VideoFrame out;
        if (!upload(out, picture)) throw Error(noFrame());
        return out;
    }
    /// Staged: `picture`'s planes (of the staged format and size, rows `linesize` apart) as a CUDA
    /// frame, read where they are; they must not change until this returns. The device reads
    /// page-locked planes itself (avp::PinnedFrameMemory tells); pageable ones the driver copies
    /// first, which costs more than writing them to block().
    av::VideoFrame uploadPlanes(const AVFrame *picture) {
        if (!convert_) throw Error("pinned upload: only a staged picture is read from its own planes");
        HostPlanes planes{};
        for (int i = 0; i < 4 && layout_.row_bytes[i]; ++i) {
            if (!picture->data[i] || picture->linesize[i] < layout_.row_bytes[i])
                throw Error("pinned upload: the picture's planes are not of the staged layout");
            planes.data[i] = picture->data[i];
            planes.pitch[i] = size_t(picture->linesize[i]);
        }
        av::VideoFrame out;
        if (!pool_->get(out)) throw Error(noFrame());
        fill(out, planes, nullptr);
        return out;
    }
    /// Staged: `picture` (of the staged format and size) as a CUDA frame. Read where it is when it
    /// is `page_locked` (avp::PinnedFrameMemory tells); else copied into the block first, the one
    /// CPU pass over it, or, while the uploader has no block (see kStagingSwitch) or the memory
    /// none ready for it, read where it is all the same: the driver then copies it through
    /// page-locked buffers of its own, slower but the same frame.
    /// The block is the memory's from kStagingSwitch pageable pictures in a row on, and given back
    /// after as many page-locked ones.
    av::VideoFrame uploadPicture(const AVFrame *picture, bool page_locked) {
        copy_us_ = 0;
        if (page_locked) {
            pageable_run_ = 0;
            locked_run_ = std::min(locked_run_ + 1, kStagingSwitch);
            if (wanted_ && locked_run_ == kStagingSwitch) returnStagingBlock();
        } else {
            locked_run_ = 0;
            pageable_run_ = std::min(pageable_run_ + 1, kStagingSwitch);
        }
        uint8_t *const block = !page_locked && (wanted_ || pageable_run_ == kStagingSwitch) ? stagingBlock() : nullptr;
        if (!block) return uploadPlanes(picture);
        const auto started = std::chrono::steady_clock::now();
        for (int i = 0; i < 4 && layout_.row_bytes[i]; ++i)
            av_image_copy_plane(block + layout_.plane_offset[i], layout_.row_bytes[i], picture->data[i], picture->linesize[i],
                                layout_.row_bytes[i], layout_.rows[i]);
        copy_us_ = std::chrono::duration_cast<std::chrono::microseconds>(std::chrono::steady_clock::now() - started).count();
        return upload();
    }

private:
    static std::string noFrame() { return "pinned upload: av_hwframe_get_buffer: " + av::error2string(AVERROR(ENOMEM)); }

    // `host`: the picture's planes. `flat`: the same picture as layout() lays it out, when it is
    // (the block): a packed or staged one then goes over in one piece.
    void fill(av::VideoFrame &out, const HostPlanes &host, const uint8_t *flat) {
        std::string error;
        if (failed(cuCtxPushCurrent(cuda_->cuda_ctx), "cuCtxPushCurrent", error))
            throw Error("pinned upload: " + error);
        // The packed or staged picture is a buffer of this uploader alone, so its transfer need not wait.
        bool stop = false;
        if (staged_ && flat)
            stop = failed(cuMemcpyHtoDAsync(staged_, flat, size_t(layout_.frame_size), stream_), "cuMemcpyHtoDAsync", error);
        else if (staged_)
            stop = transfer(host, [&](int i) { return staged_ + CUdeviceptr(layout_.plane_offset[i]); },
                            [&](int i) { return size_t(layout_.row_bytes[i]); }, error);
        // A reader on the device's stream may have let go of this pool frame with its read
        // still queued: the writes wait for everything queued there so far.
        stop = stop || failed(cuEventRecord(readers_done_, cuda_->stream), "cuEventRecord", error) ||
               failed(cuStreamWaitEvent(stream_, readers_done_, 0), "cuStreamWaitEvent", error);
        if (!stop && unpack_) {
            AVFrame *frame = out.raw();
            // A kernel takes as many of these as it has parameters: the v210 ones not the last five.
            void *args[] = {&staged_, &layout_.row_bytes[0], &frame->width, &frame->height, &interlaced_,
                            &frame->data[0], &frame->linesize[0], &frame->data[1], &frame->linesize[1],
                            &red_shift_, &conversion_.kr, &conversion_.kb, &conversion_.full_range, &conversion_.opaque};
            stop = failed(cuLaunchKernel(unpack_, (frame->width + unpack_pixels_ - 1) / unpack_pixels_,
                                         (frame->height + unpack_rows_ - 1) / unpack_rows_, 1, 32, 8, 1, 0,
                                         stream_, args, nullptr), "cuLaunchKernel", error);
        }
        bool timed = false;
        if (!stop && convert_) {
            AVFrame *frame = out.raw();
            CUdeviceptr extra = 0;
            try {
                extra = pool_->extra(frame);
            } catch (const std::exception &e) {
                error = e.what();
            }
            // The conversion is timed on the device, between two events of the stream: the one
            // wait below is all this thread sleeps for a picture.
            stop = !error.empty() || failed(cuEventRecord(convert_from_, stream_), "cuEventRecord", error);
            try {
                if (!stop)
                    convert_->launch(stream_, staged_, layout_, frame, extra);
            } catch (const std::exception &e) {
                error = e.what();
            }
            timed = error.empty() && !failed(cuEventRecord(convert_to_, stream_), "cuEventRecord", error);
            stop = !error.empty();
        }
        if (!stop && !staged_)
            stop = transfer(host, [&](int i) { return reinterpret_cast<CUdeviceptr>(out.raw()->data[i]); },
                            [&](int i) { return size_t(out.raw()->linesize[i]); }, error);
        // Also after a failure: neither the frame nor the picture's memory may be reused while a
        // queued copy still reads or writes it.
        failed(cuStreamSynchronize(stream_), "cuStreamSynchronize", error);
        float convert_ms = 0;
        if (timed && !failed(cuEventElapsedTime(&convert_ms, convert_from_, convert_to_), "cuEventElapsedTime", error))
            convert_us_ = int64_t(convert_ms * 1000.f + .5f);
        CUcontext previous;
        cuCtxPopCurrent(&previous);
        if (!error.empty()) throw Error("pinned upload: " + error);
    }
};
