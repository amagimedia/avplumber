#pragma once
// A software decoder's pictures in page-locked host memory of a CUDA device, so the device reads
// them where the decoder wrote them (host_to_cuda) and no CPU copies a picture to get it there.
//
// Why the decoder allocates them, instead of the uploader page-locking whatever buffers arrive
// (cuMemHostRegister, cached by address): a registration outlives the pages it locked. Once
// libavcodec frees a pool buffer and the allocator unmaps it, a new buffer at the same address is
// still "registered", and the device silently reads the old pages (measured on driver 620.70:
// munmap, MADV_DONTNEED and malloc_trim all end so, with CUDA_SUCCESS). Nothing tells a consumer
// when an AVBuffer it does not own goes away, so only the allocator can pair lock and unlock.
// Registering each frame for its one transfer is safe but costs more CPU than the copy it saves.
//
// The memory is ordinary (not write-combined): decoders read their own pictures back.
//
// Blocks are made and freed by the device's keeper thread alone, paced (pinned_block_ledger.hpp
// says why): a decoder or an uploader only takes spare blocks and gives them back, and a picture
// that finds none ready (a clip's first frames while its blocks are being made, or past the
// budget) goes the way it would without page-locked memory, through a copy.
#include "cuda.hpp"
#include "hwaccel.hpp"
#include "pinned_block_ledger.hpp"
#include "util.hpp"

#include <unistd.h>

#include <condition_variable>
#include <cstring>
#include <memory>
#include <mutex>
#include <thread>

extern "C" {
#include <libavcodec/avcodec.h>
#include <libavutil/buffer.h>
#include <libavutil/frame.h>
#include <libavutil/hwcontext.h>
#include <libavutil/hwcontext_cuda.h>
#include <libavutil/imgutils.h>
#include <libavutil/pixdesc.h>
}

namespace avp {

/// The page-locked blocks of one CUDA device that decoders' frames and uploaders' staged pictures
/// live in: an instance-shared object under the device's hwaccel name. A consumer asks it whether
/// a frame may be read by the device directly.
class PinnedFrameMemory {
public:
    using Clock = PinnedBlockLedger::Clock;
    /// How long a block nobody wants is kept for the next owner of its size (a restart's).
    static constexpr std::chrono::seconds kLinger{30};
    /// The keeper's rest after each block it makes or frees, so that no burst of driver calls
    /// holds the context's lock tick after tick (a free behind a running kernel waits for it).
    static constexpr std::chrono::milliseconds kRestAfterGrow{50}, kRestAfterTrim{250};
    /// After the driver refused a block, how long before the keeper asks again.
    static constexpr std::chrono::seconds kRetryRefused{1};

private:
    mutable std::mutex mutex_;
    std::condition_variable wake_;
    PinnedBlockLedger ledger_;
    std::shared_ptr<HWAccelDevice> device_;
    CUcontext context_ = nullptr;
    bool stop_ = false, refusal_logged_ = false;
    uint64_t changes_ = 0;   // what an owner did, counted: the keeper looks again when it moves
    std::thread keeper_;

    // The lock is held.
    void changed() {
        ++changes_;
        wake_.notify_all();
    }
    // A quarter of the host's memory: page-locked memory is never swapped out.
    static size_t defaultBudget() {
        const long pages = sysconf(_SC_PHYS_PAGES), page = sysconf(_SC_PAGE_SIZE);
        return pages > 0 && page > 0 ? size_t(pages) * size_t(page) / 4 : 0;
    }
    // One driver call with the device's context current. The context is current for nothing else.
    template<typename Call> CUresult inContext(Call &&call) {
        CUresult r = cuCtxPushCurrent(context_);
        if (r != CUDA_SUCCESS) return r;
        r = call();
        CUcontext previous;
        cuCtxPopCurrent(&previous);
        return r;
    }
    void keep() {
        std::unique_lock<std::mutex> lock(mutex_);
        while (!stop_) {
            PinnedBlockLedger::Chore chore = ledger_.next(Clock::now());
            const size_t budget = ledger_.budget();
            const uint64_t seen = changes_;
            lock.unlock();
            for (const std::string &name: chore.over_budget)
                logstream << "pinned frames: " << name << ": the page-locked memory budget (" << (budget >> 20)
                          << " MiB) is spent: its pictures are copied";
            Clock::duration rest{};
            if (chore.kind == PinnedBlockLedger::Chore::Grow) {
                void *block = nullptr;
                const CUresult r = inContext([&] { return cuMemHostAlloc(&block, chore.bytes, 0); });
                // Zeroed once, as the blocks of libavcodec's own pool are (av_buffer_allocz).
                if (r == CUDA_SUCCESS) std::memset(block, 0, chore.bytes);
                lock.lock();
                if (r == CUDA_SUCCESS) {
                    ledger_.grown(static_cast<uint8_t *>(block), chore.bytes, Clock::now());
                } else {
                    ledger_.refused(Clock::now() + kRetryRefused);
                    if (!refusal_logged_)
                        logstream << "pinned frames: cuMemHostAlloc of " << chore.bytes << " bytes: " << getCudaDrvErrorString(r)
                                  << ": pictures are copied until the device gives page-locked memory again";
                    refusal_logged_ = true;
                }
                lock.unlock();
                rest = kRestAfterGrow;
            } else if (chore.kind == PinnedBlockLedger::Chore::Trim) {
                inContext([&] { return cuMemFreeHost(chore.block); });
                rest = kRestAfterTrim;
            }
            lock.lock();
            const auto moved = [&] { return stop_ || changes_ != seen; };
            if (chore.kind != PinnedBlockLedger::Chore::None)
                wake_.wait_for(lock, rest, [this] { return stop_; });
            else if (chore.wake == Clock::time_point::max())
                wake_.wait(lock, moved);
            else
                wake_.wait_until(lock, chore.wake, moved);
        }
    }

public:
    PinnedFrameMemory(): ledger_(defaultBudget(), kLinger) {}
    PinnedFrameMemory(const PinnedFrameMemory &) = delete;
    PinnedFrameMemory &operator=(const PinnedFrameMemory &) = delete;
    ~PinnedFrameMemory() {
        {
            std::lock_guard<std::mutex> lock(mutex_);
            stop_ = true;
        }
        wake_.notify_all();
        if (keeper_.joinable()) keeper_.join();
        // Every owner is gone (each holds this object): all blocks are spare.
        for (uint8_t *block: ledger_.drain()) inContext([&] { return cuMemFreeHost(block); });
    }

    /// The CUDA device whose memory this is; starts the keeper. Every caller names the same one.
    void attach(const std::shared_ptr<HWAccelDevice> &device) {
        if (!device || device->hardwarePixelFormat() != AV_PIX_FMT_CUDA) throw Error("page-locked frames need a CUDA hwaccel");
        const CUcontext context = static_cast<AVCUDADeviceContext *>(
            reinterpret_cast<AVHWDeviceContext *>(device->deviceContext()->data)->hwctx)->cuda_ctx;
        std::lock_guard<std::mutex> lock(mutex_);
        if (device_) {
            if (context != context_) throw Error("page-locked frames: one hwaccel name, two CUDA devices");
            return;
        }
        device_ = device;
        context_ = context;
        keeper_ = std::thread(&PinnedFrameMemory::keep, this);
    }
    /// Page-locked bytes all owners together may have; 0 for no limit. By default a quarter of
    /// the host's memory.
    void setBudget(size_t bytes) {
        std::lock_guard<std::mutex> lock(mutex_);
        ledger_.setBudget(bytes);
        changed();
    }
    /// An owner's budget for the whole device (PinnedBlockLedger::askBudget): the first asked
    /// replaces the default, later ones only raise it, so the order owners open in does not matter.
    void askBudget(size_t bytes) {
        std::lock_guard<std::mutex> lock(mutex_);
        ledger_.askBudget(bytes);
        changed();
    }

    /// PinnedBlockLedger's, for the device's owners: `owner` will want `count` blocks of `bytes`.
    void want(const void *owner, size_t bytes, int count, std::string name) {
        std::lock_guard<std::mutex> lock(mutex_);
        ledger_.want(owner, bytes, count, std::move(name));
        changed();
    }
    void forget(const void *owner) {
        std::lock_guard<std::mutex> lock(mutex_);
        ledger_.forget(owner);
        changed();
    }
    /// A spare block, or null when none is ready. Never a driver call: any thread may ask.
    uint8_t *take(const void *owner, size_t bytes) {
        std::lock_guard<std::mutex> lock(mutex_);
        uint8_t *block = ledger_.take(owner, bytes);
        if (!block) changed();
        return block;
    }
    /// A block taken before back, for the next owner of its size. Never a driver call.
    void give(const void *owner, uint8_t *block) {
        std::lock_guard<std::mutex> lock(mutex_);
        ledger_.give(owner, block, Clock::now());
        changed();
    }

    /// Whether every buffer of `frame` is a block of this memory, alive for as long as the frame is.
    bool holds(const AVFrame *frame) const {
        std::lock_guard<std::mutex> lock(mutex_);
        if (!frame->buf[0]) return false;
        for (int i = 0; i < AV_NUM_DATA_POINTERS && frame->buf[i]; ++i)
            if (!ledger_.holds(frame->buf[i]->data)) return false;
        return true;
    }
    /// Host memory page-locked now, in bytes, and how much of it no owner holds.
    size_t bytes() const {
        std::lock_guard<std::mutex> lock(mutex_);
        return ledger_.bytes();
    }
    size_t spareBytes() const {
        std::lock_guard<std::mutex> lock(mutex_);
        return ledger_.spareBytes();
    }
};

/// One decoder's frames in a PinnedFrameMemory: what its AVCodecContext::get_buffer2 calls. Each
/// frame is one block from a pool, which keeps as many blocks as were ever out at once, as
/// libavcodec's own pool does, and gives them back to the memory when it goes (a reopened decoder
/// of the same layout takes them again). Frames still out keep their memory after this object has gone.
class PinnedFramePool {
    // The memory's owner of a pool's blocks; lives as long as FFmpeg's pool, which outlives this
    // object with its frames.
    struct Owner {
        std::shared_ptr<PinnedFrameMemory> memory;
    };
    std::shared_ptr<PinnedFrameMemory> memory_;
    std::string name_;
    int blocks_ = 0;   // wanted ahead
    std::mutex mutex_;   // frame threads ask for buffers at the same time
    AVBufferPool *pool_ = nullptr;
    Owner *owner_ = nullptr;   // pool_'s
    // What pool_ was laid out for, and the layout.
    int format_ = AV_PIX_FMT_NONE, width_ = 0, height_ = 0;
    int linesize_[4] = {};
    size_t offset_[4] = {};

    static void forget(void *opaque) { delete static_cast<Owner *>(opaque); }
    static AVBufferRef *allocate(void *opaque, size_t size) {
        auto *owner = static_cast<Owner *>(opaque);
        uint8_t *block = owner->memory->take(owner, size);
        if (!block) return nullptr;
        AVBufferRef *buffer = av_buffer_create(block, size, &PinnedFramePool::free, owner, 0);
        if (!buffer) owner->memory->give(owner, block);
        return buffer;
    }
    static void free(void *opaque, uint8_t *data) {
        auto *owner = static_cast<Owner *>(opaque);
        owner->memory->give(owner, data);
    }
    // Lets go of pool_: its blocks go back to the memory as their frames come back.
    void drop() {
        if (owner_) memory_->forget(owner_);
        owner_ = nullptr;
        av_buffer_pool_uninit(&pool_);
    }

    // Lays the pool out for `frame`. What avcodec_default_get_buffer2 does before it allocates
    // (libavcodec/get_buffer.c, update_frame_pool): libavcodec has no call that tells a decoder's
    // frame layout without also allocating the frame from its own pool. One block a frame here,
    // each plane with the slack libavcodec gives it.
    int layOut(AVCodecContext *codec, const AVFrame *frame) {
        const auto format = static_cast<AVPixelFormat>(frame->format);
        int width = frame->width, height = frame->height, align[AV_NUM_DATA_POINTERS], linesize[4], unaligned;
        avcodec_align_dimensions2(codec, &width, &height, align);
        do {
            // Each plane's stride is to be a multiple of its alignment: widen until all are.
            if (const int r = av_image_fill_linesizes(linesize, format, width); r < 0) return r;
            width += width & ~(width - 1);
            unaligned = 0;
            for (int i = 0; i < 4; ++i) unaligned |= linesize[i] % align[i];
        } while (unaligned);
        ptrdiff_t strides[4];
        size_t sizes[4], total = 0;
        for (int i = 0; i < 4; ++i) strides[i] = linesize[i];
        if (const int r = av_image_fill_plane_sizes(sizes, format, height, strides); r < 0) return r;
        const size_t slack = 16 + kAlign - 1;   // get_buffer.c: decoders read a little past a plane
        for (int i = 0; i < 4; ++i) {
            offset_[i] = total;
            linesize_[i] = linesize[i];
            if (sizes[i]) total += (sizes[i] + slack + kAlign - 1) / kAlign * kAlign;
        }
        drop();
        auto *owner = new Owner{memory_};
        pool_ = av_buffer_pool_init2(total, owner, &PinnedFramePool::allocate, &PinnedFramePool::forget);
        if (!pool_) {
            delete owner;
            format_ = AV_PIX_FMT_NONE;
            return AVERROR(ENOMEM);
        }
        owner_ = owner;
        memory_->want(owner_, total, blocks_, name_);
        format_ = frame->format;
        width_ = frame->width;
        height_ = frame->height;
        return 0;
    }

public:
    static constexpr size_t kAlign = 64;   // of every plane: libavcodec's widest SIMD (its STRIDE_ALIGN)

    /// `blocks`: how many frames the decoder is expected to have out at once (its threads', and
    /// those queued after it), made ahead of its frames from prepare() on; more are made as it
    /// turns out to need them. `name` is what the log calls the decoder.
    PinnedFramePool(std::shared_ptr<PinnedFrameMemory> memory, const std::shared_ptr<HWAccelDevice> &device,
                    std::string name, int blocks): memory_(std::move(memory)), name_(std::move(name)), blocks_(blocks) {
        if (!memory_) throw Error("page-locked decoder frames need the device's memory");
        memory_->attach(device);
    }
    PinnedFramePool(const PinnedFramePool &) = delete;
    PinnedFramePool &operator=(const PinnedFramePool &) = delete;
    ~PinnedFramePool() { drop(); }

    /// Lays the pool out for the stream `stream` describes, at decoder open: the memory starts
    /// making its blocks before the first frame is decoded. A stream whose frames turn out
    /// otherwise is laid out again at its first frame.
    void prepare(const AVCodecParameters *stream) {
        if (stream->codec_type != AVMEDIA_TYPE_VIDEO || stream->format < 0 || stream->width <= 0 || stream->height <= 0) return;
        // avcodec_align_dimensions2 reads the codec id, pixel format and lowres alone.
        std::unique_ptr<AVCodecContext, void (*)(AVCodecContext *)> codec(avcodec_alloc_context3(nullptr), [](AVCodecContext *c) {
            avcodec_free_context(&c);
        });
        if (!codec || avcodec_parameters_to_context(codec.get(), stream) < 0) return;
        AVFrame frame{};
        frame.format = stream->format;
        frame.width = stream->width;
        frame.height = stream->height;
        std::lock_guard<std::mutex> lock(mutex_);
        layOut(codec.get(), &frame);
    }

    /// AVCodecContext::get_buffer2. Libavcodec's own buffers for what cannot live here: a decoder
    /// that does not take a caller's buffers, a hardware or paletted frame, anything but video, or
    /// when the memory has no block ready (its first frames while the blocks are made, the budget
    /// spent, the device out of page-locked memory): the frame is then uploaded through a copy, as
    /// without this pool.
    int getBuffer(AVCodecContext *codec, AVFrame *frame, int flags) {
        const AVPixFmtDescriptor *layout = av_pix_fmt_desc_get(static_cast<AVPixelFormat>(frame->format));
        if (codec->codec_type != AVMEDIA_TYPE_VIDEO || !(codec->codec->capabilities & AV_CODEC_CAP_DR1) || !layout ||
            (layout->flags & (AV_PIX_FMT_FLAG_HWACCEL | AV_PIX_FMT_FLAG_PAL)))
            return avcodec_default_get_buffer2(codec, frame, flags);
        AVBufferRef *block = nullptr;
        {
            std::lock_guard<std::mutex> lock(mutex_);
            if (!pool_ || frame->format != format_ || frame->width != width_ || frame->height != height_)
                if (const int r = layOut(codec, frame); r < 0) return r;
            if ((block = av_buffer_pool_get(pool_))) {
                for (int i = 0; i < 4; ++i) {
                    frame->linesize[i] = linesize_[i];
                    frame->data[i] = linesize_[i] ? block->data + offset_[i] : nullptr;
                }
            }
        }
        if (!block) return avcodec_default_get_buffer2(codec, frame, flags);
        frame->buf[0] = block;
        frame->extended_data = frame->data;
        return 0;
    }
};

}   // namespace avp
