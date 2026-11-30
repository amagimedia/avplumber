#pragma once
// The frames a flatten node draws into: alpha layers (yuva_frame.hpp) of one canvas, a bounded set
// of buffers reused whole. A buffer is a canvas frame plus one block for A and Ac, and it remembers
// the rectangles it was last drawn with, one per layer: the flatten pass writes only where its layers
// are (CudaRectDraw::drawFlatten), so before a buffer is reused only what it still shows elsewhere
// has to be cleared, and FFmpeg's pools, which pair a frame with any free buffer, cannot keep that.
// Bounded because consumers hold frames (a playout's held frame, a keyer's queue): past the cap a
// tick is skipped and counted instead of the device filling up.
#include "../../hwaccel.hpp"
#include "cuda_rect_frame.hpp"
#include "cuda_rect_viewport.h"
#include "yuva_frame.hpp"

#include <atomic>
#include <memory>
#include <vector>

namespace avp::mixer {

class YuvaPool {
    struct Buffer {
        AVFrame *frame = nullptr;       // the canvas frame: Y and CbCr
        CUdeviceptr alpha = 0;          // A, then Ac (YuvaLayout)
        std::atomic<bool> leased{false};
        std::vector<RectViewport> drawn;   // by the node's render thread, while it holds the lease
    };
    // Shared with every frame handed out: a consumer may let go of the last one after the node.
    struct State {
        avp::AvBufferRef frames;
        CUcontext context = nullptr;
        YuvaLayout layout;
        RectViewport whole;
        std::vector<std::unique_ptr<Buffer>> buffers;   // grown by the render thread only
        ~State() {
            if (buffers.empty()) return;
            CUcontext previous = nullptr;
            cuCtxPushCurrent(context);
            for (auto &buffer : buffers) {
                if (buffer->alpha) cuMemFree(buffer->alpha);
                av_frame_free(&buffer->frame);
            }
            cuCtxPopCurrent(&previous);
        }
    };
    struct Lease {
        std::shared_ptr<State> state;
        Buffer *buffer;
    };
    std::shared_ptr<State> state_ = std::make_shared<State>();
    const size_t cap_;
    const std::string type_;
    Buffer *last_ = nullptr;

    static void release(void *opaque, uint8_t *) {
        auto *lease = static_cast<Lease *>(opaque);
        lease->buffer->leased.store(false, std::memory_order_release);
        delete lease;
    }

public:
    /// At most `cap` buffers of `canvas` on `hw`, allocated as they are first needed.
    YuvaPool(HWAccelDevice &hw, const CudaRectDraw::Canvas &canvas, size_t cap, const std::string &type)
        : cap_(cap), type_(type) {
        state_->frames = allocCanvasFrames(hw, canvas, type);
        const auto *device = reinterpret_cast<const AVHWDeviceContext *>(hw.deviceContext()->data);
        state_->context = static_cast<const AVCUDADeviceContext *>(device->hwctx)->cuda_ctx;
        state_->layout = yuvaLayout(canvas.sw_fmt, canvas.width, canvas.height);
        state_->whole = {0, 0, canvas.width, canvas.height};
        if (!state_->layout.bytes) throw Error(type + ": an alpha canvas must be nv12, nv16, p010le or p210le");
    }

    size_t allocated() const { return state_->buffers.size(); }
    size_t cap() const { return cap_; }

    /// A frame to draw into, null when every buffer is still in use. The device's context is
    /// current. drawn() then names what the buffer holds: the whole canvas for a new one.
    av::VideoFrame acquire() {
        Buffer *buffer = nullptr;
        for (auto &candidate : state_->buffers)
            if (!candidate->leased.load(std::memory_order_acquire)) { buffer = candidate.get(); break; }
        if (!buffer) {
            if (state_->buffers.size() >= cap_) return {};
            auto fresh = std::make_unique<Buffer>();
            fresh->frame = av_frame_alloc();
            const int r = fresh->frame ? av_hwframe_get_buffer(state_->frames.get(), fresh->frame, 0) : AVERROR(ENOMEM);
            if (r < 0 || cuMemAlloc(&fresh->alpha, state_->layout.bytes) != CUDA_SUCCESS) {
                av_frame_free(&fresh->frame);
                throw NoCanvasFrame(type_ + ": cannot allocate an alpha layer buffer");
            }
            // Never drawn: all of it is to be cleared before its first use.
            fresh->drawn = {state_->whole};
            state_->buffers.push_back(std::move(fresh));
            buffer = state_->buffers.back().get();
        }
        av::VideoFrame out;
        AVFrame *f = out.raw();
        const AVFrame *base = buffer->frame;
        auto *lease = new Lease{state_, buffer};
        // The planes stay the buffer's; this reference only tells the pool when the last reader let go.
        f->buf[0] = av_buffer_create(base->data[0], 0, release, lease, AV_BUFFER_FLAG_READONLY);
        f->hw_frames_ctx = av_buffer_ref(base->hw_frames_ctx);
        if (!f->buf[0] || !f->hw_frames_ctx) {
            if (!f->buf[0]) delete lease;
            av_frame_unref(f);
            throw NoCanvasFrame(type_ + ": out of memory");
        }
        buffer->leased.store(true, std::memory_order_release);
        f->format = base->format;
        f->width = base->width;
        f->height = base->height;
        for (int p = 0; p < 2; ++p) {
            f->data[p] = base->data[p];
            f->linesize[p] = base->linesize[p];
        }
        attachYuvaPlanes(f, buffer->alpha, state_->layout);
        out.setComplete(true);
        last_ = buffer;
        return out;
    }

    /// The rectangles the buffer of the last acquire() was drawn with; the render thread updates them.
    std::vector<RectViewport> &drawn() { return last_->drawn; }
};

}  // namespace avp::mixer
