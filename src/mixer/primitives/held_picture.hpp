#pragma once
// A picture a node keeps a reference to, to tell later whether another frame shows the same one
// without reading a sample. The same buffer at the same planes is the same picture while this
// reference lives: nobody writes into a buffer others hold, and its pool cannot hand it out
// again. A timestamp tells nothing here (a still repeated at the canvas rate, a flattened scene
// handed out again unchanged: one buffer, a new timestamp each tick), and neither does an address
// alone (a pool hands a freed buffer out again with another picture in it).
#include <avcpp/frame.h>

namespace avp::mixer {

/// Whether `a` and `b` reference one buffer and the same planes of it.
inline bool samePicture(const AVFrame *a, const AVFrame *b) {
    if (!a || !b || !a->buf[0] || !b->buf[0] || a->buf[0]->buffer != b->buf[0]->buffer) return false;
    if (a->format != b->format || a->width != b->width || a->height != b->height) return false;
    for (int p = 0; p < 4; ++p)
        if (a->data[p] != b->data[p] || a->linesize[p] != b->linesize[p]) return false;
    return true;
}

class HeldPicture {
    av::VideoFrame frame_;
public:
    HeldPicture() = default;
    explicit HeldPicture(const av::VideoFrame &frame) : frame_(frame) {}
    /// False for one that holds nothing: an empty frame has no buffer.
    bool shows(const AVFrame *frame) const { return samePicture(frame_.raw(), frame); }
};

}  // namespace avp::mixer
