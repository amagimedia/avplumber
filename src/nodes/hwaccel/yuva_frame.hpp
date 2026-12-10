#pragma once
// The mixer's alpha layer: a CUDA frame in the canvas's own semiplanar format whose Y and CbCr
// planes are premultiplied over video black, plus two alpha planes. FFmpeg has no semiplanar
// format with alpha, so A and Ac ride in data[2] and data[3]; for these sw_formats FFmpeg never
// sets them, so their presence (with alpha_mode premultiplied) identifies the layout without a
// side channel, and av_frame_ref carries them like any plane.
//   Y    = ky + a  (Y'  - ky)    ky = 16 << (depth - 8),  a  = A  / max
//   CbCr = kc + ac (C'  - kc)    kc = 128 << (depth - 8), ac = Ac / max
// A has one sample per luma sample. Ac has one per CbCr pair: the coverage that pair was
// premultiplied with. A separate Ac keeps chroma associative when layers overlap inside one chroma
// block (the mean of A is not the compounded coverage). Both are full range 0..max in the luma's
// storage: one byte, or a 16-bit word with the value in the high `depth` bits like P010. Their
// memory belongs to one of the frame's buf[] references; consumers never assume which.
#include <cstddef>
#include <cstdint>

extern "C" {
#include <libavutil/frame.h>
#include <libavutil/hwcontext.h>
#include <libavutil/pixdesc.h>
}
#include "../../frame_alpha_mode.hpp"

namespace avp::mixer {

struct YuvaPlanes {
    uint64_t a = 0, ac = 0;          // CUdeviceptr of A and Ac
    int a_pitch = 0, ac_pitch = 0;   // bytes
    int bytes = 1;                   // per sample: 1 or 2
    int depth = 8;                   // significant bits; max = (1 << depth) - 1
    int shift = 0;                   // the value sits at bit `shift` of its storage (P010: 6)
    int log2_chroma_w = 1, log2_chroma_h = 1;
};

/// Where A and Ac sit in one block: A first, Ac after it, each pitch aligned to `align`.
struct YuvaLayout {
    int a_pitch = 0, ac_pitch = 0;
    size_t ac_offset = 0, bytes = 0;
};

/// The canvas formats an alpha layer may use.
inline bool yuvaCanvasFormat(AVPixelFormat sw) {
    return sw == AV_PIX_FMT_NV12 || sw == AV_PIX_FMT_NV16 || sw == AV_PIX_FMT_P010LE || sw == AV_PIX_FMT_P210LE;
}

inline size_t yuvaAlign(size_t v, size_t align) { return (v + align - 1) / align * align; }

/// Block layout for a width x height alpha layer of `sw`; `align` a power of two (256 suits textures).
inline YuvaLayout yuvaLayout(AVPixelFormat sw, int width, int height, int align = 256) {
    const AVPixFmtDescriptor *d = av_pix_fmt_desc_get(sw);
    YuvaLayout l;
    if (!d || !yuvaCanvasFormat(sw) || width <= 0 || height <= 0) return l;
    const int bytes = d->comp[0].step;
    const int cw = -((-width) >> d->log2_chroma_w), ch = -((-height) >> d->log2_chroma_h);
    l.a_pitch = int(yuvaAlign(size_t(width) * bytes, align));
    l.ac_pitch = int(yuvaAlign(size_t(cw) * bytes, align));
    l.ac_offset = yuvaAlign(size_t(l.a_pitch) * height, align);
    l.bytes = l.ac_offset + size_t(l.ac_pitch) * ch;
    return l;
}

/// Points data[2]/data[3] of `f` at a block laid out by yuvaLayout() and, from libavutil 60.11,
/// marks the frame premultiplied. The caller keeps the block alive through one of f->buf[].
inline void attachYuvaPlanes(AVFrame *f, uint64_t base, const YuvaLayout &l) {
    f->data[2] = reinterpret_cast<uint8_t *>(uintptr_t(base));
    f->data[3] = reinterpret_cast<uint8_t *>(uintptr_t(base + l.ac_offset));
    f->linesize[2] = l.a_pitch;
    f->linesize[3] = l.ac_pitch;
#if AVP_HAVE_FRAME_ALPHA_MODE
    f->alpha_mode = AVALPHA_MODE_PREMULTIPLIED;
#endif
}

/// True, filling `out` when given, only for an alpha layer: a CUDA frame of a canvas semiplanar
/// sw_format with both alpha planes set and premultiplied alpha.
inline bool yuvaPlanes(const AVFrame *f, YuvaPlanes *out = nullptr) {
    if (!f || f->format != AV_PIX_FMT_CUDA || !f->hw_frames_ctx || !f->data[2] || !f->data[3])
        return false;
    // Before libavutil 60.11 the planes alone identify the layout: the tag cannot be stored.
#if AVP_HAVE_FRAME_ALPHA_MODE
    if (f->alpha_mode != AVALPHA_MODE_PREMULTIPLIED) return false;
#endif
    const auto *ctx = reinterpret_cast<const AVHWFramesContext *>(f->hw_frames_ctx->data);
    if (!yuvaCanvasFormat(ctx->sw_format)) return false;
    if (out) {
        const AVPixFmtDescriptor *d = av_pix_fmt_desc_get(ctx->sw_format);
        out->a = uint64_t(uintptr_t(f->data[2]));
        out->ac = uint64_t(uintptr_t(f->data[3]));
        out->a_pitch = f->linesize[2];
        out->ac_pitch = f->linesize[3];
        out->bytes = d->comp[0].step;
        out->depth = d->comp[0].depth;
        out->shift = d->comp[0].shift;
        out->log2_chroma_w = d->log2_chroma_w;
        out->log2_chroma_h = d->log2_chroma_h;
    }
    return true;
}

}  // namespace avp::mixer
