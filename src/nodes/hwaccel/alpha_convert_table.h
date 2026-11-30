#pragma once
// What the alpha conversion kernels (alpha_convert.cu) are told, shared with the host like
// cuda_rect_table.h: where the samples of a picture in its decoder's own layout are, and what
// frame to write. One reader serves every layout libavutil's descriptor can express as "component
// c of pixel x is `depth` bits at byte `offset + x * step` of a plane", so a new pixel format is a
// row in the host's family table (below), not a kernel.

struct AvpAlphaReader {
    unsigned long long plane[4];   // device addresses of the picture's planes
    int pitch[4];
    // Components in libavutil's order: 0..2 are Y' Cb Cr or R' G' B', 3 is alpha.
    int c_plane[4], c_step[4], c_offset[4], c_shift[4], c_depth[4];
    int bytes;                     // of a sample: 1, or 2 (a word, byte-swapped when big_endian)
    int big_endian, rgb, has_alpha;
    int log2_cw, log2_ch;          // chroma subsampling; a pixel takes its block's chroma sample
    int width, height;
    int premultiplied;             // the picture's colour is already multiplied by its alpha
    // (code - off) * gain is R' G' B' at 0..255, or Y' at 0..255 and Cb, Cr at -127.5..127.5,
    // which rv, gu, gv and bu (the source's matrix) turn into R' G' B'.
    float off[3], gain[3];
    float alpha_gain;              // code * alpha_gain is alpha at 0..1
    float rv, gu, gv, bu;
    // A key and fill pair: alpha is the luma of a second picture of the same size, the key, and the
    // picture above is the fill. (code - key_off) * key_gain is alpha, clamped to 0..1: a key
    // signal's luma has headroom on both sides (limited range) that is no alpha.
    int key;
    unsigned long long key_plane;
    int key_pitch, key_bytes, key_shift, key_depth;
    float key_off, key_gain;
};

struct AvpAlphaTarget {
    // alpha_to_bgra: plane 0, premultiplied bgra. alpha_to_yuva: Y, CbCr, A and Ac of the mixer's
    // alpha layer (yuva_frame.hpp), in the canvas's storage.
    unsigned long long plane[4];
    int pitch[4];
    int bytes, depth, shift;       // of a stored sample (p010: 2, 10, 6)
    int log2_ch;                   // 1: 4:2:0 canvas, 0: 4:2:2
    int interlaced;                // 4:2:0 chroma rows are taken field by field
    int transfer;                  // graphic_color.h: 0 HLG, 1 PQ, 2 SDR
    float white, peak;             // nits: SDR graphics white on an HDR canvas, and its peak
    // The picture is Y'CbCr of the canvas's own matrix and range: its codes are rescaled by
    // identity_gain (to 8-bit scale) instead of going through R'G'B'.
    int identity;
    float identity_gain;
};

#ifdef AVP_ALPHA_HOST
// Host side: the kernel image is built without FFmpeg include paths.
#include <cmath>
#include <string>

extern "C" {
#include <libavutil/csp.h>
#include <libavutil/pixdesc.h>
}

namespace avp::mixer {

/// The layouts the reader takes, by family. A family is the unit of support: its row says which
/// descriptors belong to it, and every format of it converts with no code of its own.
struct AlphaFamily {
    const char *name;
    bool (*accepts)(const AVPixFmtDescriptor &);
};

namespace alpha_family {
inline bool plain(const AVPixFmtDescriptor &d) {
    return !(d.flags & (AV_PIX_FMT_FLAG_BITSTREAM | AV_PIX_FMT_FLAG_PAL | AV_PIX_FMT_FLAG_HWACCEL |
                        AV_PIX_FMT_FLAG_FLOAT | AV_PIX_FMT_FLAG_BAYER | AV_PIX_FMT_FLAG_XYZ));
}
inline bool sameDepth(const AVPixFmtDescriptor &d, int low, int high) {
    for (int c = 0; c < d.nb_components; ++c)
        if (d.comp[c].depth != d.comp[0].depth || d.comp[c].depth < low || d.comp[c].depth > high) return false;
    return true;
}
// rgba, bgra, argb, abgr and their opaque twins (rgb0, bgr0, 0rgb, 0bgr).
inline bool packedRgb8(const AVPixFmtDescriptor &d) {
    return plain(d) && (d.flags & AV_PIX_FMT_FLAG_RGB) && !(d.flags & AV_PIX_FMT_FLAG_PLANAR) &&
           d.nb_components >= 3 && d.comp[0].step == 4 && sameDepth(d, 8, 8);
}
// yuv(a)420p, 422p and 444p at 8 to 16 bits, either byte order: each component a plane of its own.
inline bool planarYuv(const AVPixFmtDescriptor &d) {
    if (!plain(d) || (d.flags & AV_PIX_FMT_FLAG_RGB) || !(d.flags & AV_PIX_FMT_FLAG_PLANAR) || d.nb_components < 3 ||
        d.log2_chroma_w > 1 || d.log2_chroma_h > 1 || !sameDepth(d, 8, 16))
        return false;
    for (int c = 0; c < d.nb_components; ++c)
        if (d.comp[c].plane != c || d.comp[c].step != (d.comp[c].depth + 7) / 8) return false;
    return true;
}
// uyvy422, yuyv422, yvyu422: what an NDI receiver or a capture card delivers without alpha.
inline bool packedYuv422(const AVPixFmtDescriptor &d) {
    return plain(d) && !(d.flags & (AV_PIX_FMT_FLAG_RGB | AV_PIX_FMT_FLAG_PLANAR)) && d.nb_components == 3 &&
           d.log2_chroma_w == 1 && d.log2_chroma_h == 0 && d.comp[0].step == 2 && sameDepth(d, 8, 8);
}
// nv12, nv16, p010, p210, p016...: luma and an interleaved CbCr plane, what a GPU decoder makes;
// the fill of a key and fill pair.
inline bool semiplanarYuv(const AVPixFmtDescriptor &d) {
    return plain(d) && !(d.flags & AV_PIX_FMT_FLAG_RGB) && (d.flags & AV_PIX_FMT_FLAG_PLANAR) && d.nb_components == 3 &&
           d.log2_chroma_w <= 1 && d.log2_chroma_h <= 1 && sameDepth(d, 8, 16) && d.comp[0].plane == 0 &&
           d.comp[1].plane == 1 && d.comp[2].plane == 1 && d.comp[0].step == (d.comp[0].depth + 7) / 8 &&
           d.comp[1].step == 2 * d.comp[0].step && d.comp[2].step == d.comp[1].step;
}
}  // namespace alpha_family

inline const AlphaFamily kAlphaFamilies[] = {
    {"packed 8-bit RGB(A)", alpha_family::packedRgb8},
    {"planar YUV(A) 4:2:0/4:2:2/4:4:4 at 8 to 16 bits", alpha_family::planarYuv},
    {"semiplanar YUV 4:2:0/4:2:2 at 8 to 16 bits", alpha_family::semiplanarYuv},
    {"packed 8-bit 4:2:2", alpha_family::packedYuv422},
};

inline const AlphaFamily *alphaFamily(AVPixelFormat format) {
    const AVPixFmtDescriptor *d = av_pix_fmt_desc_get(format);
    if (d)
        for (const AlphaFamily &family : kAlphaFamilies)
            if (family.accepts(*d)) return &family;
    return nullptr;
}

/// Why `format` cannot be read, naming it and what can; empty when it can.
inline std::string alphaFormatProblem(AVPixelFormat format, const std::string &who) {
    if (alphaFamily(format)) return {};
    std::string families;
    for (const AlphaFamily &family : kAlphaFamilies) families += std::string(families.empty() ? "" : "; ") + family.name;
    const char *name = av_get_pix_fmt_name(format);
    return who + ": pixel format " + (name ? name : "none") + " has no alpha reader (supported families: " + families + ")";
}

/// The reader of a `width` x `height` picture of `format` (of a family: alphaFamily()), its
/// planes left for the caller to place. `space` and `range` are the picture's Y'CbCr matrix and
/// range: unspecified is BT.709 from 720 rows up and BT.601 below, limited range.
inline AvpAlphaReader alphaReader(AVPixelFormat format, int width, int height, AVColorSpace space, AVColorRange range,
                                  bool premultiplied) {
    const AVPixFmtDescriptor &d = *av_pix_fmt_desc_get(format);
    AvpAlphaReader r{};
    r.width = width;
    r.height = height;
    r.rgb = (d.flags & AV_PIX_FMT_FLAG_RGB) != 0;
    r.has_alpha = (d.flags & AV_PIX_FMT_FLAG_ALPHA) != 0;
    r.big_endian = (d.flags & AV_PIX_FMT_FLAG_BE) != 0;
    r.bytes = (d.comp[0].depth + 7) / 8;
    r.log2_cw = d.log2_chroma_w;
    r.log2_ch = d.log2_chroma_h;
    r.premultiplied = premultiplied && r.has_alpha;
    // libavutil lists a format's components as Y U V A or R G B A whatever their order in memory.
    for (int c = 0; c < d.nb_components; ++c) {
        const int slot = c == d.nb_components - 1 && r.has_alpha ? 3 : c;
        r.c_plane[slot] = d.comp[c].plane;
        r.c_step[slot] = d.comp[c].step;
        r.c_offset[slot] = d.comp[c].offset;
        r.c_shift[slot] = d.comp[c].shift;
        r.c_depth[slot] = d.comp[c].depth;
    }
    const int depth = d.comp[0].depth;
    const double max = double((1 << depth) - 1), unit = double(1 << (depth - 8));
    r.alpha_gain = r.has_alpha ? float(1.0 / double((1 << r.c_depth[3]) - 1)) : 1.f;
    if (r.rgb) {
        for (int c = 0; c < 3; ++c) r.gain[c] = float(255.0 / max);
        return r;
    }
    const bool full = range == AVCOL_RANGE_JPEG;
    r.off[0] = full ? 0.f : float(16 * unit);
    r.off[1] = r.off[2] = float(128 * unit);
    r.gain[0] = float(255.0 / (full ? max : 219 * unit));
    r.gain[1] = r.gain[2] = float(255.0 / (full ? max : 224 * unit));
    const AVLumaCoefficients *luma = av_csp_luma_coeffs_from_avcsp(space);
    if (!luma) luma = av_csp_luma_coeffs_from_avcsp(height >= 720 ? AVCOL_SPC_BT709 : AVCOL_SPC_SMPTE170M);
    const double kr = av_q2d(luma->cr), kb = av_q2d(luma->cb), kg = 1.0 - kr - kb;
    r.rv = float(2 * (1 - kr));
    r.bu = float(2 * (1 - kb));
    r.gu = float(-2 * kb * (1 - kb) / kg);
    r.gv = float(-2 * kr * (1 - kr) / kg);
    return r;
}

/// Why the luma of `format` cannot be a key; empty when it can: a plane of its own, one sample a
/// pixel (every planar and semiplanar Y'CbCr format, and gray).
inline std::string alphaKeyProblem(AVPixelFormat format, const std::string &who) {
    const AVPixFmtDescriptor *d = av_pix_fmt_desc_get(format);
    if (d && alpha_family::plain(*d) && !(d->flags & (AV_PIX_FMT_FLAG_RGB | AV_PIX_FMT_FLAG_BE)) && d->comp[0].plane == 0 && d->comp[0].offset == 0 &&
        d->comp[0].depth >= 8 && d->comp[0].depth <= 16 && d->comp[0].step == (d->comp[0].depth + 7) / 8)
        return {};
    const char *name = av_get_pix_fmt_name(format);
    return who + ": pixel format " + (name ? name : "none") + " cannot be a key (its luma must be a plane of its own, 8 to 16 bits, little-endian)";
}

/// Makes `reader` (of the fill) take its alpha from the luma of a key picture of `format`
/// (alphaKeyProblem() is empty for it), its plane left for the caller to place. `full`: luma 0 is
/// clear and the largest code opaque; else a key signal's limited range, 16 clear and 235 opaque
/// at 8 bits. `shaped`: the fill is already multiplied by the key (a shaped fill).
inline void alphaKeyReader(AvpAlphaReader &reader, AVPixelFormat format, bool full, bool shaped) {
    const AVPixFmtDescriptor &d = *av_pix_fmt_desc_get(format);
    const int depth = d.comp[0].depth;
    const double max = double((1 << depth) - 1), unit = double(1 << (depth - 8));
    reader.key = 1;
    reader.key_bytes = (depth + 7) / 8;
    reader.key_shift = d.comp[0].shift;
    reader.key_depth = depth;
    reader.key_off = full ? 0.f : float(16 * unit);
    reader.key_gain = float(1.0 / (full ? max : 219 * unit));
    reader.premultiplied = shaped;
}

/// The target for frames of `storage`: bgra, or a canvas format (yuvaCanvasFormat) whose colour is
/// `transfer` (graphic_color.h's id), its planes left for the caller to place.
inline AvpAlphaTarget alphaTarget(AVPixelFormat storage, int transfer, float white, float peak, bool interlaced) {
    const AVPixFmtDescriptor &d = *av_pix_fmt_desc_get(storage);
    AvpAlphaTarget t{};
    t.bytes = (d.comp[0].depth + 7) / 8;
    t.depth = d.comp[0].depth;
    t.shift = d.comp[0].shift;
    t.log2_ch = d.log2_chroma_h;
    t.interlaced = interlaced;
    t.transfer = transfer;
    t.white = white;
    t.peak = peak;
    return t;
}

/// Sets `target.identity` for `reader`: limited-range BT.709 Y'CbCr onto an SDR canvas (whose
/// codes graphic_color.h defines as exactly that) needs no trip through R'G'B'.
inline void alphaIdentity(const AvpAlphaReader &reader, AvpAlphaTarget &target) {
    const AVLumaCoefficients *bt709 = av_csp_luma_coeffs_from_avcsp(AVCOL_SPC_BT709);
    const int depth = reader.c_depth[0];
    target.identity = !reader.rgb && target.transfer == 2 && reader.off[0] != 0.f &&
                      std::fabs(reader.rv - float(2 * (1 - av_q2d(bt709->cr)))) < 1e-5f &&
                      std::fabs(reader.bu - float(2 * (1 - av_q2d(bt709->cb)))) < 1e-5f;
    target.identity_gain = 1.f / float(1 << (depth - 8));
}

/// Whether `target` (of an alpha layer) takes alpha_to_yuva_hdr, not alpha_to_yuva: a PQ or HLG
/// canvas (alpha_convert.cu says why there are two).
inline bool alphaYuvaHdr(const AvpAlphaTarget &target) { return target.transfer != 2; }

/// A launch of either kernel: blocks of kAlphaBlockX x kAlphaBlockY threads, a thread taking 8
/// pixels of a row (alpha_to_bgra: `log2_rows` 0) or of the 1 << `log2_rows` rows of a chroma row.
constexpr int kAlphaBlockX = 32, kAlphaBlockY = 8;
inline void alphaGrid(int width, int height, int log2_rows, unsigned &grid_x, unsigned &grid_y) {
    const int rows = (height + (1 << log2_rows) - 1) >> log2_rows;
    grid_x = unsigned((width + 8 * kAlphaBlockX - 1) / (8 * kAlphaBlockX));
    grid_y = unsigned((rows + kAlphaBlockY - 1) / kAlphaBlockY);
}

}  // namespace avp::mixer
#endif
