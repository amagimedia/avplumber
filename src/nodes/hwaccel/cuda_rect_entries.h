#pragma once
// Which composite kernel entry a rect table takes (cuda_rect_scale.cu): the host picks it per frame
// from what the table holds, and whether a layer gets filtering textures. No CUDA here, so both
// choices are testable on their own.

#include <algorithm>

namespace avp::mixer {

enum class CompositeEntry {
    Packed4, Yuv, YuvArray, Full, Array, Opacity, OpacityArray, YuvFilter, YuvArrayFilter, YuvWideFilter, YuvUnitFilter,
    Filter, RgbFilter, LinearLight, YuvAffine, Affine, Yuva, YuvaRgb, YuvaFilter, Flatten, FlattenLean
};

/// What a table holds: packed RGB(A) layers, faded keys, CUarray sources, filtered or demoted
/// layers, the 4x4 cubic or 8 samples, transformed (sub-pixel or rotated) layers, packed RGB(A)
/// layers under a filter other than bilinear (a table with one has `rgb` and `filter` set too),
/// packed layers averaged in linear light (always filtered ones: `rgb_filter` is set with it),
/// CUarray YUV planes with texture-unit taps (`yuv_filtered`: only under 8 samples or area, so
/// `array`, `filter` and `wide` are set with it). `yuva`: an alpha layer (AVP_RECT_KIND_YUVA),
/// which only the entries made for such tables draw. `alpha_out`: the canvas is itself an alpha
/// layer (a flattened scene).
struct TableKinds {
    bool rgb = false, fade = false, array = false, filter = false, wide = false, affine = false, rgb_filter = false,
         linear_light = false, unit_taps = false, yuva = false, alpha_out = false;
};

/// The entry for a table on a canvas of `planes` planes. A table without a transformed layer takes
/// the entry it always took; the affine entries draw every kind, the lean one YUV from linear buffers.
inline CompositeEntry compositeEntry(const TableKinds &k, int planes) {
    if (planes == 1) return CompositeEntry::Packed4;
    // An alpha canvas, or an alpha layer beside a transformed layer or a packed one under a filter:
    // the one entry that does everything (every filter, packed layers included, and transformed
    // layers; it draws linear_light layers on their codes and CUarray planes with exact taps, as the
    // affine entries do); an alpha canvas of bilinear, untransformed layers, its lean twin. Alpha
    // layers beside YUV layers under a filter (or under one themselves) have YuvaFilter, which also
    // takes CUarray planes' exact taps; drawn bilinear, they have their own two, lean and beside
    // packed layers. A table without an alpha layer takes the entry below it always took.
    if (k.alpha_out) return k.affine || k.filter ? CompositeEntry::Flatten : CompositeEntry::FlattenLean;
    if (k.yuva && k.filter && !k.affine && !k.rgb && !k.fade) return CompositeEntry::YuvaFilter;
    if (k.yuva && (k.affine || k.filter)) return CompositeEntry::Flatten;
    if (k.yuva) return k.rgb || k.fade ? CompositeEntry::YuvaRgb : CompositeEntry::Yuva;
    if (k.affine) return !k.rgb && !k.array && !k.fade ? CompositeEntry::YuvAffine : CompositeEntry::Affine;
    // RgbFilter and LinearLight are the only entries here that draw packed layers under a filter.
    // They run two blocks per SM where the others run three, so a table whose packed layers are all
    // bilinear (a key over a filtered multiview) keeps Filter, and YUV-only tables the leaner
    // entries. LinearLight is RgbFilter plus the linear-light average, which costs the other layers
    // of its table, so only a table that asks for it pays. A table with a transformed layer does not
    // get it (the check above comes first): an affine entry with that code would be another copy
    // of the module's largest entry, so such a table draws linear_light layers on their codes.
    // YuvUnitFilter is YuvWideFilter plus the texture-unit taps of CUarray planes, whose spills
    // would slow the YUV-only grids from linear buffers (NVDEC) if every wide table took them.
    if (k.filter)
        return k.rgb_filter ? (k.linear_light ? CompositeEntry::LinearLight : CompositeEntry::RgbFilter)
             : k.rgb ? CompositeEntry::Filter
             : k.wide ? (k.unit_taps ? CompositeEntry::YuvUnitFilter : CompositeEntry::YuvWideFilter)
             : k.array ? CompositeEntry::YuvArrayFilter : CompositeEntry::YuvFilter;
    if (k.fade) return k.array ? CompositeEntry::OpacityArray : CompositeEntry::Opacity;
    if (k.rgb) return k.array ? CompositeEntry::Array : CompositeEntry::Full;
    return k.array ? CompositeEntry::YuvArray : CompositeEntry::Yuv;
}

/// Whether a layer under multisample or area may take its taps from the texture unit (a filtering
/// texture: an opaque or premultiplied packed layer's src[1] or linear_tex, a CUarray YUV layer's
/// yuv_filtered). The unit weights a tap with 8 fractional bits, so its taps are only near the
/// exact ones: within an 8-bit code where a sample averages many taps, on an 8-bit SDR canvas.
/// So only there: `canvas_depth` 8, no PQ or HLG (`hdr`: the canvas's transfer, or a YUV source's),
/// and a shrink of 2:1 or more on both axes (`shrink_x`, `shrink_y`: source units per canvas
/// sample; a transformed layer's footprint), so a layer that enlarges or barely shrinks along one
/// axis takes exact taps. A `linear_light` layer needs 4:1 on both axes: its weights' rounding is
/// an error in linear light, which the way back to sRGB codes enlarges in the dark (up to 6 codes
/// at 2.5:1, cuda_rect_scale.cu). 10-bit and HDR canvases, smaller shrinks and enlargements draw
/// exact taps.
inline bool unitTapsAllowed(int canvas_depth, bool hdr, float shrink_x, float shrink_y, bool linear_light = false) {
    return canvas_depth == 8 && !hdr && std::min(shrink_x, shrink_y) >= (linear_light ? 4.f : 2.f);
}

/// Whether a transformed layer's map (AffinePlane::m) keeps the source's axes on the canvas's: no
/// rotation but quarter turns. A rotated layer's taps fall at fractions of a texel the unit's 8-bit
/// weights round everywhere: two codes under `area` on a one-pixel checker at 8:1 (rotated 20
/// degrees), so such a layer takes exact taps whatever its shrink.
inline bool axisAligned(const float m[6]) {
    return (m[1] == 0.f && m[3] == 0.f) || (m[0] == 0.f && m[4] == 0.f);
}

/// Whether the entry's grid interleaves the planes' rows (cuda_rect_table.h) instead of spanning
/// them in gridDim.z.
inline bool interleavedGrid(CompositeEntry entry) {
    return entry == CompositeEntry::Filter || entry == CompositeEntry::RgbFilter || entry == CompositeEntry::LinearLight;
}

/// Whether the entry is two kernels, one per plane, each launched with gridDim.z = 1: the flatten
/// entry (composite_planes_flatten for luma, composite_planes_flatten_chroma for chroma).
inline bool perPlaneGrid(CompositeEntry entry) {
    return entry == CompositeEntry::Flatten;
}

}
