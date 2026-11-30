// CUDA compositor kernel: one launch composes a whole canvas from a rect table
// (see cuda_rect_table.h and CudaRectDraw). Semiplanar YUV canvases (NV12,
// P010, P210) take same-format YUV, lower- and higher-depth semiplanar and
// packed RGB(A) sources; packed 8-bit canvases (rgb0, rgba) take same-format sources.
#include <cuda_runtime.h>
#include "cuda_rect_table.h"
#include "graphic_color.h"

// Logical-sample access shared by every kernel here: a plane holds either
// bytes or little-endian 16-bit words whose meaningful bits sit above `shift`
// (P210/P010 store 10-bit codes as word >> 6; planar 10-bit uses shift 0).
__device__ __forceinline__ float load_sample(const unsigned char *p, int sample_bytes, int shift) {
    return sample_bytes == 2 ? float(*(const unsigned short *)p >> shift) : float(*p);
}

// Round-to-nearest store (+0.5 on a non-negative value); padding bits stay zero.
__device__ __forceinline__ void store_sample(unsigned char *p, int sample_bytes, int shift, float v) {
    if (sample_bytes == 2)
        *(unsigned short *)p = (unsigned short)((unsigned short)(v + 0.5f) << shift);
    else
        *p = (unsigned char)(v + 0.5f);
}

// Channel `off` (byte offset in the pixel) of a packed 4-byte texel.
__device__ __forceinline__ float texel_channel(uchar4 v, int off) {
    return off == 0 ? float(v.x) : off == 1 ? float(v.y) : off == 2 ? float(v.z) : float(v.w);
}

// Bilinear RGB (8-bit codes) of a packed source; the caller converts to the
// canvas transfer and depth.
__device__ __forceinline__ void sample_rgb(
    const unsigned char *src, int src_pitch, int sx, int sy, int sw, int sh,
    int step, int r_off, int g_off, int b_off, float fx, float fy, float *rgb) {
    const int ix = int(floorf(fx)), iy = int(floorf(fy));
    const float tx = fx - ix, ty = fy - iy;
    const int x0 = sx + max(0, min(ix, sw - 1)), x1 = sx + max(0, min(ix + 1, sw - 1));
    const int y0 = sy + max(0, min(iy, sh - 1)), y1 = sy + max(0, min(iy + 1, sh - 1));
    const unsigned char *p00 = src + y0 * src_pitch + x0 * step, *p01 = src + y0 * src_pitch + x1 * step;
    const unsigned char *p10 = src + y1 * src_pitch + x0 * step, *p11 = src + y1 * src_pitch + x1 * step;
    const int offs[3] = {r_off, g_off, b_off};
    for (int c = 0; c < 3; ++c) {
        const float top = p00[offs[c]] + tx * (float(p01[offs[c]]) - p00[offs[c]]);
        const float bottom = p10[offs[c]] + tx * (float(p11[offs[c]]) - p10[offs[c]]);
        rgb[c] = top + ty * (bottom - top);
    }
}

// ---------------------------------------------------------------------------
// Single-launch composite. One launch draws the whole canvas: gridDim.z selects
// the plane (0 luma or packed pixels, 1 interleaved chroma of a semiplanar
// canvas), each thread owns AVP_RECT_PX lane groups of one row, walks the
// draw-ordered rect table bottom to top and produces: bilinear scale or blit for
// canvas-format sources, code promotion for lower-depth semiplanar sources,
// fused RGB(A) conversion onto YUV with chroma-block averaging, alpha blending
// against what lower layers produced, and the clear value where nothing draws.
// Every intermediate value is rounded as a stored sample would be, so the result
// equals clear + one launch per layer (tests/cuda/legacy_rect_kernels.cuh).
// ---------------------------------------------------------------------------

// Emulate store_sample followed by load_sample: the rounded code as a float.
__device__ __forceinline__ float stored_code(float v) { return truncf(v + 0.5f); }

__device__ __forceinline__ bool rect_overlaps(int ax, int ay, int aw, int ah, int bx, int by, int bw, int bh) {
    return ax < bx + bw && bx < ax + aw && ay < by + bh && by < ay + ah;
}

// Bilinear sample of lane `c` of a lane-group plane (canvas-format and promoted sources).
// The vertical terms depend only on the row, so the caller computes them once per thread.
struct RowTaps { int y0, y1; float ty; };
// Source coordinate of destination sample `o` when `sn` source samples map onto `dn`: sample
// centres align, and the integer part is the tap left of (above) the position.
__device__ __forceinline__ float source_coord(int o, int sn, int dn) { return (o + 0.5f) * sn / dn - 0.5f; }
// The same for a destination position given by its continuous centre `c` (sample o: o + 0.5), which
// may lie between samples: the middle of a chroma block's luma positions.
__device__ __forceinline__ float source_coord_at(float c, int sn, int dn) { return c * sn / dn - 0.5f; }
// The two rows around source coordinate `fy`, clamped to the layer's source rect.
__device__ __forceinline__ RowTaps row_taps_at(int sy, int sh, float fy) {
    const int iy = int(floorf(fy));
    RowTaps t;
    t.ty = fy - iy;
    t.y0 = sy + max(0, min(iy, sh - 1));
    t.y1 = sy + max(0, min(iy + 1, sh - 1));
    return t;
}
__device__ __forceinline__ RowTaps row_taps(int sy, int sh, int oy, int dh) {
    return row_taps_at(sy, sh, source_coord(oy, sh, dh));
}
__device__ __forceinline__ float load_lane(unsigned long long storage, bool textured, int pitch,
                                           int x, int y, int lanes, int c, int bytes, int shift) {
    if (!textured)
        return load_sample((const unsigned char *)storage + y * pitch + (x * lanes + c) * bytes, bytes, shift);
    // Point sampling returns exact stored codes. Keep the same software bilinear
    // arithmetic as linear inputs; CUDA's hardware interpolation has lower precision.
    if (bytes == 1) {
        if (lanes == 1) return float(tex2D<unsigned char>(storage, x + 0.5f, y + 0.5f));
        const uchar2 pair = tex2D<uchar2>(storage, x + 0.5f, y + 0.5f);
        return float(c ? pair.y : pair.x);
    }
    if (lanes == 1) return float(tex2D<unsigned short>(storage, x + 0.5f, y + 0.5f) >> shift);
    const ushort2 pair = tex2D<ushort2>(storage, x + 0.5f, y + 0.5f);
    return float((c ? pair.y : pair.x) >> shift);
}

// The four taps where columns x0, x1 meet the rows of `t`, blended by `tx` and the row weight.
__device__ __forceinline__ float blend_lane(unsigned long long src, bool textured, int src_pitch, int lanes, int c,
                                            int bytes, int shift, int x0, int x1, float tx, RowTaps t) {
    const float a = load_lane(src, textured, src_pitch, x0, t.y0, lanes, c, bytes, shift);
    const float b = load_lane(src, textured, src_pitch, x1, t.y0, lanes, c, bytes, shift);
    const float d = load_lane(src, textured, src_pitch, x0, t.y1, lanes, c, bytes, shift);
    const float e = load_lane(src, textured, src_pitch, x1, t.y1, lanes, c, bytes, shift);
    const float top = a + tx * (b - a), bottom = d + tx * (e - d);
    return top + t.ty * (bottom - top);
}
// Bilinear sample at source column coordinate `fx` on the rows of `t`.
__device__ __forceinline__ float sample_lane_at(unsigned long long src, bool textured, int src_pitch, int sx, int sw,
                                                int lanes, int c, int bytes, int shift, float fx, RowTaps t) {
    const int ix = int(floorf(fx));
    const float tx = fx - ix;
    const int x0 = sx + max(0, min(ix, sw - 1));
    const int x1 = sx + max(0, min(ix + 1, sw - 1));
    return blend_lane(src, textured, src_pitch, lanes, c, bytes, shift, x0, x1, tx, t);
}
__device__ __forceinline__ float sample_lane(unsigned long long src, bool textured, int src_pitch, int sx, int sw,
                                             int lanes, int c, int bytes, int shift, int ox, int dw, RowTaps t) {
    return sample_lane_at(src, textured, src_pitch, sx, sw, lanes, c, bytes, shift, source_coord(ox, sw, dw), t);
}

// ---------------------------------------------------------------------------
// What only the *_filter entry points draw (kFilters): the filters other than bilinear
// (AVP_RECT_FILTER_*) of YUV/PROMOTE/DEMOTE layers and, in composite_planes_rgb_filter, of packed
// RGB(A) layers (PackedPlane), and DEMOTE layers under any filter. A layer reaches this code only
// when the host put a filter or the DEMOTE kind in its table entry. All of it reads exact stored
// codes (load_lane, point-sampled texels), so linear and array or texture sources give the same
// result, and every tap is clamped to the layer's source rect like the bilinear taps. The one
// exception is FilteredTexturePlane: the multisample and area taps of a source that came with a
// filtering texture, within the bound stated there.
//
// A DEMOTE layer (P010 or P210 on an NV12 canvas) is the mirror of PROMOTE: the sample, taken
// in the source's codes, times 2^(canvas depth - source depth), limited to the canvas codes and
// rounded to nearest, halves up. For a 10-bit code v at 1:1 that is min(255, (v + 2) >> 2):
// 64, 512, 940 give 16, 128, 235. No dithering, and no tone mapping: an HDR signal keeps its
// transfer and only loses depth.
// ---------------------------------------------------------------------------

// The bilinear taps of any plane the filters read (Plane::load), whatever value it loads: the four
// taps where columns x0, x1 meet the rows of `rows`, and the same at source column `fx`.
template <class Plane>
__device__ __forceinline__ auto blend_taps(const Plane &P, int x0, int x1, float tx, RowTaps rows, int c) {
    const auto a = P.load(x0, rows.y0, c), b = P.load(x1, rows.y0, c);
    const auto d = P.load(x0, rows.y1, c), e = P.load(x1, rows.y1, c);
    const auto top = a + tx * (b - a), bottom = d + tx * (e - d);
    return top + rows.ty * (bottom - top);
}
template <class Plane>
__device__ __forceinline__ auto bilinear_taps(const Plane &P, float fx, RowTaps rows, int c) {
    const int ix = int(floorf(fx));
    return P.blend(P.sx + max(0, min(ix, P.sw - 1)), P.sx + max(0, min(ix + 1, P.sw - 1)), fx - ix, rows, c);
}

// One plane of a layer as the filters read it, in lane groups.
struct LanePlane {
    unsigned long long src;
    bool textured;
    int pitch, sx, sy, sw, sh, lanes, bytes, shift;
    const unsigned char *lut = nullptr; // Y table or the adjacent U/V tables
    __device__ __forceinline__ float load(int x, int y, int c) const {
        const float code = load_lane(src, textured, pitch, x, y, lanes, c, bytes, shift);
        return lut ? float(lut[c * 256 + int(code)]) : code;
    }
    __device__ __forceinline__ float blend(int x0, int x1, float tx, RowTaps rows, int c) const {
        if (lut) return blend_taps(*this, x0, x1, tx, rows, c);
        return blend_lane(src, textured, pitch, lanes, c, bytes, shift, x0, x1, tx, rows);
    }
    __device__ __forceinline__ float bilinear(float fx, RowTaps rows, int c) const {
        if (lut) return bilinear_taps(*this, fx, rows, c);
        return sample_lane_at(src, textured, pitch, sx, sw, lanes, c, bytes, shift, fx, rows);
    }
};

// The four values of a packed pixel, which the filters average as one lane. PackedPlane loads
// x, y, z = R, G, B (8-bit codes) premultiplied by alpha and w = alpha in 0..1, so every filter
// averages coverage-weighted colour and a transparent texel adds no colour to its neighbours; an
// opaque layer loads its colour with alpha 1. FilteredTexturePlane loads the texel's channels in
// memory order.
struct Quad {
    float x, y, z, w;
};
__device__ __forceinline__ Quad operator+(Quad a, Quad b) { return {a.x + b.x, a.y + b.y, a.z + b.z, a.w + b.w}; }
__device__ __forceinline__ Quad operator-(Quad a, Quad b) { return {a.x - b.x, a.y - b.y, a.z - b.z, a.w - b.w}; }
__device__ __forceinline__ Quad operator*(float k, Quad a) { return {k * a.x, k * a.y, k * a.z, k * a.w}; }
__device__ __forceinline__ Quad operator*(Quad a, float k) { return k * a; }
__device__ __forceinline__ Quad operator/(Quad a, float k) { return {a.x / k, a.y / k, a.z / k, a.w / k}; }
__device__ __forceinline__ Quad &operator+=(Quad &a, Quad b) { return a = a + b; }
// The value at byte offset `off` of the pixel, of a Quad in memory order.
__device__ __forceinline__ float quad_channel(Quad v, int off) { return off == 0 ? v.x : off == 1 ? v.y : off == 2 ? v.z : v.w; }

// The sRGB transfer (IEC 61966-2-1) on 8-bit code scale, for layers averaged in linear light
// (table `linear_light`). To linear: three channels a call and never inlined, as the power function
// would otherwise be expanded at every texel load of every tap.
__device__ __noinline__ void srgb_codes_to_linear(float &r, float &g, float &b) {
    float *const c[3] = {&r, &g, &b};
    for (int i = 0; i < 3; ++i) {
        const float v = *c[i] * (1.f / 255.f);
        *c[i] = 255.f * (v <= 0.04045f ? v * (1.f / 12.92f) : powf((v + 0.055f) * (1.f / 1.055f), 2.4f));
    }
}
__device__ __forceinline__ float linear_code_to_srgb(float code) {
    const float v = fminf(fmaxf(code * (1.f / 255.f), 0.f), 1.f);
    return 255.f * (v <= 0.0031308f ? 12.92f * v : 1.055f * powf(v, 1.f / 2.4f) - 0.055f);
}

// A packed RGB(A) layer's one plane as the filters read it: linear (step bytes per pixel) or a
// uchar4 texture, read as exact texels like the bilinear path; the lane argument is unused.
// kLinearLight loads the colour in linear light instead (straight colour through the sRGB transfer,
// then weighted by alpha as below), still on the 8-bit code scale. It is a separate type so that
// the layers without it keep their loads as they are.
template <bool kLinearLight>
struct PackedPlaneOf {
    unsigned long long src;
    bool textured, alpha, premultiplied;
    int pitch, sx, sy, sw, sh, step, r_off, g_off, b_off, a_off;
    __device__ __forceinline__ PackedPlaneOf(const AvpRectLayer &L, bool blend)
        : src(L.src[0]), textured(L.kind >= AVP_RECT_KIND_RGB_TEX), alpha(blend), premultiplied(L.premultiplied != 0),
          pitch(L.src_pitch[0]), sx(L.sx[0]), sy(L.sy[0]), sw(L.sw[0]), sh(L.sh[0]), step(L.step), r_off(L.r_off),
          g_off(L.g_off), b_off(L.b_off), a_off(L.a_off) {}
    __device__ __forceinline__ Quad load(int x, int y, int) const {
        float r, g, b, a = 255.f;
        if (textured) {
            const uchar4 v = tex2D<uchar4>(src, x + 0.5f, y + 0.5f);
            r = texel_channel(v, r_off); g = texel_channel(v, g_off); b = texel_channel(v, b_off);
            if (alpha) a = texel_channel(v, a_off);
        } else {
            const unsigned char *p = (const unsigned char *)src + y * pitch + x * step;
            r = p[r_off]; g = p[g_off]; b = p[b_off];
            if (alpha) a = p[a_off];
        }
        const float k = a / 255.f;
        if constexpr (kLinearLight) {   // discarded elsewhere: the other loads compile as they did
            if (k <= 0.f) return {0.f, 0.f, 0.f, 0.f};
            if (alpha && premultiplied) {
                r = fminf(r / k, 255.f); g = fminf(g / k, 255.f); b = fminf(b / k, 255.f);
            }
            srgb_codes_to_linear(r, g, b);
            return {r * k, g * k, b * k, k};   // k is 1 without alpha
        }
        if (!alpha || premultiplied) return {r, g, b, k};
        return {r * k, g * k, b * k, k};
    }
    __device__ __forceinline__ Quad blend(int x0, int x1, float tx, RowTaps rows, int c) const {
        return blend_taps(*this, x0, x1, tx, rows, c);
    }
    __device__ __forceinline__ Quad bilinear(float fx, RowTaps rows, int c) const {
        return bilinear_taps(*this, fx, rows, c);
    }
};
using PackedPlane = PackedPlaneOf<false>;

// A texture-backed plane for the filters made of bilinear taps (multisample, area): a packed layer
// where the plain mean of the stored channels is the filter's result (an opaque layer, or one whose
// colour is premultiplied by its alpha), or a plane of a YUV layer in CUDA arrays (decoder
// surfaces). `tex` is a second texture object over the plane's pixels (its array, or a packed
// layer's linear buffer bound as a pitch-2D texture) that filters linearly and returns channels as
// 0..1 (rectFilteredTextureDesc, rectFilteredPitchDesc), so the texture unit blends the four texels
// of a tap in one fetch instead of four fetches and three blends per channel; a chroma pair comes
// back in one fetch too. The unit places a tap with 8 fractional bits per axis (CUDA's linear
// filtering: 9-bit fixed-point weights), so along one axis a tap is up to 1/512 of the difference
// between neighbouring texels off, whatever the depth (the texels themselves are blended in float):
// half an 8-bit code between texels at the two ends of the code range. Where both axes alternate (a
// one-pixel checkerboard) a tap was measured up to 1.8 8-bit codes off. Over a filter's many taps
// the errors mostly cancel; with the few taps of a layer shrunk by less than 2:1 they need not, and
// on a 10-bit canvas the same share of the range is four times the codes. So the host gives a layer
// this texture only on an 8-bit SDR canvas at a shrink of 2:1 or more on both axes (unitTapsAllowed in
// cuda_rect_entries.h), where tests/cuda/test_rect_filters.cu holds it to hardwareTapsWithin of
// the exact taps (for a premultiplied layer: its alpha, and its colour as blended; the straight
// colour of a nearly transparent sample is further off, and weighs as little). The kernel itself
// only follows the table. Straight alpha keeps PackedPlane: its colour is weighted by alpha before
// it is averaged, which the unit cannot do. Planes whose codes pass through a table before they
// are averaged (yuv_lut) keep LanePlane.
// For a `linear_light` layer `tex` is the table's linear_tex, which decodes sRGB before it filters
// (rectLinearLightTextureDesc), so the same fetch returns a linear-light tap. The weights' rounding
// is then an error in linear light, which the way back to sRGB codes enlarges in the dark: at the
// foot of the curve a code of linear light is 12.92 sRGB codes, and a dark sample next to a white
// texel can be that far off; so the host gives a `linear_light` layer this texture only at a shrink
// of 4:1 or more on both axes, where the many taps of a sample bring that back near a code.
struct FilteredTexturePlane {
    unsigned long long tex;
    int sx, sy, sw, sh;
    Quad load(int, int, int) const;   // never called: names the value the filters average
    // The position is limited to the centres of the source rect's outer texels, which is what
    // clamping each tap's texels to the rect does on the exact path; `rows` already holds the
    // row pair limited that way (the same row twice at the rect's edge).
    __device__ __forceinline__ Quad bilinear(float fx, RowTaps rows, int) const {
        const float x = float(sx) + fminf(fmaxf(fx, 0.f), float(sw - 1));
        const float y = float(rows.y0) + (rows.y1 != rows.y0 ? rows.ty : 0.f);
        const float4 v = tex2D<float4>(tex, x + 0.5f, y + 0.5f);
        return {v.x, v.y, v.z, v.w};
    }
};

// The bilinear sample, for layers that need what draw_filtered adds to it (DEMOTE).
struct BilinearFilter {
    RowTaps rows;
    __device__ __forceinline__ BilinearFilter(const LanePlane &P, int oy, int dh) : rows(row_taps(P.sy, P.sh, oy, dh)) {}
    __device__ __forceinline__ float column(const LanePlane &P, int ox, int dw) const {
        return source_coord(ox, P.sw, dw);
    }
    __device__ __forceinline__ float sample(const LanePlane &P, float fx, int c) const { return P.bilinear(fx, rows, c); }
};

// Four taps of one axis and their cubic weights. The weights are bicubic_coeffs of FFmpeg's
// libavfilter/vf_scale_cuda.cu (MIT-style licence, see that file's header), with its
// A = -param already applied by the host. A = 0, scale_cuda's default, leaves the outer taps
// without weight: a 2x2 interpolation with Hermite (smoothstep) weights.
struct CubicTaps { int i[4]; float w[4]; };
__device__ __forceinline__ CubicTaps cubic_taps_at(int s0, int sn, float f, float A) {
    const int first = int(floorf(f));
    const float x = f - first;
    CubicTaps t;
#pragma unroll
    for (int k = 0; k < 4; ++k) t.i[k] = s0 + max(0, min(first - 1 + k, sn - 1));
    t.w[0] = ((A * (x + 1) - 5 * A) * (x + 1) + 8 * A) * (x + 1) - 4 * A;
    t.w[1] = ((A + 2) * x - (A + 3)) * x * x + 1;
    t.w[2] = ((A + 2) * (1 - x) - (A + 3)) * (1 - x) * (1 - x) + 1;
    t.w[3] = 1.f - t.w[0] - t.w[1] - t.w[2];
    return t;
}
__device__ __forceinline__ CubicTaps cubic_taps(int s0, int sn, int o, int dn, float A) {
    return cubic_taps_at(s0, sn, source_coord(o, sn, dn), A);
}

// 4x4 cubic without a prefilter: when shrinking it reads the same 4x4 samples and aliases.
// The row taps are computed once per thread, the column taps once per lane group.
struct CubicFilter {
    CubicTaps rows;
    float A;
    __device__ __forceinline__ CubicFilter(const LanePlane &P, int oy, int dh, float param)
        : rows(cubic_taps(P.sy, P.sh, oy, dh, param)), A(param) {}
    __device__ __forceinline__ CubicFilter(CubicTaps r, float param) : rows(r), A(param) {}   // affine entries
    __device__ __forceinline__ CubicTaps column(const LanePlane &P, int ox, int dw) const {
        return cubic_taps(P.sx, P.sw, ox, dw, A);
    }
    template <class Plane>
    __device__ __forceinline__ auto sample(const Plane &P, const CubicTaps &cols, int c) const {
        decltype(P.load(0, 0, c)) v{};
#pragma unroll
        for (int r = 0; r < 4; ++r) {
            decltype(v) line{};
#pragma unroll
            for (int k = 0; k < 4; ++k) line += P.load(cols.i[k], rows.i[r], c) * cols.w[k];
            v += line * rows.w[r];
        }
        return v;
    }
};

// The cubic at A = 0. Its outer taps weigh nothing, so each axis blends its two inner taps with
// the cubic's weight of the second one (res.z of bicubic_coeffs): four reads instead of sixteen.
struct CubicA0Filter {
    RowTaps rows;
    __device__ __forceinline__ static RowTaps taps(int s0, int sn, int o, int dn) {
        return taps_at(s0, sn, source_coord(o, sn, dn));
    }
    __device__ __forceinline__ static RowTaps taps_at(int s0, int sn, float f) {
        RowTaps t = row_taps_at(s0, sn, f);
        const float x = t.ty;
        t.ty = (2.f * (1.f - x) - 3.f) * (1.f - x) * (1.f - x) + 1.f;
        return t;
    }
    __device__ __forceinline__ CubicA0Filter(const LanePlane &P, int oy, int dh) : rows(taps(P.sy, P.sh, oy, dh)) {}
    __device__ __forceinline__ explicit CubicA0Filter(RowTaps r) : rows(r) {}   // affine entries
    // The column pair of a lane group, in the row structure: y0, y1 are x0, x1 and ty its weight.
    __device__ __forceinline__ RowTaps column(const LanePlane &P, int ox, int dw) const {
        return taps(P.sx, P.sw, ox, dw);
    }
    template <class Plane>
    __device__ __forceinline__ auto sample(const Plane &P, const RowTaps &cols, int c) const {
        return P.blend(cols.y0, cols.y1, cols.ty, rows, c);
    }
};

// Mean of kN bilinear samples spread over the source area one destination sample covers.
// 4: the 2x2 grid of scale_cuda's bilinear (Subsample_Bilinear in the file named above), at
// +-w / (0.5 + w) with w = clamp((scale - 1) / 2, 0, 1) per axis, which is a {w, 1, w} filter
// written as two bilinear taps; the grid stops widening at 3:1, and without shrinking all four
// samples coincide with the bilinear one. 8: the positions of the Direct3D standard 8-sample
// pattern (sixteenths of a pixel) scaled to that area. Only the row coordinate and the offset
// units are kept per thread; each sample derives its taps, which costs less than the registers
// a table of them would take from every path of the kernel.
template <int kN>
struct MultisampleFilter {
    float fy, gx, gy;
    template <class Plane>
    __device__ __forceinline__ MultisampleFilter(const Plane &P, int oy, int dw, int dh)
        : MultisampleFilter(source_coord(oy, P.sh, dh), float(P.sw) / dw, float(P.sh) / dh) {}
    // Row coordinate `fy` and `xs`, `ys` source units per destination sample (the affine entries
    // pass the layer's footprint along u and v).
    __device__ __forceinline__ MultisampleFilter(float row, float xs, float ys) : fy(row) {
        if (kN == 4) {
            const float wx = min(max(0.5f * (xs - 1.f), 0.f), 1.f), wy = min(max(0.5f * (ys - 1.f), 0.f), 1.f);
            gx = wx / (0.5f + wx);
            gy = wy / (0.5f + wy);
        } else {
            gx = xs * 0.0625f;
            gy = ys * 0.0625f;
        }
    }
    // Offset of sample `k` on `axis` (0: x, 1: y) for the unit `g` of that axis.
    __device__ __forceinline__ static float offset(int k, int axis, float g) {
        if (kN == 4) return (k >> axis) & 1 ? g : -g;
        const int pattern[8][2] = {{1, -3}, {-1, 3}, {5, 1}, {-3, -5}, {-5, 5}, {-7, -1}, {3, 7}, {7, -7}};
        // A plain product, never fused into the position's sum: a CPU reference can then
        // reproduce the tap positions exactly.
        return __fmul_rn(float(pattern[k][axis]), g);
    }
    template <class Plane>
    __device__ __forceinline__ float column(const Plane &P, int ox, int dw) const {
        return source_coord(ox, P.sw, dw);
    }
    template <class Plane>
    __device__ __forceinline__ auto sample(const Plane &P, float fx, int c) const {
        decltype(P.load(0, 0, c)) sum{};
#pragma unroll
        for (int k = 0; k < kN; ++k)
            sum += P.bilinear(fx + offset(k, 0, gx), row_taps_at(P.sy, P.sh, fy + offset(k, 1, gy)), c);
        return sum * (1.f / kN);
    }
};

// Box mean over the source area one destination sample covers: an nx x ny grid of bilinear taps
// about two source pixels apart (n = ceil(scale / 2) per axis, 1..16: up to a 32:1 shrink), each tap
// the mean of a 2x2 block, so every source pixel under a thumbnail's sample counts and thin
// strokes do not alias. Each offset is an exact multiple of the once-rounded step, so a CPU
// reference reproduces the tap positions. Runtime loops: it only draws layers that shrink a lot.
// `span_x`, `span_y` make it one sample over that many destination samples side by side (the luma
// positions of a packed layer's chroma block), centred on their joint centre: each keeps its n taps
// at its step, so the grid is the grids of the samples it stands for put together, and the result
// their mean (the positions are rounded from the joint centre, not from each sample's own: equal
// but for the last bit of a tap position).
struct AreaFilter {
    float fy, sx, sy;
    int nx, ny;
    template <class Plane>
    __device__ __forceinline__ AreaFilter(const Plane &P, int oy, int dw, int dh)
        : AreaFilter(source_coord(oy, P.sh, dh), float(P.sw) / dw, float(P.sh) / dh) {}
    // Row coordinate `fy` and `xs`, `ys` source units per destination sample (the affine entries
    // pass the layer's footprint along u and v).
    __device__ __forceinline__ AreaFilter(float row, float xs, float ys, int span_x = 1, int span_y = 1) : fy(row) {
        nx = min(max(int(ceilf(xs * 0.5f)), 1), 16);
        ny = min(max(int(ceilf(ys * 0.5f)), 1), 16);
        sx = __fdiv_rn(xs, float(nx));
        sy = __fdiv_rn(ys, float(ny));
        nx *= span_x;
        ny *= span_y;
    }
    template <class Plane>
    __device__ __forceinline__ float column(const Plane &P, int ox, int dw) const {
        return source_coord(ox, P.sw, dw);
    }
    template <class Plane>
    __device__ __forceinline__ auto sample(const Plane &P, float fx, int c) const {
        decltype(P.load(0, 0, c)) sum{};
        for (int j = 0; j < ny; ++j) {
            const float oy = __fmul_rn(float(j) - 0.5f * float(ny - 1), sy);
            const RowTaps rows = row_taps_at(P.sy, P.sh, fy + oy);
            for (int i = 0; i < nx; ++i)
                sum += P.bilinear(fx + __fmul_rn(float(i) - 0.5f * float(nx - 1), sx), rows, c);
        }
        return sum / float(nx * ny);
    }
};

// A YUVA layer (AVP_RECT_KIND_YUVA) over what is below: `P` its premultiplied sample, `a` its alpha
// in 0..1 from the same taps, `o` the layer's weight (opacity, times the coverage of an affine
// edge), `k` the plane's black. Written so that o = 1 with a = 1 gives P and with a = 0 (where P is
// k) gives `below`, both exactly: an opaque alpha layer equals the same planes drawn as YUV, and a
// transparent sample leaves the canvas as it was.
__device__ __forceinline__ float yuva_over(float P, float o, float a, float k, float below) {
    return o * P + ((1.f - o) * k + (1.f - o * a) * (below - k));
}
// A YUVA layer's alpha plane beside its colour plane `P`: the same rect, one lane.
__device__ __forceinline__ LanePlane yuva_alpha_plane(const AvpRectLayer &L, int plane, const LanePlane &P) {
    return {L.alpha_src[plane], false, L.alpha_pitch[plane], P.sx, P.sy, P.sw, P.sh, 1, P.bytes, P.shift, nullptr};
}
// The *_flatten entries (kAlphaOut) keep the coverage of each lane group beside its colour: a layer
// of weight `w` leaves w + (1 - w) x what was there, the alpha of "over". `cov` is null elsewhere.
__device__ __forceinline__ void cover(float *cov, int p, float w) {
    if (cov) cov[p] = w + (1.f - w) * cov[p];
}

// The lanes of one lane group under filter `F` at its `column`: a sample per lane, or, where the
// texture unit returns the group's lanes together, one sample for all of them.
template <int kLanes, class Filter, class Column>
__device__ __forceinline__ void sample_group(const LanePlane &P, const Filter &F, const Column &column, float *out) {
#pragma unroll
    for (int c = 0; c < kLanes; ++c) out[c] = F.sample(P, column, c);
}
template <int kLanes, class Filter, class Column>
__device__ __forceinline__ void sample_group(const FilteredTexturePlane &P, const Filter &F, const Column &column,
                                             float *out) {
    const Quad group = F.sample(P, column, 0);
    out[0] = group.x;
    if (kLanes > 1) out[1] = group.y;
}

// The lane groups of one thread from such a layer: sample, promote or demote (`gain`; for a
// FilteredTexturePlane also what turns its 0..1 into codes), limit to the canvas codes (a cubic
// overshoots, and a demoted 1023 would round to 256) and round as a stored sample.
template <int kPx, int kLanes, class Plane, class Filter>
__device__ __forceinline__ void draw_filtered(float (*acc)[kLanes], const Plane &P, const Filter &F,
                                              int X0, int ldx, int ldw, float gain, float maxv) {
#pragma unroll
    for (int p = 0; p < kPx; ++p) {
        const int ox = X0 + p - ldx;
        if (ox < 0 || ox >= ldw) continue;
        float group[kLanes];
        sample_group<kLanes>(P, F, F.column(P, ox, ldw), group);
#pragma unroll
        for (int c = 0; c < kLanes; ++c) acc[p][c] = stored_code(min(max(group[c] * gain, 0.f), maxv));
    }
}

// The same under the layer's `filter` when it is one made of bilinear taps (multisample, area), which
// is all a FilteredTexturePlane can draw; false, drawing nothing, for any other. kFilters as in
// composite_body: the 8 samples and the area are compiled only where it is above 1.
template <int kPx, int kLanes, int kFilters, class Plane>
__device__ __forceinline__ bool draw_tap_filtered(float (*acc)[kLanes], const Plane &P, int filter, int oy, int X0,
                                                  int ldx, int ldw, int ldh, float gain, float maxv) {
    if (filter == AVP_RECT_FILTER_MULTISAMPLE4)
        draw_filtered<kPx, kLanes>(acc, P, MultisampleFilter<4>(P, oy, ldw, ldh), X0, ldx, ldw, gain, maxv);
    else if (kFilters > 1 && filter == AVP_RECT_FILTER_AREA)
        draw_filtered<kPx, kLanes>(acc, P, AreaFilter(P, oy, ldw, ldh), X0, ldx, ldw, gain, maxv);
    else if (kFilters > 1 && filter == AVP_RECT_FILTER_MULTISAMPLE8)
        draw_filtered<kPx, kLanes>(acc, P, MultisampleFilter<8>(P, oy, ldw, ldh), X0, ldx, ldw, gain, maxv);
    else
        return false;
    return true;
}

// The flatten entries' coverage of a layer that draws every lane group it reaches opaque (anything
// but an alpha layer): 1 at this thread's groups inside the layer's columns.
template <int kPx>
__device__ __forceinline__ void cover_span(float *cov, int X0, int ldx, int ldw) {
#pragma unroll
    for (int p = 0; p < kPx; ++p)
        if (X0 + p - ldx >= 0 && X0 + p - ldx < ldw) cover(cov, p, 1.f);
}

// draw_filtered for an alpha layer (AVP_RECT_KIND_YUVA), compiled only into the entries that draw
// one (kYuva), so draw_filtered keeps the code the other entries have: `A` is its alpha plane, taken
// with the same taps, and each sample is blended with weight `gain` (its opacity) over black `k`
// instead of written. `A` is an argument of its own, not a pointer that may be null: a plane chosen
// while the kernel runs has to live in memory, and the sm_120 compiler then keeps every tap of every
// unrolled sample there (13 kB of stack and 34 s for one small entry, where it needs 2 s; no end
// within 5.5 GB for a full one). Everything a sampler reads must stay a value the compiler can keep
// in registers.
template <int kPx, int kLanes, class Filter>
__device__ __forceinline__ void draw_filtered_yuva(float (*acc)[kLanes], const LanePlane &P, const LanePlane &A,
                                                   const Filter &F, int X0, int ldx, int ldw, float gain, float maxv,
                                                   float *cov, float k) {
#pragma unroll
    for (int p = 0; p < kPx; ++p) {
        const int ox = X0 + p - ldx;
        if (ox < 0 || ox >= ldw) continue;
        const auto column = F.column(P, ox, ldw);
        const float a = min(max(F.sample(A, column, 0) / maxv, 0.f), 1.f);
        if (a <= 0.f) continue;   // premultiplied: nothing there
        float group[kLanes];
        sample_group<kLanes>(P, F, column, group);
#pragma unroll
        for (int c = 0; c < kLanes; ++c)
            acc[p][c] = stored_code(min(max(yuva_over(min(max(group[c], 0.f), maxv), gain, a, k, acc[p][c]), 0.f), maxv));
        cover(cov, p, gain * a);
    }
}
// The alpha layer under its `filter` (`param`: the cubic's A); kFilters as in composite_body.
template <int kPx, int kLanes, int kFilters>
__device__ __forceinline__ void draw_yuva_filtered(float (*acc)[kLanes], const LanePlane &P, const LanePlane &A,
                                                   int filter, float param, int oy, int X0, int ldx, int ldw, int ldh,
                                                   float gain, float maxv, float *cov, float k) {
    if (filter == AVP_RECT_FILTER_BILINEAR)
        draw_filtered_yuva<kPx, kLanes>(acc, P, A, BilinearFilter(P, oy, ldh), X0, ldx, ldw, gain, maxv, cov, k);
    else if (filter == AVP_RECT_FILTER_BICUBIC_A0)
        draw_filtered_yuva<kPx, kLanes>(acc, P, A, CubicA0Filter(P, oy, ldh), X0, ldx, ldw, gain, maxv, cov, k);
    else if (filter == AVP_RECT_FILTER_MULTISAMPLE4)
        draw_filtered_yuva<kPx, kLanes>(acc, P, A, MultisampleFilter<4>(P, oy, ldw, ldh), X0, ldx, ldw, gain, maxv, cov, k);
    else if (kFilters > 1 && filter == AVP_RECT_FILTER_BICUBIC)
        draw_filtered_yuva<kPx, kLanes>(acc, P, A, CubicFilter(P, oy, ldh, param), X0, ldx, ldw, gain, maxv, cov, k);
    else if (kFilters > 1 && filter == AVP_RECT_FILTER_AREA)
        draw_filtered_yuva<kPx, kLanes>(acc, P, A, AreaFilter(P, oy, ldw, ldh), X0, ldx, ldw, gain, maxv, cov, k);
    else if (kFilters > 1)
        draw_filtered_yuva<kPx, kLanes>(acc, P, A, MultisampleFilter<8>(P, oy, ldw, ldh), X0, ldx, ldw, gain, maxv, cov, k);
}

// Every lane of a plane at source position (fx, fy), relative to its source rect, under a `filter`
// made of bilinear taps (multisample, area); false, leaving `out` alone, for any other filter. `xs`,
// `ys` are the source units one destination sample covers. `span_x`, `span_y`: the destination
// samples an area sample stands for (AreaFilter), (fx, fy) then being their joint centre; only the
// area filter can stand for several, so they must be 1 under any other.
// Apart from filter_lanes below, this is all a plane that only has bilinear taps can draw
// (FilteredTexturePlane).
template <int kLanes, class Plane, class Value>
__device__ __forceinline__ bool tap_filter_lanes(int filter, const Plane &P, float fx, float fy, float xs, float ys,
                                                 Value *out, int span_x = 1, int span_y = 1) {
    if (filter == AVP_RECT_FILTER_MULTISAMPLE4) {
        const MultisampleFilter<4> F(fy, xs, ys);
#pragma unroll
        for (int c = 0; c < kLanes; ++c) out[c] = F.sample(P, fx, c);
    } else if (filter == AVP_RECT_FILTER_MULTISAMPLE8) {
        const MultisampleFilter<8> F(fy, xs, ys);
#pragma unroll
        for (int c = 0; c < kLanes; ++c) out[c] = F.sample(P, fx, c);
    } else if (filter == AVP_RECT_FILTER_AREA) {
        const AreaFilter F(fy, xs, ys, span_x, span_y);
#pragma unroll
        for (int c = 0; c < kLanes; ++c) out[c] = F.sample(P, fx, c);
    } else {
        return false;
    }
    return true;
}

// Every lane of a plane at source position (fx, fy), relative to its source rect, under `filter`
// (`param`: the cubic's A); `xs`, `ys` are the source units one destination sample covers. For the
// layers drawn one position at a time: affine ones, and packed RGB(A) (a single Quad lane).
template <int kLanes, class Plane, class Value>
__device__ __forceinline__ void filter_lanes(int filter, float param, const Plane &P, float fx, float fy, float xs,
                                             float ys, Value *out, int span_x = 1, int span_y = 1) {
    if (filter == AVP_RECT_FILTER_BICUBIC) {
        const CubicFilter F(cubic_taps_at(P.sy, P.sh, fy, param), param);
        const CubicTaps cols = cubic_taps_at(P.sx, P.sw, fx, param);
#pragma unroll
        for (int c = 0; c < kLanes; ++c) out[c] = F.sample(P, cols, c);
    } else if (filter == AVP_RECT_FILTER_BICUBIC_A0) {
        const CubicA0Filter F(CubicA0Filter::taps_at(P.sy, P.sh, fy));
        const RowTaps cols = CubicA0Filter::taps_at(P.sx, P.sw, fx);
#pragma unroll
        for (int c = 0; c < kLanes; ++c) out[c] = F.sample(P, cols, c);
    } else if (!tap_filter_lanes<kLanes>(filter, P, fx, fy, xs, ys, out, span_x, span_y)) {
        const RowTaps rows = row_taps_at(P.sy, P.sh, fy);
#pragma unroll
        for (int c = 0; c < kLanes; ++c) out[c] = P.bilinear(fx, rows, c);
    }
}

// Straight colour (8-bit codes, in `rgb`) and alpha of a packed RGB(A) layer at source position
// (fx, fy) under its table filter other than bilinear; `xs`, `ys` are the source units one
// destination sample covers, `span_x`, `span_y` as tap_filter_lanes takes them (above 1 for an area
// sample of a whole chroma block). The filter averages premultiplied colour (PackedPlane), so this
// divides the alpha back out; a cubic's overshoot is limited to the codes and to alpha 0..1.
// `blend`: the layer uses its alpha; without it the alpha returned is 1. An opaque or premultiplied
// layer that came with a filtering texture (src[1]) takes its multisample and area taps from the
// texture unit (FilteredTexturePlane); a straight-alpha one never does, whatever the host put there.
__device__ __forceinline__ float sample_packed_codes(const AvpRectLayer &L, bool blend, float fx, float fy, float xs,
                                                     float ys, float *rgb, int span_x, int span_y) {
    if (L.src[1] && (!blend || L.premultiplied)) {
        const FilteredTexturePlane H{L.src[1], L.sx[0], L.sy[0], L.sw[0], L.sh[0]};
        Quad v;
        if (tap_filter_lanes<1>(L.filter, H, fx, fy, xs, ys, &v, span_x, span_y)) {
            // The mean is in memory order and 0..1: one channel pick per result, not per texel.
            // Premultiplied colour leaves straight, as below.
            const float a = blend ? fminf(quad_channel(v, L.a_off), 1.f) : 1.f;
            if (a <= 0.f) return 0.f;
            const float k = 255.f / a;
            rgb[0] = fminf(k * quad_channel(v, L.r_off), 255.f);
            rgb[1] = fminf(k * quad_channel(v, L.g_off), 255.f);
            rgb[2] = fminf(k * quad_channel(v, L.b_off), 255.f);
            return a;
        }
    }
    Quad v;
    filter_lanes<1>(L.filter, L.filter_param, PackedPlane(L, blend), fx, fy, xs, ys, &v, span_x, span_y);
    const float a = blend ? min(max(v.w, 0.f), 1.f) : 1.f;
    if (a <= 0.f) return 0.f;
    rgb[0] = min(max(v.x / a, 0.f), 255.f);
    rgb[1] = min(max(v.y / a, 0.f), 255.f);
    rgb[2] = min(max(v.z / a, 0.f), 255.f);
    return a;
}

// The same sample of a `linear_light` layer, which the host sets under multisample and area only:
// its taps averaged in linear light, by the texture unit (linear_tex) or texel by texel
// (PackedPlaneOf<true>), and the mean taken back to sRGB codes.
__device__ __forceinline__ float sample_packed_linear_light(const AvpRectLayer &L, bool blend, float fx, float fy, float xs,
                                                            float ys, float *rgb, int span_x, int span_y) {
    Quad v{};
    float a = 1.f;
    if (L.kind == AVP_RECT_KIND_RGB_TEX && L.linear_tex) {
        const FilteredTexturePlane H{L.linear_tex, L.sx[0], L.sy[0], L.sw[0], L.sh[0]};
        Quad mean{};
        tap_filter_lanes<1>(L.filter, H, fx, fy, xs, ys, &mean, span_x, span_y);
        v = {255.f * quad_channel(mean, L.r_off), 255.f * quad_channel(mean, L.g_off), 255.f * quad_channel(mean, L.b_off), 1.f};
    } else {
        tap_filter_lanes<1>(L.filter, PackedPlaneOf<true>(L, blend), fx, fy, xs, ys, &v, span_x, span_y);
        if (blend) a = min(max(v.w, 0.f), 1.f);
    }
    if (a <= 0.f) return 0.f;
    rgb[0] = linear_code_to_srgb(v.x / a);
    rgb[1] = linear_code_to_srgb(v.y / a);
    rgb[2] = linear_code_to_srgb(v.z / a);
    return a;
}

// kLinearLight: compiled into composite_planes_linear_light only. In the entries every table took
// before, its code made the layers without the flag up to 8 % slower (inlined) or twice as slow
// (as a call), YUV ones in the same table too; they draw a `linear_light` layer as any other.
template <bool kLinearLight = false>
__device__ __forceinline__ float sample_packed_filtered(const AvpRectLayer &L, bool blend, float fx, float fy, float xs,
                                                        float ys, float *rgb, int span_x = 1, int span_y = 1) {
    if (kLinearLight && L.linear_light) return sample_packed_linear_light(L, blend, fx, fy, xs, ys, rgb, span_x, span_y);
    return sample_packed_codes(L, blend, fx, fy, xs, ys, rgb, span_x, span_y);
}

// Bilinear alpha at the footprint sample_rgb uses.
__device__ __forceinline__ float sample_alpha(const unsigned char *src, int src_pitch, int sx, int sy, int sw, int sh,
                                              int step, int a_off, float fx, float fy) {
    const int ix = int(floorf(fx)), iy = int(floorf(fy));
    const float tx = fx - ix, ty = fy - iy;
    const int x0 = sx + max(0, min(ix, sw - 1)), x1 = sx + max(0, min(ix + 1, sw - 1));
    const int y0 = sy + max(0, min(iy, sh - 1)), y1 = sy + max(0, min(iy + 1, sh - 1));
    const float a00 = src[y0 * src_pitch + x0 * step + a_off], a01 = src[y0 * src_pitch + x1 * step + a_off];
    const float a10 = src[y1 * src_pitch + x0 * step + a_off], a11 = src[y1 * src_pitch + x1 * step + a_off];
    return ((a00 + tx * (a01 - a00)) + ty * ((a10 + tx * (a11 - a10)) - (a00 + tx * (a01 - a00)))) / 255.f;
}

// Texture-backed packed RGBA (zero-copy DMA-BUF): the same four taps as sample_rgb /
// sample_alpha, fetched as exact texels (point sampling, unnormalized coordinates), so the
// result matches the pointer path bit for bit.
__device__ __forceinline__ void sample_rgb_tex(unsigned long long tex, int sx, int sy, int sw, int sh,
                                               int r_off, int g_off, int b_off, float fx, float fy, float *rgb) {
    const int ix = int(floorf(fx)), iy = int(floorf(fy));
    const float tx = fx - ix, ty = fy - iy;
    const int x0 = sx + max(0, min(ix, sw - 1)), x1 = sx + max(0, min(ix + 1, sw - 1));
    const int y0 = sy + max(0, min(iy, sh - 1)), y1 = sy + max(0, min(iy + 1, sh - 1));
    const uchar4 p00 = tex2D<uchar4>(tex, x0 + 0.5f, y0 + 0.5f), p01 = tex2D<uchar4>(tex, x1 + 0.5f, y0 + 0.5f);
    const uchar4 p10 = tex2D<uchar4>(tex, x0 + 0.5f, y1 + 0.5f), p11 = tex2D<uchar4>(tex, x1 + 0.5f, y1 + 0.5f);
    const int offs[3] = {r_off, g_off, b_off};
    for (int c = 0; c < 3; ++c) {
        const float a = texel_channel(p00, offs[c]), b = texel_channel(p01, offs[c]);
        const float d = texel_channel(p10, offs[c]), e = texel_channel(p11, offs[c]);
        const float top = a + tx * (b - a);
        const float bottom = d + tx * (e - d);
        rgb[c] = top + ty * (bottom - top);
    }
}
__device__ __forceinline__ float sample_alpha_tex(unsigned long long tex, int sx, int sy, int sw, int sh,
                                                  int a_off, float fx, float fy) {
    const int ix = int(floorf(fx)), iy = int(floorf(fy));
    const float tx = fx - ix, ty = fy - iy;
    const int x0 = sx + max(0, min(ix, sw - 1)), x1 = sx + max(0, min(ix + 1, sw - 1));
    const int y0 = sy + max(0, min(iy, sh - 1)), y1 = sy + max(0, min(iy + 1, sh - 1));
    const float a00 = texel_channel(tex2D<uchar4>(tex, x0 + 0.5f, y0 + 0.5f), a_off);
    const float a01 = texel_channel(tex2D<uchar4>(tex, x1 + 0.5f, y0 + 0.5f), a_off);
    const float a10 = texel_channel(tex2D<uchar4>(tex, x0 + 0.5f, y1 + 0.5f), a_off);
    const float a11 = texel_channel(tex2D<uchar4>(tex, x1 + 0.5f, y1 + 0.5f), a_off);
    return ((a00 + tx * (a01 - a00)) + ty * ((a10 + tx * (a11 - a10)) - (a00 + tx * (a01 - a00)))) / 255.f;
}

#include "cuda_rect_affine.cuh"

// Whether a tile of a blended layer may draw anything: some source pixel its samples can read is
// occupied (AvpRectLayer::occ). The tile, in plane units, goes to luma canvas units, is clipped to
// the layer's luma rect and mapped to source pixels, grown by what a filter reaches past a
// pixel's own footprint: a bilinear or area tap one pixel, the 4x4 cubic two; a chroma sample
// reads source chroma pairs that are two luma pixels wide, so twice that and one pair more. A
// tile it refuses reads only pixels whose alpha (and, premultiplied, colour) is 0, which leave
// what lies below exactly as it was (out = acc (1 - 0) + 0), so the result is the same with the
// test as without; it only saves the reads. A transformed layer is always drawn.
__device__ __forceinline__ bool occupied(const AvpRectLayer &L, int plane, int tx, int ty, int tw, int th,
                                         int sub_x, int sub_y) {
    if (!L.occ || L.affine) return true;
    const int shx = plane ? sub_x : 0, shy = plane ? sub_y : 0;
    const int x0 = max(tx << shx, L.dx[0]), y0 = max(ty << shy, L.dy[0]);
    const int x1 = min((tx + tw) << shx, L.dx[0] + L.dw[0]), y1 = min((ty + th) << shy, L.dy[0] + L.dh[0]);
    if (x1 <= x0 || y1 <= y0) return false;
    const int reach = (L.filter == AVP_RECT_FILTER_BICUBIC ? 2 : 1) * (plane ? 2 : 1) + (plane ? 2 : 0);
    const float xs = float(L.sw[0]) / L.dw[0], ys = float(L.sh[0]) / L.dh[0];
    const int u0 = max(L.sx[0] + int(floorf((x0 - L.dx[0]) * xs)) - reach, 0) / AVP_OCC_W;
    const int v0 = max(L.sy[0] + int(floorf((y0 - L.dy[0]) * ys)) - reach, 0) / AVP_OCC_H;
    const int u1 = min((L.sx[0] + int(ceilf((x1 - L.dx[0]) * xs)) + reach) / AVP_OCC_W, L.occ_stride - 1);
    const int v1 = min((L.sy[0] + int(ceilf((y1 - L.dy[0]) * ys)) + reach) / AVP_OCC_H, L.occ_rows - 1);
    const unsigned char *map = (const unsigned char *)L.occ;
    for (int v = v0; v <= v1; ++v)
        for (int u = u0; u <= u1; ++u)
            if (map[v * L.occ_stride + u]) return true;
    return false;
}

// Each thread owns AVP_RECT_PX consecutive lane groups of one row (4 luma samples, or 2 chroma
// pairs): layer geometry is fetched once per thread and the results leave in one vector store.
// kRgb=false compiles a lean YUV-only body (no transfer math, far fewer registers) for scenes
// without packed-RGB layers; the host picks the entry point per frame. kLanes and kChroma are
// compile-time so the per-sample loops unroll and the accumulators stay in registers:
// <1,false> luma, <2,true> chroma pairs, <4,false> packed RGB canvas. kOpacity=true also
// weights each blended RGBA layer's alpha by its table `mul` (a key fade); only the
// composite_planes_opacity entry sets it, so the other entries keep their code. kFilters=true
// also draws layers whose table `filter` is not bilinear and DEMOTE layers; only the *_filter
// entries set it. 1 compiles what the scaler's defaults use (the limited bilinear of DEMOTE, the
// cubic at A = 0, 4 samples); 2 adds the 4x4 cubic and 8 samples, whose registers would
// otherwise slow every path of the lean entries; 3 adds the filters of packed RGB(A) layers, which
// need more registers than three blocks per SM leave (composite_planes_rgb_filter). kAffine=true
// also draws layers whose table entry has `affine` set (draw_affine_*); only the *_affine entries
// set it. kLinearLight=true also averages packed layers whose table entry has `linear_light` set in
// linear light (with kFilters 3: packed layers are filtered there only); only
// composite_planes_linear_light sets it. kUnitTaps=false leaves out the texture-unit taps of CUarray
// YUV planes (table `yuv_filtered`) where kArrays and kFilters above 1 would compile them; only
// composite_planes_yuv_wide_filter and the flatten entries clear it. kYuva=true also draws alpha
// layers (AVP_RECT_KIND_YUVA): only the entries made for tables that hold one set it, so every
// other entry keeps the code and the registers it had (the second sample per lane group cost the
// lean entry 23 registers when it was compiled into all of them). kAlphaOut=true may also write
// the coverage the layers left: when the table slot after the last layer (AvpRectAlphaOut) names
// alpha planes, the canvas is itself an alpha layer; it then starts from video black whatever the
// clear value is, premultiplied over that black. With the slot empty the entry draws as the others
// do. Only the flatten entries set it.
template <bool kRgb, int kLanes, bool kChroma, bool kOpacity = false, bool kArrays = false, int kFilters = 0,
          bool kAffine = false, bool kLinearLight = false, bool kUnitTaps = true, bool kAlphaOut = false,
          bool kYuva = false>
__device__ __forceinline__ void composite_body(
    const AvpRectLayer *__restrict__ layers, int n,
    unsigned char *dst_y, int y_pitch, unsigned char *dst_uv, int uv_pitch,
    int canvas_w, int canvas_h, int chroma_w, int chroma_h,
    int dst_sb, int dst_shift, int dst_scale, int sub_x, int sub_y,
    int clear_y, int clear_uv, int transfer, float white, float peak, int tile_row = blockIdx.y) {
    constexpr int plane = kChroma ? 1 : 0;
    constexpr int px = kChroma ? AVP_RECT_PX / 2 : AVP_RECT_PX;   // lane groups per thread
    constexpr int lanes = kLanes;
    const int pw = plane ? chroma_w : canvas_w, ph = plane ? chroma_h : canvas_h;
    const int tile_w = blockDim.x * px;
    const int tile_x = blockIdx.x * tile_w, tile_y = tile_row * blockDim.y;
    if (tile_x >= pw || tile_y >= ph) return;   // block-uniform: no thread reaches the barrier below

    // Per-block culling: one bit per layer whose rect touches this tile.
    extern __shared__ unsigned int hit[];
    const int threads = blockDim.x * blockDim.y;
    const int tid = threadIdx.y * blockDim.x + threadIdx.x;
    const int words = (n + 31) / 32;
    for (int w = tid; w < words; w += threads) hit[w] = 0;
    __syncthreads();
    for (int i = tid; i < n; i += threads) {
        const AvpRectLayer &L = layers[i];
        // Only the entries that draw blended layers test occupancy: those without filters
        // (kFilters below 2), the packed layers' filter entries (RgbFilter, LinearLight: kFilters 3,
        // at no register cost) and those that draw alpha layers. The lean YUV entries keep their code
        // (a YUV layer is opaque, and the host sets occ on blended layers only), and so do Filter
        // (held to 80 registers) and the affine entries, which draw every tile of a layer with
        // `occ`: the same picture, without the culling.
        constexpr bool kOccupancy = kYuva || (kRgb && (kFilters < 2 || (kFilters == 3 && !kAffine)));
        if (rect_overlaps(tile_x, tile_y, tile_w, blockDim.y, L.dx[plane], L.dy[plane], L.dw[plane], L.dh[plane]) &&
            (!kOccupancy || occupied(L, plane, tile_x, tile_y, tile_w, blockDim.y, sub_x, sub_y)))
            atomicOr(&hit[i >> 5], 1u << (i & 31));
    }
    __syncthreads();
    // A launch that says so leaves a tile only its bottom layers reach as it is
    // (AvpRectAlphaOut::keep): the host then draws a canvas that already holds those tiles in one
    // launch over all of it instead of a launch per rectangle, which the device runs one after
    // another. Every thread of the block reads the same words, so the block leaves as one.
    if (kAlphaOut || kYuva) {
        const int keep = ((const AvpRectAlphaOut *)(layers + n))->keep;
        if (keep) {
            unsigned int reached = 0;
            for (int w = 0; w < words; ++w) reached |= w ? hit[w] : hit[0] >> (keep - 1);
            if (!reached) return;
        }
    }

    const int X0 = tile_x + threadIdx.x * px, Y = tile_y + threadIdx.y;
    if (X0 >= pw || Y >= ph) return;
    const int bw = 1 << sub_x, bh = 1 << sub_y;
    const float maxv = 256.f * dst_scale - 1.f;
    // The black a YUVA layer is premultiplied over: the plane's code for no light, no colour.
    const float black = (kChroma ? 128.f : 16.f) * dst_scale;
    // acc[p][0] is luma or lane 0; acc[p][1..] the other lanes of the group.
    float acc[px][lanes];
    float coverage[px];
    float *const cov = kAlphaOut ? coverage : nullptr;
    // Where this launch writes the coverage; null: an ordinary canvas.
    unsigned char *const alpha_out =
        kAlphaOut ? (unsigned char *)((const AvpRectAlphaOut *)(layers + n))->dst[plane] : nullptr;
#pragma unroll
    for (int p = 0; p < px; ++p) {
        if (kAlphaOut) coverage[p] = 0.f;
#pragma unroll
        for (int c = 0; c < lanes; ++c)
            acc[p][c] = kAlphaOut && alpha_out ? black : kChroma ? float(clear_uv) : float(clear_y);
    }

    for (int w = 0; w < words; ++w) {
        unsigned int bits = hit[w];
        while (bits) {
            const int bit = __ffs(bits) - 1;
            bits &= bits - 1;
            const AvpRectLayer &L = layers[w * 32 + bit];
            const int ldx = L.dx[plane], ldy = L.dy[plane], ldw = L.dw[plane], ldh = L.dh[plane];
            const int oy = Y - ldy;
            if (oy < 0 || oy >= ldh || X0 + px <= ldx || X0 >= ldx + ldw) continue;

            // A YUVA layer is in the canvas's storage like a YUV one; its `mul` is its opacity. Every
            // test of it below starts with kYuva, which the front end folds, so that the entries
            // without it compile the code they had before alpha layers (the same PTX).
            const bool yuva = kYuva && L.kind == AVP_RECT_KIND_YUVA;
            if (kAffine && L.affine) {
                if (L.kind == AVP_RECT_KIND_YUV || (kYuva && yuva) || L.kind == AVP_RECT_KIND_PROMOTE ||
                    L.kind == AVP_RECT_KIND_DEMOTE) {
                    const bool same = L.kind == AVP_RECT_KIND_YUV || (kYuva && yuva);
                    const LanePlane P = {L.src[plane], kArrays && L.yuv_texture, L.src_pitch[plane], L.sx[plane], L.sy[plane],
                                         L.sw[plane], L.sh[plane], lanes, same ? dst_sb : L.src_bytes,
                                         same ? dst_shift : L.src_shift, L.yuv_lut ? L.lut[plane] : nullptr};
                    draw_affine_yuv<px, lanes, kYuva>(acc, L, P, plane, X0, Y, ldx, ldw, same ? 1.f : L.mul, maxv, cov, black);
                } else if (kRgb) {
                    draw_affine_rgb<px, lanes, kChroma, kOpacity, kYuva>(acc, L, X0, Y, ldx, ldw, sub_x, sub_y, canvas_w, canvas_h,
                                                                  transfer, white, peak, dst_scale, maxv, cov);
                }
                continue;
            }

            if (L.kind == AVP_RECT_KIND_YUV || (kYuva && yuva) || L.kind == AVP_RECT_KIND_PROMOTE ||
                (kFilters && L.kind == AVP_RECT_KIND_DEMOTE)) {
                const unsigned long long src = L.src[plane];
                const int pitch = L.src_pitch[plane];
                const int sx = L.sx[plane], sy = L.sy[plane], sw = L.sw[plane], sh = L.sh[plane];
                const int bytes = L.kind == AVP_RECT_KIND_YUV || (kYuva && yuva) ? dst_sb : L.src_bytes;
                const int shift = L.kind == AVP_RECT_KIND_YUV || (kYuva && yuva) ? dst_shift : L.src_shift;
                const float mul = L.mul;
                if (kFilters && (L.yuv_lut || L.filter != AVP_RECT_FILTER_BILINEAR || L.kind == AVP_RECT_KIND_DEMOTE)) {
                    // One branch per layer and thread; the sample loops below it are fixed.
                    const float gain = L.kind == AVP_RECT_KIND_YUV ? 1.f : mul;
                    // An array source that came with filtering textures takes its 8-sample and area
                    // taps from the texture unit; 0..1 is the whole range of the stored words. Only the
                    // entries that compile those filters (kFilters above 1, kUnitTaps) carry this path,
                    // so the lean array entry and the wide one keep their registers; the host sets
                    // yuv_filtered for no other filter.
                    if (kFilters > 1 && kArrays && kUnitTaps && L.yuv_filtered[plane]) {
                        const FilteredTexturePlane H = {L.yuv_filtered[plane], sx, sy, sw, sh};
                        const float codes = bytes == 2 ? 65535.f / float(1 << shift) : 255.f;
                        if (draw_tap_filtered<px, lanes, kFilters>(acc, H, L.filter, oy, X0, ldx, ldw, ldh, codes * gain, maxv))
                            continue;
                    }
                    const LanePlane P = {src, kArrays && L.yuv_texture, pitch, sx, sy, sw, sh, lanes, bytes, shift,
                                         L.yuv_lut ? L.lut[plane] : nullptr};
                    if (kYuva && kFilters > 1 && yuva) {
                        // An alpha layer: its alpha plane taken with the same taps (linear memory, so
                        // never through the texture unit above).
                        draw_yuva_filtered<px, lanes, kFilters>(acc, P, yuva_alpha_plane(L, plane, P), L.filter,
                                                                L.filter_param, oy, X0, ldx, ldw, ldh, gain, maxv, cov,
                                                                black);
                        continue;
                    }
                    if (L.filter == AVP_RECT_FILTER_BILINEAR)
                        draw_filtered<px, lanes>(acc, P, BilinearFilter(P, oy, ldh), X0, ldx, ldw, gain, maxv);
                    else if (L.filter == AVP_RECT_FILTER_BICUBIC_A0)
                        draw_filtered<px, lanes>(acc, P, CubicA0Filter(P, oy, ldh), X0, ldx, ldw, gain, maxv);
                    else if (kFilters > 1 && L.filter == AVP_RECT_FILTER_BICUBIC)
                        draw_filtered<px, lanes>(acc, P, CubicFilter(P, oy, ldh, L.filter_param), X0, ldx, ldw, gain, maxv);
                    else
                        draw_tap_filtered<px, lanes, kFilters>(acc, P, L.filter, oy, X0, ldx, ldw, ldh, gain, maxv);
                    // Every layer but an alpha one covers what it draws.
                    if (kAlphaOut) cover_span<px>(cov, X0, ldx, ldw);
                    continue;
                }
                const RowTaps taps = row_taps(sy, sh, oy, ldh);
#pragma unroll
                for (int p = 0; p < px; ++p) {
                    const int ox = X0 + p - ldx;
                    if (ox < 0 || ox >= ldw) continue;
                    float a = 1.f;
                    if (kYuva && yuva) {
                        // Divided, not multiplied by a reciprocal: a full alpha code is exactly 1.
                        a = sample_lane(L.alpha_src[plane], false, L.alpha_pitch[plane], sx, sw, 1, 0, bytes, shift,
                                        ox, ldw, taps) / maxv;
                        if (a <= 0.f) continue;   // premultiplied: nothing there
                    }
#pragma unroll
                    for (int c = 0; c < lanes; ++c) {
                        float sv = sample_lane(src, kArrays && L.yuv_texture, pitch, sx, sw,
                                               lanes, c, bytes, shift, ox, ldw, taps);
                        if (L.kind == AVP_RECT_KIND_PROMOTE) sv *= mul;
                        // Limited above: the layer's and the canvas's own roundings can add up to a
                        // code past white, which a stored sample would wrap to black.
                        acc[p][c] = stored_code(kYuva && yuva ? fminf(yuva_over(sv, mul, a, black, acc[p][c]), maxv) : sv);
                    }
                    if (kAlphaOut) cover(cov, p, yuva ? mul * a : 1.f);
                }
                continue;
            }

            // The host never puts RGB entries in a YUV-only table, nor an alpha layer in one
            // whose entry does not draw it; neither may be read as packed pixels here.
            if (!kRgb || L.kind < AVP_RECT_KIND_RGB) continue;
            // Packed RGB(A): plane 0 is one luma sample; plane 1 is one chroma block of bw x bh luma
            // positions averaged, skipping positions outside the rect or the canvas. A filter other
            // than bilinear (only in composite_planes_rgb_filter, _linear_light, the affine and the flatten
            // entries: kFilters 3) samples each position through
            // sample_packed_filtered, which returns straight colour: a sample per position, whose
            // colours are converted to the canvas transfer and then averaged. The one exception
            // (`joint`) is an opaque layer under the area filter on an SDR canvas: there the
            // conversion leaves the codes as they are and every position weighs the same, so the mean
            // of the positions' samples is the mean of all their taps, which one area sample spanning
            // the block takes (AreaFilter's span) without the per-position work around the taps. It
            // differs from the samples it replaces only in float rounding. Everything else keeps the
            // sample per position, because a single sample would not be their mean: on a PQ or HLG
            // canvas and for a `linear_light` layer each position's colour goes through a transfer
            // curve before the block is averaged (taken in one sample, chroma came out up to 7 8-bit
            // codes apart on PQ and HLG canvases and 23 under linear light); a layer that blends by
            // its alpha has each position's colour divided by that position's alpha and limited to
            // the codes first; and the taps of the multisample filters and the cubics do not tile a
            // block (8 samples over a block's area are a quarter of the samples of its four
            // positions: on noise that moved chroma by up to 43 8-bit codes).
            const bool filtered = kFilters > 2 && L.filter != AVP_RECT_FILTER_BILINEAR;
            const bool blend = L.kind == AVP_RECT_KIND_RGBA || L.kind == AVP_RECT_KIND_RGBA_TEX;
            const bool joint = filtered && !blend && L.filter == AVP_RECT_FILTER_AREA && transfer == 2 &&
                               !(kLinearLight && L.linear_light);
            const bool textured = L.kind >= AVP_RECT_KIND_RGB_TEX;
            const unsigned long long tex = L.src[0];
            const unsigned char *src = (const unsigned char *)L.src[0];   // packed RGB: one plane for both passes
            const int pitch = L.src_pitch[0];
            const int sx = L.sx[0], sy = L.sy[0], sw = L.sw[0], sh = L.sh[0];
            const int dx = L.dx[0], dy = L.dy[0], dw = L.dw[0], dh = L.dh[0];
            const float xs = float(sw) / dw, ys = float(sh) / dh;
            const int step = L.step, r_off = L.r_off, g_off = L.g_off, b_off = L.b_off, a_off = L.a_off;
            const int premultiplied = filtered ? 0 : L.premultiplied;
            const float opacity = kOpacity ? L.mul : 1.f;
#pragma unroll 1
            for (int p = 0; p < px; ++p) {
                const int X = X0 + p;
                const int ox = X - ldx;
                if (ox < 0 || ox >= ldw) continue;
                if (!kChroma) {
                    float rgb[3], a;
                    if (filtered) {
                        a = sample_packed_filtered<kLinearLight>(L, blend, source_coord(ox, sw, dw), source_coord(oy, sh, dh),
                                                                 xs, ys, rgb);
                        if (a <= 0.f) continue;
                    } else {
                        const float fx = (ox + 0.5f) * xs - 0.5f, fy = (oy + 0.5f) * ys - 0.5f;
                        a = !blend ? 1.f : (textured ? sample_alpha_tex(tex, sx, sy, sw, sh, a_off, fx, fy)
                                                     : sample_alpha(src, pitch, sx, sy, sw, sh, step, a_off, fx, fy));
                        // Transparent browser margins need neither RGB reads nor HDR conversion.
                        if (a <= 0.f) continue;
                        if (textured) sample_rgb_tex(tex, sx, sy, sw, sh, r_off, g_off, b_off, fx, fy, rgb);
                        else sample_rgb(src, pitch, sx, sy, sw, sh, step, r_off, g_off, b_off, fx, fy, rgb);
                    }
                    if (!blend) {
                        convert_graphic_rgb(rgb, transfer, white, peak);
                        const float luma = graphic_luma(rgb, transfer) * dst_scale;
                        acc[p][0] = stored_code(min(max(luma, 0.f), maxv));
                        if (kAlphaOut) cover(cov, p, 1.f);
                    } else {
                        if (premultiplied)
                            for (int c = 0; c < 3; ++c)
                                rgb[c] = min(rgb[c] / a, 255.f);
                        convert_graphic_rgb(rgb, transfer, white, peak);
                        const float luma = graphic_luma(rgb, transfer) * dst_scale;
                        // Opacity weights coverage only: the colour above was un-premultiplied
                        // by the sampled alpha, so a fading key keeps its colours.
                        const float w = kOpacity ? a * opacity : a;
                        acc[p][0] = stored_code(min(max(w * luma + (1.f - w) * acc[p][0], 0.f), maxv));
                        if (kAlphaOut) cover(cov, p, w);
                    }
                    continue;
                }
                // Chroma: this thread's block origin in luma coordinates, relative to the layer.
                const int box = (X << sub_x) - dx, boy = (Y << sub_y) - dy;
                const int x = dx + box, y = dy + boy;
                // The block's positions inside the rect and the canvas: its first nbx columns and nby rows.
                const int nbx = min(bw, min(dw - box, canvas_w - x)), nby = min(bh, min(dh - boy, canvas_h - y));
                if (nbx <= 0 || nby <= 0) continue;
                // Samples per axis and the positions each one covers.
                const int nsx = joint ? 1 : nbx, nsy = joint ? 1 : nby;
                const int span_x = joint ? nbx : 1, span_y = joint ? nby : 1;
                float sum[3] = {0.f, 0.f, 0.f}, sum_a = 0.f;
                // Transparent samples still count in the chroma block's coverage.
                const int cnt = nsx * nsy;
                for (int j = 0; j < nsy; ++j) {
                    for (int i2 = 0; i2 < nsx; ++i2) {
                        float rgb[3], a;
                        if (filtered) {
                            a = sample_packed_filtered<kLinearLight>(L, blend, source_coord_at(box + i2 + 0.5f * span_x, sw, dw),
                                                                     source_coord_at(boy + j + 0.5f * span_y, sh, dh),
                                                                     xs, ys, rgb, span_x, span_y);
                            if (a <= 0.f) continue;
                        } else {
                            const float fx = (box + i2 + 0.5f) * xs - 0.5f, fy = (boy + j + 0.5f) * ys - 0.5f;
                            a = !blend ? 1.f : (textured ? sample_alpha_tex(tex, sx, sy, sw, sh, a_off, fx, fy)
                                                         : sample_alpha(src, pitch, sx, sy, sw, sh, step, a_off, fx, fy));
                            if (a <= 0.f) continue;
                            if (textured) sample_rgb_tex(tex, sx, sy, sw, sh, r_off, g_off, b_off, fx, fy, rgb);
                            else sample_rgb(src, pitch, sx, sy, sw, sh, step, r_off, g_off, b_off, fx, fy, rgb);
                        }
                        if (!blend) {
                            convert_graphic_rgb(rgb, transfer, white, peak);
                            sum[0] += rgb[0]; sum[1] += rgb[1]; sum[2] += rgb[2];
                        } else {
                            if (premultiplied)
                                for (int c = 0; c < 3; ++c)
                                    rgb[c] = min(rgb[c] / a, 255.f);
                            convert_graphic_rgb(rgb, transfer, white, peak);
                            sum[0] += a * rgb[0]; sum[1] += a * rgb[1]; sum[2] += a * rgb[2];
                            sum_a += a;
                        }
                    }
                }
                float cb, cr;
                if (!blend) {
                    const float r = sum[0] / cnt, g = sum[1] / cnt, b = sum[2] / cnt;
                    graphic_chroma(r, g, b, transfer, cb, cr);
                    cb *= dst_scale; cr *= dst_scale;
                    acc[p][0] = stored_code(min(max(cb, 0.f), maxv));
                    acc[p][1] = stored_code(min(max(cr, 0.f), maxv));
                    if (kAlphaOut) cover(cov, p, 1.f);
                } else {
                    if (cnt == 0 || sum_a <= 0.f) continue;
                    // The colour is alpha-weighted, so opacity scales only the block coverage.
                    const float r = sum[0] / sum_a, g = sum[1] / sum_a, b = sum[2] / sum_a;
                    const float a = kOpacity ? sum_a / cnt * opacity : sum_a / cnt;
                    graphic_chroma(r, g, b, transfer, cb, cr);
                    cb *= dst_scale; cr *= dst_scale;
                    acc[p][0] = stored_code(min(max(a * cb + (1.f - a) * acc[p][0], 0.f), maxv));
                    acc[p][1] = stored_code(min(max(a * cr + (1.f - a) * acc[p][1], 0.f), maxv));
                    // The weight the block's colour was blended with: what makes Ac the coverage
                    // of this chroma pair and not the mean of its luma samples' alpha.
                    if (kAlphaOut) cover(cov, p, a);
                }
            }
        }
    }

    if (kAlphaOut && alpha_out) {
        // One alpha code per lane group, rounded once: A beside luma, Ac beside the chroma pairs.
        unsigned char *alpha_row = alpha_out + Y * ((const AvpRectAlphaOut *)(layers + n))->pitch[plane] + X0 * dst_sb;
#pragma unroll
        for (int p = 0; p < px; ++p)
            if (p < min(px, pw - X0)) store_sample(alpha_row + p * dst_sb, dst_sb, dst_shift, coverage[p] * maxv);
    }
    // Store: the group's samples in one aligned vector write for the two common layouts
    // (4 luma samples; 2 chroma pairs), scalar stores otherwise (tail groups, packed canvases).
    unsigned char *row = kChroma ? dst_uv + Y * uv_pitch : dst_y + Y * y_pitch;
    const int valid = min(px, pw - X0);
    if (valid == px && lanes <= 2) {
        if (dst_sb == 1) {
            uchar4 out;
            if (!kChroma)
                out = make_uchar4((unsigned char)(acc[0][0] + 0.5f), (unsigned char)(acc[1 % px][0] + 0.5f),
                                  (unsigned char)(acc[2 % px][0] + 0.5f), (unsigned char)(acc[3 % px][0] + 0.5f));
            else
                out = make_uchar4((unsigned char)(acc[0][0] + 0.5f), (unsigned char)(acc[0][1 % lanes] + 0.5f),
                                  (unsigned char)(acc[1 % px][0] + 0.5f), (unsigned char)(acc[1 % px][1 % lanes] + 0.5f));
            *(uchar4 *)(row + X0 * lanes) = out;
        } else {
            ushort4 out;
            if (!kChroma)
                out = make_ushort4((unsigned short)((unsigned short)(acc[0][0] + 0.5f) << dst_shift),
                                   (unsigned short)((unsigned short)(acc[1 % px][0] + 0.5f) << dst_shift),
                                   (unsigned short)((unsigned short)(acc[2 % px][0] + 0.5f) << dst_shift),
                                   (unsigned short)((unsigned short)(acc[3 % px][0] + 0.5f) << dst_shift));
            else
                out = make_ushort4((unsigned short)((unsigned short)(acc[0][0] + 0.5f) << dst_shift),
                                   (unsigned short)((unsigned short)(acc[0][1 % lanes] + 0.5f) << dst_shift),
                                   (unsigned short)((unsigned short)(acc[1 % px][0] + 0.5f) << dst_shift),
                                   (unsigned short)((unsigned short)(acc[1 % px][1 % lanes] + 0.5f) << dst_shift));
            *(ushort4 *)(row + X0 * lanes * 2) = out;
        }
        return;
    }
#pragma unroll
    for (int p = 0; p < px; ++p) {
        if (p >= valid) break;
#pragma unroll
        for (int c = 0; c < lanes; ++c)
            store_sample(row + ((X0 + p) * lanes + c) * dst_sb, dst_sb, dst_shift, acc[p][c]);
    }
}

#define AVP_COMPOSITE_ARGS \
    const AvpRectLayer *__restrict__ layers, int n, \
    unsigned char *dst_y, int y_pitch, unsigned char *dst_uv, int uv_pitch, \
    int canvas_w, int canvas_h, int chroma_w, int chroma_h, \
    int dst_sb, int dst_shift, int dst_scale, int sub_x, int sub_y, \
    int clear_y, int clear_uv, int transfer, float white, float peak
#define AVP_COMPOSITE_PASS \
    layers, n, dst_y, y_pitch, dst_uv, uv_pitch, canvas_w, canvas_h, chroma_w, chroma_h, \
    dst_sb, dst_shift, dst_scale, sub_x, sub_y, clear_y, clear_uv, transfer, white, peak

// The entries come in two groups, and a translation unit may ask for one of them
// (-DAVP_RECT_ENTRIES=...; both when it says nothing). The driver compiles a module whole when it
// is first loaded, in time and memory that grow with its size, so a kernel test that draws with a
// few entries compiles their group only.
#define AVP_RECT_ENTRIES_CANVAS 1   // every entry that draws tables without an alpha layer
#define AVP_RECT_ENTRIES_ALPHA 2    // composite_planes_yuva, _yuva_rgb, _yuva_filter, the flatten pair and _flatten_lean
#ifndef AVP_RECT_ENTRIES
#define AVP_RECT_ENTRIES (AVP_RECT_ENTRIES_CANVAS | AVP_RECT_ENTRIES_ALPHA)
#endif

#if AVP_RECT_ENTRIES & AVP_RECT_ENTRIES_CANVAS
// Semiplanar YUV canvas, any layer kind (gridDim.z = 2: luma, chroma).
extern "C" __global__ void __launch_bounds__(256) composite_planes(AVP_COMPOSITE_ARGS) {
    if (blockIdx.z) composite_body<true, 2, true>(AVP_COMPOSITE_PASS);
    else composite_body<true, 1, false>(AVP_COMPOSITE_PASS);
}
// Semiplanar YUV canvas, no packed-RGB layers in the table (lean, the common case).
extern "C" __global__ void __launch_bounds__(256) composite_planes_yuv(AVP_COMPOSITE_ARGS) {
    if (blockIdx.z) composite_body<false, 2, true>(AVP_COMPOSITE_PASS);
    else composite_body<false, 1, false>(AVP_COMPOSITE_PASS);
}
// Semiplanar YUV canvas where a blended RGBA layer is faded (table mul < 1): composite_planes
// plus the opacity weight. The host picks it only for such frames.
extern "C" __global__ void __launch_bounds__(256) composite_planes_opacity(AVP_COMPOSITE_ARGS) {
    if (blockIdx.z) composite_body<true, 2, true, true>(AVP_COMPOSITE_PASS);
    else composite_body<true, 1, false, true>(AVP_COMPOSITE_PASS);
}
// Packed 8-bit RGB canvas with 4 bytes per pixel (rgb0/bgr0/rgba/bgra), same-format sources (gridDim.z = 1).
extern "C" __global__ void __launch_bounds__(256) composite_planes_packed4(AVP_COMPOSITE_ARGS) {
    composite_body<false, 4, false>(AVP_COMPOSITE_PASS);
}

// Keep array fetches out of the linear-only kernels' instruction/register budget.
// These variants accept a mix of pointer and array YUV layers in the same draw.
extern "C" __global__ void __launch_bounds__(256) composite_planes_array(AVP_COMPOSITE_ARGS) {
    if (blockIdx.z) composite_body<true, 2, true, false, true>(AVP_COMPOSITE_PASS);
    else composite_body<true, 1, false, false, true>(AVP_COMPOSITE_PASS);
}
extern "C" __global__ void __launch_bounds__(256) composite_planes_yuv_array(AVP_COMPOSITE_ARGS) {
    if (blockIdx.z) composite_body<false, 2, true, false, true>(AVP_COMPOSITE_PASS);
    else composite_body<false, 1, false, false, true>(AVP_COMPOSITE_PASS);
}
extern "C" __global__ void __launch_bounds__(256) composite_planes_opacity_array(AVP_COMPOSITE_ARGS) {
    if (blockIdx.z) composite_body<true, 2, true, true, true>(AVP_COMPOSITE_PASS);
    else composite_body<true, 1, false, true, true>(AVP_COMPOSITE_PASS);
}

// Tables holding a layer with a filter other than bilinear or a DEMOTE layer. The host launches
// these only for such tables, so every entry above keeps its code. A YUV or PROMOTE layer with
// the bilinear filter draws here exactly as it does above.
// Lean pair, the scaler's case: YUV/PROMOTE/DEMOTE layers only, linear or with arrays, without
// the 4x4 cubic and the 8 samples. The host never sends them a table holding one of those.
extern "C" __global__ void __launch_bounds__(256) composite_planes_yuv_filter(AVP_COMPOSITE_ARGS) {
    if (blockIdx.z) composite_body<false, 2, true, false, false, 1>(AVP_COMPOSITE_PASS);
    else composite_body<false, 1, false, false, false, 1>(AVP_COMPOSITE_PASS);
}
extern "C" __global__ void __launch_bounds__(256) composite_planes_yuv_array_filter(AVP_COMPOSITE_ARGS) {
    if (blockIdx.z) composite_body<false, 2, true, false, true, 1>(AVP_COMPOSITE_PASS);
    else composite_body<false, 1, false, false, true, 1>(AVP_COMPOSITE_PASS);
}
// The same layers under every filter (the 4x4 cubic, 8 samples and the area too), from either
// storage. Without the packed layers' code it fits 80 registers, and so the three blocks per SM
// that grids under multisample 8 or area need: at composite_planes_rgb_filter's 128 they lose a
// third of their speed to the lower occupancy. The bound only states that, so ptxas does not aim lower.
// It draws CUarray planes with exact taps: the texture-unit taps (table `yuv_filtered`) spill more
// of its registers, which made the NVDEC grids from linear buffers that take it up to 4 % slower.
extern "C" __global__ void __launch_bounds__(256, 3) composite_planes_yuv_wide_filter(AVP_COMPOSITE_ARGS) {
    if (blockIdx.z) composite_body<false, 2, true, false, true, 2, false, false, false>(AVP_COMPOSITE_PASS);
    else composite_body<false, 1, false, false, true, 2, false, false, false>(AVP_COMPOSITE_PASS);
}
// The same with those taps, for tables holding a layer with `yuv_filtered` set; the host launches
// it only for such tables.
extern "C" __global__ void __launch_bounds__(256, 3) composite_planes_yuv_unit_filter(AVP_COMPOSITE_ARGS) {
    if (blockIdx.z) composite_body<false, 2, true, false, true, 2>(AVP_COMPOSITE_PASS);
    else composite_body<false, 1, false, false, true, 2>(AVP_COMPOSITE_PASS);
}
// The entries for tables that also hold packed-RGB layers: every filter for the YUV layers, key
// fades (an opacity of 1 weights nothing) and either storage. Their grid has one z layer whose rows
// interleave the planes (avp_rect_interleaved_rows): a packed layer's chroma blocks read the texels
// its luma blocks over the same canvas rows read, and the GPU starts blocks in grid order, so they
// find those texels in its cache instead of fetching a shrunk page from memory twice.
template <int kFilters, bool kLinearLight = false>
__device__ __forceinline__ void composite_interleaved(AVP_COMPOSITE_ARGS) {
    const int luma_rows = 1 << sub_y, group = blockIdx.y / (luma_rows + 1), row = blockIdx.y % (luma_rows + 1);
    if (row == luma_rows)
        composite_body<true, 2, true, true, true, kFilters, false, kLinearLight>(AVP_COMPOSITE_PASS, group);
    else
        composite_body<true, 1, false, true, true, kFilters, false, kLinearLight>(AVP_COMPOSITE_PASS, group * luma_rows + row);
}
// Packed layers all bilinear (a key or a logo over a filtered multiview or zoom). Like the entry
// above it holds 80 registers for three blocks per SM, which is what the YUV layers' filters run
// fastest at; the packed layers' bilinear code fits beside them.
extern "C" __global__ void __launch_bounds__(256, 3) composite_planes_filter(AVP_COMPOSITE_ARGS) {
    composite_interleaved<2>(AVP_COMPOSITE_PASS);
}
// A packed layer under a filter other than bilinear: everything the entry above draws, and those.
// Two blocks per SM (up to 128 registers), not the three of the entries above: held to 80, the
// packed layers' filters spill and take twice the time. The bound has to say two: without a
// minimum ptxas chooses 80 registers and the spills by itself on the architectures before sm_120.
extern "C" __global__ void __launch_bounds__(256, 2) composite_planes_rgb_filter(AVP_COMPOSITE_ARGS) {
    composite_interleaved<3>(AVP_COMPOSITE_PASS);
}
// The same for tables holding a packed layer averaged in linear light (table `linear_light`), on the
// same grid and at the same two blocks per SM. The host launches it only for such tables, so the
// entry above keeps its code; the affine entries below draw such a layer as they draw any other, on
// its stored codes.
extern "C" __global__ void __launch_bounds__(256, 2) composite_planes_linear_light(AVP_COMPOSITE_ARGS) {
    composite_interleaved<3, true>(AVP_COMPOSITE_PASS);
}

// Tables holding a transformed layer (sub-pixel crop or rotation, table `affine`); the host launches
// these only for such tables, so every entry above keeps its code. A YUV, PROMOTE or DEMOTE layer
// without `affine`, and a bilinear packed one, draws here exactly as on the filter entries. A
// filtered packed layer takes the same taps as on composite_planes_rgb_filter, but may land a
// chroma code apart near a rounding tie, as nvcc contracts the float arithmetic of its chroma block
// differently in the two entries (tests/cuda/test_rect_filters.cu).
// Lean: YUV/PROMOTE/DEMOTE layers from linear buffers, every filter (the smooth zoom's case).
extern "C" __global__ void __launch_bounds__(256) composite_planes_yuv_affine(AVP_COMPOSITE_ARGS) {
    if (blockIdx.z) composite_body<false, 2, true, false, false, 2, true>(AVP_COMPOSITE_PASS);
    else composite_body<false, 1, false, false, false, 2, true>(AVP_COMPOSITE_PASS);
}
// Everything: packed RGB(A) layers and keys, fades, arrays, every filter.
extern "C" __global__ void __launch_bounds__(256) composite_planes_affine(AVP_COMPOSITE_ARGS) {
    if (blockIdx.z) composite_body<true, 2, true, true, true, 3, true>(AVP_COMPOSITE_PASS);
    else composite_body<true, 1, false, true, true, 3, true>(AVP_COMPOSITE_PASS);
}

#endif   // AVP_RECT_ENTRIES_CANVAS

#if AVP_RECT_ENTRIES & AVP_RECT_ENTRIES_ALPHA
// Tables holding an alpha layer (AVP_RECT_KIND_YUVA, a flattened scene or a converted alpha input);
// the host launches these only for such tables, so every entry above keeps its code.
// Lean: alpha layers drawn bilinear beside YUV and PROMOTE layers from either storage. A program
// with a flattened key, a scene with a flattened item over cameras: the common cases.
// Every argument is written out: the trailing ones (kAffine, kLinearLight, kUnitTaps, kAlphaOut,
// kYuva) are all bool, so a list one short would compile with another meaning.
extern "C" __global__ void __launch_bounds__(256) composite_planes_yuva(AVP_COMPOSITE_ARGS) {
    if (blockIdx.z) composite_body<false, 2, true, false, true, 0, false, false, false, false, true>(AVP_COMPOSITE_PASS);
    else composite_body<false, 1, false, false, true, 0, false, false, false, false, true>(AVP_COMPOSITE_PASS);
}
// The same beside packed RGB(A) layers and faded keys (a browser key and a flattened key together).
extern "C" __global__ void __launch_bounds__(256) composite_planes_yuva_rgb(AVP_COMPOSITE_ARGS) {
    if (blockIdx.z) composite_body<true, 2, true, true, true, 0, false, false, false, false, true>(AVP_COMPOSITE_PASS);
    else composite_body<true, 1, false, true, true, 0, false, false, false, false, true>(AVP_COMPOSITE_PASS);
}
// Alpha layers beside YUV and PROMOTE/DEMOTE layers under any filter, none of them transformed or
// packed: composite_planes_yuv_wide_filter with alpha layers. A 1:1 key over a scaled or area-filtered
// picture (a PiP, a multiview), or a key scaled itself; on a 10-bit canvas, whose alpha inputs are
// alpha layers (canvas.alpha_layer auto), that is any program with a key and a filtered layer, which
// the flatten pair below drew 30 to 50 % slower (P010, P210, 1080p, RTX 5080). Its bound states the
// three blocks per SM the wide filters need, as the entry it copies: without it ptxas aims lower
// and the same table costs 0.055 ms where it costs 0.047. CUarray planes take exact taps, as there.
extern "C" __global__ void __launch_bounds__(256, 3) composite_planes_yuva_filter(AVP_COMPOSITE_ARGS) {
    if (blockIdx.z) composite_body<false, 2, true, false, true, 2, false, false, false, false, true>(AVP_COMPOSITE_PASS);
    else composite_body<false, 1, false, false, true, 2, false, false, false, false, true>(AVP_COMPOSITE_PASS);
}
// Everything, alpha layers under any filter and transformed too, and a canvas that is itself an
// alpha layer (a flattened scene): with the slot after the layers naming alpha planes
// (AvpRectAlphaOut) the colour planes are premultiplied over video black and the coverage is written
// beside them; with the slot empty it is one more full entry. One pair for both: a flatten pass
// runs once per scene and tick whoever uses the result and composes only the rectangles its layers
// cover, and an ordinary canvas takes it only for an alpha layer beside a transformed or a
// filtered packed layer (a turned bug beside a key: 13 to 20 % over the entries without alpha
// layers on P010/P210, where an affine twin of composite_planes_yuva_filter measured no faster).
// A pair, one entry per plane, each launched with gridDim.z = 1: both planes in one entry would be
// the largest function of the module, and what the driver needs to compile the module on a cold
// cache follows its largest function (2.1 GB for the one entry against 0.8 GB for each of the
// pair, where the largest so far, composite_planes_affine, takes 1.6 GB; ptxas, sm_120).
// kFilters 3: a packed layer under multisample, area or a cubic is filtered here as on
// composite_planes_rgb_filter, so a scene draws the same flattened as inline. Without linear light
// and the texture-unit taps of CUarray planes, as the affine entries: a `linear_light` layer is
// averaged on its codes and a decoder surface takes exact taps here.
extern "C" __global__ void __launch_bounds__(256) composite_planes_flatten(AVP_COMPOSITE_ARGS) {
    composite_body<true, 1, false, true, true, 3, true, false, false, true, true>(AVP_COMPOSITE_PASS);
}
extern "C" __global__ void __launch_bounds__(256) composite_planes_flatten_chroma(AVP_COMPOSITE_ARGS) {
    composite_body<true, 2, true, true, true, 3, true, false, false, true, true>(AVP_COMPOSITE_PASS);
}
// A flatten whose layers are all bilinear and untransformed, as a graphics combo's usually are
// (graphics placed at their own size): the same alpha out without the filters and the transforms,
// both planes in one launch. The pair above costs a combo of four packed graphics 0.057 ms at
// 1080p NV12 (0.131 ms P010 PQ) on an RTX 5080, more than keying the four separately, which made
// flattening them dearer than not (doc/mixer.md).
extern "C" __global__ void __launch_bounds__(256) composite_planes_flatten_lean(AVP_COMPOSITE_ARGS) {
    if (blockIdx.z) composite_body<true, 2, true, true, true, 0, false, false, false, true, true>(AVP_COMPOSITE_PASS);
    else composite_body<true, 1, false, true, true, 0, false, false, false, true, true>(AVP_COMPOSITE_PASS);
}
#endif   // AVP_RECT_ENTRIES_ALPHA

// The occupancy a table entry's `occ` names (AvpRectLayer): one block of AVP_OCC_W x 8 threads per
// AVP_OCC_W x AVP_OCC_H tile of a source's alpha, writing the tile's byte: 1 when any pixel's
// `mask`ed bits are not 0, else 0 (every byte is written: nothing to clear first). The source is `step` bytes per pixel from `src` (a device pointer, or
// with `textured` a texture of uchar4 texels whose bytes the mask covers): packed RGBA (mask the
// alpha byte, or every byte of a premultiplied pixel, whose colour shows even where its alpha is
// 0), or the alpha plane of an alpha layer (step 1 or 2, mask its sample). `out` holds rows of
// `stride` bytes. In every entry group:
// the keyer loads it beside the composite entries.
extern "C" __global__ void __launch_bounds__(256) alpha_occupancy(unsigned long long src, int textured, int pitch,
                                                                  int step, unsigned int mask, int w, int h,
                                                                  unsigned char *out, int stride) {
    const int x = blockIdx.x * AVP_OCC_W + threadIdx.x, y0 = blockIdx.y * AVP_OCC_H;
    unsigned int any = 0;
    if (x < w)
        for (int y = y0 + threadIdx.y; y < min(y0 + AVP_OCC_H, h); y += blockDim.y) {
            unsigned int v;
            if (textured) {
                const uchar4 t = tex2D<uchar4>((cudaTextureObject_t)src, x + .5f, y + .5f);
                v = t.x | t.y << 8 | t.z << 16 | unsigned(t.w) << 24;
            } else {
                const unsigned char *p = (const unsigned char *)src + size_t(y) * pitch + size_t(x) * step;
                v = step == 4 ? *(const unsigned int *)p : step == 2 ? *(const unsigned short *)p : *p;
            }
            any |= v & mask;
        }
    const int occupied = __syncthreads_or(any != 0);
    if (threadIdx.x == 0 && threadIdx.y == 0) out[blockIdx.y * stride + blockIdx.x] = occupied ? 1 : 0;
}
