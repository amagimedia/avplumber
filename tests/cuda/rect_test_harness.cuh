#pragma once
// Shared by the rect kernel's NVIDIA tests (test_rect_filters.cu, test_rect_affine.cu): semiplanar
// frames (noise, or codes a test chooses) held as host bytes, linear device buffers and CUarray plane
// textures, the exact ones and the ones the texture unit filters; packed RGB(A) images held the same
// way and behind the textures the compositor samples them through; the texture unit's bound; a
// canvas the kernel entries draw into; the CPU reference samplers (bilinear, cubic, multisample)
// that reproduce the kernel's tap positions in float; and the affine entries' coverage and
// packed-layer reference. Include after the kernel source and cuda_rect_sampler.h. Its last part
// serves the alpha layer tests (test_rect_yuva.cu, test_rect_flatten.cu): surfaces with alpha
// planes, the flatten entry's launches and the entries of alpha, packed and transformed layers.
#include "../../src/nodes/hwaccel/cuda_rect_viewport.h"
#include <cuda.h>
#include <algorithm>
#include <array>
#include <cmath>
#include <cstdint>
#include <cstring>
#include <functional>
#include <random>
#include <stdexcept>
#include <string>
#include <vector>
#include "../../src/nodes/hwaccel/cuda_rect_entries.h"

static void check(CUresult result, const char *what) {
    if (result == CUDA_SUCCESS) return;
    const char *message = nullptr;
    cuGetErrorString(result, &message);
    throw std::runtime_error(std::string(what) + ": " + (message ? message : "CUDA error"));
}

struct Format {
    const char *name;
    int bytes, shift, depth, sub_y;
    CUarray_format array_format;
};
static const Format NV12{"nv12", 1, 0, 8, 1, CU_AD_FORMAT_NV12}, P010{"p010", 2, 6, 10, 1, CU_AD_FORMAT_P016},
                    P210{"p210", 2, 6, 10, 0, CU_AD_FORMAT_P216};
// 8-bit 4:2:2, for Surface only: no Frame (a CUarray) is made of it.
static const Format NV16{"nv16", 1, 0, 8, 0, CU_AD_FORMAT_NV12};

// Logical code of the sample at byte offset `at`.
static int decode(const unsigned char *at, const Format &format) {
    if (format.bytes == 1) return *at;
    uint16_t word;
    std::memcpy(&word, at, 2);
    return word >> format.shift;
}

// A semiplanar frame held three ways: host bytes for the reference, linear device buffers (padded
// pitch) and a multi-planar CUarray behind the production plane textures: `texture` reads exact
// codes, `filtered` is the view the texture unit filters (cuda_array_textures.hpp makes both).
struct Frame {
    const Format &format;
    int width, height, pitch;
    std::array<std::vector<unsigned char>, 2> host;
    std::array<CUdeviceptr, 2> linear{};
    std::array<CUtexObject, 2> texture{}, filtered{};
    CUarray array = nullptr;

    int rows(int plane) const { return plane ? (height + (1 << format.sub_y) - 1) >> format.sub_y : height; }
    // Lane `c` of lane group (x, y): a luma sample, or one of a chroma pair.
    int code(int plane, int x, int y, int c) const {
        return decode(&host[plane][size_t(y) * pitch + (x * (plane ? 2 : 1) + c) * format.bytes], format);
    }

    // Noise over the whole code range.
    Frame(const Format &fmt, int w, int h, std::mt19937 &rng)
        : Frame(fmt, w, h, [&rng, &fmt](int, int, int) { return int(rng() % (256u << (fmt.depth - 8))); }) {}
    // `code(plane, x, y)`: the code of stored sample x of row y (a chroma row interleaves U and V).
    Frame(const Format &fmt, int w, int h, const std::function<int(int, int, int)> &code)
        : format(fmt), width(w), height(h), pitch((w * fmt.bytes + 63) / 64 * 64 + 64) {
        CUDA_ARRAY3D_DESCRIPTOR desc{};
        desc.Width = w;
        desc.Height = h;
        desc.Format = fmt.array_format;
        desc.NumChannels = 3;
        desc.Flags = CUDA_ARRAY3D_SURFACE_LDST | CUDA_ARRAY3D_VIDEO_ENCODE_DECODE;
        check(cuArray3DCreate(&array, &desc), "create multi-planar array");
        for (unsigned p = 0; p < 2; ++p) {
            host[p].assign(size_t(pitch) * rows(p), 0xee);   // the padding never holds a valid 10-bit word
            for (int y = 0; y < rows(p); ++y)
                for (int x = 0; x < w; ++x) {
                    unsigned char *at = &host[p][size_t(y) * pitch + x * fmt.bytes];
                    if (fmt.bytes == 1) {
                        *at = static_cast<unsigned char>(code(int(p), x, y));
                    } else {
                        const uint16_t word = uint16_t(code(int(p), x, y) << fmt.shift);
                        std::memcpy(at, &word, 2);
                    }
                }
            check(cuMemAlloc(&linear[p], host[p].size()), "allocate linear plane");
            check(cuMemcpyHtoD(linear[p], host[p].data(), host[p].size()), "upload linear plane");
            CUarray plane = nullptr;
            check(cuArrayGetPlane(&plane, array, p), "get plane");
            CUDA_MEMCPY2D copy{};
            copy.srcMemoryType = CU_MEMORYTYPE_HOST;
            copy.srcHost = host[p].data();
            copy.srcPitch = pitch;
            copy.dstMemoryType = CU_MEMORYTYPE_ARRAY;
            copy.dstArray = plane;
            copy.WidthInBytes = size_t(w) * fmt.bytes;
            copy.Height = rows(p);
            check(cuMemcpy2D(&copy), "upload array plane");
            CUDA_RESOURCE_DESC resource;
            CUDA_TEXTURE_DESC sampler;
            avp::mixer::rectTextureDesc(plane, resource, sampler);
            check(cuTexObjectCreate(&texture[p], &resource, &sampler, nullptr), "create plane texture");
            avp::mixer::rectFilteredTextureDesc(plane, resource, sampler);
            check(cuTexObjectCreate(&filtered[p], &resource, &sampler, nullptr), "create filtered plane texture");
        }
    }
    ~Frame() {
        for (const auto &handles : {texture, filtered})
            for (auto handle : handles) if (handle) cuTexObjectDestroy(handle);
        for (auto pointer : linear) if (pointer) cuMemFree(pointer);
        if (array) cuArrayDestroy(array);
    }
    Frame(const Frame &) = delete;
    Frame &operator=(const Frame &) = delete;
};

// How far a layer whose multisample or area taps the texture unit blended may be from the same layer
// drawn from exact texels, in 8-bit codes: on average over a test's samples and at most. The host
// lets the unit take a layer's taps only where unitTapsAllowed holds (an 8-bit SDR canvas, a shrink
// of 2:1 or more on both axes, 4:1 for a `linear_light` layer; a transformed layer only unrotated,
// axisAligned), and these bound those draws, a `linear_light` layer's sRGB-decoding texture
// included. Measured: one code at most, 0.27 codes on average at most (a rotated one-pixel checker
// under `area` reaches two codes, so rotated layers stay exact). Under linear light a dark sample is
// further off, as a code of linear light is up to 12.92 sRGB codes there: two codes at most at 4:1
// or more (light strokes on a dark page under `area`, a page's dark strokes under 4 samples), six
// at 2.5:1, 0.12 on average at most. Outside the rule the unit's 8-bit weights cancel less (a shrink
// below 2:1 has few taps per sample: 13 codes under linear light) and a 10-bit canvas sees them four
// times as large, so those draws stay exact.
static constexpr double kHardwareMean = 0.3;
static constexpr int kHardwareWorst = 1, kHardwareWorstLinearLight = 2;
static bool hardwareTapsWithin(double mean_codes, int worst_codes, const Format &canvas, bool linear_light = false) {
    const int scale = 1 << (canvas.depth - 8);
    return mean_codes <= kHardwareMean * scale &&
           worst_codes <= (linear_light ? kHardwareWorstLinearLight : kHardwareWorst) * scale;
}

// Whether the host gives a layer drawn from `cw` x `ch` source units into `dw` x `dh` canvas
// samples its filtering textures (unitTapsAllowed in cuda_rect_entries.h, as fillTableEntry asks
// it); `hdr`: a PQ or HLG canvas; `linear_light`: a layer averaged in linear light. Tables a test builds with filtering textures follow it, so they
// describe what the host draws.
static bool unitTapsFor(const Format &canvas, double cw, double ch, double dw, double dh, bool hdr = false,
                        bool linear_light = false) {
    return avp::mixer::unitTapsAllowed(canvas.depth, hdr, float(cw / dw), float(ch / dh), linear_light);
}

// A packed 8-bit image (step 3 or 4 bytes, channel offsets as BGRA or RGB24) held as host bytes, a
// linear device buffer (padded pitch) and, for 4-byte pixels, a uchar4 CUDA array behind the
// production texture descriptors (exact texels, the one the texture unit filters and the one it
// filters in linear light), as a DMA-BUF import presents it, and the texture the unit filters the
// linear buffer through, as the compositor binds an uploaded frame.
struct Packed {
    const char *name;
    int width, height, step, pitch, r_off, g_off, b_off, a_off;
    bool premultiplied;
    std::vector<unsigned char> host;
    CUdeviceptr linear = 0;
    CUarray array = nullptr;
    CUtexObject texture = 0, filtered = 0, filtered_linear = 0, pitched = 0;

    Packed(const char *n, int w, int h, int step_, bool premul, const std::function<void(int, int, unsigned char *)> &fill)
        : name(n), width(w), height(h), step(step_), pitch((w * step_ + 63) / 64 * 64 + 64),
          r_off(step_ == 4 ? 2 : 0), g_off(1), b_off(step_ == 4 ? 0 : 2), a_off(step_ == 4 ? 3 : -1),
          premultiplied(premul), host(size_t(pitch) * h, 0xee) {
        for (int y = 0; y < h; ++y)
            for (int x = 0; x < w; ++x) fill(x, y, &host[size_t(y) * pitch + x * step]);
        check(cuMemAlloc(&linear, host.size()), "allocate packed");
        check(cuMemcpyHtoD(linear, host.data(), host.size()), "upload packed");
        if (step != 4) return;
        CUDA_ARRAY_DESCRIPTOR desc{};
        desc.Width = w; desc.Height = h; desc.Format = CU_AD_FORMAT_UNSIGNED_INT8; desc.NumChannels = 4;
        check(cuArrayCreate(&array, &desc), "create packed array");
        CUDA_MEMCPY2D copy{};
        copy.srcMemoryType = CU_MEMORYTYPE_HOST; copy.srcHost = host.data(); copy.srcPitch = pitch;
        copy.dstMemoryType = CU_MEMORYTYPE_ARRAY; copy.dstArray = array;
        copy.WidthInBytes = size_t(w) * 4; copy.Height = h;
        check(cuMemcpy2D(&copy), "upload packed array");
        CUDA_RESOURCE_DESC resource;
        CUDA_TEXTURE_DESC sampler;
        avp::mixer::rectTextureDesc(array, resource, sampler);
        check(cuTexObjectCreate(&texture, &resource, &sampler, nullptr), "create packed texture");
        avp::mixer::rectFilteredTextureDesc(array, resource, sampler);
        check(cuTexObjectCreate(&filtered, &resource, &sampler, nullptr), "create filtered packed texture");
        avp::mixer::rectLinearLightTextureDesc(array, resource, sampler);
        check(cuTexObjectCreate(&filtered_linear, &resource, &sampler, nullptr), "create linear-light packed texture");
        avp::mixer::rectFilteredPitchDesc(linear, w, h, pitch, resource, sampler);
        check(cuTexObjectCreate(&pitched, &resource, &sampler, nullptr), "create filtered texture over the linear buffer");
    }
    ~Packed() {
        if (pitched) cuTexObjectDestroy(pitched);
        if (filtered_linear) cuTexObjectDestroy(filtered_linear);
        if (filtered) cuTexObjectDestroy(filtered);
        if (texture) cuTexObjectDestroy(texture);
        if (array) cuArrayDestroy(array);
        if (linear) cuMemFree(linear);
    }
    Packed(const Packed &) = delete;
    Packed &operator=(const Packed &) = delete;
    int at(int x, int y, int off) const { return host[size_t(y) * pitch + x * step + off]; }
};

// A layer in luma pixels (all even, as the host aligns them) and its table entry, built the way
// CudaRectDraw::fillTableEntry builds it.
struct Draw {
    const Frame *source;
    int cx, cy, cw, ch;   // crop
    int dx, dy, dw, dh;   // destination on the canvas
    int filter = AVP_RECT_FILTER_BILINEAR;
    float param = 0.f;
};

// `hardware`: an array source also brings its filtering textures, as the host gives them to a layer
// under multisample or area.
static AvpRectLayer entry(const Draw &draw, const Format &canvas, bool arrays, bool hardware = false) {
    const Frame &source = *draw.source;
    AvpRectLayer out{};
    out.kind = &source.format == &canvas ? AVP_RECT_KIND_YUV
             : source.format.depth > canvas.depth ? AVP_RECT_KIND_DEMOTE : AVP_RECT_KIND_PROMOTE;
    out.yuv_texture = arrays;
    out.src_bytes = source.format.bytes;
    out.src_shift = source.format.shift;
    out.mul = std::ldexp(1.f, canvas.depth - source.format.depth);
    out.filter = draw.filter;
    out.filter_param = draw.param;
    for (int p = 0; p < 2; ++p) {
        const int src_y = p ? source.format.sub_y : 0, dst_y = p ? canvas.sub_y : 0;
        out.src[p] = arrays ? source.texture[p] : source.linear[p];
        if (arrays && hardware && draw.filter >= AVP_RECT_FILTER_MULTISAMPLE4) out.yuv_filtered[p] = source.filtered[p];
        out.src_pitch[p] = arrays ? 0 : source.pitch;
        out.sx[p] = draw.cx >> p; out.sy[p] = draw.cy >> src_y;
        out.sw[p] = draw.cw >> p; out.sh[p] = draw.ch >> src_y;
        out.dx[p] = draw.dx >> p; out.dy[p] = draw.dy >> dst_y;
        out.dw[p] = draw.dw >> p; out.dh[p] = draw.dh >> dst_y;
    }
    return out;
}

static std::vector<AvpRectLayer> table(const std::vector<Draw> &draws, const Format &canvas, bool arrays,
                                       bool hardware = false) {
    std::vector<AvpRectLayer> out;
    for (const Draw &draw : draws) out.push_back(entry(draw, canvas, arrays, hardware));
    return out;
}

using Kernel = decltype(&composite_planes_yuv);

// A canvas the kernels draw into; its padded pitch must come back untouched.
// The entries CudaRectDraw::launch puts on the interleaved grid (interleavedGrid in cuda_rect_entries.h).
static bool interleavedKernel(Kernel kernel) {
    return kernel == Kernel(composite_planes_filter) || kernel == Kernel(composite_planes_rgb_filter) ||
           kernel == Kernel(composite_planes_linear_light);
}

struct Canvas {
    const Format &format;
    int width, height, pitch, uv_rows;
    size_t y_size, uv_size;
    CUdeviceptr device = 0, device_table = 0;
    std::vector<unsigned char> pixels;
    static constexpr int kMaxLayers = 8;
    static constexpr unsigned char kUntouched = 0xa5;
    int transfer = 0;   // graphics transfer of the launch: 0 HLG, 1 PQ, 2 SDR

    Canvas(const Format &fmt, int w, int h)
        : format(fmt), width(w), height(h), pitch((w * fmt.bytes + 63) / 64 * 64 + 64), uv_rows(h >> fmt.sub_y),
          y_size(size_t(pitch) * h), uv_size(size_t(pitch) * uv_rows), pixels(y_size + uv_size) {
        check(cuMemAlloc(&device, pixels.size()), "allocate canvas");
        check(cuMemAlloc(&device_table, kMaxLayers * sizeof(AvpRectLayer)), "allocate table");
        check(cuMemsetD8(device, kUntouched, pixels.size()), "fill canvas");
    }
    ~Canvas() { cuMemFree(device_table); cuMemFree(device); }
    Canvas(const Canvas &) = delete;
    Canvas &operator=(const Canvas &) = delete;

    void upload(const std::vector<AvpRectLayer> &layers) {
        if (layers.size() > kMaxLayers) throw std::runtime_error("test table too long");
        check(cuMemcpyHtoD(device_table, layers.data(), layers.size() * sizeof(AvpRectLayer)), "upload table");
    }
    // One launch, as CudaRectDraw::draw issues it (the two full filter entries on their interleaved grid);
    // not synchronized.
    void launch(Kernel kernel, int layers) {
        auto *y = reinterpret_cast<unsigned char *>(device), *uv = y + y_size;
        const bool interleaved = interleavedKernel(kernel);
        const dim3 grid((width + 32 * AVP_RECT_PX - 1) / (32 * AVP_RECT_PX),
                        interleaved ? avp_rect_interleaved_rows(height, format.sub_y) : (height + 7) / 8, interleaved ? 1 : 2),
            block(32, 8);
        const int scale = 1 << (format.depth - 8);
        kernel<<<grid, block, (size_t(layers) + 31) / 32 * sizeof(unsigned)>>>(
            reinterpret_cast<const AvpRectLayer *>(device_table), layers, y, pitch, uv, pitch,
            width, height, width / 2, uv_rows, format.bytes, format.shift, scale, 1, format.sub_y,
            16 * scale, 128 * scale, transfer, 100.f, 1000.f);
    }
    void draw(Kernel kernel, const std::vector<AvpRectLayer> &layers) {
        upload(layers);
        launch(kernel, int(layers.size()));
        check(cuCtxSynchronize(), "render");
        check(cuMemcpyDtoH(pixels.data(), device, pixels.size()), "download canvas");
        for (int p = 0; p < 2; ++p)
            for (int y = 0; y < (p ? uv_rows : height); ++y)
                for (int byte = width * format.bytes; byte < pitch; ++byte)
                    if (pixels[(p ? y_size : 0) + size_t(y) * pitch + byte] != kUntouched)
                        throw std::runtime_error("the kernel wrote beyond the canvas width");
    }
    int code(int plane, int x, int y, int c) const {
        return decode(&pixels[(plane ? y_size : 0) + size_t(y) * pitch + (x * (plane ? 2 : 1) + c) * format.bytes], format);
    }
    int clearCode(int plane) const { return (plane ? 128 : 16) << (format.depth - 8); }
};

// ---------------------------------------------------------------------------
// CPU reference. Tap positions are computed in float exactly as the kernel computes them (a
// position one float step away moves a noise sample by more than rounding hides); the taps are
// then combined in double. The kernel combines them in float, where nvcc fuses some products
// and sums, so a result within kTieSlack of a rounding tie may land on either code.
// ---------------------------------------------------------------------------
static constexpr double kTieSlack = 0.01;

static float sourceCoord(int o, int sn, int dn) { return (o + 0.5f) * sn / dn - 0.5f; }
// As the kernel's source_coord_at: for a destination position given by its continuous centre.
static float sourceCoordAt(float c, int sn, int dn) { return c * sn / dn - 0.5f; }

struct PlaneView {   // one plane of a layer's source rect
    const Frame &frame;
    int plane, sx, sy, sw, sh;
    double tap(int x, int y, int c) const {
        return frame.code(plane, sx + std::max(0, std::min(x, sw - 1)), sy + std::max(0, std::min(y, sh - 1)), c);
    }
};

// The samplers take any view with tap(x, y, c) clamped to its rect: PlaneView, or a packed RGB(A)
// view (test_rect_filters.cu).
template <class View>
static double bilinear(const View &v, float fx, float fy, int c) {
    const int ix = int(std::floor(fx)), iy = int(std::floor(fy));
    const double tx = double(fx) - ix, ty = double(fy) - iy;
    const double top = v.tap(ix, iy, c) + tx * (v.tap(ix + 1, iy, c) - v.tap(ix, iy, c));
    const double bottom = v.tap(ix, iy + 1, c) + tx * (v.tap(ix + 1, iy + 1, c) - v.tap(ix, iy + 1, c));
    return top + ty * (bottom - top);
}

static std::array<double, 4> cubicWeights(double x, double A) {
    std::array<double, 4> w;
    w[0] = ((A * (x + 1) - 5 * A) * (x + 1) + 8 * A) * (x + 1) - 4 * A;
    w[1] = ((A + 2) * x - (A + 3)) * x * x + 1;
    w[2] = ((A + 2) * (1 - x) - (A + 3)) * (1 - x) * (1 - x) + 1;
    w[3] = 1 - w[0] - w[1] - w[2];
    return w;
}

template <class View>
static double bicubic(const View &v, float fx, float fy, double A, int c) {
    const int ix = int(std::floor(fx)), iy = int(std::floor(fy));
    const auto wx = cubicWeights(double(fx) - ix, A), wy = cubicWeights(double(fy) - iy, A);
    double value = 0;
    for (int r = 0; r < 4; ++r) {
        double line = 0;
        for (int k = 0; k < 4; ++k) line += v.tap(ix - 1 + k, iy - 1 + r, c) * wx[k];
        value += line * wy[r];
    }
    return value;
}

// The area filter: an nx x ny grid of bilinear taps about two source pixels apart over the area one
// output sample covers (n = ceil(scale / 2), 1..16 per axis), each offset an exact multiple of
// the rounded step, as the kernel's AreaFilter.
template <class View>
static double area(const View &v, float fx, float fy, float xs, float ys, int c) {
    const int nx = std::min(std::max(int(std::ceil(xs * 0.5f)), 1), 16), ny = std::min(std::max(int(std::ceil(ys * 0.5f)), 1), 16);
    volatile float sx = xs / float(nx), sy = ys / float(ny);
    double sum = 0;
    for (int j = 0; j < ny; ++j) {
        volatile float oy = (float(j) - 0.5f * float(ny - 1)) * sy;
        for (int i = 0; i < nx; ++i) {
            volatile float ox = (float(i) - 0.5f * float(nx - 1)) * sx;
            sum += bilinear(v, fx + ox, fy + oy, c);
        }
    }
    return sum / (nx * ny);
}

template <class View>
static double multisample(const View &v, float fx, float fy, float xs, float ys, int samples, int c) {
    float dx[8], dy[8];
    if (samples == 4) {
        const float wx = std::min(std::max(0.5f * (xs - 1.f), 0.f), 1.f), wy = std::min(std::max(0.5f * (ys - 1.f), 0.f), 1.f);
        const float gx = wx / (0.5f + wx), gy = wy / (0.5f + wy);
        for (int k = 0; k < 4; ++k) { dx[k] = k & 1 ? gx : -gx; dy[k] = k & 2 ? gy : -gy; }
    } else {
        // Direct3D standard 8-sample pattern, sixteenths of the area one output sample covers.
        static const int pattern[8][2] = {{1, -3}, {-1, 3}, {5, 1}, {-3, -5}, {-5, 5}, {-7, -1}, {3, 7}, {7, -7}};
        for (int k = 0; k < 8; ++k) {
            // volatile: the product is rounded to float before it is added to the position.
            volatile float ox = float(pattern[k][0]) * (xs * 0.0625f), oy = float(pattern[k][1]) * (ys * 0.0625f);
            dx[k] = ox; dy[k] = oy;
        }
    }
    double sum = 0;
    for (int k = 0; k < samples; ++k) sum += bilinear(v, fx + dx[k], fy + dy[k], c);
    return sum / samples;
}

// ---------------------------------------------------------------------------
// The affine entries (cuda_rect_affine.cuh), shared by test_rect_affine.cu and the packed layers of
// test_rect_filters.cu.
// ---------------------------------------------------------------------------

// The kernel's map and coverage (affine_coverage), in the same float operations: the coverage of
// sample (X, Y) of plane `p` and its centre mapped to (u, v).
static float affineCoverage(const AvpRectLayer &L, int p, int X, int Y, float &u, float &v) {
    auto saturate = [](float value) { return std::fmin(std::fmax(value, 0.f), 1.f); };
    const float *m = L.m[p], *e = L.edge[p];
    const float x = X + 0.5f, y = Y + 0.5f;
    u = std::fmaf(m[0], x, std::fmaf(m[1], y, m[2]));
    v = std::fmaf(m[3], x, std::fmaf(m[4], y, m[5]));
    const float cu = saturate(std::fmaf(std::fmin(u - e[0], e[2] - u), L.aa[p][0], 0.5f));
    const float cv = saturate(std::fmaf(std::fmin(v - e[1], e[3] - v), L.aa[p][1], 0.5f));
    return cu * cv * (1.f - L.transparency);
}

// The unrounded value an affine packed RGB(A) layer (draw_affine_rgb) gives lane `c` of canvas lane
// group (X, Y) of `plane` over `below`; false where it leaves the sample alone. `sample(fx, fy, rgb)`
// returns the alpha at source position (fx, fy), relative to the taps' rect, and puts the straight
// colour there, converted to the canvas transfer, in `rgb`; an alpha of 0 draws nothing. Each luma
// position weighs coverage x alpha x the table `mul`; a chroma block averages its positions' colour
// by that weight, as the kernel does, so a position the quad misses still counts in the block.
template <class Sample>
static bool affinePackedReference(const AvpRectLayer &L, const Canvas &canvas, int plane, int X, int Y, int c, double below,
                                  const Sample &sample, double &value) {
    if (X < L.dx[plane] || Y < L.dy[plane] || X >= L.dx[plane] + L.dw[plane] || Y >= L.dy[plane] + L.dh[plane]) return false;
    const float scale = float(1 << (canvas.format.depth - 8));
    const double maxv = 256. * scale - 1.;
    auto weight = [&](int lx, int ly, float *rgb) {
        float u, v;
        const float cov = affineCoverage(L, 0, lx, ly, u, v);
        if (!(cov > 0.f)) return 0.f;
        const float a = sample(u - 0.5f - L.sx[0], v - 0.5f - L.sy[0], rgb);
        return a > 0.f ? cov * a : 0.f;
    };
    if (plane == 0) {
        float rgb[3];
        const float w = weight(X, Y, rgb) * L.mul;
        if (!(w > 0.f)) return false;
        value = std::min(std::max(double(w * graphic_luma(rgb, canvas.transfer) * scale) + (1. - w) * below, 0.), maxv);
        return true;
    }
    const int bh = 1 << canvas.format.sub_y;
    float sum[3] = {0.f, 0.f, 0.f}, sum_a = 0.f;
    int cnt = 0;
    for (int j = 0; j < bh; ++j)
        for (int i = 0; i < 2; ++i) {
            const int lx = 2 * X + i, ly = Y * bh + j;
            if (lx >= canvas.width || ly >= canvas.height) continue;
            ++cnt;
            float rgb[3];
            const float w = weight(lx, ly, rgb);
            if (w <= 0.f) continue;
            for (int k = 0; k < 3; ++k) sum[k] += w * rgb[k];
            sum_a += w;
        }
    if (cnt == 0 || sum_a <= 0.f) return false;
    float cb, cr;
    graphic_chroma(sum[0] / sum_a, sum[1] / sum_a, sum[2] / sum_a, canvas.transfer, cb, cr);
    const float a = sum_a / cnt * L.mul;
    value = std::min(std::max(double(a * (c ? cr : cb) * scale) + (1. - a) * below, 0.), maxv);
    return true;
}

// The unrounded sample a layer's `filter` takes at source position (fx, fy) of `v`; xs and ys are
// the source samples one destination sample covers on each axis.
template <class View>
static double filterSample(const View &v, int filter, float param, float fx, float fy, float xs, float ys, int c) {
    switch (filter) {
    case AVP_RECT_FILTER_BICUBIC: return bicubic(v, fx, fy, param, c);
    case AVP_RECT_FILTER_BICUBIC_A0: return bicubic(v, fx, fy, 0., c);   // the same cubic, all 16 taps
    case AVP_RECT_FILTER_MULTISAMPLE4: return multisample(v, fx, fy, xs, ys, 4, c);
    case AVP_RECT_FILTER_MULTISAMPLE8: return multisample(v, fx, fy, xs, ys, 8, c);
    case AVP_RECT_FILTER_AREA: return area(v, fx, fy, xs, ys, c);
    default: return bilinear(v, fx, fy, c);
    }
}

// ---------------------------------------------------------------------------
// Alpha layers (yuva_frame.hpp): a linear semiplanar surface that may carry A (one sample per luma
// sample) and Ac (one per chroma pair), as a source, as a plain canvas and as the flatten entry's
// canvas. Planes: 0 Y, 1 CbCr, 2 A, 3 Ac; every one has the same padded pitch.
// ---------------------------------------------------------------------------
struct Surface {
    const Format &format;
    int width, height, pitch;
    bool alpha;
    std::array<std::vector<unsigned char>, 4> host;
    std::array<CUdeviceptr, 4> device{};
    static constexpr unsigned char kPadding = 0xa5;

    int planes() const { return alpha ? 4 : 2; }
    int rows(int p) const { return p & 1 ? (height + (1 << format.sub_y) - 1) >> format.sub_y : height; }
    int groups(int p) const { return p & 1 ? (width + 1) / 2 : width; }   // lane groups per row
    int lanes(int p) const { return p == 1 ? 2 : 1; }
    int maxCode() const { return (1 << format.depth) - 1; }
    int black(int p) const { return (p ? 128 : 16) << (format.depth - 8); }

    Surface(const Format &f, int w, int h, bool with_alpha)
        : format(f), width(w), height(h), pitch((w * f.bytes + 63) / 64 * 64 + 64), alpha(with_alpha) {
        for (int p = 0; p < planes(); ++p) {
            host[p].assign(size_t(pitch) * rows(p), kPadding);
            check(cuMemAlloc(&device[p], host[p].size()), "allocate surface plane");
        }
        upload();
    }
    ~Surface() { for (auto pointer : device) if (pointer) cuMemFree(pointer); }
    Surface(const Surface &) = delete;
    Surface &operator=(const Surface &) = delete;

    int code(int p, int x, int y, int c = 0) const {
        return decode(&host[p][size_t(y) * pitch + (x * lanes(p) + c) * format.bytes], format);
    }
    void set(int p, int x, int y, int c, int value) {
        unsigned char *at = &host[p][size_t(y) * pitch + (x * lanes(p) + c) * format.bytes];
        if (format.bytes == 1) { *at = static_cast<unsigned char>(value); return; }
        const uint16_t word = uint16_t(value << format.shift);
        std::memcpy(at, &word, 2);
    }
    /// fill(plane, x, y, lane) for every sample, then upload.
    template <class Fill> void fill(const Fill &value) {
        for (int p = 0; p < planes(); ++p)
            for (int y = 0; y < rows(p); ++y)
                for (int x = 0; x < groups(p); ++x)
                    for (int c = 0; c < lanes(p); ++c) set(p, x, y, c, value(p, x, y, c));
        upload();
    }
    void noise(std::mt19937 &rng) {
        fill([&](int, int, int, int) { return int(rng() % (maxCode() + 1)); });
    }
    void upload() {
        for (int p = 0; p < planes(); ++p) check(cuMemcpyHtoD(device[p], host[p].data(), host[p].size()), "upload surface");
    }
    /// Reads the planes back; the padding beyond each row must be as it was.
    void download() {
        check(cuCtxSynchronize(), "render");
        for (int p = 0; p < planes(); ++p) {
            check(cuMemcpyDtoH(host[p].data(), device[p], host[p].size()), "download surface");
            for (int y = 0; y < rows(p); ++y)
                for (int byte = groups(p) * lanes(p) * format.bytes; byte < pitch; ++byte)
                    if (host[p][size_t(y) * pitch + byte] != kPadding)
                        throw std::runtime_error("the kernel wrote beyond a surface's width");
        }
    }
    bool sameAs(const Surface &o) const {
        for (int p = 0; p < planes(); ++p) if (host[p] != o.host[p]) return false;
        return true;
    }
};

using avp::mixer::RectViewport;

// Only where the translation unit compiled the alpha entries (AVP_RECT_ENTRIES): the older tests ask
// for the canvas group alone, the module they always loaded.
#if AVP_RECT_ENTRIES & AVP_RECT_ENTRIES_ALPHA
// One launch of `kernel` drawing `layers` into `out`, as CudaRectDraw issues it: over `view` when
// given (the kernel's canvas is the viewport, the table relative to it), with the slot after the
// layers naming the alpha planes for a flatten (`out` has them and the kernel is
// composite_planes_flatten or _lean) and empty otherwise; `keep` as AvpRectAlphaOut's. The table is
// uploaded once; run() only launches.
struct Launch {
    Kernel kernel = nullptr;
    Surface *out = nullptr;
    CUdeviceptr table = 0;
    int n = 0, transfer = 2;
    RectViewport v;

    Launch(Kernel k, Surface &surface, std::vector<AvpRectLayer> layers, int transfer_ = 2, const RectViewport *view = nullptr,
           int keep = 0)
        : kernel(k), out(&surface), n(int(layers.size())), transfer(transfer_),
          v(view ? *view : RectViewport{0, 0, surface.width, surface.height}) {
        const Format &f = surface.format;
        for (auto &layer : layers) layer = avp::mixer::viewportLayer(layer, v, 1, f.sub_y);
        layers.emplace_back();
        AvpRectAlphaOut slot{};
        if ((kernel == composite_planes_flatten || kernel == composite_planes_flatten_lean) && surface.alpha) {
            slot.dst[0] = surface.device[2] + size_t(v.y) * surface.pitch + size_t(v.x) * f.bytes;
            slot.dst[1] = surface.device[3] + size_t(v.y >> f.sub_y) * surface.pitch + size_t(v.x >> 1) * f.bytes;
            slot.pitch[0] = slot.pitch[1] = surface.pitch;
        }
        slot.keep = keep;   // AvpRectAlphaOut::keep; only the entries that draw alpha read it
        std::memcpy(&layers[n], &slot, sizeof(slot));
        check(cuMemAlloc(&table, layers.size() * sizeof(AvpRectLayer)), "allocate table");
        check(cuMemcpyHtoD(table, layers.data(), layers.size() * sizeof(AvpRectLayer)), "upload table");
    }
    ~Launch() { if (table) { cuCtxSynchronize(); cuMemFree(table); } }
    Launch(const Launch &) = delete;
    Launch &operator=(const Launch &) = delete;

    void run() const {   // not synchronized
        const Format &f = out->format;
        auto *y = reinterpret_cast<unsigned char *>(out->device[0]) + size_t(v.y) * out->pitch + size_t(v.x) * f.bytes;
        auto *uv = reinterpret_cast<unsigned char *>(out->device[1]) + size_t(v.y >> f.sub_y) * out->pitch + size_t(v.x >> 1) * 2 * f.bytes;
        // As CudaRectDraw::launch: the planes in gridDim.z, in interleaved rows for the full filter
        // entry, and in two launches for the flatten pair.
        const bool interleaved = interleavedKernel(kernel), per_plane = kernel == composite_planes_flatten;
        const dim3 grid((v.w + 32 * AVP_RECT_PX - 1) / (32 * AVP_RECT_PX),
                        interleaved ? avp_rect_interleaved_rows(v.h, f.sub_y) : (v.h + 7) / 8, interleaved || per_plane ? 1 : 2),
            block(32, 8);
        const int scale = 1 << (f.depth - 8);
        for (Kernel entry : {kernel, per_plane ? Kernel(composite_planes_flatten_chroma) : nullptr})
            if (entry)
                entry<<<grid, block, (size_t(n) + 31) / 32 * sizeof(unsigned)>>>(
                    reinterpret_cast<const AvpRectLayer *>(table), n, y, out->pitch, uv, out->pitch, v.w, v.h, (v.w + 1) / 2,
                    (v.h + (1 << f.sub_y) - 1) >> f.sub_y, f.bytes, f.shift, scale, 1, f.sub_y, 16 * scale, 128 * scale, transfer,
                    100.f, 1000.f);
    }
};

static void compose(Kernel kernel, Surface &out, const std::vector<AvpRectLayer> &layers, int transfer = 2,
                    const RectViewport *view = nullptr, int keep = 0) {
    Launch(kernel, out, layers, transfer, view, keep).run();
}

#endif   // AVP_RECT_ENTRIES_ALPHA

struct Box { int x, y, w, h; };

// A layer of `source` in the canvas's own format, crop to destination in luma pixels (all even):
// an alpha layer (AVP_RECT_KIND_YUVA) when `blend` and the source has alpha planes, else YUV.
static AvpRectLayer surfaceEntry(const Surface &source, Box crop, Box dst, bool blend, float opacity = 1.f,
                                 int filter = AVP_RECT_FILTER_BILINEAR, float param = 0.f) {
    AvpRectLayer out{};
    const bool alpha = blend && source.alpha;
    out.kind = alpha ? AVP_RECT_KIND_YUVA : AVP_RECT_KIND_YUV;
    out.src_bytes = source.format.bytes;
    out.src_shift = source.format.shift;
    out.mul = alpha ? opacity : 1.f;
    out.filter = filter;
    out.filter_param = param;
    for (int p = 0; p < 2; ++p) {
        const int sub = p ? source.format.sub_y : 0;
        out.src[p] = source.device[p];
        out.src_pitch[p] = source.pitch;
        if (alpha) { out.alpha_src[p] = source.device[2 + p]; out.alpha_pitch[p] = source.pitch; }
        out.sx[p] = crop.x >> p; out.sy[p] = crop.y >> sub; out.sw[p] = crop.w >> p; out.sh[p] = crop.h >> sub;
        out.dx[p] = dst.x >> p; out.dy[p] = dst.y >> sub; out.dw[p] = dst.w >> p; out.dh[p] = dst.h >> sub;
    }
    return out;
}

// Packed 8-bit RGBA (r, g, b, a in that byte order), linear memory.
struct Rgba {
    int width, height, pitch;
    bool premultiplied;
    std::vector<unsigned char> host;
    CUdeviceptr device = 0;
    /// fill(x, y, rgba) writes straight colour and alpha; premultiplied storage is derived from it.
    template <class Fill> Rgba(int w, int h, bool premul, const Fill &fill)
        : width(w), height(h), pitch(w * 4 + 64), premultiplied(premul), host(size_t(pitch) * h, 0xee) {
        for (int y = 0; y < h; ++y)
            for (int x = 0; x < w; ++x) {
                unsigned char *px = &host[size_t(y) * pitch + x * 4];
                fill(x, y, px);
                if (premul) for (int c = 0; c < 3; ++c) px[c] = static_cast<unsigned char>((px[c] * px[3] + 127) / 255);
            }
        check(cuMemAlloc(&device, host.size()), "allocate rgba");
        check(cuMemcpyHtoD(device, host.data(), host.size()), "upload rgba");
    }
    ~Rgba() { if (device) cuMemFree(device); }
    Rgba(const Rgba &) = delete;
    Rgba &operator=(const Rgba &) = delete;
};

// A packed layer, as CudaRectDraw::fillTableEntry builds it on a semiplanar canvas: any position.
static AvpRectLayer rgbaEntry(const Rgba &source, Box crop, Box dst, const Format &canvas, bool blend, float opacity = 1.f,
                              int filter = AVP_RECT_FILTER_BILINEAR) {
    AvpRectLayer out{};
    out.kind = blend ? AVP_RECT_KIND_RGBA : AVP_RECT_KIND_RGB;
    out.src[0] = source.device;
    out.src_pitch[0] = source.pitch;
    out.step = 4; out.r_off = 0; out.g_off = 1; out.b_off = 2; out.a_off = 3;
    out.premultiplied = source.premultiplied;
    out.mul = blend ? opacity : 1.f;
    out.filter = filter;
    out.sx[0] = crop.x; out.sy[0] = crop.y; out.sw[0] = crop.w; out.sh[0] = crop.h;
    out.dx[0] = dst.x; out.dy[0] = dst.y; out.dw[0] = dst.w; out.dh[0] = dst.h;
    const int bh = 1 << canvas.sub_y;
    out.dx[1] = dst.x >> 1; out.dy[1] = dst.y >> canvas.sub_y;
    out.dw[1] = (dst.x + dst.w + 1) / 2 - out.dx[1]; out.dh[1] = (dst.y + dst.h + bh - 1) / bh - out.dy[1];
    return out;
}

// Turns `layer` (a surfaceEntry or rgbaEntry) into the transformed layer CudaRectDraw builds from
// `t`, a compositor_affine.hpp LayerTransform; a template so that only tests that transform need
// that header. `canvas` and `source_sub_y` give the planes' subsampling.
template <class Transform>
static void makeAffine(AvpRectLayer &layer, const Transform &t, const Format &canvas, int source_sub_y) {
    const bool packed = layer.kind >= AVP_RECT_KIND_RGB;
    layer.affine = 1;
    for (int p = 0; p < (packed ? 1 : 2); ++p) {
        const auto plane = affinePlane(t, p, p ? canvas.sub_y : 0, p, p ? source_sub_y : 0);
        if (!plane) throw std::runtime_error("a transformed test layer has no bounds");
        layer.sx[p] = plane->taps.x; layer.sy[p] = plane->taps.y; layer.sw[p] = plane->taps.w; layer.sh[p] = plane->taps.h;
        layer.dx[p] = plane->bounds.x; layer.dy[p] = plane->bounds.y; layer.dw[p] = plane->bounds.w; layer.dh[p] = plane->bounds.h;
        std::copy(plane->m, plane->m + 6, layer.m[p]);
        std::copy(plane->edge, plane->edge + 4, layer.edge[p]);
        std::copy(plane->aa, plane->aa + 2, layer.aa[p]);
        std::copy(plane->footprint, plane->footprint + 2, layer.footprint[p]);
    }
    if (!packed) return;
    const int bh = 1 << canvas.sub_y;
    layer.dx[1] = layer.dx[0] >> 1; layer.dy[1] = layer.dy[0] >> canvas.sub_y;
    layer.dw[1] = (layer.dx[0] + layer.dw[0] + 1) / 2 - layer.dx[1];
    layer.dh[1] = (layer.dy[0] + layer.dh[0] + bh - 1) / bh - layer.dy[1];
}

// `layer`, authored on a canvas, as the same layer of a canvas whose origin is at (ox, oy) of the
// first (both even): destinations move by the offset and a transformed layer's map still gets the
// positions it was computed for (AvpRectLayer::origin), so the two draw the same samples.
static AvpRectLayer movedBy(AvpRectLayer layer, int ox, int oy, int sub_y) {
    return avp::mixer::viewportLayer(layer, RectViewport{-ox, -oy, 0, 0}, 1, sub_y);
}
