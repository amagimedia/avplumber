// NVIDIA end-to-end accuracy of an alpha source keyed on each canvas format: a picture with alpha
// is converted on the GPU into what canvas.alpha_layer stores (alpha_convert.cu: alpha_to_yuva for
// "yuva", the canvas's own planes with A and Ac; alpha_to_bgra for "bgra", 8-bit premultiplied) and
// keyed 1:1 over a background by the entry the host takes for that table (composite_planes_yuva,
// composite_planes), then compared with the float64 blend of the source picture itself, not of the
// stored layer:
//   luma         a Y'(fg) + (1 - a) Y'(bg)
//   chroma site  k + (1/n) sum a_i (C'_i - k) + (1 - (1/n) sum a_i) (C'(bg) - k), over the n luma
//                positions of the chroma block (2x2 on 4:2:0, 2x1 on 4:2:2): the alpha layer's
//                definition (yuva_frame.hpp), which the packed path's chroma average follows too.
// Sources: 8-bit straight RGBA (PNG, QuickTime Animation, NDI) and 12-bit Y'CbCrA 4:4:4 (ProRes
// 4444), both of SDR BT.709 colour; the picture has opaque, clear, ramped and random alpha.
// Canvases NV12, NV16, P010, P210, SDR. Gate, with yuva storage on every canvas and with bgra
// storage on 8-bit canvases: every sample within one code of the reference's nearest code
// (|out - round(R)| <= 1), within the analytic bound of the unrounded reference (|out - R| <= 1.45
// luma, 1.25 chroma), and bit-exact background where alpha is 0. The bound: a layer stored at
// canvas depth is rounded three times, its colour (0.5 code), its alpha (0.5 / max, times the
// background's distance from black: up to 0.43 luma, 0.22 chroma) and the canvas (0.5), so some
// samples land over 1 from R whatever the arithmetic while the layer is stored at canvas depth. bgra on a 10-bit
// canvas is reported, not gated: its premultiplied 8-bit colour is a step of about 3.4 ten-bit codes.
//   nvcc -std=c++17 -O2 -gencode arch=compute_89,code=compute_89 -I<ffmpeg prefix>/include \
//        tests/cuda/test_alpha_key_accuracy.cu -L<ffmpeg prefix>/lib -lavutil -lcuda -o test_alpha_key_accuracy
#define AVP_ALPHA_HOST 1
#include <cuda.h>
#include <algorithm>
#include <cmath>
#include <cstdio>
#include <iostream>
#include <random>
#include <string>
#include <vector>
#include "../../src/nodes/hwaccel/alpha_convert.cu"
#include "../../src/nodes/hwaccel/raw_frame_index.hpp"
#include "../../src/nodes/hwaccel/cuda_rect_scale.cu"
#include "../../src/nodes/hwaccel/cuda_rect_sampler.h"
#include "rect_test_harness.cuh"

extern "C" {
#include <libavutil/imgutils.h>
}

using avp::mixer::alphaGrid;
using avp::mixer::alphaIdentity;
using avp::mixer::alphaReader;
using avp::mixer::alphaTarget;
using avp::mixer::kAlphaBlockX;
using avp::mixer::kAlphaBlockY;

static constexpr int kW = 512, kH = 288;     // the canvas
static constexpr int kGW = 384, kGH = 216;   // the graphic, keyed 1:1 at kAt
static constexpr int kAtX = 64, kAtY = 40;   // even: on every canvas's chroma grid

static void check(cudaError_t result) {
    if (result != cudaSuccess) throw std::runtime_error(cudaGetErrorString(result));
}

// The source picture in double: straight R'G'B' in [0, 1] and alpha, as both source formats store it.
struct Source {
    std::vector<double> r, g, b, a;
    Source(std::mt19937 &rng) : r(size_t(kGW) * kGH), g(r.size()), b(r.size()), a(r.size()) {
        std::uniform_real_distribution<double> unit(0, 1);
        for (int y = 0; y < kGH; ++y)
            for (int x = 0; x < kGW; ++x) {
                const size_t i = size_t(y) * kGW + x;
                r[i] = unit(rng), g[i] = unit(rng), b[i] = unit(rng);
                // Bands of 24 rows: clear, opaque, a horizontal ramp, a vertical ramp in steps of
                // one row, random alpha; a soft edge of 12 pixels round the whole graphic.
                const int band = (y / 24) % 5;
                double alpha = band == 0 ? 0 : band == 1 ? 1 : band == 2 ? x / double(kGW - 1) : band == 3 ? (y % 24) / 23.0 : unit(rng);
                const int edge = std::min(std::min(x, kGW - 1 - x), std::min(y, kGH - 1 - y));
                a[i] = std::min(alpha, edge / 12.0);
            }
    }
};

// The picture staged as host_to_cuda stages it (RawPictureLayout): `format` rgba (8-bit straight)
// or yuva444p12le (limited-range BT.709). The stored codes are the source as it is read back:
// `stored` gets the picture's own R'G'B' (rgba) or Y'CbCr (yuva) in [0, 1] scale, and its alpha.
struct Staged {
    RawPictureLayout layout;
    std::vector<uint8_t> bytes;
    uint8_t *device = nullptr;
    Staged(AVPixelFormat format, const Source &s, std::vector<std::array<double, 4>> &stored) : layout(format, kGW, kGH),
                                                                                                bytes(size_t(layout.frame_size)) {
        const AVPixFmtDescriptor *d = av_pix_fmt_desc_get(format);
        uint8_t *data[4];
        int linesize[4];
        for (int p = 0; p < 4; ++p) data[p] = bytes.data() + layout.plane_offset[p], linesize[p] = layout.row_bytes[p];
        const bool rgb = d->flags & AV_PIX_FMT_FLAG_RGB;
        const int depth = d->comp[0].depth, max = (1 << depth) - 1;
        const double unit = double(1 << (depth - 8));
        stored.assign(s.r.size(), {});
        std::vector<uint16_t> row[4];
        for (auto &v : row) v.resize(kGW);
        for (int y = 0; y < kGH; ++y) {
            for (int x = 0; x < kGW; ++x) {
                const size_t i = size_t(y) * kGW + x;
                double c[3];
                if (rgb) {
                    c[0] = s.r[i], c[1] = s.g[i], c[2] = s.b[i];
                } else {   // BT.709 limited range, as a ProRes 4444 encoder writes it
                    const double yl = 0.2126 * s.r[i] + 0.7152 * s.g[i] + 0.0722 * s.b[i];
                    c[0] = (16 + 219 * yl) * unit / max, c[1] = (128 + 224 * (s.b[i] - yl) / 1.8556) * unit / max,
                    c[2] = (128 + 224 * (s.r[i] - yl) / 1.5748) * unit / max;
                }
                for (int k = 0; k < 3; ++k) {
                    row[k][x] = uint16_t(std::lround(c[k] * max));
                    stored[i][k] = row[k][x] / double(max);
                }
                row[3][x] = uint16_t(std::lround(s.a[i] * max));
                stored[i][3] = row[3][x] / double(max);
            }
            for (int k = 0; k < 4; ++k) av_write_image_line2(row[k].data(), data, linesize, d, 0, y, k, kGW, 2);
        }
        check(cudaMalloc(&device, bytes.size()));
        check(cudaMemcpy(device, bytes.data(), bytes.size(), cudaMemcpyHostToDevice));
    }
    ~Staged() { cudaFree(device); }
    Staged(const Staged &) = delete;
    Staged &operator=(const Staged &) = delete;
};

static AVPixelFormat avFormat(const Format &f) {
    return &f == &NV12 ? AV_PIX_FMT_NV12 : &f == &NV16 ? AV_PIX_FMT_NV16 : &f == &P010 ? AV_PIX_FMT_P010LE : AV_PIX_FMT_P210LE;
}

struct Tally { double worst = 0, sum = 0; long samples = 0, over = 0; };
static constexpr double kLumaBound = 1.45, kChromaBound = 1.25;   // |out - R|, the header's analytic bound

// The keyed canvas against the float64 blend of the source. `stored`: the picture's codes in
// [0, 1] (R'G'B' or Y'CbCr) and alpha. Returns luma and chroma tallies; `over` counts samples more
// than one code from the rounded reference; a sample of alpha 0 (a chroma site whose block is all
// 0) must be the background's exactly.
static void compare(const Surface &out, const Surface &bg, bool rgb_source, const std::vector<std::array<double, 4>> &stored,
                    Tally tally[2], const std::string &where) {
    const Format &f = out.format;
    const double s = double(1 << (f.depth - 8));
    // The picture's canvas codes (unrounded) per luma position.
    std::vector<std::array<double, 3>> fg(stored.size());
    for (size_t i = 0; i < stored.size(); ++i) {
        const auto &v = stored[i];
        if (rgb_source) {
            const double yl = 0.2126 * v[0] + 0.7152 * v[1] + 0.0722 * v[2];
            fg[i] = {(16 + 219 * yl) * s, (128 + 224 * (v[2] - yl) / 1.8556) * s, (128 + 224 * (v[0] - yl) / 1.5748) * s};
        } else {   // a 12-bit code c is c / 16 at 8-bit scale
            for (int k = 0; k < 3; ++k) fg[i][k] = v[k] * 4095.0 / 16.0 * s;
        }
    }
    const auto at = [&](int x, int y) { return size_t(y) * kGW + x; };
    const auto judge = [&](int plane, double got, double want, double below, bool clear, int x, int y) {
        Tally &t = tally[plane];
        if (clear) {
            if (got != below) throw std::runtime_error(where + ": plane " + std::to_string(plane) + " changed under alpha 0 at " +
                                                       std::to_string(x) + "," + std::to_string(y));
            return;
        }
        const double off = std::fabs(got - want);
        t.worst = std::max(t.worst, off), t.sum += off, ++t.samples;
        if (std::fabs(got - std::floor(want + 0.5)) > 1) ++t.over;
    };
    for (int y = 0; y < kGH; ++y)
        for (int x = 0; x < kGW; ++x) {
            const double a = stored[at(x, y)][3], below = bg.code(0, kAtX + x, kAtY + y);
            judge(0, out.code(0, kAtX + x, kAtY + y), a * fg[at(x, y)][0] + (1 - a) * below, below, a == 0, x, y);
        }
    const int rows = 1 << f.sub_y;
    const double k = 128 * s;
    for (int cy = 0; cy < kGH / rows; ++cy)
        for (int cx = 0; cx < kGW / 2; ++cx) {
            double sum_a = 0, sum[2] = {};
            for (int j = 0; j < rows; ++j)
                for (int i = 0; i < 2; ++i) {
                    const size_t n = at(cx * 2 + i, cy * rows + j);
                    sum_a += stored[n][3];
                    for (int c = 0; c < 2; ++c) sum[c] += stored[n][3] * (fg[n][1 + c] - k);
                }
            const double n = 2.0 * rows, ac = sum_a / n;
            for (int c = 0; c < 2; ++c) {
                const int X = (kAtX >> 1) + cx, Y = (kAtY >> f.sub_y) + cy;
                const double below = bg.code(1, X, Y, c);
                judge(1, out.code(1, X, Y, c), k + sum[c] / n + (1 - ac) * (below - k), below, sum_a == 0, cx, cy);
            }
        }
}

// One source keyed on one canvas through one storage; prints and returns whether it met the gate.
static bool keyed(const Format &f, AVPixelFormat source_format, bool yuva, const Source &source, std::mt19937 &rng) {
    std::vector<std::array<double, 4>> stored;
    Staged staged(source_format, source, stored);
    const AVPixelFormat storage = yuva ? avFormat(f) : AV_PIX_FMT_BGRA;
    AvpAlphaReader reader = alphaReader(source_format, kGW, kGH, AVCOL_SPC_BT709, AVCOL_RANGE_MPEG, false);
    for (int p = 0; p < 4; ++p) {
        reader.plane[p] = reinterpret_cast<unsigned long long>(staged.device + staged.layout.plane_offset[p]);
        reader.pitch[p] = staged.layout.row_bytes[p];
    }
    AvpAlphaTarget target = alphaTarget(storage, 2, 203.f, 1000.f, false);
    Surface bg(f, kW, kH, false), out(f, kW, kH, false), layer(f, kGW, kGH, true);
    // Legal-range noise under the key.
    bg.fill([&](int p, int, int, int) { return (p ? 16 : 16) * (1 << (f.depth - 8)) + int(rng() % ((p ? 224 : 219) * (1 << (f.depth - 8)) + 1)); });
    Rgba bgra(kGW, kGH, true, [](int, int, unsigned char *px) { px[0] = px[1] = px[2] = px[3] = 0; });
    unsigned gx, gy;
    if (yuva) {
        alphaIdentity(reader, target);
        for (int p = 0; p < 4; ++p) target.plane[p] = layer.device[p], target.pitch[p] = layer.pitch;
        alphaGrid(kGW, kGH, target.log2_ch, gx, gy);
        alphaToYuva(dim3(gx, gy), dim3(kAlphaBlockX, kAlphaBlockY), reader, target);
    } else {
        target.plane[0] = bgra.device, target.pitch[0] = bgra.pitch;
        alphaGrid(kGW, kGH, 0, gx, gy);
        alpha_to_bgra<<<dim3(gx, gy), dim3(kAlphaBlockX, kAlphaBlockY)>>>(reader, target);
    }
    check(cudaGetLastError());
    const AvpRectLayer base = surfaceEntry(bg, {0, 0, kW, kH}, {0, 0, kW, kH}, false);
    if (yuva) {
        compose(composite_planes_yuva, out, {base, surfaceEntry(layer, {0, 0, kGW, kGH}, {kAtX, kAtY, kGW, kGH}, true)});
    } else {
        AvpRectLayer key = rgbaEntry(bgra, {0, 0, kGW, kGH}, {kAtX, kAtY, kGW, kGH}, f, true);
        key.r_off = 2, key.g_off = 1, key.b_off = 0, key.a_off = 3;   // alpha_to_bgra's byte order
        compose(composite_planes, out, {base, key});
    }
    out.download();
    const std::string where = std::string(av_get_pix_fmt_name(source_format)) + " as " + (yuva ? "yuva" : "bgra") + " on " + f.name;
    Tally tally[2];
    compare(out, bg, source_format == AV_PIX_FMT_RGBA, stored, tally, where);
    const bool gated = yuva || f.depth == 8,
               met = !tally[0].over && !tally[1].over && tally[0].worst <= kLumaBound && tally[1].worst <= kChromaBound;
    std::printf("  %-32s luma max %.3f mean %.3f, %ld over 1 code; chroma max %.3f mean %.3f, %ld over; %s\n", where.c_str(),
                tally[0].worst, tally[0].sum / tally[0].samples, tally[0].over, tally[1].worst, tally[1].sum / tally[1].samples,
                tally[1].over, !gated ? "reported" : met ? "ok" : "FAILED");
    return !gated || met;
}

int main() {
    CUcontext context = nullptr;
    try {
        check(cuInit(0), "initialize CUDA");
        check(cuDevicePrimaryCtxRetain(&context, 0), "retain primary context");
        check(cuCtxSetCurrent(context), "set context");
        std::mt19937 rng(20261128);
        const Source source(rng);
        bool ok = true;
        for (const Format *f : {&NV12, &NV16, &P010, &P210})
            for (AVPixelFormat src : {AV_PIX_FMT_RGBA, AV_PIX_FMT_YUVA444P12LE})
                for (bool yuva : {true, false}) ok = keyed(*f, src, yuva, source, rng) && ok;
        std::cout << (ok ? "PASS" : "FAIL") << " test_alpha_key_accuracy\n";
        return ok ? 0 : 1;
    } catch (const std::exception &e) {
        std::cerr << "FAIL: " << e.what() << "\n";
        return 1;
    }
}
