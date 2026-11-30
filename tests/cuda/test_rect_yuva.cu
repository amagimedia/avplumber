// NVIDIA integration test of the alpha layer kind (AVP_RECT_KIND_YUVA, yuva_frame.hpp) and of the
// launches a flattened scene is composed and keyed with:
//   - an alpha layer over a background equals a CPU reference of out = k + o (P - k) + (1 - o a)
//     (below - k), P and a taken with the same taps: bilinear on the two entries made for it
//     (composite_planes_yuva, _yuva_rgb), every filter and a rotation on composite_planes_flatten
//     drawing an ordinary canvas, at opacity 1 and below; a sample of alpha 0 leaves the
//     background bit for bit;
//   - composite_planes_yuva_filter draws an alpha layer under every filter, and a 1:1 alpha layer
//     over a picture under every filter, bit for bit as the flatten pair;
//   - an alpha layer whose alpha is full everywhere draws as the same planes drawn as YUV;
//   - a flatten composed per viewport, after clearing what the buffer held before, equals one
//     launch over the whole canvas, transformed layers included;
//   - a key cut into its content rectangles (avp.alpha.rects) equals the key drawn whole.
// The host's guard for alpha layers a canvas cannot draw (CudaRectDraw::alphaLayerProblem) needs
// frames, not tables, and a canvas of another format than the mixer's: a show, not this test.
// Formats NV12, NV16, P010, P210.
//   nvcc -std=c++17 -O2 -gencode arch=compute_89,code=compute_89 -I/usr/local/include \
//        tests/cuda/test_rect_yuva.cu -lcuda -o /tmp/test_rect_yuva
#include <cuda.h>
#include <algorithm>
#include <cmath>
#include <cstdio>
#include <iostream>
#include <random>
#include <string>
#include <vector>
#include "../../src/nodes/hwaccel/cuda_rect_scale.cu"
#include "../../src/nodes/hwaccel/cuda_rect_sampler.h"
#include "../../src/mixer/primitives/compositor_affine.hpp"
#include "rect_test_harness.cuh"

using avp::mixer::LayerTransform;

static constexpr int kW = 384, kH = 216;   // the canvas
static constexpr int kSW = 240, kSH = 144;   // the alpha layer

struct SurfaceView {   // one plane of a layer's source rect, lanes as the plane has them
    const Surface &surface;
    int plane, sx, sy, sw, sh;
    double tap(int x, int y, int c) const {
        return surface.code(plane, sx + std::max(0, std::min(x, sw - 1)), sy + std::max(0, std::min(y, sh - 1)), c);
    }
};

// A premultiplied picture: noise colour under an alpha with transparent, opaque and soft regions.
static void premultipliedNoise(Surface &s, std::mt19937 &rng, bool opaque = false) {
    const int max = s.maxCode(), bh = 1 << s.format.sub_y;
    std::vector<int> a(size_t(s.width) * s.height);
    for (int y = 0; y < s.height; ++y)
        for (int x = 0; x < s.width; ++x) {
            const int zone = (x / 24 + y / 24) % 4;
            a[size_t(y) * s.width + x] = opaque || zone == 1 ? max : zone == 0 ? 0 : int(rng() % (max + 1));
        }
    s.fill([&](int p, int x, int y, int) {
        if (p == 2) return a[size_t(y) * s.width + x];
        int sum = 0;
        if (p == 0) sum = a[size_t(y) * s.width + x] * 2 * bh;
        else for (int j = 0; j < bh; ++j) for (int i = 0; i < 2; ++i) sum += a[size_t(y * bh + j) * s.width + x * 2 + i];
        const int coverage = (sum + bh) / (2 * bh);   // A, or the block's mean for the chroma planes
        if (p == 3) return coverage;
        const int k = s.black(p), v = int(rng() % (max + 1));
        return int(std::lround(k + double(coverage) / max * (v - k)));
    });
}

struct Tally { size_t samples = 0, untouched = 0, drawn = 0; double worst = 0, sum = 0; };

// `out` holds the alpha layer `L` of `source` drawn over `below`. Float against double, and a blend
// after the filter: a result this close to a rounding tie may land on either code.
static constexpr double kSlack = 0.03;
static void compareLayer(const Surface &out, const Surface &below, const AvpRectLayer &L, const Surface &source,
                         bool filter_entry, const std::string &what, Tally &tally) {
    const double max = out.maxCode();
    for (int p = 0; p < 2; ++p) {
        const SurfaceView colour{source, p, L.sx[p], L.sy[p], L.sw[p], L.sh[p]}, alpha{source, 2 + p, L.sx[p], L.sy[p], L.sw[p], L.sh[p]};
        const double k = out.black(p);
        for (int Y = 0; Y < out.rows(p); ++Y)
            for (int X = 0; X < out.groups(p); ++X) {
                bool drawn = X >= L.dx[p] && Y >= L.dy[p] && X < L.dx[p] + L.dw[p] && Y < L.dy[p] + L.dh[p];
                float fx = 0, fy = 0, xs = 1, ys = 1;
                double weight = L.mul;
                if (drawn && L.affine) {
                    const float *m = L.m[p], *e = L.edge[p];
                    const float x = X + 0.5f, y = Y + 0.5f;
                    const float u = std::fmaf(m[0], x, std::fmaf(m[1], y, m[2])), v = std::fmaf(m[3], x, std::fmaf(m[4], y, m[5]));
                    const auto ramp = [](float d) { return std::fmin(std::fmax(d, 0.f), 1.f); };
                    const float cover = ramp(std::fmaf(std::fmin(u - e[0], e[2] - u), L.aa[p][0], 0.5f)) *
                                        ramp(std::fmaf(std::fmin(v - e[1], e[3] - v), L.aa[p][1], 0.5f));
                    drawn = cover > 0.f;
                    weight = double(cover * L.mul);
                    fx = u - 0.5f - L.sx[p]; fy = v - 0.5f - L.sy[p];
                    xs = L.footprint[p][0]; ys = L.footprint[p][1];
                } else if (drawn) {
                    fx = sourceCoord(X - L.dx[p], L.sw[p], L.dw[p]); fy = sourceCoord(Y - L.dy[p], L.sh[p], L.dh[p]);
                    xs = float(L.sw[p]) / L.dw[p]; ys = float(L.sh[p]) / L.dh[p];
                }
                double a = drawn ? filterSample(alpha, L.filter, L.filter_param, fx, fy, xs, ys, 0) / max : 0;
                a = std::min(std::max(a, 0.), 1.);
                for (int c = 0; c < out.lanes(p); ++c) {
                    const int got = out.code(p, X, Y, c), under = below.code(p, X, Y, c);
                    ++tally.samples;
                    if (!drawn || !(weight * a > 0)) {
                        ++tally.untouched;
                        if (got != under) throw std::runtime_error(what + ": a sample the layer does not cover changed");
                        continue;
                    }
                    double v = filterSample(colour, L.filter, L.filter_param, fx, fy, xs, ys, c);
                    if (filter_entry) v = std::min(std::max(v, 0.), max);
                    const double want = std::min(std::max(weight * v + (1 - weight) * k + (1 - weight * a) * (under - k), 0.), max);
                    const double off = std::fabs(got - want);
                    tally.worst = std::max(tally.worst, off);
                    tally.sum += off;
                    ++tally.drawn;
                    if (off > 0.5 + kSlack) {
                        char text[160];
                        std::snprintf(text, sizeof text, ": plane %d (%d,%d) lane %d is %d, the reference %.4f", p, X, Y, c, got, want);
                        throw std::runtime_error(what + text);
                    }
                }
            }
    }
}

struct FilterCase { const char *name; int code; float param; };
static const FilterCase kFilters[] = {
    {"bilinear", AVP_RECT_FILTER_BILINEAR, 0.f},       {"bicubic a0", AVP_RECT_FILTER_BICUBIC_A0, 0.f},
    {"bicubic", AVP_RECT_FILTER_BICUBIC, -0.5f},       {"multisample4", AVP_RECT_FILTER_MULTISAMPLE4, 0.f},
    {"multisample8", AVP_RECT_FILTER_MULTISAMPLE8, 0.f}, {"area", AVP_RECT_FILTER_AREA, 0.f}};
struct Placement { const char *name; Box crop, dst; };
static const Placement kPlacements[] = {
    {"1:1", {0, 0, kSW, kSH}, {40, 20, kSW, kSH}},
    {"1.5:1 down", {0, 0, kSW, kSH}, {100, 60, 160, 96}},
    {"3:1 down, cropped", {24, 12, 192, 120}, {200, 10, 64, 40}},
    {"1.25:1 up", {40, 24, 160, 96}, {150, 80, 200, 120}}};

static AvpRectLayer rotatedEntry(const Surface &source, const Format &format, float opacity, int filter, float param) {
    AvpRectLayer layer = surfaceEntry(source, {0, 0, kSW, kSH}, {70, 40, 180, 108}, true, opacity, filter, param);
    LayerTransform t;
    t.crop = t.edges = {0, 0, double(kSW), double(kSH)};
    t.box = {70, 40, 180, 108};
    t.rotation_deg = 15;
    t.pivot_x = 120; t.pivot_y = 70;
    t.clip = {0, 0, kW, kH};
    makeAffine(layer, t, format, format.sub_y);
    return layer;
}

static void matches_the_reference(const Format &format, std::mt19937 &rng) {
    Surface below(format, kW, kH, false), source(format, kSW, kSH, true);
    below.noise(rng);
    premultipliedNoise(source, rng);
    const AvpRectLayer base = surfaceEntry(below, {0, 0, kW, kH}, {0, 0, kW, kH}, false);
    Tally tally;
    const auto draw = [&](Kernel kernel, const AvpRectLayer &layer, bool filter_entry, const std::string &what) {
        Surface out(format, kW, kH, false);
        compose(kernel, out, {base, layer});
        out.download();
        compareLayer(out, below, layer, source, filter_entry, std::string(format.name) + " " + what, tally);
    };
    for (float opacity : {1.f, 0.4f}) {
        const std::string faded = opacity < 1.f ? " at 40 %" : "";
        for (const Placement &place : kPlacements) {
            // Bilinear is what every entry draws, the lean one first of all.
            const AvpRectLayer plain = surfaceEntry(source, place.crop, place.dst, true, opacity);
            draw(composite_planes_yuva, plain, false, std::string("lean entry, ") + place.name + faded);
            draw(composite_planes_yuva_rgb, plain, false, std::string("entry beside packed layers, ") + place.name + faded);
            for (const FilterCase &filter : kFilters) {
                if (filter.code == AVP_RECT_FILTER_BILINEAR) continue;
                draw(composite_planes_flatten, surfaceEntry(source, place.crop, place.dst, true, opacity, filter.code, filter.param),
                     true, std::string(filter.name) + ", " + place.name + faded);
            }
        }
        for (const FilterCase &filter : kFilters) {
            if (filter.code == AVP_RECT_FILTER_AREA) continue;   // a transformed layer's area is its multisample
            draw(composite_planes_flatten, rotatedEntry(source, format, opacity, filter.code, filter.param), true,
                 std::string("rotated, ") + filter.name + faded);
        }
    }
    if (tally.untouched * 20 < tally.samples) throw std::runtime_error("the alpha layer leaves too few samples untouched to test them");
    std::printf("PASS %-4s alpha layer vs reference: %zu samples, worst %.3f off, mean %.3f over the %zu drawn, %zu untouched and exact\n",
                format.name, tally.samples, tally.worst, tally.sum / tally.drawn, tally.drawn, tally.untouched);
}

// composite_planes_yuva_filter draws the tables the host gives it (cuda_rect_entries.h) as the
// flatten pair draws them, bit for bit: an alpha layer under each filter, and an alpha layer at 1:1
// over a picture scaled under each filter (a key over a PiP or a multiview cell).
static void filter_entry_is_flatten(const Format &format, std::mt19937 &rng) {
    Surface below(format, kW, kH, false), picture(format, kSW, kSH, false), source(format, kSW, kSH, true);
    below.noise(rng);
    picture.noise(rng);
    premultipliedNoise(source, rng);
    const AvpRectLayer base = surfaceEntry(below, {0, 0, kW, kH}, {0, 0, kW, kH}, false);
    const AvpRectLayer key = surfaceEntry(source, {0, 0, kSW, kSH}, {40, 20, kSW, kSH}, true);
    size_t tables = 0;
    const auto same = [&](const std::vector<AvpRectLayer> &layers, const std::string &what) {
        Surface flatten(format, kW, kH, false), filter(format, kW, kH, false);
        compose(composite_planes_flatten, flatten, layers);
        compose(composite_planes_yuva_filter, filter, layers);
        flatten.download();
        filter.download();
        if (!flatten.sameAs(filter))
            throw std::runtime_error(std::string(format.name) + " " + what + ": composite_planes_yuva_filter differs from the flatten pair");
        ++tables;
    };
    for (const Placement &place : kPlacements)
        for (const FilterCase &filter : kFilters) {
            const std::string where = std::string(filter.name) + ", " + place.name;
            for (float opacity : {1.f, 0.4f})
                same({base, surfaceEntry(source, place.crop, place.dst, true, opacity, filter.code, filter.param)},
                     "alpha layer, " + where + (opacity < 1.f ? " at 40 %" : ""));
            same({base, surfaceEntry(picture, place.crop, place.dst, false, 1.f, filter.code, filter.param), key},
                 "1:1 alpha layer over a picture, " + where);
        }
    std::printf("PASS %-4s composite_planes_yuva_filter draws as the flatten pair: %zu tables bit for bit\n", format.name, tables);
}

static void opaque_alpha_is_yuv(const Format &format, std::mt19937 &rng) {
    Surface below(format, kW, kH, false), source(format, kSW, kSH, true);
    below.noise(rng);
    premultipliedNoise(source, rng, true);
    const AvpRectLayer base = surfaceEntry(below, {0, 0, kW, kH}, {0, 0, kW, kH}, false);
    size_t cubic_samples = 0, cubic_off = 0;
    const auto same = [&](Kernel kernel, AvpRectLayer layer, const std::string &what, bool cubic) {
        Surface blended(format, kW, kH, false), opaque(format, kW, kH, false);
        compose(kernel, blended, {base, layer});
        layer.kind = AVP_RECT_KIND_YUV;
        compose(kernel, opaque, {base, layer});
        blended.download();
        opaque.download();
        if (blended.sameAs(opaque)) return;
        if (!cubic) throw std::runtime_error(std::string(format.name) + " " + what + ": full alpha does not draw as YUV");
        // A cubic's weights sum to 1 only up to float rounding, so alpha comes out a hair under 1
        // on some samples and may turn a rounding tie; never more than one code.
        for (int p = 0; p < 2; ++p)
            for (int y = 0; y < opaque.rows(p); ++y)
                for (int x = 0; x < opaque.groups(p); ++x)
                    for (int c = 0; c < opaque.lanes(p); ++c) {
                        const int d = std::abs(blended.code(p, x, y, c) - opaque.code(p, x, y, c));
                        ++cubic_samples;
                        cubic_off += d != 0;
                        if (d > 1) throw std::runtime_error(std::string(format.name) + " " + what + ": full alpha is over a code from YUV");
                    }
    };
    for (const Placement &place : kPlacements) {
        same(composite_planes_yuva, surfaceEntry(source, place.crop, place.dst, true), std::string("lean, ") + place.name, false);
        for (const FilterCase &filter : kFilters)
            same(composite_planes_flatten, surfaceEntry(source, place.crop, place.dst, true, 1.f, filter.code, filter.param),
                 std::string(filter.name) + ", " + place.name,
                 filter.code == AVP_RECT_FILTER_BICUBIC || filter.code == AVP_RECT_FILTER_BICUBIC_A0);
    }
    if (cubic_off * 1000 > cubic_samples) throw std::runtime_error(std::string(format.name) + ": full alpha under a cubic differs from YUV on over 0.1 % of the samples");
    std::printf("PASS %-4s full alpha draws as YUV (cubics: %zu of %zu samples one code off)\n", format.name, cubic_off, cubic_samples);
}

// The rectangles CudaRectDraw::drawFlatten launches for a table.
static std::vector<RectViewport> viewsOf(const std::vector<AvpRectLayer> &layers, int w, int h) {
    std::vector<RectViewport> views;
    for (const AvpRectLayer &l : layers) {
        const RectViewport v = avp::mixer::alignViewport(l.dx[0], l.dy[0], l.dw[0], l.dh[0], w, h);
        if (!v.empty()) views.push_back(v);
    }
    avp::mixer::mergeViewports(views);
    return views;
}

static void viewports_and_content_rects(const Format &format, std::mt19937 &rng) {
    Surface program(format, kW, kH, false), member(format, kSW, kSH, true), box(format, 96, 64, false);
    program.noise(rng);
    box.noise(rng);
    premultipliedNoise(member, rng);
    const Rgba graphic(120, 60, true, [&](int x, int, unsigned char *px) {
        for (int c = 0; c < 3; ++c) px[c] = static_cast<unsigned char>(rng());
        px[3] = static_cast<unsigned char>(std::min(255, x * 4));
    });
    // Two layouts of the same scene: the second moves and drops layers, so a reused buffer holds
    // rectangles the new layout does not draw.
    const auto layout = [&](bool second) {
        std::vector<AvpRectLayer> layers;
        layers.push_back(surfaceEntry(box, {0, 0, 96, 64}, {second ? 20 : 8, 8, 96, 64}, false));
        layers.push_back(rgbaEntry(graphic, {0, 0, 120, 60}, {second ? 201 : 251, 131, 80, 40}, format, true, 0.8f, AVP_RECT_FILTER_AREA));
        if (!second) layers.push_back(surfaceEntry(member, {0, 0, 96, 48}, {16, 150, 96, 48}, true));
        AvpRectLayer rotated = surfaceEntry(member, {0, 0, kSW, kSH}, {250, 10, 100, 60}, true);
        LayerTransform t;
        t.crop = t.edges = {0, 0, double(kSW), double(kSH)};
        t.box = {250, 10, 100, 60};
        t.rotation_deg = second ? -20 : 15;
        t.pivot_x = 300; t.pivot_y = 40;
        t.clip = {0, 0, kW, kH};
        makeAffine(rotated, t, format, format.sub_y);
        layers.push_back(rotated);
        return layers;
    };
    Surface reused(format, kW, kH, true);   // starts as garbage, like a new buffer
    std::vector<RectViewport> previous{{0, 0, kW, kH}}, views;
    for (bool second : {false, true}) {
        const auto layers = layout(second);
        Surface whole(format, kW, kH, true);
        compose(composite_planes_flatten, whole, layers);
        whole.download();
        views = viewsOf(layers, kW, kH);
        long long covered = 0;
        for (const RectViewport &v : views) covered += (long long)v.w * v.h;
        if (views.size() < 2 || covered * 2 > (long long)kW * kH) throw std::runtime_error("the layout does not test viewports");
        for (const RectViewport &old : previous) {
            const bool redrawn = std::any_of(views.begin(), views.end(), [&](const RectViewport &v) {
                return v.x <= old.x && v.y <= old.y && v.x + v.w >= old.x + old.w && v.y + v.h >= old.y + old.h;
            });
            if (!redrawn) compose(composite_planes_flatten, reused, {}, 2, &old);   // no layers: black, alpha 0
        }
        for (const RectViewport &v : views) compose(composite_planes_flatten, reused, layers, 2, &v);
        reused.download();
        if (!reused.sameAs(whole))
            throw std::runtime_error(std::string(format.name) + ": a flatten composed per viewport differs from one launch (layout " +
                                     (second ? "2" : "1") + ")");
        previous = views;
    }
    // The flattened frame as a key: whole, cut into its rectangles, and cut and launched per
    // viewport over a copy of the program (CudaRectDraw::drawOver).
    const int ox = 0, oy = 0;
    const AvpRectLayer base = surfaceEntry(program, {0, 0, kW, kH}, {0, 0, kW, kH}, false);
    Surface keyed(format, kW, kH, false), cut(format, kW, kH, false), over(format, kW, kH, false);
    compose(composite_planes_yuva, keyed, {base, surfaceEntry(reused, {0, 0, kW, kH}, {ox, oy, kW, kH}, true)});
    std::vector<AvpRectLayer> parts{base};
    for (const RectViewport &v : views) parts.push_back(surfaceEntry(reused, {v.x, v.y, v.w, v.h}, {ox + v.x, oy + v.y, v.w, v.h}, true));
    compose(composite_planes_yuva, cut, parts);
    compose(composite_planes_yuva, over, {base});
    for (const RectViewport &v : views) compose(composite_planes_yuva, over, parts, 2, &v);
    keyed.download();
    cut.download();
    over.download();
    if (!cut.sameAs(keyed)) throw std::runtime_error(std::string(format.name) + ": a key cut into its content rectangles differs from the whole key");
    if (!over.sameAs(keyed)) throw std::runtime_error(std::string(format.name) + ": a key launched per viewport differs from the whole key");
    std::printf("PASS %-4s viewport flatten with stale clearing, and a key cut into %zu rectangles, equal the whole launches\n",
                format.name, views.size());
}

int main() {
    CUcontext context = nullptr;
    try {
        check(cuInit(0), "initialize CUDA");
        check(cuDevicePrimaryCtxRetain(&context, 0), "retain primary context");
        check(cuCtxSetCurrent(context), "set context");
        std::mt19937 rng(20261127);
        for (const Format *format : {&NV12, &NV16, &P010, &P210}) {
            matches_the_reference(*format, rng);
            filter_entry_is_flatten(*format, rng);
            opaque_alpha_is_yuv(*format, rng);
            viewports_and_content_rects(*format, rng);
        }
        std::cout << "PASS test_rect_yuva\n";
        return 0;
    } catch (const std::exception &e) {
        std::cerr << "FAIL: " << e.what() << "\n";
        return 1;
    }
}
