// NVIDIA integration test of the rect kernel's layer filters (bicubic, multisample 4 and 8, area) and
// of sources deeper than the canvas (P010 and P210 on NV12); packed RGB(A) layers under those
// filters too, from linear buffers, exact textures and the textures the texture unit filters (over
// the array and over the linear buffer), on composite_planes_rgb_filter and, transformed or not, on
// the affine entry, whose identity transform must draw them as the plain entry does; and those
// layers averaged in linear light (table `linear_light`) under multisample and area, on the entry
// that has that code.
// Every sample a filtered or demoted layer draws is compared with a CPU reference of the same
// formulas, for 2x enlarging, 3:1 and 1.5:1 shrinking, crops, rects partly off the canvas,
// NV12/P010/P210 and the depth promotions and demotions; linear buffers and CUarray planes must
// agree byte for byte. CUarray planes whose 8-sample or area taps the texture unit filters must
// stay within its bound of the exact taps, on noise and on a one-pixel checker of the code range's
// ends, and be the same through every entry that draws arrays. A 10-bit frame copied 1:1 onto NV12
// must be min(255, (v + 2) >> 2) of every code. The *_filter entries are also drawn against the existing entries for tables
// without a filter, and each filter is timed on 1920x1080 -> 640x360 and 1280x720 -> 1920x1080.
//   nvcc -std=c++17 -O2 tests/cuda/test_rect_filters.cu -lcuda -o /tmp/test_rect_filters
#include <cuda.h>
#include <algorithm>
#include <array>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <functional>
#include <iostream>
#include <random>
#include <stdexcept>
#include <string>
#include <vector>
#include "../../src/nodes/hwaccel/cuda_rect_scale.cu"
#include "../../src/nodes/hwaccel/cuda_rect_sampler.h"
#include "../../src/mixer/primitives/compositor_affine.hpp"

#include "rect_test_harness.cuh"

// The unrounded value `layer` gives lane `c` of canvas lane group (X, Y) of `plane`; false
// outside the layer's rect.
static bool reference(const AvpRectLayer &layer, const Frame &source, const Format &canvas, int plane, int X, int Y, int c,
                      double &value) {
    const int ox = X - layer.dx[plane], oy = Y - layer.dy[plane];
    if (ox < 0 || oy < 0 || ox >= layer.dw[plane] || oy >= layer.dh[plane]) return false;
    const PlaneView view{source, plane, layer.sx[plane], layer.sy[plane], layer.sw[plane], layer.sh[plane]};
    const float fx = sourceCoord(ox, view.sw, layer.dw[plane]), fy = sourceCoord(oy, view.sh, layer.dh[plane]);
    const float xs = float(view.sw) / layer.dw[plane], ys = float(view.sh) / layer.dh[plane];
    value = filterSample(view, layer.filter, layer.filter_param, fx, fy, xs, ys, c);
    if (layer.kind != AVP_RECT_KIND_YUV) value *= layer.mul;   // promoted or demoted codes
    value = std::min(std::max(value, 0.), double((256 << (canvas.depth - 8)) - 1));
    return true;
}

struct Tally {
    size_t samples = 0, off_tie = 0;   // off_tie: not the code the reference rounds to (within the slack)
    double worst = 0;                  // largest distance between a drawn code and the reference value
    size_t limited = 0;                // samples the cubic took beyond the code range
};

// A canvas holding one layer against the reference, sample by sample.
static void compare(const Canvas &out, const AvpRectLayer &layer, const Frame &source, const std::string &what, Tally &tally) {
    const int max_code = (256 << (out.format.depth - 8)) - 1;
    for (int p = 0; p < 2; ++p)
        for (int y = 0; y < (p ? out.uv_rows : out.height); ++y)
            for (int x = 0; x < (p ? out.width / 2 : out.width); ++x)
                for (int c = 0; c < (p ? 2 : 1); ++c) {
                    const int got = out.code(p, x, y, c);
                    double want;
                    if (!reference(layer, source, out.format, p, x, y, c, want)) {
                        if (got != out.clearCode(p))
                            throw std::runtime_error(what + ": drew outside the layer at plane " + std::to_string(p) + " " +
                                                     std::to_string(x) + "," + std::to_string(y));
                        continue;
                    }
                    ++tally.samples;
                    const double distance = std::abs(got - want);
                    tally.worst = std::max(tally.worst, distance);
                    if (distance > 0.5 + kTieSlack)
                        throw std::runtime_error(what + ": plane " + std::to_string(p) + " " + std::to_string(x) + "," +
                                                 std::to_string(y) + " lane " + std::to_string(c) + " is " + std::to_string(got) +
                                                 ", reference " + std::to_string(want));
                    if (got != int(want + 0.5)) ++tally.off_tie;
                    if (want == 0 || want == max_code) ++tally.limited;
                }
}

// A layer whose multisample or area taps the texture unit filtered (`hardware`: an opaque or
// premultiplied packed layer, from its array or its linear buffer, or a YUV layer's CUarray planes),
// against the reference and against the same layer drawn from exact texels (`exact`). The unit
// places each tap with 8 fractional bits, so its codes are near the exact ones, not equal.
struct HardwareTally {
    size_t samples = 0, differing = 0;
    double from_reference = 0, worst_reference = 0;   // sum and largest distance to the unrounded reference
    long from_exact = 0;                              // sum of code differences to the exact taps
    int worst_exact = 0;
    std::string worst_at;                             // the draw and sample of worst_exact
    size_t plane_samples[2] = {};                     // per plane: luma, chroma
    long plane_from_exact[2] = {};
    int plane_worst_exact[2] = {};
};
// `reference(p, x, y, c, want)`: the layer's unrounded value there, false where it draws nothing.
template <class Reference>
static void compareHardware(const Canvas &hardware, const Canvas &exact, const Reference &reference, const std::string &what,
                            HardwareTally &tally) {
    for (int p = 0; p < 2; ++p)
        for (int y = 0; y < (p ? exact.uv_rows : exact.height); ++y)
            for (int x = 0; x < (p ? exact.width / 2 : exact.width); ++x)
                for (int c = 0; c < (p ? 2 : 1); ++c) {
                    const int got = hardware.code(p, x, y, c), was = exact.code(p, x, y, c);
                    double want;
                    if (!reference(p, x, y, c, want)) {
                        if (got != exact.clearCode(p))
                            throw std::runtime_error(what + ": the filtering texture drew where the layer draws nothing");
                        continue;
                    }
                    ++tally.samples;
                    tally.from_reference += std::abs(got - want);
                    tally.worst_reference = std::max(tally.worst_reference, std::abs(got - want));
                    tally.from_exact += std::abs(got - was);
                    ++tally.plane_samples[p];
                    tally.plane_from_exact[p] += std::abs(got - was);
                    tally.plane_worst_exact[p] = std::max(tally.plane_worst_exact[p], std::abs(got - was));
                    if (std::abs(got - was) > tally.worst_exact) {
                        tally.worst_exact = std::abs(got - was);
                        tally.worst_at = what + ", plane " + std::to_string(p) + " " + std::to_string(x) + "," + std::to_string(y);
                    }
                    if (got != was) ++tally.differing;
                }
}

// The tally's distance from the exact taps per plane: a source of other subsampling than the
// canvas (4:2:0 on 4:2:2) shrinks its chroma rows by half the luma's.
static void printPlanes(const HardwareTally &h) {
    for (int p = 0; p < 2; ++p)
        if (h.plane_samples[p])
            std::printf("     %s: %.4f codes on average from the exact taps, %d at most\n", p ? "chroma" : "luma  ",
                        double(h.plane_from_exact[p]) / h.plane_samples[p], h.plane_worst_exact[p]);
}

// Prints the texture unit's tally for `what` and throws when its taps are further from the exact
// ones than hardwareTapsWithin allows (`linear_light`: for layers averaged in linear light).
static void reportHardware(const HardwareTally &h, const std::string &what, const Format &canvas_format,
                           bool linear_light = false) {
    if (!h.samples) return;
    const double mean_exact = double(h.from_exact) / h.samples;
    std::printf("PASS %s, texture unit's taps: %.2f%% of %zu samples differ from the exact taps, by %.4f codes on average "
                "and %d at most; from the reference %.4f on average, %.4f at most\n",
                what.c_str(), 100. * h.differing / h.samples, h.samples, mean_exact, h.worst_exact,
                h.from_reference / h.samples, h.worst_reference);
    printPlanes(h);
    if (!hardwareTapsWithin(mean_exact, h.worst_exact, canvas_format, linear_light))
        throw std::runtime_error(what + ": the texture unit's taps are further from the exact ones than its 8-bit tap weights "
                                 "explain (worst at " + h.worst_at + ")");
}

// The same tally for draws the host keeps on exact taps (outside unitTapsAllowed): printed, not
// bounded, to show what the rule spares them.
static void reportOutsideRule(const HardwareTally &h, const std::string &what) {
    if (!h.samples) return;
    std::printf("INFO %s, texture unit's taps outside the rule (the host draws these exact): %.2f%% of %zu samples would "
                "differ from the exact taps, by %.4f codes on average and %d at most\n",
                what.c_str(), 100. * h.differing / h.samples, h.samples, double(h.from_exact) / h.samples, h.worst_exact);
    printPlanes(h);
}

struct Geometry { const char *name; int cx, cy, cw, ch, dx, dy, dw, dh; };
struct Filter { const char *name; int code; float param; };

// Sources are 240x144, the canvas 512x288.
static const Geometry geometries[] = {
    {"2x enlarge", 0, 0, 240, 144, 16, 0, 480, 288},
    {"3:1 shrink", 0, 0, 240, 144, 100, 40, 80, 48},
    {"1.5:1 shrink", 0, 0, 240, 144, 20, 20, 160, 96},
    {"crop, 2x enlarge", 36, 20, 120, 72, 8, 4, 240, 144},
    {"crop, 3:1 shrink, off the top left", 36, 20, 180, 108, -20, -12, 60, 36},
    {"2x enlarge, off the bottom right", 0, 0, 240, 144, 300, 200, 480, 288},
    {"wider and flatter", 0, 0, 240, 144, 0, 100, 400, 48},
    {"8:1 shrink", 0, 0, 240, 144, 10, 10, 30, 18},
    // The smallest shrink the host lets the texture unit take (unitTapsAllowed).
    {"2:1 shrink", 0, 0, 240, 144, 20, 20, 120, 72},
    {"2.5:1 shrink", 0, 0, 240, 140, 300, 20, 96, 56},
    // 3:1 across but enlarged 1.67x down: outside the rule, which asks for 2:1 on both axes.
    {"3:1 x 0.6", 0, 0, 240, 144, 400, 20, 80, 240},
};
// Both sides of the rule's both-axes shrink, as the host decides it (unitTapsAllowed): a 2.5:1 x
// 2.5:1 layer takes the texture unit's taps on an 8-bit SDR canvas, a 3:1 x 0.6 layer exact ones.
static void verifyRuleGeometries() {
    if (!unitTapsFor(NV12, 240, 140, 96, 56) || !unitTapsFor(NV12, 480, 288, 192, 115))
        throw std::runtime_error("a 2.5:1 x 2.5:1 layer must take the texture unit's taps");
    if (unitTapsFor(NV12, 240, 144, 80, 240) || unitTapsFor(NV12, 480, 150, 160, 250))
        throw std::runtime_error("a 3:1 x 0.6 layer must take exact taps");
    if (unitTapsFor(NV12, 480, 288, 160, 96, false, true) || !unitTapsFor(NV12, 480, 288, 107, 64, false, true))
        throw std::runtime_error("a linear_light layer must take exact taps at 3:1 and the texture unit's at 4.5:1");
    std::printf("PASS texture-unit rule: 2.5:1 x 2.5:1 on the unit, 3:1 x 0.6 exact, linear light exact at 3:1\n");
}

static const Filter filters[] = {
    {"bilinear", AVP_RECT_FILTER_BILINEAR, 0.f},
    {"bicubic A=0", AVP_RECT_FILTER_BICUBIC, 0.f},
    {"bicubic A=0 2x2", AVP_RECT_FILTER_BICUBIC_A0, 0.f},
    {"bicubic A=-0.5", AVP_RECT_FILTER_BICUBIC, -0.5f},
    {"bicubic A=-0.75", AVP_RECT_FILTER_BICUBIC, -0.75f},
    {"multisample 4", AVP_RECT_FILTER_MULTISAMPLE4, 0.f},
    {"multisample 8", AVP_RECT_FILTER_MULTISAMPLE8, 0.f},
    {"area", AVP_RECT_FILTER_AREA, 0.f},
};

// The entry CudaRectDraw::draw launches for a table of YUV layers holding this filter: the lean
// pair has the filters the scaler's defaults use, the wide entry also the 4x4 cubic, 8 samples and
// the area. (The full entry, which draws all of it too, is the one for tables with packed layers.)
// A table with a CUarray layer's filtering textures takes composite_planes_yuv_unit_filter instead.
static Kernel filterKernel(const Filter &filter, bool arrays) {
    if (filter.code == AVP_RECT_FILTER_BICUBIC || filter.code == AVP_RECT_FILTER_MULTISAMPLE8 || filter.code == AVP_RECT_FILTER_AREA)
        return composite_planes_yuv_wide_filter;
    return arrays ? composite_planes_yuv_array_filter : composite_planes_yuv_filter;
}

// `content` names what the source holds. Under the 8 samples and the area the CUarray planes are
// drawn a second time with their filtering textures (FilteredTexturePlane in the kernel): within
// reportHardware's bound where the host would give them (unitTapsFor), only reported elsewhere.
static void verifyFilters(const Frame &source, const Format &canvas_format, const char *content = "noise") {
    for (const Filter &filter : filters) {
        Tally tally;
        HardwareTally hardware_tally, outside_tally;
        // The filters the host gives array planes their filtering textures for (cuda_rect_draw.cpp).
        const bool taps = filter.code == AVP_RECT_FILTER_MULTISAMPLE8 || filter.code == AVP_RECT_FILTER_AREA;
        for (const Geometry &g : geometries) {
            const Draw draw{&source, g.cx, g.cy, g.cw, g.ch, g.dx, g.dy, g.dw, g.dh, filter.code, filter.param};
            const std::string what = std::string(source.format.name) + " -> " + canvas_format.name + ", " + filter.name + ", " + g.name;
            Canvas linear(canvas_format, 512, 288), arrays(canvas_format, 512, 288);
            const AvpRectLayer layer = entry(draw, canvas_format, false);
            linear.draw(filterKernel(filter, false), {layer});
            compare(linear, layer, source, what, tally);
            arrays.draw(filterKernel(filter, true), {entry(draw, canvas_format, true)});
            if (arrays.pixels != linear.pixels) throw std::runtime_error(what + ": array and linear sources differ");
            if (filter.code == AVP_RECT_FILTER_MULTISAMPLE4 || taps) {
                // The lean array entry (kFilters 1) and the wide one (kUnitTaps false) have no texture
                // path: filtering textures change nothing there.
                Canvas plain(canvas_format, 512, 288);
                plain.draw(filterKernel(filter, true), {entry(draw, canvas_format, true, true)});
                if (plain.pixels != linear.pixels)
                    throw std::runtime_error(what + ": an entry without the texture path read the filtering textures");
            }
            if (filterKernel(filter, true) == Kernel(composite_planes_yuv_wide_filter)) {
                // Without filtering textures the entry with them draws as the wide one.
                Canvas unit(canvas_format, 512, 288);
                unit.draw(composite_planes_yuv_unit_filter, {entry(draw, canvas_format, true)});
                if (unit.pixels != linear.pixels)
                    throw std::runtime_error(what + ": the unit-tap entry differs on exact taps");
            }
            if (!taps) continue;
            const AvpRectLayer filtered = entry(draw, canvas_format, true, true);
            Canvas hardware(canvas_format, 512, 288);
            hardware.draw(composite_planes_yuv_unit_filter, {filtered});
            compareHardware(hardware, linear,
                            [&](int p, int x, int y, int c, double &want) { return reference(layer, source, canvas_format, p, x, y, c, want); },
                            what, unitTapsFor(canvas_format, g.cw, g.ch, g.dw, g.dh) ? hardware_tally : outside_tally);
            // Every entry that draws arrays under this filter takes the same taps.
            for (Kernel other : {Kernel(composite_planes_filter),
                                  Kernel(composite_planes_rgb_filter), Kernel(composite_planes_affine)}) {
                Canvas again(canvas_format, 512, 288);
                again.draw(other, {filtered});
                if (again.pixels != hardware.pixels)
                    throw std::runtime_error(what + ": the filtering textures draw differently through another entry");
            }
        }
        std::printf("PASS %s (%s) -> %s, %-16s %zu samples in %zu geometries: %zu on the other side of a rounding tie, "
                    "largest distance from the reference %.4f codes, %zu at a code limit; arrays identical\n",
                    source.format.name, content, canvas_format.name, filter.name, tally.samples, std::size(geometries),
                    tally.off_tie, tally.worst, tally.limited);
        const std::string arrays_what = std::string(source.format.name) + " (" + content + ") arrays -> " + canvas_format.name +
                                        ", " + filter.name;
        reportHardware(hardware_tally, arrays_what, canvas_format);
        reportOutsideRule(outside_tally, arrays_what);
    }
}

// The *_filter entries must draw layers without a filter, RGB(A) keys and key fades exactly as
// the entries they stand in for, and a filtered or demoted layer must not disturb its
// neighbours. `left_source` may be deeper than the canvas; `right_source` is not.
// The two entries for tables with packed layers: the host launches the first when those are all
// bilinear and the second when one is filtered; both draw every table here alike.
static const Kernel kFullEntries[] = {composite_planes_filter, composite_planes_rgb_filter, composite_planes_linear_light};
static void verifyEntries(const Frame &left_source, const Frame &right_source, const Format &canvas_format,
                          CUdeviceptr key_pixels) {
    const std::string names = std::string(left_source.format.name) + " and " + right_source.format.name + " -> " +
                              canvas_format.name;
    const bool demoted = left_source.format.depth > canvas_format.depth;
    auto key = [&](float opacity) {
        AvpRectLayer out{};
        out.kind = AVP_RECT_KIND_RGBA;
        out.src[0] = key_pixels;
        out.src_pitch[0] = 32 * 4;
        out.step = 4;
        out.r_off = 0; out.g_off = 1; out.b_off = 2; out.a_off = 3;
        out.sw[0] = out.sh[0] = 32;
        out.mul = opacity;
        for (int p = 0; p < 2; ++p) {   // over the right-hand layer only
            out.dx[p] = 300 >> p; out.dy[p] = 40 >> (p ? canvas_format.sub_y : 0);
            out.dw[p] = 120 >> p; out.dh[p] = 100 >> (p ? canvas_format.sub_y : 0);
        }
        return out;
    };
    auto same = [&](Kernel filter_kernel, Kernel plain_kernel, const std::vector<AvpRectLayer> &layers, const char *what) {
        Canvas a(canvas_format, 512, 288), b(canvas_format, 512, 288);
        a.draw(filter_kernel, layers);
        b.draw(plain_kernel, layers);
        if (a.pixels != b.pixels)
            throw std::runtime_error(names + ": " + what + " differs from the entry without filters");
    };
    const Draw left{&left_source, 0, 0, 240, 144, 0, 0, 256, 288}, right{&right_source, 36, 20, 180, 108, 256, 0, 256, 200};
    for (bool arrays : {false, true}) {
        // The entries without filters cannot draw a demoted layer, so they get the right one alone;
        // only that half is compared with them.
        std::vector<AvpRectLayer> faded = table(demoted ? std::vector<Draw>{right} : std::vector<Draw>{left, right},
                                                canvas_format, arrays);
        if (!demoted) {
            const std::vector<AvpRectLayer> yuv = faded;
            same(arrays ? composite_planes_yuv_array_filter : composite_planes_yuv_filter,
                 arrays ? composite_planes_yuv_array : composite_planes_yuv, yuv, "yuv filter entry");
            auto keyed = yuv;
            keyed.push_back(key(1.f));
            same(composite_planes_yuv_wide_filter, arrays ? composite_planes_yuv_array : composite_planes_yuv, yuv, "wide yuv filter entry");
            same(composite_planes_yuv_unit_filter, arrays ? composite_planes_yuv_array : composite_planes_yuv, yuv, "unit-tap yuv filter entry");
            for (Kernel full_entry : kFullEntries) {
                same(full_entry, arrays ? composite_planes_yuv_array : composite_planes_yuv, yuv, "full filter entry, yuv only");
                same(full_entry, arrays ? composite_planes_array : composite_planes, keyed, "full filter entry with a key");
            }
        }
        faded.push_back(key(0.4f));
        if (!demoted)
            for (Kernel full_entry : kFullEntries)
                same(full_entry, arrays ? composite_planes_opacity_array : composite_planes_opacity, faded,
                     "full filter entry with a faded key");

        // A filtered (or demoted) layer on the left: the right half, key included, must not change,
        // and the left half must be what the entry for YUV-only tables draws.
        for (const Filter &filter : filters) {
            if (filter.code == AVP_RECT_FILTER_BILINEAR && !demoted) continue;
            Draw filtered_left = left;
            filtered_left.filter = filter.code;
            filtered_left.param = filter.param;
            auto mixed = table({filtered_left, right}, canvas_format, arrays);
            Canvas lean(canvas_format, 512, 288), plain(canvas_format, 512, 288);
            lean.draw(filterKernel(filter, arrays), mixed);
            mixed.push_back(key(0.4f));
            plain.draw(arrays ? composite_planes_opacity_array : composite_planes_opacity, faded);
            for (Kernel full_entry : kFullEntries) {
                Canvas full(canvas_format, 512, 288);
                full.draw(full_entry, mixed);
                for (int p = 0; p < 2; ++p)
                    for (int y = 0; y < (p ? full.uv_rows : full.height); ++y)
                        for (int x = 0; x < (p ? 256 : 512); ++x)
                            for (int c = 0; c < (p ? 2 : 1); ++c) {
                                const bool is_left = x < (p ? 128 : 256);
                                if (full.code(p, x, y, c) != (is_left ? lean : plain).code(p, x, y, c))
                                    throw std::runtime_error(names + ", " + filter.name + ": a filtered layer next to a key differs on the " +
                                                             (is_left ? "filtered" : "unfiltered") + " side");
                            }
            }
        }
    }
    if (demoted)
        std::printf("PASS %s: a demoted layer under every filter leaves its neighbour and a faded key as the "
                    "plain entries draw them, linear and arrays\n", names.c_str());
    else
        std::printf("PASS %s: filter entries equal the plain entries without a filter (yuv, key, faded key, "
                    "arrays); a filtered layer leaves its neighbours and a key unchanged\n", names.c_str());
}

// A frame deeper than the canvas copied 1:1: every drawn code against the integer formula, with
// no float reference in between. Luma and 4:2:0 chroma are min(max, (v + r/2) / r) of the source
// code v, r = 2^(depth difference); chroma of a 4:2:2 source on a 4:2:0 canvas is that of the mean of
// the two source rows a canvas row covers, min(max, (a + b + r) / (2r)).
static void verifyDemoteCopy(const Frame &source, const Format &canvas_format) {
    const int ratio = 1 << (source.format.depth - canvas_format.depth), max_code = (256 << (canvas_format.depth - 8)) - 1;
    const bool halves_rows = source.format.sub_y < canvas_format.sub_y;
    const Draw copy{&source, 0, 0, source.width, source.height, 0, 0, source.width, source.height};
    std::vector<bool> seen(size_t(256) << (source.format.depth - 8));
    const struct { Kernel kernel; bool arrays; const char *name; } runs[] = {
        {composite_planes_yuv_filter, false, "linear"},
        {composite_planes_yuv_array_filter, true, "array"},
        {composite_planes_yuv_wide_filter, false, "linear, wide entry"},
        {composite_planes_yuv_wide_filter, true, "array, wide entry"},
        {composite_planes_yuv_unit_filter, false, "linear, unit-tap entry"},
        {composite_planes_yuv_unit_filter, true, "array, unit-tap entry"},
        {composite_planes_filter, false, "linear, full entry"},
        {composite_planes_filter, true, "array, full entry"},
        {composite_planes_rgb_filter, false, "linear, packed-filter entry"},
        {composite_planes_rgb_filter, true, "array, packed-filter entry"},
    };
    for (const auto &run : runs) {
        Canvas out(canvas_format, source.width, source.height);
        out.draw(run.kernel, {entry(copy, canvas_format, run.arrays)});
        for (int p = 0; p < 2; ++p)
            for (int y = 0; y < (p ? out.uv_rows : out.height); ++y)
                for (int x = 0; x < (p ? out.width / 2 : out.width); ++x)
                    for (int c = 0; c < (p ? 2 : 1); ++c) {
                        int want;
                        if (p && halves_rows) {
                            want = (source.code(p, x, 2 * y, c) + source.code(p, x, 2 * y + 1, c) + ratio) / (2 * ratio);
                        } else {
                            const int v = source.code(p, x, y, c);
                            if (!p) seen[v] = true;
                            want = (v + ratio / 2) / ratio;
                        }
                        want = std::min(want, max_code);
                        if (out.code(p, x, y, c) != want)
                            throw std::runtime_error(std::string(source.format.name) + " -> " + canvas_format.name + " 1:1 " +
                                                     run.name + ": plane " + std::to_string(p) + " " + std::to_string(x) + "," +
                                                     std::to_string(y) + " is " + std::to_string(out.code(p, x, y, c)) +
                                                     ", want " + std::to_string(want));
                    }
    }
    if (std::find(seen.begin(), seen.end(), false) != seen.end())
        throw std::runtime_error("the 1:1 fixture does not hold every source code; the test is weaker than it says");
    std::printf("PASS %s -> %s 1:1: every sample equals min(%d, (v + %d) >> %d)%s, all %zu source codes present; "
                "linear and array sources, lean and full filter entries\n", source.format.name, canvas_format.name,
                max_code, ratio / 2, source.format.depth - canvas_format.depth,
                halves_rows ? " (chroma: of the mean of its two source rows)" : "", seen.size());
}

// ---------------------------------------------------------------------------
// Packed RGB(A) layers on a YUV canvas under a filter. The kernel filters alpha-premultiplied colour
// (straight sources weighted by their alpha) and divides the alpha back out before the conversion;
// the reference does the same in double through the samplers above, then converts as the kernel
// does (graphic_color.h) and blends over the clear value.
// ---------------------------------------------------------------------------

// A packed layer's table entry, as CudaRectDraw::fillTableEntry builds it on a semiplanar canvas.
// `hardware` adds the storage's filtering texture whatever the kind and filter, which is more than
// the host does (it only gives one to opaque and premultiplied layers under multisample or area):
// the kernel must ignore it under the other filters and for straight alpha. `linear_light` sets the
// table flag and, with `hardware`, adds the array's texture that decodes sRGB first; the host sets
// them under multisample and area only, and the texture for opaque layers only.
static AvpRectLayer packedEntry(const Packed &src, bool blend, bool textured, const Geometry &g, const Format &canvas,
                                int filter, float param, bool hardware = false, bool linear_light = false) {
    AvpRectLayer out{};
    out.kind = textured ? (blend ? AVP_RECT_KIND_RGBA_TEX : AVP_RECT_KIND_RGB_TEX) : (blend ? AVP_RECT_KIND_RGBA : AVP_RECT_KIND_RGB);
    out.src[0] = textured ? src.texture : src.linear;
    if (hardware) out.src[1] = textured ? src.filtered : src.pitched;
    if (hardware && linear_light && textured) out.linear_tex = src.filtered_linear;
    out.linear_light = linear_light;
    out.src_pitch[0] = textured ? 0 : src.pitch;
    out.step = src.step; out.r_off = src.r_off; out.g_off = src.g_off; out.b_off = src.b_off; out.a_off = src.a_off;
    out.premultiplied = src.premultiplied;
    out.mul = 1.f;
    out.filter = filter;
    out.filter_param = param;
    out.sx[0] = g.cx; out.sy[0] = g.cy; out.sw[0] = g.cw; out.sh[0] = g.ch;
    out.dx[0] = g.dx; out.dy[0] = g.dy; out.dw[0] = g.dw; out.dh[0] = g.dh;
    const int bh = 1 << canvas.sub_y;
    out.dx[1] = g.dx >> 1; out.dy[1] = g.dy >> canvas.sub_y;
    out.dw[1] = (g.dx + g.dw + 1) / 2 - out.dx[1]; out.dh[1] = (g.dy + g.dh + bh - 1) / bh - out.dy[1];
    if (g.dx + g.dw <= 0) out.dw[1] = 0;
    if (g.dy + g.dh <= 0) out.dh[1] = 0;
    return out;
}

// The sRGB transfer (IEC 61966-2-1) on 8-bit code scale, in double.
static double srgbToLinear(double code) {
    const double v = code / 255.;
    return 255. * (v <= 0.04045 ? v / 12.92 : std::pow((v + 0.055) / 1.055, 2.4));
}
static double linearToSrgb(double code) {
    const double v = std::min(std::max(code / 255., 0.), 1.);
    return 255. * (v <= 0.0031308 ? 12.92 * v : 1.055 * std::pow(v, 1. / 2.4) - 0.055);
}

// The kernel's PackedPlane in double: channel c of texel (x, y) of the source rect (clamped), colour
// premultiplied by alpha (0..1) and alpha as channel 3; without `alpha`, colour and 1. `linear`: the
// straight colour in linear light, weighted by alpha the same way (PackedPlaneOf<true>).
struct PackedView {
    const Packed &src;
    bool alpha, linear;
    int sx, sy, sw, sh;
    double tap(int x, int y, int c) const {
        x = sx + std::max(0, std::min(x, sw - 1));
        y = sy + std::max(0, std::min(y, sh - 1));
        const double a = alpha ? src.at(x, y, src.a_off) / 255. : 1.;
        if (c == 3) return a;
        const double v = src.at(x, y, c == 0 ? src.r_off : c == 1 ? src.g_off : src.b_off);
        if (linear) return a > 0 ? srgbToLinear(alpha && src.premultiplied ? std::min(v / a, 255.) : v) * a : 0.;
        return !alpha || src.premultiplied ? v : v * a;
    }
};

// Straight colour and alpha of the layer at source position (fx, fy) under its filter, as
// sample_packed_filtered (a `linear_light` layer: averaged in linear light, the mean back in sRGB
// codes); `naive` instead averages straight colour unweighted (what the filter must not do), for
// the transparent-edge fixture.
static double packedSample(const AvpRectLayer &L, const Packed &src, bool blend, float fx, float fy, float xs, float ys,
                           double *rgb, bool naive = false) {
    const PackedView view{src, blend && !naive, L.linear_light != 0, L.sx[0], L.sy[0], L.sw[0], L.sh[0]};
    double v[4];
    for (int c = 0; c < 4; ++c) {
        switch (L.filter) {
        case AVP_RECT_FILTER_BICUBIC: v[c] = bicubic(view, fx, fy, L.filter_param, c); break;
        case AVP_RECT_FILTER_BICUBIC_A0: v[c] = bicubic(view, fx, fy, 0., c); break;
        case AVP_RECT_FILTER_MULTISAMPLE4: v[c] = multisample(view, fx, fy, xs, ys, 4, c); break;
        case AVP_RECT_FILTER_MULTISAMPLE8: v[c] = multisample(view, fx, fy, xs, ys, 8, c); break;
        default: v[c] = area(view, fx, fy, xs, ys, c);
        }
    }
    if (naive && blend) {   // alpha of its own, colour unweighted
        const PackedView alpha_view{src, true, false, L.sx[0], L.sy[0], L.sw[0], L.sh[0]};
        v[3] = L.filter == AVP_RECT_FILTER_AREA ? area(alpha_view, fx, fy, xs, ys, 3) : multisample(alpha_view, fx, fy, xs, ys, 4, 3);
        for (int c = 0; c < 3; ++c) v[c] *= v[3];
    }
    const double a = blend ? std::min(std::max(v[3], 0.), 1.) : 1.;
    if (a <= 0) return 0;
    for (int c = 0; c < 3; ++c) rgb[c] = std::min(std::max(v[c] / a, 0.), 255.);
    if (L.linear_light)
        for (int c = 0; c < 3; ++c) rgb[c] = linearToSrgb(rgb[c]);
    return a;
}

// The unrounded value the layer gives lane `c` of canvas lane group (X, Y) of `plane` over the clear
// value; false where it draws nothing.
static bool packedReference(const AvpRectLayer &L, const Packed &src, bool blend, const Canvas &canvas, int plane, int X,
                            int Y, int c, double &value, bool naive = false) {
    const int dx = L.dx[0], dy = L.dy[0], dw = L.dw[0], dh = L.dh[0];
    const float xs = float(L.sw[0]) / dw, ys = float(L.sh[0]) / dh;
    const double scale = 1 << (canvas.format.depth - 8), maxv = 256 * scale - 1, clear = canvas.clearCode(plane);
    const int transfer = canvas.transfer;
    // Straight colour converted to the canvas transfer, and alpha, of the layer position whose
    // centre is (cx, cy).
    auto sample = [&](float cx, float cy, float *rgb) {
        double straight[3];
        const double a = packedSample(L, src, blend, sourceCoordAt(cx, L.sw[0], dw), sourceCoordAt(cy, L.sh[0], dh), xs, ys,
                                      straight, naive);
        for (int k = 0; k < 3; ++k) rgb[k] = float(straight[k]);
        if (a > 0) convert_graphic_rgb(rgb, transfer, 100.f, 1000.f);
        return a;
    };
    if (plane == 0) {
        const int ox = X - dx, oy = Y - dy;
        if (ox < 0 || oy < 0 || ox >= dw || oy >= dh) return false;
        float rgb[3];
        const double a = sample(ox + 0.5f, oy + 0.5f, rgb);
        if (a <= 0) return false;
        const double luma = double(graphic_luma(rgb, transfer)) * scale;
        value = std::min(std::max(a * luma + (1 - a) * clear, 0.), maxv);
        return true;
    }
    if (X < L.dx[1] || Y < L.dy[1] || X >= L.dx[1] + L.dw[1] || Y >= L.dy[1] + L.dh[1]) return false;
    const int bh = 1 << canvas.format.sub_y, box = 2 * X - dx, boy = Y * bh - dy;
    // The block's positions inside the rect and the canvas, one sample each whatever the layer and
    // the filter: where the kernel takes a block in one sample (an opaque layer under area on an
    // SDR canvas), that sample must be the mean of these.
    const int nbx = std::min(2, std::min(dw - box, canvas.width - (dx + box)));
    const int nby = std::min(bh, std::min(dh - boy, canvas.height - (dy + boy)));
    if (nbx <= 0 || nby <= 0) return false;
    double sum[3] = {0, 0, 0}, sum_a = 0;
    const int cnt = nbx * nby;
    for (int j = 0; j < nby; ++j)
        for (int i = 0; i < nbx; ++i) {
            float rgb[3];
            const double a = sample(box + i + 0.5f, boy + j + 0.5f, rgb);
            if (a <= 0) continue;
            for (int k = 0; k < 3; ++k) sum[k] += a * rgb[k];
            sum_a += a;
        }
    if (sum_a <= 0) return false;
    float cb, cr;
    graphic_chroma(float(sum[0] / sum_a), float(sum[1] / sum_a), float(sum[2] / sum_a), transfer, cb, cr);
    const double a = blend ? sum_a / cnt : 1.;
    value = std::min(std::max(a * (c ? cr : cb) * scale + (1 - a) * clear, 0.), maxv);
    return true;
}

// Sources are 480x288, the canvas 512x288.
static const Geometry packed_geometries[] = {
    {"8:1 shrink", 0, 0, 480, 288, 10, 10, 60, 36},
    {"15:1 shrink", 0, 0, 480, 288, 100, 40, 32, 20},
    {"crop, 8:1 shrink, off the top left", 40, 24, 400, 240, -20, -12, 50, 30},
    {"3:1 shrink", 0, 0, 480, 288, 100, 40, 160, 96},
    {"crop, 3:1 shrink, off the bottom right", 40, 24, 240, 144, 460, 250, 80, 48},
    {"crop, 2x enlarge", 100, 60, 128, 72, 16, 0, 256, 144},
    {"crop, 2x enlarge, off the bottom right", 0, 0, 240, 144, 300, 200, 480, 288},
    // Taps at uneven fractions of a texel, which the texture unit's 8-bit weights round.
    {"crop, 1.66x enlarge", 100, 60, 127, 71, 16, 0, 211, 118},
    // An odd size: the last chroma column and row hold one luma position, not two.
    {"7.9:1 shrink, odd size", 0, 0, 480, 288, 200, 150, 61, 37},
    // An odd origin: the first chroma column and row lie half outside the rect (the kernel reads the
    // rect's edge texels for that half), as every other row of a bank of 135-row cells does.
    {"8:1 shrink, odd origin", 0, 0, 480, 288, 135, 67, 60, 36},
    // Shrinks by less than 2:1, where area and multisample take few taps per sample and so the
    // texture unit's 8-bit tap weights cancel least: on the checkerboards these two sizes put the
    // taps where a drawn sample is furthest from the exact one. The host keeps them on exact taps.
    {"1.8:1 shrink", 0, 0, 480, 288, 2, 0, 263, 156},
    {"1.05:1 shrink", 0, 0, 480, 288, 2, 0, 457, 274},
    // The smallest shrink the host lets the texture unit take (unitTapsAllowed).
    {"2:1 shrink", 0, 0, 480, 288, 2, 0, 240, 144},
    // Shrinks whose rounded-up factor is odd (2.5, 4.5 and 10.67:1): a chroma block's positions then
    // take more area taps together (2 * ceil(shrink / 2) per axis) than the block's own shrink would
    // (ceil(shrink)), so one sample of the block must keep the positions' taps to be their mean.
    {"2.5:1 shrink", 0, 0, 480, 288, 4, 2, 192, 115},
    {"4.5:1 shrink, odd origin", 0, 0, 480, 288, 33, 5, 107, 64},
    {"10.67:1 shrink", 0, 0, 480, 288, 300, 100, 45, 27},
    // 3:1 across but enlarged 1.67x down: outside the rule, which asks for 2:1 on both axes.
    {"3:1 x 0.6", 0, 0, 480, 150, 300, 20, 160, 250},
};
// Which filter each geometry is meant for; every filter also runs on the others.
static const Filter packed_filters[] = {
    {"area", AVP_RECT_FILTER_AREA, 0.f},
    {"multisample 4", AVP_RECT_FILTER_MULTISAMPLE4, 0.f},
    {"multisample 8", AVP_RECT_FILTER_MULTISAMPLE8, 0.f},
    {"bicubic A=0", AVP_RECT_FILTER_BICUBIC, 0.f},
    {"bicubic A=0 2x2", AVP_RECT_FILTER_BICUBIC_A0, 0.f},
    {"bicubic A=-0.5", AVP_RECT_FILTER_BICUBIC, -0.5f},
};

// Whether the kernel takes a layer's taps from a filtering texture it is given: multisample and area,
// of an opaque layer or one whose colour is premultiplied (sample_packed_filtered).
static bool unitFilters(const Packed &src, bool blend, const Filter &filter) {
    return (!blend || src.premultiplied) && avp_rect_tap_filter(filter.code);
}
// The two storages a filtering texture reads, and their tallies' names.
static const char *const kUnitStorage[] = {"linear buffer", "array"};

// The affine entry draws a table without an affine layer as the filter entry does, except that a
// filtered packed layer's chroma may land a code apart near a rounding tie: nvcc contracts the float
// arithmetic of its chroma block differently in the two entries. Counts the chroma samples drawn and
// those a code apart.
struct EntryTally {
    size_t chroma = 0, differing = 0;
};
static void compareAffineEntry(const Canvas &filter_entry, const AvpRectLayer &layer, const std::string &what,
                               EntryTally &tally) {
    Canvas affine(filter_entry.format, filter_entry.width, filter_entry.height);
    affine.transfer = filter_entry.transfer;
    affine.draw(composite_planes_affine, {layer});
    for (int p = 0; p < 2; ++p)
        for (int y = 0; y < (p ? affine.uv_rows : affine.height); ++y)
            for (int x = 0; x < (p ? affine.width / 2 : affine.width); ++x)
                for (int c = 0; c < (p ? 2 : 1); ++c) {
                    const int distance = std::abs(affine.code(p, x, y, c) - filter_entry.code(p, x, y, c));
                    if (distance > (p ? 1 : 0))
                        throw std::runtime_error(what + ": the affine entry draws plane " + std::to_string(p) + " " +
                                                 std::to_string(x) + "," + std::to_string(y) + " " + std::to_string(distance) +
                                                 " codes from the filter entry");
                    if (!p || (affine.code(p, x, y, c) == affine.clearCode(p) && !distance)) continue;
                    ++tally.chroma;
                    if (distance) ++tally.differing;
                }
}

// Only composite_planes_linear_light averages in linear light: the filter and affine entries, which
// tables without the flag and tables with a transformed layer take, must draw a layer that has it
// (and its sRGB-decoding texture) as they draw it without.
static void verifyFlagIgnored(const Canvas &like, const AvpRectLayer &flagged, const std::string &what) {
    AvpRectLayer plain = flagged;
    plain.linear_light = 0;
    plain.linear_tex = 0;
    for (Kernel entry : {Kernel(composite_planes_rgb_filter), Kernel(composite_planes_affine)}) {
        Canvas with(like.format, like.width, like.height), without(like.format, like.width, like.height);
        with.transfer = without.transfer = like.transfer;
        with.draw(entry, {flagged});
        without.draw(entry, {plain});
        if (with.pixels != without.pixels)
            throw std::runtime_error(what + ": an entry without the linear-light code draws the flagged layer differently");
    }
}

// Every sample a filtered packed layer draws against packedReference (within half a code plus the
// tie slack), outside the layer the clear value, and the texture-backed source byte for byte equal
// to the linear one. With its filtering texture (the array's, then the linear buffer's), a layer the
// texture unit may not filter (straight alpha, or under a cubic) is still byte for byte equal; an
// opaque or premultiplied one under multisample or area is within reportHardware's bounds of the
// exact taps. The affine entry draws them as compareAffineEntry allows. `linear_light`: the same for
// the layer averaged in linear light by its own entry, under the filters the host sets it for
// (multisample and area), where only an opaque layer's array texture (linear_tex) is the texture
// unit's and every other storage converts exact texels; the other entries as verifyFlagIgnored says.
static void verifyPackedFilters(const Packed &src, bool blend, const Format &canvas_format, int transfer,
                                bool linear_light = false) {
    const bool textures = src.step == 4;
    const std::string light = linear_light ? ", linear light" : "";
    const Kernel entry = linear_light ? composite_planes_linear_light : composite_planes_rgb_filter;
    auto otherEntries = [&](const Canvas &drawn, const AvpRectLayer &layer, const std::string &what, EntryTally &tally) {
        if (linear_light) verifyFlagIgnored(drawn, layer, what);
        else compareAffineEntry(drawn, layer, what, tally);
    };
    for (const Filter &filter : packed_filters) {
        Tally tally;
        HardwareTally hardware_tally[2], outside_tally[2];   // kUnitStorage
        EntryTally entry_tally;
        const bool taps = avp_rect_tap_filter(filter.code);
        if (linear_light && !taps) continue;
        // Per storage (kUnitStorage): whether the kernel takes this layer's taps from the texture unit.
        const bool unit_filters[2] = {!linear_light && unitFilters(src, blend, filter),
                                      linear_light ? !blend && taps : unitFilters(src, blend, filter)};
        for (const Geometry &g : packed_geometries) {
            const std::string what = std::string(src.name) + (blend ? " blended" : " opaque") + " -> " + canvas_format.name +
                                     ", " + filter.name + light + ", " + g.name;
            Canvas linear(canvas_format, 512, 288), texture(canvas_format, 512, 288);
            linear.transfer = texture.transfer = transfer;
            const AvpRectLayer layer = packedEntry(src, blend, false, g, canvas_format, filter.code, filter.param, false, linear_light);
            linear.draw(entry, {layer});
            for (int p = 0; p < 2; ++p)
                for (int y = 0; y < (p ? linear.uv_rows : linear.height); ++y)
                    for (int x = 0; x < (p ? linear.width / 2 : linear.width); ++x)
                        for (int c = 0; c < (p ? 2 : 1); ++c) {
                            const int got = linear.code(p, x, y, c);
                            double want;
                            if (!packedReference(layer, src, blend, linear, p, x, y, c, want)) {
                                if (got != linear.clearCode(p))
                                    throw std::runtime_error(what + ": drew where the layer draws nothing at plane " +
                                                             std::to_string(p) + " " + std::to_string(x) + "," + std::to_string(y));
                                continue;
                            }
                            ++tally.samples;
                            const double distance = std::abs(got - want);
                            tally.worst = std::max(tally.worst, distance);
                            if (distance > 0.5 + kTieSlack)
                                throw std::runtime_error(what + ": plane " + std::to_string(p) + " " + std::to_string(x) + "," +
                                                         std::to_string(y) + " lane " + std::to_string(c) + " is " +
                                                         std::to_string(got) + ", reference " + std::to_string(want));
                            if (got != int(want + 0.5)) ++tally.off_tie;
                        }
            otherEntries(linear, layer, what, entry_tally);
            if (textures) {
                texture.draw(entry,
                             {packedEntry(src, blend, true, g, canvas_format, filter.code, filter.param, false, linear_light)});
                if (texture.pixels != linear.pixels) throw std::runtime_error(what + ": texture and linear sources differ");
                for (bool textured : {false, true}) {
                    Canvas hardware(canvas_format, 512, 288);
                    hardware.transfer = transfer;
                    const AvpRectLayer filtered = packedEntry(src, blend, textured, g, canvas_format, filter.code, filter.param,
                                                              true, linear_light);
                    hardware.draw(entry, {filtered});
                    if (unit_filters[textured])
                        compareHardware(hardware, linear,
                                        [&](int p, int x, int y, int c, double &want) {
                                            return packedReference(layer, src, blend, linear, p, x, y, c, want);
                                        },
                                        what, unitTapsFor(canvas_format, g.cw, g.ch, g.dw, g.dh, transfer != 2, linear_light)
                                                  ? hardware_tally[textured] : outside_tally[textured]);
                    else if (hardware.pixels != linear.pixels)
                        throw std::runtime_error(what + ": a filtering texture changed a layer that must draw exact texels");
                    otherEntries(hardware, filtered, what + ", filtering texture", entry_tally);
                }
            }
        }
        const std::string what = std::string(src.name) + (blend ? " blended" : " opaque") + " -> " + canvas_format.name + " (" +
                                 (transfer == 2 ? "sdr" : "hlg") + "), " + filter.name + light;
        const std::string others = linear_light ? "filter and affine entries: drawn as without the flag"
            : "affine entry: " + std::to_string(entry_tally.differing) + " of " + std::to_string(entry_tally.chroma) + " chroma samples a code off";
        std::printf("PASS %s: %zu samples in %zu geometries: %zu on the other side of a rounding tie, largest distance from the "
                    "reference %.4f codes%s; %s\n",
                    what.c_str(), tally.samples, std::size(packed_geometries), tally.off_tie, tally.worst,
                    textures ? "; texture identical" : "", others.c_str());
        for (bool textured : {false, true}) {
            reportHardware(hardware_tally[textured], what + ", " + kUnitStorage[textured], canvas_format, linear_light);
            reportOutsideRule(outside_tally[textured], what + ", " + kUnitStorage[textured]);
        }
    }
}

// A straight-alpha source whose transparent texels are black: filtering must not pull the colour of
// a partly covered sample towards black. The reference above weights colour by alpha; this checks
// that the unweighted mean would differ by more than a code there, so the fixture can tell them apart.
static void verifyTransparentEdge(const Packed &src) {
    Canvas canvas(NV12, 512, 288);
    canvas.transfer = 2;
    for (const Filter &filter : {packed_filters[0], packed_filters[1]}) {
        const AvpRectLayer layer = packedEntry(src, true, false, packed_geometries[0], NV12, filter.code, filter.param);
        size_t telling = 0;
        for (int y = 0; y < canvas.height; ++y)
            for (int x = 0; x < canvas.width; ++x) {
                double want, naive;
                if (!packedReference(layer, src, true, canvas, 0, x, y, 0, want)) continue;
                packedReference(layer, src, true, canvas, 0, x, y, 0, naive, true);
                if (std::abs(want - naive) > 1.) ++telling;
            }
        if (!telling) throw std::runtime_error(std::string("transparent edge, ") + filter.name + ": the fixture cannot tell "
                                               "alpha-weighted from unweighted colour");
        std::printf("PASS transparent edge, %-14s %zu luma samples where unweighted colour would be off by more than a code "
                    "(compared with the reference above)\n", filter.name, telling);
    }
}

// ---------------------------------------------------------------------------
// Filtered packed RGB(A) layers on the affine entries (draw_affine_rgb): each luma position maps
// through the layer's transform and is sampled with its filter over the transform's footprint
// (sample_packed_filtered), a chroma block one position at a time.
// ---------------------------------------------------------------------------

// A packed layer drawn into `box` from `crop`, rotated `deg` about the box's centre, as
// CudaRectDraw::fillTableEntry builds it: dst and crop hold plane 0's bounds and taps, and every
// position maps through plane 0.
static AvpRectLayer packedAffineEntry(const Packed &src, bool blend, bool textured, avp::mixer::RectF crop,
                                      avp::mixer::RectF box, double deg, const Format &canvas, const Filter &filter,
                                      bool hardware = false) {
    avp::mixer::LayerTransform t;
    t.crop = crop;
    const double x0 = std::max(crop.x, 0.), y0 = std::max(crop.y, 0.);
    t.edges = {x0, y0, std::min(crop.x + crop.w, double(src.width)) - x0, std::min(crop.y + crop.h, double(src.height)) - y0};
    t.box = box;
    t.rotation_deg = avp::mixer::normalizedRotation(deg);
    t.pivot_x = box.x + box.w / 2.;
    t.pivot_y = box.y + box.h / 2.;
    t.clip = {0, 0, 512, 288};
    const auto plane = avp::mixer::affinePlane(t, 0, 0, 0, 0);
    if (!plane) throw std::runtime_error("affine packed test layer has no bounds");
    const Geometry g{"", plane->taps.x, plane->taps.y, plane->taps.w, plane->taps.h,
                     plane->bounds.x, plane->bounds.y, plane->bounds.w, plane->bounds.h};
    AvpRectLayer out = packedEntry(src, blend, textured, g, canvas, filter.code, filter.param, hardware);
    out.affine = 1;
    std::copy(plane->m, plane->m + 6, out.m[0]);
    std::copy(plane->edge, plane->edge + 4, out.edge[0]);
    std::copy(plane->aa, plane->aa + 2, out.aa[0]);
    std::copy(plane->footprint, plane->footprint + 2, out.footprint[0]);
    return out;
}

// Every sample against affinePackedReference over packedSample (within half a code plus the tie
// slack); a texture-backed source byte for byte equal to the linear one; with either storage's
// filtering texture, an opaque or premultiplied layer under multisample or area within
// hardwareTapsWithin of its exact taps, any other layer unchanged.
static void verifyAffinePacked(const Packed &src, bool blend, const Format &canvas_format, int transfer) {
    struct Turn { const char *name; avp::mixer::RectF crop, box; double deg; };
    static const Turn turns[] = {
        {"rotated 20 deg, 8:1 shrink", {0, 0, 480, 288}, {150, 60, 60, 36}, 20},
        {"sub-pixel crop, 3:1 shrink", {40.37, 24.21, 360.4, 216.6}, {100.5, 40.25, 120, 72}, 0},
        {"sub-pixel crop, rotated -110 deg, 1.6x enlarge", {100.3, 60.6, 128, 72}, {200, 60, 204.8, 115.2}, -110},
    };
    const bool textures = src.step == 4;
    for (const Filter &filter : packed_filters) {
        Tally tally;
        HardwareTally hardware_tally[2], outside_tally[2];   // kUnitStorage
        const bool unit_filters = unitFilters(src, blend, filter);
        for (const Turn &turn : turns) {
            const std::string what = std::string(src.name) + (blend ? " blended" : " opaque") + " -> " + canvas_format.name +
                                     ", affine " + filter.name + ", " + turn.name;
            auto layer = [&](bool textured, bool hardware) {
                return packedAffineEntry(src, blend, textured, turn.crop, turn.box, turn.deg, canvas_format, filter, hardware);
            };
            const AvpRectLayer exact = layer(false, false);
            Canvas linear(canvas_format, 512, 288);
            linear.transfer = transfer;
            linear.draw(composite_planes_affine, {exact});
            auto reference = [&](int p, int x, int y, int c, double &want) {
                auto sample = [&](float fx, float fy, float *rgb) {
                    double straight[3];
                    const double a = packedSample(exact, src, blend, fx, fy, exact.footprint[0][0], exact.footprint[0][1], straight);
                    if (a <= 0) return 0.f;
                    for (int k = 0; k < 3; ++k) rgb[k] = float(straight[k]);
                    convert_graphic_rgb(rgb, transfer, 100.f, 1000.f);
                    return float(a);
                };
                return affinePackedReference(exact, linear, p, x, y, c, linear.clearCode(p), sample, want);
            };
            for (int p = 0; p < 2; ++p)
                for (int y = 0; y < (p ? linear.uv_rows : linear.height); ++y)
                    for (int x = 0; x < (p ? linear.width / 2 : linear.width); ++x)
                        for (int c = 0; c < (p ? 2 : 1); ++c) {
                            const int got = linear.code(p, x, y, c);
                            const std::string at = what + ": plane " + std::to_string(p) + " " + std::to_string(x) + "," +
                                                   std::to_string(y) + " lane " + std::to_string(c);
                            double want;
                            if (!reference(p, x, y, c, want)) {
                                if (got != linear.clearCode(p)) throw std::runtime_error(at + " drawn where the layer draws nothing");
                                continue;
                            }
                            ++tally.samples;
                            const double distance = std::abs(got - want);
                            tally.worst = std::max(tally.worst, distance);
                            if (distance > 0.5 + kTieSlack)
                                throw std::runtime_error(at + " is " + std::to_string(got) + ", reference " + std::to_string(want));
                            if (got != int(want + 0.5)) ++tally.off_tie;
                        }
            if (!textures) continue;
            Canvas texture(canvas_format, 512, 288);
            texture.transfer = transfer;
            texture.draw(composite_planes_affine, {layer(true, false)});
            if (texture.pixels != linear.pixels) throw std::runtime_error(what + ": texture and linear sources differ");
            for (bool textured : {false, true}) {
                Canvas hardware(canvas_format, 512, 288);
                hardware.transfer = transfer;
                hardware.draw(composite_planes_affine, {layer(textured, true)});
                // A transformed layer's shrink is its footprint, as the host asks unitTapsAllowed, and a
                // rotated one stays exact (axisAligned).
                const bool in_rule = avp::mixer::axisAligned(exact.m[0]) &&
                                     avp::mixer::unitTapsAllowed(canvas_format.depth, transfer != 2, exact.footprint[0][0],
                                                                 exact.footprint[0][1]);
                if (unit_filters)
                    compareHardware(hardware, linear, reference, what, in_rule ? hardware_tally[textured] : outside_tally[textured]);
                else if (hardware.pixels != linear.pixels)
                    throw std::runtime_error(what + ": a filtering texture changed a layer that must draw exact texels");
            }
        }
        const std::string what = std::string(src.name) + (blend ? " blended" : " opaque") + " -> " + canvas_format.name + " (" +
                                 (transfer == 2 ? "sdr" : "hlg") + "), affine " + filter.name;
        std::printf("PASS %s: %zu samples in %zu transforms: %zu on the other side of a rounding tie, largest distance from "
                    "the reference %.4f codes%s\n",
                    what.c_str(), tally.samples, std::size(turns), tally.off_tie, tally.worst,
                    textures ? "; texture identical" : "");
        for (bool textured : {false, true}) {
            reportHardware(hardware_tally[textured], what + ", " + kUnitStorage[textured], canvas_format);
            reportOutsideRule(outside_tally[textured], what + ", " + kUnitStorage[textured]);
        }
    }
}

// The seam between the two entries: under an identity transform the affine entry, which samples
// every luma position of every layer, must draw a filtered packed layer as the filter entry draws it
// plain. Whole-pixel crops and boxes of even origin and size, so the box's edge cuts no chroma block
// (the affine entry blends a cut block by its coverage, the plain path does not). The positions are
// the same but for the map's fused arithmetic, so a sample may land a code apart at a rounding tie,
// luma or chroma, under every filter; that holds an opaque layer's chroma under area on an SDR
// canvas, which the filter entry takes in one sample per block, to the mean of the samples per
// position, also where the shrink's rounded-up factor is odd (2.5, 4.5 and 10.7:1).
static void verifyIdentityAffine(const Packed &src, bool blend, const Format &canvas_format, int transfer) {
    static const Geometry seams[] = {
        {"8:1 shrink", 0, 0, 480, 288, 10, 10, 60, 36},
        {"3:1 shrink", 0, 0, 480, 288, 100, 40, 160, 96},
        {"crop, 2x enlarge", 100, 60, 128, 72, 16, 0, 256, 144},
        {"2.5:1 shrink", 0, 0, 480, 288, 4, 2, 192, 116},
        {"4.5:1 shrink", 0, 0, 480, 288, 32, 6, 106, 64},
        {"10.7:1 shrink", 0, 0, 480, 288, 300, 100, 44, 28},
    };
    for (const Filter &filter : packed_filters) {
        size_t samples[2] = {0, 0}, differing[2] = {0, 0};
        for (const Geometry &g : seams) {
            const std::string what = std::string(src.name) + (blend ? " blended" : " opaque") + " -> " + canvas_format.name +
                                     ", " + filter.name + ", " + g.name;
            Canvas plain(canvas_format, 512, 288), affine(canvas_format, 512, 288);
            plain.transfer = affine.transfer = transfer;
            plain.draw(composite_planes_rgb_filter, {packedEntry(src, blend, false, g, canvas_format, filter.code, filter.param)});
            affine.draw(composite_planes_affine,
                        {packedAffineEntry(src, blend, false, {double(g.cx), double(g.cy), double(g.cw), double(g.ch)},
                                           {double(g.dx), double(g.dy), double(g.dw), double(g.dh)}, 0., canvas_format, filter)});
            for (int p = 0; p < 2; ++p)
                for (int y = 0; y < (p ? plain.uv_rows : plain.height); ++y)
                    for (int x = 0; x < (p ? plain.width / 2 : plain.width); ++x)
                        for (int c = 0; c < (p ? 2 : 1); ++c) {
                            const int distance = std::abs(affine.code(p, x, y, c) - plain.code(p, x, y, c));
                            if (distance > 1)
                                throw std::runtime_error(what + ": identity affine draws plane " + std::to_string(p) + " " +
                                                         std::to_string(x) + "," + std::to_string(y) + " " +
                                                         std::to_string(distance) + " codes from the plain layer");
                            if (plain.code(p, x, y, c) == plain.clearCode(p) && !distance) continue;
                            ++samples[p];
                            if (distance) ++differing[p];
                        }
        }
        const std::string what = std::string(src.name) + (blend ? " blended" : " opaque") + " -> " + canvas_format.name + " (" +
                                 (transfer == 2 ? "sdr" : "hlg") + "), identity affine vs plain, " + filter.name;
        for (int p = 0; p < 2; ++p)
            if (differing[p] * 100 > samples[p])
                throw std::runtime_error(what + ": " + std::to_string(differing[p]) + " of " + std::to_string(samples[p]) +
                                         (p ? " chroma" : " luma") + " samples differ, more than rounding ties explain");
        std::printf("PASS %s: %zu of %zu luma and %zu of %zu chroma samples a code apart in %zu geometries\n", what.c_str(),
                    differing[0], samples[0], differing[1], samples[1], std::size(seams));
    }
}

// What linear light is for: one-pixel light strokes on a dark page keep their weight when the page
// shrinks to a thumbnail. Averaged as sRGB codes, a stroke covering an eighth of a sample's area
// adds an eighth of its code; in linear light it adds an eighth of its light, which is a much
// higher code. No sample may come out darker (the transfer is convex), and the strokes' cells must
// be clearly brighter, or the flag does nothing.
static void verifyLinearLightWeight(const Packed &src) {
    const Geometry &g = packed_geometries[0];
    for (const Filter &filter : {packed_filters[0], packed_filters[1]}) {
        Canvas off(NV12, 512, 288), on(NV12, 512, 288);
        off.transfer = on.transfer = 2;
        off.draw(composite_planes_rgb_filter, {packedEntry(src, false, false, g, NV12, filter.code, filter.param)});
        on.draw(composite_planes_linear_light, {packedEntry(src, false, false, g, NV12, filter.code, filter.param, false, true)});
        double sum_off = 0, sum_on = 0;
        for (int y = g.dy; y < g.dy + g.dh; ++y)
            for (int x = g.dx; x < g.dx + g.dw; ++x) {
                if (on.code(0, x, y, 0) < off.code(0, x, y, 0))
                    throw std::runtime_error(std::string("linear light, ") + filter.name + ": luma " + std::to_string(x) + "," +
                                             std::to_string(y) + " is darker than averaged as codes");
                sum_off += off.code(0, x, y, 0);
                sum_on += on.code(0, x, y, 0);
            }
        const double n = double(g.dw) * g.dh, gain = (sum_on - sum_off) / n;
        if (gain < 10.)
            throw std::runtime_error(std::string("linear light, ") + filter.name + ": light strokes on dark gained only " +
                                     std::to_string(gain) + " luma codes on average");
        std::printf("PASS linear light, %-14s light strokes on dark at 8:1: mean luma %.1f averaged as codes, %.1f in linear "
                    "light; no sample darker\n", filter.name, sum_off / n, sum_on / n);
    }
}

static void verifyPacked(std::mt19937 &rng) {
    auto noise = [&](bool premultiplied, int step) {
        return [&rng, premultiplied, step](int, int, unsigned char *px) {
            for (int k = 0; k < step; ++k) px[k] = static_cast<unsigned char>(rng());
            if (step == 4 && premultiplied)   // valid premultiplied: no colour above its alpha
                for (int k : {0, 1, 2}) px[k] = static_cast<unsigned char>(px[k] % (px[3] + 1));
        };
    };
    Packed rgb24("rgb24", 480, 288, 3, false, noise(false, 3)), straight("bgra", 480, 288, 4, false, noise(false, 4)),
        premultiplied("bgra premultiplied", 480, 288, 4, true, noise(true, 4));
    // Red glyph-like strokes on transparent black, with fully transparent and fully opaque areas.
    Packed edge("bgra red strokes on transparent black", 480, 288, 4, false, [](int x, int y, unsigned char *px) {
        const bool on = (x / 3 + y / 5) % 4 == 0 || (x > 300 && y < 100);
        px[0] = px[1] = 0;
        px[2] = on ? 230 : 0;
        px[3] = on ? 255 : (x < 40 ? 0 : (x * 7 + y) % 64 == 0 ? 128 : 0);
    });
    // An opaque page: dark one- and two-pixel strokes on white, a colour ramp and a flat panel.
    Packed page("bgra page", 480, 288, 4, false, [](int x, int y, unsigned char *px) {
        const bool stroke = y < 200 && ((x % 7 == 0 && (y / 9) % 2 == 0) || (y % 11 < 2 && (x / 13) % 3 == 0));
        const bool panel = x > 320 && y > 220;
        px[0] = stroke ? 20 : panel ? 180 : y < 200 ? 255 : static_cast<unsigned char>(x * 255 / 479);
        px[1] = stroke ? 20 : panel ? 60 : y < 200 ? 255 : static_cast<unsigned char>(255 - x * 255 / 479);
        px[2] = stroke ? 30 : panel ? 30 : y < 200 ? 255 : static_cast<unsigned char>(y * 255 / 287);
        px[3] = 255;
    });
    // The texture unit's worst case: every tap straddles a black and a white texel.
    Packed checker("bgra 1-px checker", 480, 288, 4, false, [](int x, int y, unsigned char *px) {
        px[0] = px[1] = px[2] = (x + y) % 2 ? 255 : 0;
        px[3] = 255;
    });
    // The same for a premultiplied key: every tap straddles an opaque white and a transparent texel,
    // so the unit's weights move its colour and its alpha together.
    Packed keyed_checker("bgra premultiplied 1-px checker", 480, 288, 4, true, [](int x, int y, unsigned char *px) {
        px[0] = px[1] = px[2] = px[3] = (x + y) % 2 ? 255 : 0;
    });
    // The same in colours of opposite chroma, for the chroma samples.
    Packed colour_checker("bgra 1-px colour checker", 480, 288, 4, false, [](int x, int y, unsigned char *px) {
        px[0] = px[2] = (x + y) % 2 ? 255 : 0;
        px[1] = (x + y) % 2 ? 0 : 255;
    });
    // What linear light is for: light one- and two-pixel strokes on a dark page.
    Packed night("bgra light strokes on dark", 480, 288, 4, false, [](int x, int y, unsigned char *px) {
        const bool stroke = (x % 7 == 0 && (y / 9) % 2 == 0) || (y % 11 < 2 && (x / 13) % 3 == 0);
        px[0] = stroke ? 235 : 24;
        px[1] = stroke ? 235 : 18;
        px[2] = stroke ? 230 : 16;
        px[3] = 255;
    });
    struct Run { const Format *canvas; int transfer; };
    // P210: a chroma block is one luma row high, so the interleaved grid alternates the planes' rows.
    for (const Run &run : {Run{&NV12, 2}, Run{&P010, 0}, Run{&P210, 2}}) {
        verifyPackedFilters(page, false, *run.canvas, run.transfer);
        verifyPackedFilters(checker, false, *run.canvas, run.transfer);
        verifyPackedFilters(colour_checker, false, *run.canvas, run.transfer);
        verifyPackedFilters(rgb24, false, *run.canvas, run.transfer);
        verifyPackedFilters(straight, false, *run.canvas, run.transfer);   // bgr0-like: alpha ignored
        verifyPackedFilters(straight, true, *run.canvas, run.transfer);
        verifyPackedFilters(premultiplied, true, *run.canvas, run.transfer);
        verifyPackedFilters(keyed_checker, true, *run.canvas, run.transfer);
        verifyPackedFilters(edge, true, *run.canvas, run.transfer);
        verifyAffinePacked(page, false, *run.canvas, run.transfer);
        verifyAffinePacked(checker, false, *run.canvas, run.transfer);
        verifyAffinePacked(rgb24, false, *run.canvas, run.transfer);
        verifyAffinePacked(straight, true, *run.canvas, run.transfer);
        verifyAffinePacked(premultiplied, true, *run.canvas, run.transfer);
        verifyAffinePacked(keyed_checker, true, *run.canvas, run.transfer);
        verifyIdentityAffine(page, false, *run.canvas, run.transfer);
        verifyIdentityAffine(rgb24, false, *run.canvas, run.transfer);
        verifyIdentityAffine(straight, true, *run.canvas, run.transfer);
        verifyIdentityAffine(premultiplied, true, *run.canvas, run.transfer);
        // Averaged in linear light: opaque pages from every storage, and keys of both alpha kinds.
        for (const Packed *opaque : {&night, &page, &checker, &rgb24, &straight}) verifyPackedFilters(*opaque, false, *run.canvas, run.transfer, true);
        for (const Packed *key : {&straight, &premultiplied, &edge}) verifyPackedFilters(*key, true, *run.canvas, run.transfer, true);
    }
    verifyTransparentEdge(edge);
    verifyLinearLightWeight(night);
}

// Median and 90th percentile of 200 launches of one full-canvas layer (table already on the device).
static void timeLayer(const char *label, const Frame &source, const Format &canvas_format, int cw, int ch,
                      Kernel kernel, const Filter &filter, bool arrays, bool hardware = false) {
    Canvas canvas(canvas_format, cw, ch);
    canvas.upload({entry({&source, 0, 0, source.width, source.height, 0, 0, cw, ch, filter.code, filter.param},
                         canvas_format, arrays, hardware)});
    CUevent start, stop;
    check(cuEventCreate(&start, CU_EVENT_DEFAULT), "event");
    check(cuEventCreate(&stop, CU_EVENT_DEFAULT), "event");
    for (int i = 0; i < 20; ++i) canvas.launch(kernel, 1);
    check(cuCtxSynchronize(), "warm up");
    std::vector<float> ms;
    for (int i = 0; i < 200; ++i) {
        check(cuEventRecord(start, nullptr), "record");
        canvas.launch(kernel, 1);
        check(cuEventRecord(stop, nullptr), "record");
        check(cuEventSynchronize(stop), "wait");
        float elapsed = 0;
        check(cuEventElapsedTime(&elapsed, start, stop), "elapsed");
        ms.push_back(elapsed);
    }
    std::sort(ms.begin(), ms.end());
    std::printf("%-48s %-22s median %.3f ms  p90 %.3f ms\n", label, filter.name, ms[ms.size() / 2], ms[ms.size() * 9 / 10]);
    cuEventDestroy(start);
    cuEventDestroy(stop);
}

static void timings(std::mt19937 &rng) {
    static const Filter plain{"bilinear, plain entry", AVP_RECT_FILTER_BILINEAR, 0.f};
    {   // A 10-bit frame onto an 8-bit canvas, next to the same-depth copy the plain entry draws.
        Frame deep(P010, 1920, 1080, rng);
        for (bool arrays : {false, true}) {
            const std::string storage = arrays ? " array" : " linear";
            timeLayer(("1920x1080 p010 -> p010 1:1" + storage).c_str(), deep, P010, 1920, 1080,
                      arrays ? composite_planes_yuv_array : composite_planes_yuv, plain, arrays);
            timeLayer(("1920x1080 p010 -> nv12 1:1" + storage).c_str(), deep, NV12, 1920, 1080,
                      filterKernel(filters[0], arrays), filters[0], arrays);
            for (const Filter &filter : filters)
                if (filter.code == AVP_RECT_FILTER_BILINEAR || filter.code == AVP_RECT_FILTER_MULTISAMPLE4)
                    timeLayer(("1920x1080 p010 -> nv12 640x360" + storage).c_str(), deep, NV12, 640, 360,
                              filterKernel(filter, arrays), filter, arrays);
        }
    }
    struct Case { const char *name; int sw, sh, cw, ch; };
    for (const Case &c : {Case{"1920x1080 -> 640x360", 1920, 1080, 640, 360}, Case{"1280x720 -> 1920x1080", 1280, 720, 1920, 1080}})
        for (const Format *format : {&NV12, &P010}) {
            Frame source(*format, c.sw, c.sh, rng);
            for (bool arrays : {false, true}) {
                const std::string label = std::string(c.name) + " " + format->name + (arrays ? " array" : " linear");
                timeLayer(label.c_str(), source, *format, c.cw, c.ch,
                          arrays ? composite_planes_yuv_array : composite_planes_yuv, plain, arrays);
                for (const Filter &filter : filters) {
                    timeLayer(label.c_str(), source, *format, c.cw, c.ch, filterKernel(filter, arrays), filter, arrays);
                    if (arrays && (filter.code == AVP_RECT_FILTER_MULTISAMPLE8 || filter.code == AVP_RECT_FILTER_AREA))
                        timeLayer((label + ", texture unit").c_str(), source, *format, c.cw, c.ch,
                                  composite_planes_yuv_unit_filter, filter, true, true);
                }
            }
        }
}

int main(int argc, char **argv) {
    const bool timing_only = argc > 1 && std::string(argv[1]) == "--timings";
    CUcontext context = nullptr;
    try {
        check(cuInit(0), "initialize CUDA");
        check(cuDevicePrimaryCtxRetain(&context, 0), "retain primary context");
        check(cuCtxSetCurrent(context), "set context");
        std::mt19937 rng(20261005);
        if (!timing_only) {
            verifyRuleGeometries();
            CUdeviceptr key = 0;
            std::vector<unsigned char> rgba(32 * 32 * 4);
            for (auto &value : rgba) value = static_cast<unsigned char>(rng());
            check(cuMemAlloc(&key, rgba.size()), "allocate RGBA key");
            check(cuMemcpyHtoD(key, rgba.data(), rgba.size()), "upload RGBA key");
            {
                Frame nv12(NV12, 240, 144, rng), p010(P010, 240, 144, rng), p210(P210, 240, 144, rng);
                const std::pair<const Frame *, const Format *> pairs[] = {
                    {&nv12, &NV12}, {&p010, &P010}, {&p210, &P210}, {&nv12, &P010}, {&nv12, &P210}, {&p010, &P210}, {&nv12, &NV16}};
                const Frame *deeper[] = {&p010, &p210};   // on an NV12 canvas
                for (const Frame *source : deeper) verifyDemoteCopy(*source, NV12);
                for (const auto &[source, canvas_format] : pairs) verifyFilters(*source, *canvas_format);
                for (const Frame *source : deeper) verifyFilters(*source, NV12);
                // The texture unit's worst case, as for packed layers: every tap straddles the lowest
                // and the highest code. Same depth, promoted and demoted.
                auto checker = [](const Format &format) {
                    return [&format](int plane, int x, int y) {
                        return ((plane ? x / 2 : x) + y) % 2 ? (256 << (format.depth - 8)) - 1 : 0;
                    };
                };
                const Frame nv12_checker(NV12, 240, 144, checker(NV12)), p010_checker(P010, 240, 144, checker(P010)),
                    p210_checker(P210, 240, 144, checker(P210));
                for (const auto &[source, canvas_format] : std::initializer_list<std::pair<const Frame *, const Format *>>{
                         {&nv12_checker, &NV12}, {&p010_checker, &P010}, {&p210_checker, &P210}, {&nv12_checker, &P010},
                         {&p010_checker, &NV12}, {&nv12_checker, &NV16}})
                    verifyFilters(*source, *canvas_format, "1-px checker");
                for (const auto &[source, canvas_format] : pairs) verifyEntries(*source, *source, *canvas_format, key);
                for (const Frame *source : deeper) verifyEntries(*source, nv12, NV12, key);
            }
            verifyPacked(rng);
            check(cuMemFree(key), "release RGBA key");
        }
        timings(rng);
        check(cuDevicePrimaryCtxRelease(0), "release context");
        std::cout << (timing_only ? "TIMINGS DONE\n" : "ALL PASS\n");
        return 0;
    } catch (const std::exception &error) {
        std::cerr << "FAIL: " << error.what() << '\n';
        if (context) cuDevicePrimaryCtxRelease(0);
        return 1;
    }
}
