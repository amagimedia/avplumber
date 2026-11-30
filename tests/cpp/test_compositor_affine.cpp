// Layer transform geometry: the inverse affine per plane, its bounds and taps, the parser's
// rotation/pivot/sub-pixel crop, and how resolveDrawOps keeps a transformed layer whole.
#include "mixer/primitives/compositor_affine.hpp"
#include "mixer/primitives/compositor_layers.hpp"
#include "nodes/hwaccel/cuda_rect_entries.h"
#include <cassert>
#include <cmath>
#include <stdexcept>

void print_stack_trace() {}

using namespace avp::mixer;

static bool near(double a, double b, double eps = 1e-4) { return std::fabs(a - b) <= eps; }
static bool sameRect(const Rect &a, const Rect &b) { return a.x == b.x && a.y == b.y && a.w == b.w && a.h == b.h; }
static bool sameBox(const RectF &a, const Rect &b) { return a.x == b.x && a.y == b.y && a.w == b.w && a.h == b.h; }

static LayerTransform transform(RectF crop, RectF box, double deg = 0, Rect clip = {0, 0, 1920, 1080}) {
    LayerTransform t;
    t.crop = t.edges = crop;
    t.box = box;
    t.rotation_deg = deg;
    t.pivot_x = box.x + box.w / 2.;
    t.pivot_y = box.y + box.h / 2.;
    t.clip = clip;
    return t;
}
static AffinePlane luma(const LayerTransform &t) {
    auto p = affinePlane(t, 0, 0, 0, 0);
    assert(p);
    return *p;
}
// Source continuous coordinates of the centre of destination sample (X, Y).
static std::pair<double, double> at(const AffinePlane &p, int X, int Y) {
    return {p.m[0] * (X + .5) + p.m[1] * (Y + .5) + p.m[2], p.m[3] * (X + .5) + p.m[4] * (Y + .5) + p.m[5]};
}
static LayerSpec parse(const char *json, LayerSpec out = {}) {
    parseLayerFromJson(Parameters::parse(json), out);
    return out;
}
static bool throws(const char *json) {
    try { parse(json); } catch (const std::exception &) { return true; }
    return false;
}

static void identity_is_the_unit_matrix() {
    const auto p = luma(transform({0, 0, 1920, 1080}, {0, 0, 1920, 1080}));
    const float unit[6] = {1, 0, 0, 0, 1, 0};
    for (int i = 0; i < 6; ++i) assert(p.m[i] == unit[i]);
    assert(p.edge[0] == 0 && p.edge[1] == 0 && p.edge[2] == 1920 && p.edge[3] == 1080);
    assert(p.aa[0] == 1 && p.aa[1] == 1);
    assert(sameRect(p.bounds, {0, 0, 1920, 1080}));
    assert(sameRect(p.taps, {0, 0, 1920, 1080}));
}

static void subpixel_crop_scales_and_offsets() {
    const auto p = luma(transform({100.5, 50.25, 960, 540}, {0, 0, 1920, 1080}));
    assert(p.m[0] == .5f && p.m[4] == .5f && p.m[1] == 0 && p.m[3] == 0);
    assert(p.m[2] == 100.5f && p.m[5] == 50.25f);
    assert(p.aa[0] == 2 && p.aa[1] == 2);
    assert(p.footprint[0] == .5f && p.footprint[1] == .5f);
    assert(sameRect(p.taps, {100, 50, 961, 541}));
}

static void quarter_turns_are_exact() {
    for (double deg : {90., 180., 270.}) {
        const auto p = luma(transform({0, 0, 512, 512}, {100, 100, 512, 512}, deg));
        for (int i : {0, 1, 3, 4}) assert(p.m[i] == 0 || p.m[i] == 1 || p.m[i] == -1);
        assert(sameRect(p.bounds, {99, 99, 514, 514}));
        if (deg == 90) {
            const auto [u, v] = at(p, 100, 100);
            assert(u == .5 && v == 511.5);   // clockwise: the crop's bottom-left lands top-left
        }
    }
}

static void flips_mirror_the_crop_about_its_centre() {
    // The crop 100..300 x 50..150 drawn 1:1 at the origin: flipped, the box's left reads the crop's right.
    auto t = transform({100, 50, 200, 100}, {0, 0, 200, 100});
    t.flip_h = true;
    auto p = luma(t);
    assert(at(p, 0, 0) == std::make_pair(299.5, 50.5) && at(p, 199, 99) == std::make_pair(100.5, 149.5));
    assert(p.aa[0] == 1 && p.aa[1] == 1 && sameRect(p.bounds, {0, 0, 201, 101}) && sameRect(p.taps, {100, 50, 200, 100}));
    t.flip_h = false;
    t.flip_v = true;
    p = luma(t);
    assert(at(p, 0, 0) == std::make_pair(100.5, 149.5));
    // Both flips are the half turn about the box's centre.
    t.flip_h = true;
    const auto both = luma(t), turned = luma(transform({100, 50, 200, 100}, {0, 0, 200, 100}, 180));
    for (int i = 0; i < 6; ++i) assert(near(both.m[i], turned.m[i]));
    // The flip is of the picture, before the rotation: a quarter turn of the mirror image puts the
    // crop's top-right corner, not its top-left, at the box's top-right.
    auto q = transform({0, 0, 512, 512}, {100, 100, 512, 512}, 90);
    q.flip_h = true;
    assert(at(luma(q), 611, 100) == std::make_pair(511.5, .5));
    // Chroma planes conjugate the flipped map as they do any other.
    const auto y = luma(q), nv12 = *affinePlane(q, 1, 1, 1, 1);
    for (int i : {0, 1, 3, 4}) assert(nv12.m[i] == y.m[i]);
    assert(near(nv12.m[2], y.m[2] / 2) && near(nv12.m[5], y.m[5] / 2));
}

static void pivot_default_is_the_box_centre() {
    const RectF box{600, 600, 512, 512};
    const Rect clip{0, 0, 3000, 3000};
    assert(sameRect(luma(transform({0, 0, 512, 512}, box, 180, clip)).bounds, {599, 599, 514, 514}));
    auto t = transform({0, 0, 512, 512}, box, 180, clip);
    t.pivot_x = 600;
    t.pivot_y = 600;
    assert(sameRect(luma(t).bounds, {87, 87, 514, 514}));
}

static void plane_matrices_conjugate_subsampling() {
    const auto t = transform({0, 0, 512, 512}, {100, 100, 512, 512}, 90);
    const auto y = luma(t);
    const auto nv12 = *affinePlane(t, 1, 1, 1, 1);
    for (int i : {0, 1, 3, 4}) assert(nv12.m[i] == y.m[i]);
    assert(near(nv12.m[2], y.m[2] / 2) && near(nv12.m[5], y.m[5] / 2));
    const auto p210 = *affinePlane(t, 1, 0, 1, 0);
    assert(p210.m[0] == y.m[0] && p210.m[4] == y.m[4]);
    assert(near(p210.m[1], y.m[1] / 2) && near(p210.m[3], y.m[3] * 2));
    assert(near(p210.m[2], y.m[2] / 2) && near(p210.m[5], y.m[5]));
    // A P210 source (chroma rows at full height) on an NV12 canvas (half height): both factors.
    const auto mixed = *affinePlane(t, 1, 1, 1, 0);
    assert(near(mixed.m[3], y.m[3] * 2) && near(mixed.m[4], y.m[4] * 2));
    assert(near(mixed.m[0], y.m[0]) && near(mixed.m[1], y.m[1]));
}

static void bounds_clip_to_the_clip_rect() {
    const RectF box{-200, 300, 800, 450};
    const auto t = transform({0, 0, 1920, 1080}, box, 30);
    const auto p = luma(t);
    assert(p.bounds.x >= 0 && p.bounds.y >= 0 && p.bounds.x + p.bounds.w <= 1920 && p.bounds.y + p.bounds.h <= 1080);
    const double c = std::cos(M_PI / 6), s = std::sin(M_PI / 6), px = t.pivot_x, py = t.pivot_y;
    for (auto [x, y] : {std::pair{box.x, box.y}, {box.x + box.w, box.y}, {box.x, box.y + box.h}, {box.x + box.w, box.y + box.h}}) {
        const double X = px + c * (x - px) - s * (y - py), Y = py + s * (x - px) + c * (y - py);
        if (X < 0 || Y < 0 || X > 1920 || Y > 1080) continue;
        assert(X >= p.bounds.x && Y >= p.bounds.y && X <= p.bounds.x + p.bounds.w && Y <= p.bounds.y + p.bounds.h);
    }
}

static void edges_clamp_but_mapping_does_not() {
    auto t = transform({0, -40, 1920, 1080}, {0, 0, 1920, 1080});
    const auto unclamped = luma(t);
    t.edges = {0, 0, 1920, 1040};
    const auto clamped = luma(t);
    assert(clamped.edge[1] == 0 && clamped.edge[3] == 1040);
    for (int i = 0; i < 6; ++i) assert(clamped.m[i] == unclamped.m[i]);
}

static void needs_transform_only_for_rotation_or_fractions() {
    assert(!needsTransform(parse(R"({"crop":{"x":100,"y":0,"w":10,"h":10}})")));
    assert(!needsTransform(parse(R"({"rotation_deg":360})")));
    assert(normalizedRotation(-180) == 180 && normalizedRotation(540) == 180 && normalizedRotation(-90) == -90);
    assert(needsTransform(parse(R"({"rotation_deg":-180})")));
    assert(needsTransform(parse(R"({"rotation_deg":0.001})")));
    assert(needsTransform(parse(R"({"crop":{"x":100.5,"y":0,"w":10,"h":10}})")));
    assert(needsTransform(parse(R"({"flip_h":true})")) && needsTransform(parse(R"({"flip_v":true})")));
    assert(!needsTransform(parse(R"({"flip_h":false,"flip_v":false})")));
}

static void parse_follows_the_geometry_rule() {
    const auto rotated = parse(R"({"rotation_deg":30,"pivot_x":10,"pivot_y":20})");
    assert(rotated.rotation_deg == 30 && rotated.pivot_set && rotated.pivot_x == 10 && rotated.pivot_y == 20);
    // metadata_without_rotation_resets_it
    const auto again = parse(R"({"dst_x":4})", rotated);
    assert(again.rotation_deg == 0 && !again.pivot_set);
    assert(throws(R"({"pivot_x":10})"));
    assert(throws(R"({"rotation_deg":"x"})"));
    LayerSpec inf;
    inf.rotation_deg = 0;
    bool threw = false;
    try { normalizedRotation(INFINITY); } catch (const std::exception &) { threw = true; }
    assert(threw);
    const auto exact = parse(R"({"crop":{"x":100.5,"y":2,"w":10,"h":4}})");
    assert(exact.crop_x == 100 && exact.crop_w == 11 && exact.crop_y == 2 && exact.crop_h == 4);
    assert(exact.crop_exact && exact.crop_exact->x == 100.5 && exact.crop_exact->w == 10);
    assert(!parse(R"({"crop":{"x":100,"y":2,"w":10,"h":4}})").crop_exact);
    assert(throws(R"({"crop":{"x":100.5,"y":2}})"));   // a fractional crop needs its size
    const auto flipped = parse(R"({"flip_h":true,"flip_v":true})");
    assert(flipped.flip_h && flipped.flip_v && !(flipped == LayerSpec{}));
    const auto unflipped = parse(R"({"dst_x":4})", flipped);   // omitted: none
    assert(!unflipped.flip_h && !unflipped.flip_v);
    assert(throws(R"({"flip_h":1})") && throws(R"({"flip_v":"yes"})"));
}


static std::vector<DrawOp> resolve(const char *json, const av::VideoFrame &frame, int w = 1920, int h = 1080) {
    return resolveDrawOps({&frame}, parseLayersArray(Parameters::parse(json)), w, h, AV_PIX_FMT_NV12);
}

static void flipped_layer_resolves_through_the_transform(const av::VideoFrame &frame) {
    const auto ops = resolve(R"([{"dst_x":960,"dst_y":0,"dst_w":960,"dst_h":540,"flip_h":true}])", frame);
    assert(ops[0].src && ops[0].transform && ops[0].transform->flip_h && !ops[0].transform->flip_v);
    const auto &t = *ops[0].transform;
    assert(sameBox(t.box, {960, 0, 960, 540}) && t.crop.w == 1920 && t.rotation_deg == 0);
    const auto plain = resolve(R"([{"dst_x":960,"dst_y":0,"dst_w":960,"dst_h":540}])", frame);
    assert(!plain[0].transform && !(ops[0] == plain[0]));
    assert(describeDrawOps(ops).find("flip_h") != std::string::npos);
}

static void rotated_layer_keeps_its_crop_whole(const av::VideoFrame &frame) {
    const auto ops = resolve(R"([{"dst_x":-480,"dst_y":0,"dst_w":960,"dst_h":540,"rotation_deg":45}])", frame);
    assert(ops[0].src && ops[0].transform);
    const auto &t = *ops[0].transform;
    assert(t.crop.x == 0 && t.crop.y == 0 && t.crop.w == 1920 && t.crop.h == 1080);
    assert(sameBox(t.box, {-480, 0, 960, 540}) && t.rotation_deg == 45);
    const auto &l = ops[0].layer;
    assert(l.dst_x == 0 && l.dst_y >= 0 && l.dst_w > 0 && l.dst_x + l.dst_w <= 1920);
    // The same layer unrotated is cut in proportion as before: half the box, half the source.
    const auto plain = resolve(R"([{"dst_x":-480,"dst_y":0,"dst_w":960,"dst_h":540}])", frame);
    assert(!plain[0].transform);
    const auto &q = plain[0].layer;
    assert(q.dst_x == 0 && q.dst_w == 480 && q.crop_x == 960 && q.crop_w == 960 && q.crop_h == 1080);
}

static void rotated_tile_layer_clips_to_its_tile(const av::VideoFrame &frame) {
    const auto ops = resolve(R"([{"dst_x":0,"dst_y":0,"dst_w":1920,"dst_h":1080,"rotation_deg":20,
        "tile":{"x":960,"y":0,"w":960,"h":540},"scene_canvas":{"w":1920,"h":1080}}])", frame);
    assert(ops[0].src && ops[0].transform);
    const auto &t = *ops[0].transform;
    assert(sameRect(t.clip, {960, 0, 960, 540}));
    assert(sameBox(t.box, {960, 0, 960, 540}));
    assert(near(t.pivot_x, 1440) && near(t.pivot_y, 270));
    const auto &l = ops[0].layer;
    assert(l.dst_x >= 960 && l.dst_y >= 0 && l.dst_x + l.dst_w <= 1920 && l.dst_y + l.dst_h <= 540);
}

static void drawop_equality_sees_the_transform(const av::VideoFrame &frame) {
    const auto a = resolve(R"([{"dst_w":960,"dst_h":540,"rotation_deg":10}])", frame);
    const auto b = resolve(R"([{"dst_w":960,"dst_h":540,"rotation_deg":11}])", frame);
    assert(a[0] == a[0] && !(a[0] == b[0]));
}

static void transformed_op_never_copies_the_whole_frame(const av::VideoFrame &frame) {
    const auto ops = resolve(R"([{"dst_w":1920,"dst_h":1080,"crop":{"x":0.25,"y":0,"w":1920,"h":1080}}])", frame);
    assert(ops[0].transform && !copiesWholeFrame(ops, 1920, 1080));
}

static void source_boundary_keeps_the_mapping(const av::VideoFrame &frame) {
    for (double angle : {0., 30., 90.}) {
        auto layer = parse(R"({"crop":{"x":100.25,"y":20,"w":1400,"h":900},
            "dst_w":1080,"dst_h":720,"crop_subpixel":true})");
        layer.rotation_deg = angle;
        const auto whole = resolveDrawOps({&frame}, {layer}, 1080, 1920, AV_PIX_FMT_NV12);
        layer.source_clip = RectF{800.5, 100.25, 600, 600};
        const auto clipped = resolveDrawOps({&frame}, {layer}, 1080, 1920, AV_PIX_FMT_NV12);
        assert(clipped[0].src && clipped[0].transform);
        const auto &t = *clipped[0].transform;
        assert(t.crop == whole[0].transform->crop && t.box == whole[0].transform->box);
        assert((t.edges == RectF{800.5, 100.25, 600, 600}));
        for (int sub : {0, 1}) {
            const auto a = *affinePlane(*whole[0].transform, sub, sub, sub, sub);
            const auto b = *affinePlane(t, sub, sub, sub, sub);
            for (int i = 0; i < 6; ++i) assert(a.m[i] == b.m[i]);
            assert(b.edge[0] == float(800.5 / (1 << sub)));
            assert(b.edge[3] == float(700.25 / (1 << sub)));
        }
        assert(!(whole[0] == clipped[0]));
    }
    assert(!resolve(R"([{"source_clip":{"x":2000,"y":0,"w":100,"h":100}}])", frame)[0].src);
    const auto bounded = resolve(R"([{"source_clip":{"x":-100,"y":-100,"w":3000,"h":2000}}])", frame);
    assert((bounded[0].transform->edges == RectF{0, 0, 1920, 1080}));
    assert(!copiesWholeFrame(bounded, 1920, 1080));
    auto clipped = parse(R"({"source_clip":{"x":800,"y":100,"w":600,"h":600}})");
    assert(needsTransform(clipped));
    assert(!parse("{}", clipped).source_clip);
    assert(!parse(R"({"source_clip":null})", clipped).source_clip);
    assert(throws(R"({"source_clip":{"x":0,"y":0,"w":0,"h":10}})"));
    assert(throws(R"({"source_clip":{"x":0,"y":0,"w":10,"h":-1}})"));
    assert(throws(R"({"source_clip":{"x":1e308,"y":0,"w":1e308,"h":1}})"));
    assert(throws(R"({"source_clip":{"x":0,"y":0}})"));

    av::VideoFrame padded(AV_PIX_FMT_NV12, 1920, 1080);
    padded.raw()->crop_left = 16;
    padded.raw()->crop_top = 8;
    const auto visible = resolve(R"([{"source_clip":{"x":800,"y":100,"w":600,"h":600}}])", padded);
    assert((visible[0].transform->edges == RectF{816, 108, 600, 600}));
}

// The chain before the affine entries and before composite_planes_filter was split, verbatim:
// tables without an affine layer keep it, except those it sent to Filter (entry_selection).
static CompositeEntry before(const TableKinds &k, int planes) {
    return planes == 1 ? CompositeEntry::Packed4
        : k.filter ? (k.rgb || k.wide ? CompositeEntry::Filter
                      : k.array ? CompositeEntry::YuvArrayFilter : CompositeEntry::YuvFilter)
        : k.fade ? (k.array ? CompositeEntry::OpacityArray : CompositeEntry::Opacity)
        : k.rgb ? (k.array ? CompositeEntry::Array : CompositeEntry::Full)
        : k.array ? CompositeEntry::YuvArray : CompositeEntry::Yuv;
}

static void entry_selection() {
    for (int bits = 0; bits < 256; ++bits) {
        TableKinds k;
        k.rgb = bits & 1; k.fade = bits & 2; k.array = bits & 4; k.filter = bits & 8; k.wide = bits & 16;
        k.rgb_filter = bits & 32; k.linear_light = bits & 64; k.unit_taps = bits & 128;
        if (k.rgb_filter && !(k.rgb && k.filter)) continue;   // a filtered packed layer sets all three
        if (k.linear_light && !k.rgb_filter) continue;        // only a filtered packed layer is averaged in linear light
        // Filtering textures for CUarray planes only under 8 samples or area.
        if (k.unit_taps && !(k.array && k.filter && k.wide)) continue;
        for (int planes : {1, 2}) {
            // The one entry that drew every filter on every kind is now five: packed layers under
            // a filter, the same averaged in linear light, packed layers all bilinear, no packed
            // layer with and without CUarray planes' texture-unit taps. Nothing else moved.
            CompositeEntry want = before(k, planes);
            if (want == CompositeEntry::Filter)
                want = k.linear_light ? CompositeEntry::LinearLight : k.rgb_filter ? CompositeEntry::RgbFilter
                     : k.rgb ? CompositeEntry::Filter
                     : k.unit_taps ? CompositeEntry::YuvUnitFilter : CompositeEntry::YuvWideFilter;
            assert(compositeEntry(k, planes) == want);
        }
        // A table with an alpha layer (yuva) takes the alpha entries whatever else it holds: under a
        // filter, YuvaFilter unless it also holds a transformed, packed or faded layer, which only the
        // flatten pair draws with it. An alpha canvas (alpha_out) takes the flatten pair or its lean
        // twin. Neither changes a table without them (above).
        for (bool affine : {false, true}) {
            TableKinds alpha = k;
            alpha.affine = affine;
            alpha.yuva = true;
            assert(compositeEntry(alpha, 1) == CompositeEntry::Packed4);
            assert(compositeEntry(alpha, 2) == (k.filter && !affine && !k.rgb && !k.fade ? CompositeEntry::YuvaFilter
                                                 : affine || k.filter ? CompositeEntry::Flatten
                                                 : k.rgb || k.fade ? CompositeEntry::YuvaRgb : CompositeEntry::Yuva));
            for (bool yuva : {false, true}) {
                alpha.yuva = yuva;
                alpha.alpha_out = true;
                assert(compositeEntry(alpha, 2) == (affine || k.filter ? CompositeEntry::Flatten : CompositeEntry::FlattenLean));
                alpha.alpha_out = false;
            }
        }
        k.affine = true;
        assert(compositeEntry(k, 1) == CompositeEntry::Packed4);
        assert(compositeEntry(k, 2) == (!k.rgb && !k.array && !k.fade ? CompositeEntry::YuvAffine : CompositeEntry::Affine));
    }
    // Only a filtered packed layer costs a table the three blocks per SM of the other filter entries:
    // a bilinear key over filtered YUV layers keeps them.
    TableKinds keyed;
    keyed.rgb = keyed.fade = keyed.array = keyed.filter = keyed.wide = true;
    assert(compositeEntry(keyed, 2) == CompositeEntry::Filter);
    keyed.rgb_filter = true;
    assert(compositeEntry(keyed, 2) == CompositeEntry::RgbFilter);
    // A packed layer averaged in linear light (always a filtered one) moves its table to
    // RgbFilter's twin, except a table with a transformed layer, whose entry draws it on its codes.
    TableKinds lit;
    lit.rgb = lit.filter = lit.wide = lit.rgb_filter = lit.linear_light = true;
    for (bool array : {false, true}) {
        lit.array = lit.fade = array;
        lit.affine = false;
        assert(compositeEntry(lit, 2) == CompositeEntry::LinearLight && compositeEntry(lit, 1) == CompositeEntry::Packed4);
        lit.affine = true;
        assert(compositeEntry(lit, 2) == CompositeEntry::Affine);
    }
    // The kernel reads its rows as interleaved planes in exactly these three entries, and the flatten
    // pair is launched per plane.
    for (CompositeEntry e : {CompositeEntry::Packed4, CompositeEntry::Yuv, CompositeEntry::YuvArray, CompositeEntry::Full,
                             CompositeEntry::Array, CompositeEntry::Opacity, CompositeEntry::OpacityArray,
                             CompositeEntry::YuvFilter, CompositeEntry::YuvArrayFilter, CompositeEntry::YuvWideFilter,
                             CompositeEntry::YuvUnitFilter,
                             CompositeEntry::Filter, CompositeEntry::RgbFilter, CompositeEntry::LinearLight,
                             CompositeEntry::YuvAffine, CompositeEntry::Affine, CompositeEntry::Yuva,
                             CompositeEntry::YuvaRgb, CompositeEntry::YuvaFilter, CompositeEntry::Flatten,
                             CompositeEntry::FlattenLean}) {
        assert(avp::mixer::interleavedGrid(e) == (e == CompositeEntry::Filter || e == CompositeEntry::RgbFilter ||
                                                  e == CompositeEntry::LinearLight));
        // Only the flatten pair is two kernels, one per plane.
        assert(avp::mixer::perPlaneGrid(e) == (e == CompositeEntry::Flatten));
    }
}

// The texture unit's taps only on an 8-bit SDR canvas and at a shrink of 2:1 or more on both axes,
// 4:1 for a `linear_light` layer (unitTapsAllowed); every other layer keeps the exact taps.
static void unit_taps_rule() {
    using avp::mixer::unitTapsAllowed;
    assert(unitTapsAllowed(8, false, 2.f, 2.f) && unitTapsAllowed(8, false, 8.f, 8.f));
    assert(unitTapsAllowed(8, false, 2.5f, 2.5f));
    assert(!unitTapsAllowed(8, false, 1.99f, 1.99f) && !unitTapsAllowed(8, false, 1.f, 1.f));
    assert(!unitTapsAllowed(8, false, 0.5f, 0.5f));                                         // enlargement
    assert(!unitTapsAllowed(8, false, 3.f, 0.6f) && !unitTapsAllowed(8, false, 0.6f, 3.f));  // both axes
    assert(!unitTapsAllowed(8, false, 2.f, 1.5f) && !unitTapsAllowed(8, false, 1.99f, 0.6f));
    assert(!unitTapsAllowed(10, false, 8.f, 8.f) && !unitTapsAllowed(16, false, 8.f, 8.f));  // P010/P210 canvases
    assert(!unitTapsAllowed(8, true, 8.f, 8.f) && !unitTapsAllowed(10, true, 8.f, 8.f));     // PQ or HLG
    // linear_light: 4:1 on both axes.
    assert(!unitTapsAllowed(8, false, 3.f, 3.f, true) && !unitTapsAllowed(8, false, 2.5f, 2.5f, true));
    assert(!unitTapsAllowed(8, false, 8.f, 3.99f, true) && !unitTapsAllowed(10, false, 8.f, 8.f, true));
    assert(unitTapsAllowed(8, false, 4.f, 4.f, true) && unitTapsAllowed(8, false, 10.67f, 4.5f, true));
    // A transformed layer only unrotated or by quarter turns.
    const float plain[6] = {2.f, 0.f, 3.5f, 0.f, 2.f, 1.f}, quarter[6] = {0.f, -2.f, 9.f, 2.f, 0.f, 1.f},
                turned[6] = {1.88f, 0.68f, 3.f, -0.68f, 1.88f, 1.f}, flipped[6] = {-2.f, -0.f, 9.f, 0.f, 2.f, 1.f};
    assert(avp::mixer::axisAligned(plain) && avp::mixer::axisAligned(quarter) && avp::mixer::axisAligned(flipped));
    assert(!avp::mixer::axisAligned(turned));
}

// A box at a fractional position maps by the fraction: the move's sub-pixel motion.
static void subpixel_box_moves_continuously() {
    const auto at = luma(transform({0, 0, 960, 540}, {100, 50, 480, 270}));
    const auto shifted = luma(transform({0, 0, 960, 540}, {100.25, 50, 480, 270}));
    assert(near(shifted.m[2], at.m[2] - 0.25 * 2) && shifted.m[0] == at.m[0]);
}

static void needs_transform_for_faded_yuv() {
    LayerSpec l;
    assert(!needsTransform(l));
    l.opacity = .5f;
    assert(needsTransform(l));
    l.blend = true;                       // a blended key fades by its table mul, on the plain entries
    assert(!needsTransform(l));
    LayerSpec box;
    box.dst_exact = RectF{10.5, 0, 100, 100};
    assert(needsTransform(box));
}

int main() {
    entry_selection();
    unit_taps_rule();
    subpixel_box_moves_continuously();
    needs_transform_for_faded_yuv();
    identity_is_the_unit_matrix();
    subpixel_crop_scales_and_offsets();
    quarter_turns_are_exact();
    flips_mirror_the_crop_about_its_centre();
    pivot_default_is_the_box_centre();
    plane_matrices_conjugate_subsampling();
    bounds_clip_to_the_clip_rect();
    edges_clamp_but_mapping_does_not();
    needs_transform_only_for_rotation_or_fractions();
    parse_follows_the_geometry_rule();
    av::VideoFrame frame(AV_PIX_FMT_NV12, 1920, 1080);
    rotated_layer_keeps_its_crop_whole(frame);
    rotated_tile_layer_clips_to_its_tile(frame);
    drawop_equality_sees_the_transform(frame);
    transformed_op_never_copies_the_whole_frame(frame);
    source_boundary_keeps_the_mapping(frame);
    flipped_layer_resolves_through_the_transform(frame);
}
