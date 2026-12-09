#pragma once
// Compositor layer descriptions: JSON parsing, per-frame metadata
// overrides, and the resolution of layers against the actual source frames into
// an ordered list of draw operations. No CUDA here.
#include "../../util.hpp"
#include "compositor_affine.hpp"
#include "compositor_geometry.hpp"
#include "pixel_layout.hpp"
#include <avcpp/frame.h>
#include <algorithm>
#include <array>
#include <cmath>
#include <iterator>
#include <optional>
#include <sstream>
#include <string>
#include <vector>

namespace avp::mixer {

/// A chroma or luma key applied to a layer's source before it is drawn. The Metal compositor
/// implements it; the CUDA one ignores it for now.
struct KeySpec {
    enum class Mode { None, Chroma, Luma };
    Mode mode = Mode::None;
    float color[3] = {0.f, 1.f, 0.f};   // the key colour, RGB 0..1
    float similarity = 0.2f;            // the key starts beyond this distance
    float softness = 0.1f;              // width of the transition
    float spill = 0.f;                  // green-spill suppression
    float luma_min = 0.f, luma_max = 1.f, luma_softness = 0.05f;
    bool operator==(const KeySpec &o) const {
        return mode == o.mode && color[0] == o.color[0] && color[1] == o.color[1] &&
               color[2] == o.color[2] && similarity == o.similarity && softness == o.softness &&
               spill == o.spill && luma_min == o.luma_min && luma_max == o.luma_max &&
               luma_softness == o.luma_softness;
    }
};

struct LayerSpec {
    int input = -1; // omitted: legacy one-layer-per-input order
    Rect tile;
    int scene_w = 0, scene_h = 0;
    int dst_x = 0;
    int dst_y = 0;
    int crop_x = 0;
    int crop_y = 0;
    int dst_w = 0;
    int dst_h = 0;
    bool fit = false;
    int source_canvas_w = 0;
    int source_canvas_h = 0;
    int crop_w= 0;
    int crop_h = 0;
    int z = 0;   // draw order: lower first, ties by source index
    bool blend = false;   // honour the source's alpha instead of overwriting
    // The layer's weight, in (0, 1]: on a blended layer's alpha, else on its coverage (drawn through
    // the affine entry while below 1). Part of a layer's description (parseLayersArray: `opacity`),
    // then scaled per tick by the downstream keyer's key fades or by the layer's fade state
    // (layer_fades.hpp); a layer at 0 is left out, not drawn. Per-frame metadata, which re-parses
    // the geometry, cannot change it.
    float opacity = 1.f;
    // Description only, like `opacity`: the layer starts not drawn (`off`), and the name its fade
    // state is kept under (`fade_key`, "<scene>/<item>"), which is the same wherever the scene is
    // drawn. The name is who controls the layer, not how it looks: operator== leaves it out, so a
    // scene with named items moves and reuses its tables exactly as the same scene without names.
    bool off = false;
    std::string fade_key;
    // A layer of a scene drawn inside another answers to the items of both (`fade_keys`, outermost
    // first, instead of `fade_key` and `off`), each with its own described state: its level is the
    // product of theirs. Control identity too, so operator== leaves it out.
    struct FadeKeyRef {
        std::string key;
        bool off = false;
    };
    std::vector<FadeKeyRef> fade_keys;
    // How the layer is resampled (`filter`, `bicubic_param`, `samples`, `bicubic_above`,
    // `multisample_above`, `area_above`, `linear_light`). Bilinear unless the layer or its node's
    // default says otherwise.
    FilterSpec filter;
    KeySpec key;
    // Layer transform (compositor_affine.hpp). Geometry rule: omitted in a layer object means
    // none, per-frame metadata included. rotation_deg clockwise, (-180, 180]; the pivot in scene
    // canvas pixels, the centre of the placed box when unset. crop_exact: a crop with a
    // fractional value, whose enclosing rect is in crop_*.
    double rotation_deg = 0;
    bool pivot_set = false;
    double pivot_x = 0, pivot_y = 0;
    // A mirror image of the crop in its box, before the rotation: flip_h left to right, flip_v top
    // to bottom (both: a half turn). Drawn through the affine entry.
    bool flip_h = false, flip_v = false;
    std::optional<RectF> crop_exact;
    // Allowed source content in visible-picture pixels. Clips coverage and filter taps
    // without changing the crop-to-destination map (for moving broadcast insets).
    std::optional<RectF> source_clip;
    // A box with a fractional value, the twin of crop_exact, whose enclosing rect is in dst_*.
    // Written by the move transition (layer_move.hpp), never parsed from JSON.
    std::optional<RectF> dst_exact;
    // Draw the compositor's debug overlay (debug_overlay.hpp) over this layer, from its source
    // frame's metadata. Part of a layer's description (parseLayersArray); per-frame metadata,
    // which re-parses the geometry, cannot change it.
    bool debug = false;
    // Optional identity for independent framings of the same input. Legacy
    // scenes omit it and retain occurrence-order matching in moveLayers.
    std::string move_id;
    // Optional source-code LUT, before resampling. NV12 only; Y, U, V tables
    // of 256 exact codes keep a quantized effect identical under any filter.
    std::optional<std::array<std::array<uint8_t, 256>, 3>> yuv_lut;

    /// The source this layer draws: `input`, or its position in the legacy one-layer-per-input order.
    size_t sourceIndex(size_t position) const { return input < 0 ? position : size_t(input); }

    bool operator==(const LayerSpec &other) const {
        return input == other.input && tile.x == other.tile.x && tile.y == other.tile.y &&
               tile.w == other.tile.w && tile.h == other.tile.h && scene_w == other.scene_w && scene_h == other.scene_h &&
               dst_x == other.dst_x && dst_y == other.dst_y && z == other.z && blend == other.blend &&
               opacity == other.opacity && off == other.off && filter == other.filter &&
               key == other.key &&
               crop_x == other.crop_x && crop_y == other.crop_y &&
               crop_w == other.crop_w && crop_h == other.crop_h &&
               dst_w == other.dst_w && dst_h == other.dst_h && fit == other.fit &&
               source_canvas_w == other.source_canvas_w && source_canvas_h == other.source_canvas_h &&
               rotation_deg == other.rotation_deg && pivot_set == other.pivot_set && pivot_x == other.pivot_x &&
               pivot_y == other.pivot_y && flip_h == other.flip_h && flip_v == other.flip_v &&
               crop_exact == other.crop_exact && source_clip == other.source_clip && dst_exact == other.dst_exact &&
               debug == other.debug && move_id == other.move_id && yuv_lut == other.yuv_lut;
    }
};

/// Whether a layer draws through the affine entry: rotated, cropped or placed at a fraction of a
/// pixel, or a faded layer that is not a blended key (a blended key fades by its table mul).
inline bool needsTransform(const LayerSpec &l) {
    return normalizedRotation(l.rotation_deg) != 0. || l.flip_h || l.flip_v || l.crop_exact.has_value() || l.source_clip.has_value() || l.dst_exact.has_value() ||
           (l.opacity < 1.f && !l.blend);
}

struct DrawOp {
    const av::VideoFrame *src = nullptr;
    int src_w = 0;
    int src_h = 0;
    LayerSpec layer;
    // A transformed layer's geometry; its layer.dst_* then hold the luma bounds and layer.crop_*
    // the integer source rect its taps read.
    std::optional<LayerTransform> transform;

    bool operator==(const DrawOp &other) const {
        return (src != nullptr) == (other.src != nullptr) &&
               src_w == other.src_w && src_h == other.src_h &&
               layer == other.layer && transform == other.transform;
    }
};

/// The filter settings a layer object names. Unlike the geometry, a setting the object omits
/// keeps its value in `out`: a new layer starts from its node's default, and per-frame metadata,
/// which usually carries only a crop, leaves the configured filter in place.
inline void parseFilterFromJson(const Parameters &obj, FilterSpec &out) {
    if (obj.contains("filter")) {
        const std::string name = obj.at("filter").get<std::string>();
        const auto known = std::find_if(std::begin(kScaleFilters), std::end(kScaleFilters),
                                        [&](ScaleFilter f) { return name == scaleFilterName(f); });
        if (known == std::end(kScaleFilters))
            throw Error("cuda_rect_overlay: filter must be auto, bilinear, bicubic, multisample or area");
        out.mode = *known;
    }
    out.bicubic_param = obj.value("bicubic_param", out.bicubic_param);
    out.samples = obj.value("samples", out.samples);
    out.bicubic_above = obj.value("bicubic_above", out.bicubic_above);
    out.multisample_above = obj.value("multisample_above", out.multisample_above);
    out.area_above = obj.value("area_above", out.area_above);
    out.linear_light = obj.value("linear_light", out.linear_light);
    if (out.samples != 4 && out.samples != 8)
        throw Error("cuda_rect_overlay: samples must be 4 or 8");
    // Negated comparisons so that NaN fails too.
    if (!(out.bicubic_above >= 1.) || !(out.multisample_above >= 1.) || !(out.area_above >= 1.))
        throw Error("cuda_rect_overlay: bicubic_above, multisample_above and area_above must be at least 1");
    if (!std::isfinite(out.bicubic_param))
        throw Error("cuda_rect_overlay: bicubic_param must be a finite number");
}

inline void parseLayerFromJson(const Parameters &obj, LayerSpec &out) {
    out.input = obj.value("input", out.input);
    out.move_id = obj.value("move_id", out.move_id);
    if (obj.contains("yuv_lut")) {
        const auto &lut = obj.at("yuv_lut");
        if (lut.is_null()) out.yuv_lut.reset();
        else {
            if (!lut.is_array() || lut.size() != 3) throw Error("yuv_lut: need Y, U and V tables");
            std::array<std::array<uint8_t, 256>, 3> codes{};
            for (size_t p = 0; p < 3; ++p) {
                if (!lut[p].is_array() || lut[p].size() != 256) throw Error("yuv_lut: each table needs 256 codes");
                for (size_t i = 0; i < 256; ++i) {
                    const auto &v = lut[p][i];
                    if (!v.is_number_integer() || v < 0 || v > 255) throw Error("yuv_lut: codes must be integers in 0..255");
                    codes[p][i] = v.get<uint8_t>();
                }
            }
            out.yuv_lut = std::move(codes);
        }
    }
    if (out.input < -1) throw Error("cuda_rect_overlay: invalid input index");
    if (obj.contains("tile")) {
        const auto &t = obj.at("tile");
        out.tile = {t.at("x"), t.at("y"), t.at("w"), t.at("h")};
        out.scene_w = obj.at("scene_canvas").at("w");
        out.scene_h = obj.at("scene_canvas").at("h");
        if (out.tile.w <= 0 || out.tile.h <= 0 || out.scene_w <= 0 || out.scene_h <= 0)
            throw Error("cuda_rect_overlay: invalid tile or scene canvas");
    }
    out.dst_x = obj.value("dst_x", 0);
    out.dst_y = obj.value("dst_y", 0);
    out.dst_w = obj.value("dst_w", 0);
    out.dst_h = obj.value("dst_h", 0);
    out.z = obj.value("z", 0);
    out.rotation_deg = normalizedRotation(obj.value("rotation_deg", 0.));
    out.pivot_set = obj.contains("pivot_x");
    if (out.pivot_set != obj.contains("pivot_y"))
        throw Error("cuda_rect_overlay: pivot_x and pivot_y go together");
    out.pivot_x = out.pivot_set ? obj.at("pivot_x").get<double>() : 0.;
    out.pivot_y = out.pivot_set ? obj.at("pivot_y").get<double>() : 0.;
    if (!std::isfinite(out.pivot_x) || !std::isfinite(out.pivot_y))
        throw Error("cuda_rect_overlay: pivot must be finite");
    for (const auto &[key, flip] : {std::pair{"flip_h", &out.flip_h}, std::pair{"flip_v", &out.flip_v}}) {
        if (obj.contains(key) && !obj.at(key).is_boolean())
            throw Error(std::string("cuda_rect_overlay: ") + key + " must be a boolean");
        *flip = obj.value(key, false);
    }
    out.blend = obj.value("blend", false);
    const std::string fit = obj.value("fit", std::string("stretch"));
    if (fit != "stretch" && fit != "contain")
        throw Error("cuda_rect_overlay: fit must be stretch or contain");
    out.fit = fit == "contain";
    out.source_canvas_w = out.source_canvas_h = 0;
    if (obj.contains("source_canvas")) {
        const auto &canvas = obj.at("source_canvas");
        out.source_canvas_w = canvas.at("w").get<int>();
        out.source_canvas_h = canvas.at("h").get<int>();
        if (!out.fit || out.dst_w <= 0 || out.dst_h <= 0 || out.source_canvas_w <= 0 || out.source_canvas_h <= 0)
            throw Error("cuda_rect_overlay: source_canvas requires positive dimensions and fit=contain");
    }
    if (out.dst_w < 0 || out.dst_h < 0 || (out.dst_w == 0) != (out.dst_h == 0))
        throw Error("cuda_rect_overlay: dst_w and dst_h must both be positive or both omitted");
    out.source_clip.reset();
    if (obj.contains("source_clip") && !obj.at("source_clip").is_null()) {
        const auto &c = obj.at("source_clip");
        const RectF r{c.at("x").get<double>(), c.at("y").get<double>(),
                      c.at("w").get<double>(), c.at("h").get<double>()};
        if (!std::isfinite(r.x) || !std::isfinite(r.y) || !std::isfinite(r.w) || !std::isfinite(r.h) ||
            !std::isfinite(r.x + r.w) || !std::isfinite(r.y + r.h) || !(r.w > 0) || !(r.h > 0))
            throw Error("cuda_rect_overlay: source_clip needs finite coordinates and positive dimensions");
        out.source_clip = r;
    }
    if (obj.contains("crop") && obj["crop"].is_object()) {
        const auto &c = obj["crop"];
        const double x = c.value("x", 0.), y = c.value("y", 0.), w = c.value("w", 0.), h = c.value("h", 0.);
        if (!std::isfinite(x) || !std::isfinite(y) || !std::isfinite(w) || !std::isfinite(h))
            throw Error("cuda_rect_overlay: crop must be finite");
        if (obj.value("crop_subpixel", false) || x != std::floor(x) || y != std::floor(y) || w != std::floor(w) || h != std::floor(h)) {
            // A sub-pixel crop draws through the affine entry; the integer fields enclose it.
            if (!(w > 0) || !(h > 0)) throw Error("cuda_rect_overlay: a fractional crop needs w and h");
            out.crop_exact = RectF{x, y, w, h};
            out.crop_x = int(std::floor(x));
            out.crop_y = int(std::floor(y));
            out.crop_w = int(std::ceil(x + w)) - out.crop_x;
            out.crop_h = int(std::ceil(y + h)) - out.crop_y;
        } else {
            out.crop_exact.reset();
            out.crop_x = int(x);
            out.crop_y = int(y);
            // 0 means "use remaining source width/height from crop_x/crop_y" (resolved per-frame in resolveDrawOps).
            out.crop_w = int(w);
            out.crop_h = int(h);
        }
    }
    // No crop object → crop_x/y/w/h all stay 0 (full source frame from origin).
    if (obj.contains("key") && obj.at("key").is_object()) {
        const auto &k = obj.at("key");
        const std::string mode = k.value("mode", std::string("chroma"));
        out.key.mode = mode == "luma" ? KeySpec::Mode::Luma
                     : mode == "chroma" ? KeySpec::Mode::Chroma : KeySpec::Mode::None;
        out.key.similarity = k.value("similarity", out.key.similarity);
        out.key.softness = k.value("softness", out.key.softness);
        out.key.spill = k.value("spill", out.key.spill);
        out.key.luma_min = k.value("luma_min", out.key.luma_min);
        out.key.luma_max = k.value("luma_max", out.key.luma_max);
        out.key.luma_softness = k.value("luma_softness", out.key.luma_softness);
        if (k.contains("color") && k.at("color").is_array() && k.at("color").size() == 3)
            for (int i = 0; i < 3; ++i) out.key.color[i] = k.at("color")[i].get<float>();
    }
    parseFilterFromJson(obj, out.filter);
}

/// What only a layer's description sets (LayerSpec::opacity, off, fade_key, fade_keys).
inline void parseLayerControl(const Parameters &obj, LayerSpec &out) {
    if (obj.contains("opacity")) {
        if (!obj.at("opacity").is_number()) throw Error("cuda_rect_overlay: opacity must be a number");
        out.opacity = obj.at("opacity").get<float>();
        if (!(out.opacity > 0.f && out.opacity <= 1.f))   // NaN fails too
            throw Error("cuda_rect_overlay: opacity must be above 0 and at most 1 (off: true leaves a layer out)");
    }
    if (obj.contains("off") && !obj.at("off").is_boolean()) throw Error("cuda_rect_overlay: off must be a boolean");
    out.off = obj.value("off", false);
    if (obj.contains("fade_key") && !obj.at("fade_key").is_string())
        throw Error("cuda_rect_overlay: fade_key must be a string");
    out.fade_key = obj.value("fade_key", std::string());
    out.fade_keys.clear();
    if (obj.contains("fade_keys")) {
        const auto &keys = obj.at("fade_keys");
        if (!keys.is_array() || obj.contains("fade_key") || obj.contains("off"))
            throw Error("cuda_rect_overlay: fade_keys must be an array, and replaces fade_key and off");
        for (const auto &ref : keys) {
            if (!ref.is_object() || !ref.contains("key") || !ref.at("key").is_string() ||
                ref.at("key").get<std::string>().empty() || (ref.contains("off") && !ref.at("off").is_boolean()))
                throw Error("cuda_rect_overlay: a fade_keys entry is {\"key\": name, \"off\"?: bool}");
            out.fade_keys.push_back({ref.at("key").get<std::string>(), ref.value("off", false)});
        }
    }
}

/// `default_filter` is the filter of a layer that names none.
inline std::vector<LayerSpec> parseLayersArray(const Parameters &arr, ScaleFilter default_filter = ScaleFilter::Bilinear) {
    std::vector<LayerSpec> layers;
    if (!arr.is_array())
        throw Error("cuda_rect_overlay: layers must be an array");
    for (const auto &item : arr) {
        if (!item.is_object())
            throw Error("cuda_rect_overlay: layers entries must be objects");
        LayerSpec s;
        s.filter.mode = default_filter;
        parseLayerFromJson(item, s);
        s.debug = item.value("debug", false);
        parseLayerControl(item, s);
        layers.push_back(s);
    }
    return layers;
}

inline std::vector<LayerSpec> parseLayersParam(const Parameters &params, ScaleFilter default_filter = ScaleFilter::Bilinear) {
    if (!params.contains("layers") || !params["layers"].is_array())
        throw Error("cuda_rect_overlay: layers array required (one entry per input in src order)");
    return parseLayersArray(params["layers"], default_filter);
}

/// Apply a per-frame metadata override (JSON text) to `layers`: either {"layers": [...]} in src
/// order or {"<index>": {...}} per input. Throws on malformed JSON or entries.
inline void applyLayerMetadata(std::vector<LayerSpec> &layers, const char *json) {
    Parameters md = Parameters::parse(json);
    if (md.contains("layers") && md["layers"].is_array()) {
        const auto &arr = md["layers"];
        for (size_t i = 0; i < layers.size(); ++i) {
            const size_t input = layers[i].sourceIndex(i);
            if (input >= arr.size() || !arr[input].is_object())
                continue;
            parseLayerFromJson(arr[input], layers[i]);
        }
    } else {
        for (size_t i = 0; i < layers.size(); ++i) {
            const std::string k = std::to_string(layers[i].sourceIndex(i));
            if (md.contains(k) && md[k].is_object())
                parseLayerFromJson(md[k], layers[i]);
        }
    }
}

/// Clip a layer drawing source `crop` into `dst` to `bounds`, cutting the source in proportion.
/// False when nothing of it remains.
inline bool clipLayer(Rect &crop, Rect &dst, const Rect &bounds) {
    const int left = std::max(dst.x, bounds.x), top = std::max(dst.y, bounds.y);
    const int right = std::min(dst.x + dst.w, bounds.x + bounds.w);
    const int bottom = std::min(dst.y + dst.h, bounds.y + bounds.h);
    if (right <= left || bottom <= top) return false;
    const Rect s = crop;
    crop.x = s.x + int(av_rescale(left - dst.x, s.w, dst.w));
    crop.y = s.y + int(av_rescale(top - dst.y, s.h, dst.h));
    crop.w = s.x + int(av_rescale(right - dst.x, s.w, dst.w)) - crop.x;
    crop.h = s.y + int(av_rescale(bottom - dst.y, s.h, dst.h)) - crop.y;
    dst = {left, top, right - left, bottom - top};
    return true;
}

/// The part of `frame` its crop fields leave visible, in storage coordinates. For hardware
/// frames av_frame_apply_cropping can apply only the right/bottom crop (it cannot move their
/// data pointers), so crop_left/crop_top reach us. A crop that leaves nothing is ignored, as
/// libavcodec ignores such a decoder crop (decode.c); `ignored`, when given, reports it.
inline Rect visibleFrameRect(const AVFrame &frame, bool *ignored = nullptr) {
    const Rect whole{0, 0, frame.width, frame.height};
    if (ignored) *ignored = false;
    if (!(frame.crop_left | frame.crop_right | frame.crop_top | frame.crop_bottom))
        return whole;
    const size_t w = std::max(frame.width, 0), h = std::max(frame.height, 0);
    if (frame.crop_left >= w || frame.crop_right >= w - frame.crop_left ||
        frame.crop_top >= h || frame.crop_bottom >= h - frame.crop_top) {
        if (ignored) *ignored = true;
        return whole;
    }
    // An origin off the chroma grid (only monochrome H.264/HEVC can signal one for a 4:2:0
    // surface) keeps luma exact; plane rounding then shifts chroma by half a sample.
    return {int(frame.crop_left), int(frame.crop_top), int(w - frame.crop_left - frame.crop_right),
            int(h - frame.crop_top - frame.crop_bottom)};
}

/// Resolve each layer against the visible part of its source frame (visibleFrameRect):
/// crop/destination clipping, chroma alignment, fit/contain placement, then z-order. Missing
/// sources and empty rectangles yield ops with src == nullptr; a placement rejected by geometry
/// keeps a negative src_w so the log can name it.
inline std::vector<DrawOp> resolveDrawOps(const std::vector<const av::VideoFrame *> &sources,
                                          const std::vector<LayerSpec> &layers,
                                          int canvas_w, int canvas_h, AVPixelFormat canvas_fmt) {
    std::vector<DrawOp> ops;
    ops.reserve(layers.size());
    for (size_t i = 0; i < layers.size(); ++i) {
        const size_t input = layers[i].sourceIndex(i);
        const av::VideoFrame *srcp = input < sources.size() ? sources[input] : nullptr;
        if (!srcp || !srcp->raw()) {
            ops.push_back({});
            continue;
        }
        const Rect visible = visibleFrameRect(*srcp->raw());
        LayerSpec L = layers[i];
        const bool transformed = needsTransform(L);
        // A transformed layer keeps its crop and box whole: rotation and the quad test decide what
        // is drawn, and `clip` (the canvas, or the AUX tile below) where.
        const auto withTransform = [&](DrawOp op, RectF box) {
            LayerTransform t;
            t.crop = L.crop_exact ? *L.crop_exact : RectF{double(L.crop_x), double(L.crop_y), double(L.crop_w), double(L.crop_h)};
            t.box = box;
            t.rotation_deg = normalizedRotation(L.rotation_deg);
            t.pivot_x = L.pivot_set ? L.pivot_x : NAN;   // NAN: the box's centre, once the box is final
            t.pivot_y = L.pivot_set ? L.pivot_y : NAN;
            t.flip_h = L.flip_h;
            t.flip_v = L.flip_v;
            t.clip = {0, 0, canvas_w, canvas_h};
            op.transform = t;
            return op;
        };
        if (L.dst_w > 0) {
            const Rect crop{L.crop_x, L.crop_y, L.crop_w, L.crop_h};
            const Rect box{L.dst_x, L.dst_y, L.dst_w, L.dst_h};
            const int ax = chromaXAlign(canvas_fmt), ay = chromaYAlign(canvas_fmt);
            auto placement = L.source_canvas_w > 0
                ? placeInCanvas(visible.w, visible.h, crop, box,
                                L.source_canvas_w, L.source_canvas_h, ax, ay)
                : place(visible.w, visible.h, crop, box, L.fit, ax, ay);
            if (!placement || (!transformed && (placement->destination.x >= canvas_w ||
                placement->destination.y >= canvas_h ||
                int64_t(placement->destination.x) + placement->destination.w <= 0 ||
                int64_t(placement->destination.y) + placement->destination.h <= 0))) {
                DrawOp rejected;
                rejected.src_w = -srcp->width(); rejected.src_h = srcp->height();   // marks "rejected" in the log
                rejected.layer = L;
                ops.push_back(rejected);
                continue;
            }
            auto p = *placement;
            if (transformed) {
                L.crop_x = p.source.x; L.crop_y = p.source.y;
                L.crop_w = p.source.w; L.crop_h = p.source.h;
                L.dst_x = p.destination.x; L.dst_y = p.destination.y;
                L.dst_w = p.destination.w; L.dst_h = p.destination.h;
                const RectF placed = L.dst_exact ? *L.dst_exact
                    : RectF{double(p.destination.x), double(p.destination.y), double(p.destination.w), double(p.destination.h)};
                ops.push_back(withTransform({srcp, srcp->width(), srcp->height(), L}, placed));
                continue;
            }
            // A box partly off the canvas draws its visible part: plane regions cannot start
            // left of or above the canvas. A tile layer is clipped to its tile below.
            if (!L.tile.w) clipLayer(p.source, p.destination, {0, 0, canvas_w, canvas_h});
            L.crop_x = p.source.x; L.crop_y = p.source.y;
            L.crop_w = p.source.w; L.crop_h = p.source.h;
            L.dst_x = p.destination.x; L.dst_y = p.destination.y;
            L.dst_w = p.destination.w; L.dst_h = p.destination.h;
            ops.push_back({srcp, srcp->width(), srcp->height(), L});
            continue;
        }
        // 0 means "remaining source extent from the crop origin".
        if (L.crop_w <= 0) L.crop_w = visible.w - L.crop_x;
        if (L.crop_h <= 0) L.crop_h = visible.h - L.crop_y;
        if (transformed) {
            // 1:1: the box is the crop's size at dst.
            const double w = L.crop_exact ? L.crop_exact->w : L.crop_w, h = L.crop_exact ? L.crop_exact->h : L.crop_h;
            const Rect box{L.dst_x, L.dst_y, int(std::lround(w)), int(std::lround(h))};
            if (box.w <= 0 || box.h <= 0) { ops.push_back({}); continue; }
            L.dst_w = box.w; L.dst_h = box.h;
            ops.push_back(withTransform({srcp, srcp->width(), srcp->height(), L},
                                        {double(box.x), double(box.y), double(box.w), double(box.h)}));
            continue;
        }
        if (!clipRect(L.crop_x, L.crop_y, L.crop_w, L.crop_h, visible.w, visible.h) ||
            !clipRect(L.dst_x, L.dst_y, L.crop_w, L.crop_h, canvas_w, canvas_h)) {
            ops.push_back({});
            continue;
        }
        const int ax = chromaXAlign(canvas_fmt);
        const int ay = chromaYAlign(canvas_fmt);
        L.crop_x = alignCoord(L.crop_x, ax);
        L.crop_y = alignCoord(L.crop_y, ay);
        L.dst_x = alignCoord(L.dst_x, ax);
        L.dst_y = alignCoord(L.dst_y, ay);
        if (!clipRect(L.crop_x, L.crop_y, L.crop_w, L.crop_h, visible.w, visible.h) ||
            !clipRect(L.dst_x, L.dst_y, L.crop_w, L.crop_h, canvas_w, canvas_h)) {
            ops.push_back({});
            continue;
        }
        ops.push_back({srcp, srcp->width(), srcp->height(), L});
    }
    for (auto &op : ops) {
        auto &l = op.layer;
        if (!op.src || !l.tile.w) continue;
        const int ax = chromaXAlign(canvas_fmt), ay = chromaYAlign(canvas_fmt);
        const auto mapped = place(l.scene_w, l.scene_h, {}, l.tile, true, ax, ay);
        if (!mapped) { op.src = nullptr; continue; }
        const auto &t = mapped->destination;
        auto map = [](int v, int extent, int original, int alignment) {
            const int n = int(av_rescale(v, extent, original));
            return n - (n % alignment + alignment) % alignment;
        };
        const int w = l.dst_w ? l.dst_w : l.crop_w, h = l.dst_h ? l.dst_h : l.crop_h;
        const int x = t.x + map(l.dst_x, t.w, l.scene_w, ax);
        const int y = t.y + map(l.dst_y, t.h, l.scene_h, ay);
        const int right = t.x + map(l.dst_x + w, t.w, l.scene_w, ax);
        const int bottom = t.y + map(l.dst_y + h, t.h, l.scene_h, ay);
        if (op.transform) {
            // The box and pivot map into the tile; the tile clips the bounds, not the source.
            auto &tr = *op.transform;
            if (l.dst_exact) {   // a fractional box maps exactly: no chroma alignment on the affine path
                const double kx = double(t.w) / l.scene_w, ky = double(t.h) / l.scene_h;
                tr.box = {t.x + tr.box.x * kx, t.y + tr.box.y * ky, tr.box.w * kx, tr.box.h * ky};
            } else {
                tr.box = {double(x), double(y), double(right - x), double(bottom - y)};
            }
            tr.clip = t;
            if (!std::isnan(tr.pivot_x)) {
                tr.pivot_x = t.x + tr.pivot_x * t.w / l.scene_w;
                tr.pivot_y = t.y + tr.pivot_y * t.h / l.scene_h;
            }
            continue;
        }
        // Clip after fitting in the original scene, before drawing into its tile.
        Rect crop{l.crop_x, l.crop_y, l.crop_w, l.crop_h}, dst{x, y, right - x, bottom - y};
        if (!clipLayer(crop, dst, t)) { op.src = nullptr; continue; }
        l.crop_x = crop.x; l.crop_y = crop.y; l.crop_w = crop.w; l.crop_h = crop.h;
        l.dst_x = dst.x; l.dst_y = dst.y; l.dst_w = dst.w; l.dst_h = dst.h;
    }
    // Up to here crops are in visible-picture coordinates; the draw samples storage.
    for (auto &op : ops) {
        if (!op.src) continue;
        const Rect visible = visibleFrameRect(*op.src->raw());
        op.layer.crop_x += visible.x;
        op.layer.crop_y += visible.y;
        if (!op.transform) continue;
        auto &t = *op.transform;
        auto &l = op.layer;
        t.crop.x += visible.x;
        t.crop.y += visible.y;
        double ex0 = std::max(t.crop.x, double(visible.x)), ey0 = std::max(t.crop.y, double(visible.y));
        double ex1 = std::min(t.crop.x + t.crop.w, double(visible.x) + visible.w);
        double ey1 = std::min(t.crop.y + t.crop.h, double(visible.y) + visible.h);
        if (l.source_clip) {
            const auto &c = *l.source_clip;
            ex0 = std::max(ex0, c.x + visible.x);
            ey0 = std::max(ey0, c.y + visible.y);
            ex1 = std::min(ex1, c.x + c.w + visible.x);
            ey1 = std::min(ey1, c.y + c.h + visible.y);
        }
        t.edges = {ex0, ey0, ex1 - ex0, ey1 - ey0};
        if (std::isnan(t.pivot_x)) {
            t.pivot_x = t.box.x + t.box.w / 2.;
            t.pivot_y = t.box.y + t.box.h / 2.;
        }
        const auto plane = t.edges.w > 0 && t.edges.h > 0 ? affinePlane(t, 0, 0, 0, 0) : std::nullopt;
        if (!plane) { op.src = nullptr; continue; }
        // The scale of crop to box decides `auto` once; rotation does not change it.
        l.filter.mode = resolveScaleFilter(l.filter, int(std::lround(t.crop.w)), int(std::lround(t.crop.h)),
                                           int(std::lround(t.box.w)), int(std::lround(t.box.h)));
        l.crop_x = plane->taps.x; l.crop_y = plane->taps.y; l.crop_w = plane->taps.w; l.crop_h = plane->taps.h;
        l.dst_x = plane->bounds.x; l.dst_y = plane->bounds.y; l.dst_w = plane->bounds.w; l.dst_h = plane->bounds.h;
    }
    // z decides who draws on top; equal z keeps source order (stable).
    std::stable_sort(ops.begin(), ops.end(),
                     [](const DrawOp &a, const DrawOp &b) { return a.layer.z < b.layer.z; });
    return ops;
}

/// The filter that draws a resolved op's layer; its luma scale decides `auto` for both planes.
inline ScaleFilter drawFilter(const LayerSpec &l) {
    return resolveScaleFilter(l.filter, l.crop_w, l.crop_h, l.dst_w ? l.dst_w : l.crop_w, l.dst_h ? l.dst_h : l.crop_h);
}

/// Whether drawing `ops` on a canvas of this size would only repeat one source frame: a single
/// unblended layer that takes the whole frame to the whole canvas at 1:1.
inline bool copiesWholeFrame(const std::vector<DrawOp> &ops, int canvas_w, int canvas_h) {
    if (ops.size() != 1 || !ops[0].src || ops[0].transform)
        return false;
    const LayerSpec &l = ops[0].layer;
    const int dst_w = l.dst_w ? l.dst_w : l.crop_w, dst_h = l.dst_h ? l.dst_h : l.crop_h;
    return !l.blend && !l.yuv_lut && ops[0].src_w == canvas_w && ops[0].src_h == canvas_h &&
           l.crop_x == 0 && l.crop_y == 0 && l.crop_w == canvas_w && l.crop_h == canvas_h &&
           l.dst_x == 0 && l.dst_y == 0 && dst_w == canvas_w && dst_h == canvas_h;
}

/// What one resolved op draws, without its geometry: whether it draws, from which input and source
/// size, in which order and how. Per-frame layer metadata (face framing) moves crops every frame;
/// a change of shape is a scene load, a source appearing or resizing, or a layer left out.
struct DrawOpShape {
    bool drawn = false;
    int src_w = 0, src_h = 0;   // negative src_w: placement rejected (resolveDrawOps)
    int input = -1, z = 0;
    bool blend = false;
    ScaleFilter filter = ScaleFilter::Bilinear;

    bool operator==(const DrawOpShape &o) const {
        return drawn == o.drawn && src_w == o.src_w && src_h == o.src_h && input == o.input && z == o.z &&
               blend == o.blend && filter == o.filter;
    }
    bool operator!=(const DrawOpShape &o) const { return !(*this == o); }
};

inline std::vector<DrawOpShape> drawOpsShape(const std::vector<DrawOp> &ops) {
    std::vector<DrawOpShape> shape;
    shape.reserve(ops.size());
    for (const DrawOp &op : ops)
        shape.push_back({op.src != nullptr, op.src_w, op.src_h, op.layer.input, op.layer.z, op.layer.blend,
                         op.layer.filter.mode});
    return shape;
}

/// One-line description of a resolved op list, for change-triggered logging.
inline std::string describeDrawOps(const std::vector<DrawOp> &ops) {
    std::ostringstream desc;
    for (size_t i = 0; i < ops.size(); ++i) {
        const DrawOp &op = ops[i];
        const LayerSpec &L = op.layer;
        if (!op.src) {
            if (op.src_w < 0)
                desc << " [" << i << ":REJECTED src " << -op.src_w << "x" << op.src_h << " crop " << L.crop_x
                     << "," << L.crop_y << " " << L.crop_w << "x" << L.crop_h << " box " << L.dst_x << ","
                     << L.dst_y << " " << L.dst_w << "x" << L.dst_h << "]";
            continue;
        }
        desc << " [" << i << ":" << op.src_w << "x" << op.src_h << " crop " << L.crop_x << "," << L.crop_y
             << " " << L.crop_w << "x" << L.crop_h << " -> " << L.dst_x << "," << L.dst_y << " "
             << L.dst_w << "x" << L.dst_h << " z" << L.z;
        if (const ScaleFilter filter = drawFilter(L); filter != ScaleFilter::Bilinear)
            desc << " " << scaleFilterName(filter) << (L.filter.linear_light && averagesTaps(filter) ? " linear-light" : "");
        if (op.transform) {
            if (op.transform->rotation_deg != 0.) desc << " rot " << op.transform->rotation_deg;
            if (op.transform->flip_h) desc << " flip_h";
            if (op.transform->flip_v) desc << " flip_v";
            if (L.crop_exact) desc << " subpixel";
        }
        bool crop_ignored;
        visibleFrameRect(*op.src->raw(), &crop_ignored);
        if (crop_ignored) desc << " invalid frame crop ignored";
        desc << "]";
    }
    return desc.str();
}

}
