#pragma once
#include "layer_zoom.hpp"

namespace avp::mixer {

// A full-width pair has one moving horizontal edge. Independent geometric
// zooms of the two box heights do not sum to the canvas height mid-move.
struct SplitPair {
    size_t top, bottom;
};

inline std::optional<SplitPair> verticalPair(const std::vector<LayerSpec> &layers) {
    for (size_t i = 0; i < layers.size(); ++i) {
        const auto &top = layers[i];
        if (top.dst_x || top.dst_y || top.dst_h <= 0 || top.dst_w <= 0 || top.opacity < 1) continue;
        for (size_t j = 0; j < layers.size(); ++j) {
            const auto &bot = layers[j];
            if (bot.dst_y == top.dst_h && !bot.dst_x && bot.dst_w == top.dst_w &&
                bot.dst_h > 0 && bot.opacity == 1) return SplitPair{i, j};
        }
    }
    return std::nullopt;
}

// Resolve both camera crops on the same input tick. The player crop may
// move while the divider is moving. Keep its centre inside the source.
inline LayerSpec splitCamera(const LayerSpec &a, const LayerSpec &b, double s, int y, int h,
                             const av::VideoFrame &frame) {
    const auto crop = [](const LayerSpec &l) {
        return l.crop_exact.value_or(RectF{double(l.crop_x), double(l.crop_y), double(l.crop_w), double(l.crop_h)});
    };
    const auto x = crop(a), z = crop(b);
    const auto mix = [s](double p, double q) { return p + s * (q - p); };
    const Rect src = visibleFrameRect(*frame.raw());
    // Interpolate the shot's visible height. Derive width from the current
    // box aspect, retaining the tiny aspect correction at each end.
    double ch = mix(x.h, z.h);
    const double aspect = mix(x.w * a.dst_h / (x.h * a.dst_w), z.w * b.dst_h / (z.h * b.dst_w));
    double cw = ch * a.dst_w / h * aspect;
    const double scale = std::min({1., src.w / cw, src.h / ch});
    cw = std::min<double>(src.w, cw * scale);
    ch = std::min<double>(src.h, ch * scale);
    const double cx = mix(x.x + x.w / 2, z.x + z.w / 2);
    const double cy = mix(x.y + x.h / 2, z.y + z.h / 2);
    LayerSpec l = b;
    l.dst_y = y;
    l.dst_h = h;
    l.fit = false;
    l.dst_exact = RectF{0, double(y), double(l.dst_w), double(h)};
    const RectF r{std::clamp(cx - cw / 2, 0., src.w - cw), std::clamp(cy - ch / 2, 0., src.h - ch), cw, ch};
    setLayerCrop(l, r);
    l.crop_exact = r;
    return l;
}

// Give both scenes the same two opaque layers for this tick. The regular
// MOVE handles labels, the background and any other unmatched items.
inline bool alignSplit(std::vector<LayerSpec> &a, std::vector<LayerSpec> &b, double s,
                       const std::vector<const av::VideoFrame *> &sources, AVPixelFormat fmt) {
    auto left = verticalPair(a), right = verticalPair(b);
    if (!left && !right) return false;
    if (!left) return alignSplit(b, a, 1 - s, sources, fmt);
    const auto &top = a[left->top], &bot = a[left->bottom];
    const int height = top.dst_h + bot.dst_h, align = chromaYAlign(fmt);
    const auto input = [&](const LayerSpec &l) {
        return l.input >= 0 && size_t(l.input) < sources.size() && sources[l.input] && sources[l.input]->raw()
               && l.crop_w > 0 && l.crop_h > 0 && !l.rotation_deg && !l.source_canvas_w
               && !l.tile.w && !l.flip_h && !l.flip_v && l.opacity == 1;
    };
    if (!input(top) || !input(bot) || top.input == bot.input) return false;
    size_t other = 0;
    if (right) {
        other = right->top;
        const auto &low = b[right->bottom];
        if (!input(low) || low.input != bot.input || low.move_id != bot.move_id ||
            low.dst_y + low.dst_h != height) return false;
    } else {
        for (; other < b.size() && b[other].input != top.input; ++other) {}
        if (other == b.size() || b[other].dst_h != height || b[other].dst_x || b[other].dst_y) return false;
        for (const auto &l : b) if (l.input == bot.input) return false;
    }
    const auto &target = b[other];
    if (!input(target) || target.input != top.input || target.move_id != top.move_id ||
        target.dst_w != top.dst_w || height % align || top.dst_h % align || target.dst_h % align) return false;
    const int seam = align * int(std::lround((top.dst_h + s * (target.dst_h - top.dst_h)) / align));
    auto upper = splitCamera(top, target, s, 0, seam, *sources[top.input]);
    auto lower = bot;
    if (right) {
        lower = splitCamera(bot, b[right->bottom], s, seam, height - seam, *sources[bot.input]);
    } else {
        // Reveal the lower camera at its natural scale as it enters from below.
        lower.dst_y = seam;
        lower.dst_h = height - seam;
        lower.opacity = lower.dst_h ? 1.f : 0.f;
        const double ch = double(bot.crop_h) * lower.dst_h / bot.dst_h;
        if (lower.dst_h) {
            const RectF r{double(bot.crop_x), double(bot.crop_y), double(bot.crop_w), ch};
            setLayerCrop(lower, r);
            lower.crop_exact = r;
            lower.dst_exact = RectF{0, double(seam), double(bot.dst_w), double(lower.dst_h)};
        }
    }
    a[left->top] = b[other] = std::move(upper);
    a[left->bottom] = lower;
    if (right) b[right->bottom] = std::move(lower);
    else b.push_back(std::move(lower));
    return true;
}

} // namespace avp::mixer
