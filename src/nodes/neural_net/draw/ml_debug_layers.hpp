#pragma once
// The layer list of ml_debug, read and collected once for everyone who draws it: the ml_debug node
// on its own frame, and a compositor's debug overlay on the composed frame at the size and place
// a layer shows the picture (face_debug_overlay.cpp). The readers are those of the draw nodes of
// each kind; this file only lists them, maps their items to output pixels and clips them there.
// First: it brings the CUDA driver loader header, which must come before the toolkit's cuda.h
// that the item headers include.
#include "cuda_overlay_base.hpp"
#include "draw_bbox_items.hpp"
#include "draw_keypoint_items.hpp"
#include "draw_label_items.hpp"
#include "draw_skeleton_items.hpp"
#include "draw_trail_items.hpp"
#include "ml_debug_renderer.hpp"

#include <algorithm>
#include <climits>
#include <cmath>
#include <cstdint>
#include <string>
#include <variant>
#include <vector>

namespace cuda_overlay {

using MlDebugLayer = std::variant<BBoxItems, LabelItems, KeypointItems, TrailItems, SkeletonItems>;

/// `layers`: [{"kind": "boxes" | "labels" | "keypoints" | "trail" | "skeleton", ...}], each with
/// the parameters of the draw node of its kind. Errors name `owner` ("ml_debug" for the node).
inline std::vector<MlDebugLayer> parseMlDebugLayers(const Parameters& layers, const std::string& owner) {
    if (!layers.is_array() || layers.empty())
        throw Error(owner + ": layers must be a non-empty list of {\"kind\": ..., ...}");
    std::vector<MlDebugLayer> parsed;
    for (const auto& layer : layers) {
        if (!layer.is_object() || !layer.contains("kind") || !layer["kind"].is_string())
            throw Error(owner + ": every layer needs a kind: boxes, labels, keypoints, skeleton or trail");
        const std::string kind = layer["kind"].get<std::string>();
        const std::string name = owner + " " + kind + " layer " + std::to_string(parsed.size());
        if (kind == "boxes") parsed.emplace_back(BBoxItems::fromParams(layer, name));
        else if (kind == "labels") parsed.emplace_back(LabelItems::fromParams(layer, name));
        else if (kind == "keypoints") parsed.emplace_back(KeypointItems::fromParams(layer, name));
        else if (kind == "trail") parsed.emplace_back(TrailItems::fromParams(layer, name));
        else if (kind == "skeleton") parsed.emplace_back(SkeletonItems::fromParams(layer, name));
        else throw Error(owner + ": unknown layer kind " + kind + ": boxes, labels, keypoints, skeleton or trail");
    }
    return parsed;
}

/// Frame pixels to output pixels (x' = kx x + bx), and the output rectangle [x0, x1) x [y0, y1)
/// items may paint. The default maps a frame onto itself and lets the kernel clip to the frame.
struct ItemTransform {
    double kx = 1, ky = 1, bx = 0, by = 0;
    int x0 = 0, y0 = 0, x1 = INT_MAX, y1 = INT_MAX;

    double x(double v) const { return kx * v + bx; }
    double y(double v) const { return ky * v + by; }
    int width() const { return x1 - x0; }
    int height() const { return y1 - y0; }
    bool identity() const { return kx == 1 && ky == 1 && bx == 0 && by == 0 && x0 <= 0 && y0 <= 0 && x1 == INT_MAX && y1 == INT_MAX; }
};

// ---- items in output pixels, clipped on the host to the rectangle: the kernel clips to the frame only.

/// A line of `radius` around (ax, ay)-(bx, by), cut where its capsule would leave the rectangle.
/// Returns whether anything was added.
inline bool addClippedSegment(MlDebugRenderer& out, const ItemTransform& p, double ax, double ay, double bx, double by,
                              int radius, const DrawColor& color) {
    const double left = p.x0 + radius, right = (double)p.x1 - 1 - radius, top = p.y0 + radius, bottom = (double)p.y1 - 1 - radius;
    if (right < left || bottom < top) return false;
    if (!std::isfinite(ax) || !std::isfinite(ay) || !std::isfinite(bx) || !std::isfinite(by)) return false;
    // Liang-Barsky.
    double t0 = 0, t1 = 1;
    const double dx = bx - ax, dy = by - ay;
    const double edges[4][2] = {{-dx, ax - left}, {dx, right - ax}, {-dy, ay - top}, {dy, bottom - ay}};
    for (const auto& edge : edges) {
        const double step = edge[0], room = edge[1];
        if (step == 0) {
            if (room < 0) return false;
            continue;
        }
        const double t = room / step;
        if (step < 0) {
            if (t > t1) return false;
            t0 = std::max(t0, t);
        } else {
            if (t < t0) return false;
            t1 = std::min(t1, t);
        }
    }
    const LineSegment cut{(int)std::lround(ax + t0 * dx), (int)std::lround(ay + t0 * dy),
                          (int)std::lround(ax + t1 * dx), (int)std::lround(ay + t1 * dy)};
    out.addSegment(cut, radius, color);
    return true;
}

/// A dot wholly inside the rectangle, else nothing.
inline bool addClippedDot(MlDebugRenderer& out, const ItemTransform& p, double x, double y, int radius, const DrawColor& color) {
    if (!std::isfinite(x) || !std::isfinite(y)) return false;
    if (x - radius < p.x0 || y - radius < p.y0 || x + radius > (double)p.x1 - 1 || y + radius > (double)p.y1 - 1) return false;
    out.addDot(KeypointPos{(float)x, (float)y}, radius, color);
    return true;
}

/// A box outline: the kernel's box when it is inside the rectangle, else the sides that are.
inline bool addClippedBox(MlDebugRenderer& out, const ItemTransform& p, double x0, double y0, double x1, double y1,
                          int thickness, const DrawColor& color) {
    if (!std::isfinite(x0) || !std::isfinite(y0) || !std::isfinite(x1) || !std::isfinite(y1)) return false;
    if (x1 - x0 < 2 || y1 - y0 < 2) return false;
    if (x0 >= p.x0 && y0 >= p.y0 && x1 <= p.x1 && y1 <= p.y1) {
        BatchedBBox b;
        b.x1 = (int)std::lround(x0);
        b.y1 = (int)std::lround(y0);
        b.x2 = (int)std::lround(x1);
        b.y2 = (int)std::lround(y1);
        b.thickness = thickness;
        b.y_color = color.y;
        b.u_color = color.u;
        b.v_color = color.v;
        out.addBox(b);
        return true;
    }
    const int radius = thickness > 1 ? 1 : 0;
    bool any = addClippedSegment(out, p, x0, y0, x1, y0, radius, color);
    any |= addClippedSegment(out, p, x0, y1, x1, y1, radius, color);
    any |= addClippedSegment(out, p, x0, y0, x0, y1, radius, color);
    any |= addClippedSegment(out, p, x1, y0, x1, y1, radius, color);
    return any;
}

/// Collects a layer list's items for one frame into a renderer. Scratch is kept for its capacity.
class MlDebugCollector {
    std::vector<BatchedBBox> boxes_;
    std::vector<KeypointPos> points_;
    std::vector<LineSegment> segments_;
    std::vector<BatchedTextLabel> labels_;
    std::vector<char> text_;

    static DrawColor colorOf(const BatchedBBox& box) { return DrawColor{box.y_color, box.u_color, box.v_color}; }

    size_t room(const MlDebugRenderer& out, size_t start, size_t max_items) const {
        const size_t added = out.itemCount() - start;
        return added >= max_items ? 0 : max_items - added;
    }

    void collect(BBoxItems& layer, FramePayloads& payloads, const FrameGeometry& frame, uint64_t n,
                 MlDebugRenderer& out, const ItemTransform& to, size_t start, size_t max_items) {
        boxes_.clear();
        layer.collect(payloads, frame, n, boxes_);
        for (const BatchedBBox& box : boxes_) {
            if (!room(out, start, max_items)) return;
            if (to.identity()) out.addBox(box);
            else addClippedBox(out, to, to.x(box.x1), to.y(box.y1), to.x(box.x2), to.y(box.y2), box.thickness, colorOf(box));
        }
    }

    void collect(LabelItems& layer, FramePayloads& payloads, const FrameGeometry& frame, uint64_t n,
                 MlDebugRenderer& out, const ItemTransform& to, size_t start, size_t max_items) {
        if (to.identity() && max_items == SIZE_MAX) {
            const size_t first = out.labels().size();
            layer.collect(payloads, frame, n, out.labels(), out.text());
            out.addLabels(first);
            return;
        }
        // Each label keeps its size and moves with its corner; one that cannot sit inside the
        // rectangle is left out. Its text is copied into the renderer's blob.
        labels_.clear();
        text_.clear();
        layer.collect(payloads, frame, n, labels_, text_);
        const size_t first = out.labels().size();
        for (BatchedTextLabel label : labels_) {
            if (out.labels().size() - first >= room(out, start, max_items)) break;   // listed by addLabels below
            if (label.bg_w > to.width() || label.bg_h > to.height()) continue;
            int x = (int)std::lround(to.x(label.bg_x)), y = (int)std::lround(to.y(label.bg_y));
            if (x + label.bg_w <= to.x0 || y + label.bg_h <= to.y0 || x >= to.x1 || y >= to.y1) continue;
            x = std::max(to.x0, std::min(x, to.x1 - label.bg_w));
            y = std::max(to.y0, std::min(y, to.y1 - label.bg_h));
            const int dx = x - label.bg_x, dy = y - label.bg_y;
            label.bg_x += dx;
            label.bg_y += dy;
            label.origin_x += dx;
            label.origin_y += dy;
            const int lens[3] = {label.line1_len, label.line2_len, label.line3_len};
            int* offsets[3] = {&label.line1_offset, &label.line2_offset, &label.line3_offset};
            for (int i = 0; i < 3; ++i) {
                if (lens[i] <= 0) continue;
                *offsets[i] = appendTextBlob(out.text(), text_.data() + *offsets[i], lens[i]);
            }
            out.labels().push_back(label);
        }
        out.addLabels(first);
    }

    void collect(KeypointItems& layer, FramePayloads& payloads, const FrameGeometry& frame, uint64_t n,
                 MlDebugRenderer& out, const ItemTransform& to, size_t start, size_t max_items) {
        points_.clear();
        layer.collect(payloads, frame, n, points_);
        for (const KeypointPos& point : points_) {
            if (!room(out, start, max_items)) return;
            if (to.identity()) out.addDot(point, layer.radius(), layer.color());
            else addClippedDot(out, to, to.x(point.x), to.y(point.y), layer.radius(), layer.color());
        }
    }

    template <typename SegmentLayer>
    void collectSegments(SegmentLayer& layer, FramePayloads& payloads, const FrameGeometry& frame, uint64_t n,
                         MlDebugRenderer& out, const ItemTransform& to, size_t start, size_t max_items) {
        segments_.clear();
        layer.collect(payloads, frame, n, segments_);
        for (const LineSegment& s : segments_) {
            if (!room(out, start, max_items)) return;
            if (to.identity()) out.addSegment(s, layer.thickness(), layer.color());
            else addClippedSegment(out, to, to.x(s.x0), to.y(s.y0), to.x(s.x1), to.y(s.y1), layer.thickness(), layer.color());
        }
    }

    void collect(TrailItems& layer, FramePayloads& payloads, const FrameGeometry& frame, uint64_t n,
                 MlDebugRenderer& out, const ItemTransform& to, size_t start, size_t max_items) {
        collectSegments(layer, payloads, frame, n, out, to, start, max_items);
    }

    void collect(SkeletonItems& layer, FramePayloads& payloads, const FrameGeometry& frame, uint64_t n,
                 MlDebugRenderer& out, const ItemTransform& to, size_t start, size_t max_items) {
        collectSegments(layer, payloads, frame, n, out, to, start, max_items);
    }

public:
    /// Adds every layer's items for this frame to `renderer`, mapped by `to` (frame pixels ->
    /// output pixels) and clipped to its rectangle; at most `max_items` items. Returns the items added.
    size_t collect(std::vector<MlDebugLayer>& layers, FramePayloads& payloads, const FrameGeometry& frame,
                   uint64_t frame_counter, MlDebugRenderer& renderer, const ItemTransform& to = {},
                   size_t max_items = SIZE_MAX) {
        const size_t start = renderer.itemCount();
        for (MlDebugLayer& layer : layers) {
            if (!room(renderer, start, max_items)) break;
            std::visit([&](auto& items) { collect(items, payloads, frame, frame_counter, renderer, to, start, max_items); }, layer);
        }
        return renderer.itemCount() - start;
    }
};

}   // namespace cuda_overlay
