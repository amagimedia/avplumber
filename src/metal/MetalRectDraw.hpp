#pragma once
// Metal implementation of the compositor's draw: resolved DrawOps (compositor_layers.hpp) become
// textured quads on a BGRA canvas. The ObjC/Metal details are behind a PIMPL so the node shells
// stay plain C++.
#include <avcpp/frame.h>

#include <memory>
#include <vector>

#include "../mixer/primitives/compositor_layers.hpp"

class InstanceData;

namespace avp::metal {

struct Canvas {
    int width = 0;
    int height = 0;
    AVPixelFormat sw_fmt = AV_PIX_FMT_NONE;
    AVColorTransferCharacteristic transfer = AVCOL_TRC_UNSPECIFIED;
    bool alpha_out = false;
};

class MetalRectDraw {
public:
    MetalRectDraw(InstanceData &instance, Canvas canvas, int max_layers = 256);
    ~MetalRectDraw();
    MetalRectDraw(const MetalRectDraw &) = delete;
    MetalRectDraw &operator=(const MetalRectDraw &) = delete;

    const Canvas &canvas() const { return canvas_; }
    static bool canvasSupported(AVPixelFormat sw_fmt);

    // Draws `ops` in order onto `output` (a VideoToolbox frame with a BGRA CVPixelBuffer), clearing
    // the rest of the canvas to black. Blocks until the GPU is done, so the output is safe to hand
    // to a cross-process consumer.
    void draw(const std::vector<avp::mixer::DrawOp> &ops, const av::VideoFrame &output,
              const av::VideoFrame *color_src);

    // A crossfade (alpha 0 = a, 1 = b) or a dip through `dip_color` (RGB 0..1) onto `output`.
    void mix(const av::VideoFrame &a, const av::VideoFrame &b, const av::VideoFrame &output,
             float alpha, const float dip_color[3], bool dip);

private:
    struct Impl;
    std::unique_ptr<Impl> impl_;
    Canvas canvas_;
};

}  // namespace avp::metal
