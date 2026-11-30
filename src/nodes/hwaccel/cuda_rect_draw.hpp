#pragma once
// GPU side of the CUDA compositor: kernel module lifetime and one draw call per
// frame that composes every resolved layer plus the background in a single
// kernel launch from a rect table. Owns no scheduling state; the node decides
// what to draw when.
#include "../../hwaccel.hpp"
#include "../../mixer/Retirement.hpp"
#include "../../mixer/primitives/compositor_layers.hpp"
#include "cuda_rect_entries.h"
#include "cuda_rect_table.h"
#include "cuda_rect_viewport.h"
#include "graphic_color.h"
#include "yuva_frame.hpp"
#include <cuda_loader/cuda_drvapi_dynlink_cuda.h>

extern "C" {
#include <libavutil/hwcontext.h>
#include <libavutil/hwcontext_cuda.h>
}

#include <memory>
#include <string>
#include <utility>
#include <vector>

namespace avp::mixer {

int checkCu(CUresult err, const char *func);
#define AVP_CHECK_CU(x) ::avp::mixer::checkCu((x), #x)

class RectArrayTextures;
class RectLinearTextures;

class CudaRectDraw {
public:
    struct Canvas {
        int width = 0;
        int height = 0;
        AVPixelFormat sw_fmt = AV_PIX_FMT_NONE;
        // Canvas transfer; unspecified skips color validation and treats graphics as SDR.
        AVColorTransferCharacteristic transfer = AVCOL_TRC_UNSPECIFIED;
        float sdr_white = kGraphicSdrWhite;
        float hdr_peak = kGraphicHdrPeak;
        // Draw a PQ/HLG source that is deeper than an 8-bit canvas anyway, keeping its tags.
        // Off, such a layer is an error (hdrOnEightBitCanvas): it needs tone mapping first.
        bool allow_hdr_depth_reduction = false;
        // The canvas is itself an alpha layer (yuva_frame.hpp): drawFlatten() composes it. Semiplanar
        // formats only.
        bool alpha_out = false;
    };

    /// Texture pools of sources no draw uses any more are destroyed here instead of in the draw.
    void setRetirement(std::shared_ptr<avp::mixer::Retirement> retirement) { retirement_ = std::move(retirement); }

    // Stream completion is for callers that already synchronize each output;
    // asynchronous callers keep the finer-grained event protecting the table.
    enum class TableCompletion { Event, Stream };
    /// `max_viewports`: how many separate rectangles drawOver() and drawFlatten() may launch before
    /// one launch over the canvas is taken instead; each costs a rect table of `max_layers`.
    CudaRectDraw(std::shared_ptr<HWAccelDevice> hw, Canvas canvas, int max_layers = 256,
                 TableCompletion table_completion = TableCompletion::Event, size_t max_viewports = kMaxViewports);
    ~CudaRectDraw();
    CudaRectDraw(const CudaRectDraw &) = delete;
    CudaRectDraw &operator=(const CudaRectDraw &) = delete;

    const Canvas &canvas() const { return canvas_; }
    int maxLayers() const { return max_layers_; }

    /// Canvas formats the composite kernel writes: semiplanar YUV with Cb before Cr (NV12, P010,
    /// P210) and packed 8-bit RGB without alpha (rgb0, bgr0).
    static bool canvasSupported(AVPixelFormat sw_fmt);

    /// Make the device's CUDA context current on this thread; throws when the hwaccel is unusable.
    void ensureDevice();
    /// Load the composite kernels and allocate the rect table once; throws without HAVE_NVCC=1.
    void ensureKernels();
    void unload();
    CUstream stream() const { return (CUstream)cuda_dev_->stream; }
    /// Wait for this stream's output and release any rect-table use it completed.
    void synchronize(CUstream stream);

    /// Compose the frame: background where nothing draws, then every resolved op in order, in one
    /// kernel launch. Validates each source's color tags against the canvas contract first.
    /// `color_src` decides the clear level (JPEG-range sources clear to 0). A layer's opacity
    /// below 1 weights a blended RGBA source's alpha; other kinds cannot fade and draw opaque.
    /// A layer's filter applies to YUV sources on YUV canvases; packed RGB draws bilinear.
    /// A YUV source deeper than the canvas is reduced to its depth (rounded, not dithered, not
    /// tone mapped); a PQ/HLG one on an 8-bit canvas throws unless the canvas allows it.
    void draw(CUstream stream, const std::vector<DrawOp> &ops, AVFrame *canvas, const AVFrame *color_src);

    /// As draw(), for a canvas whose bottom layer is `base` unchanged: a frame of the canvas's
    /// format and size drawn whole, unscaled, over the whole canvas. Copies `base` to the canvas
    /// and composes only the rectangles the other layers cover, so a key on a third of the
    /// picture costs a third of the kernel's work: a launch per rectangle, or, for a table with an
    /// alpha layer, one launch that leaves the tiles only the base reaches. The result is the one
    /// draw() gives.
    /// Returns false, having drawn nothing, when the layers are not of that shape or cover so
    /// much that one launch over the canvas is as cheap; the caller then calls draw().
    bool drawOver(CUstream stream, const std::vector<DrawOp> &ops, AVFrame *canvas, const AVFrame *color_src,
                  const AVFrame *base);
    /// Composes a canvas that is an alpha layer (Canvas::alpha_out; `canvas` from a YuvaPool): the
    /// layers premultiplied over video black in the colour planes and their coverage in A and Ac.
    /// One launch over the canvas writes only the tiles a layer reaches, so a graphics scene that
    /// spans the frame costs what its graphics cover; a member of half the canvas or more is culled
    /// by the occupancy of its own alpha, and the launch then writes every tile. `held` names where this same buffer holds
    /// something from its last use (the whole canvas for a new one), a rectangle per layer: those no
    /// layer covers now are cleared first, the rest of the buffer is transparent already; it is
    /// set to this draw's. Returns the rectangles drawn, merged so that none overlap; outside them
    /// the frame is exactly transparent (kAlphaRectsKey).
    std::vector<RectViewport> drawFlatten(CUstream stream, const std::vector<DrawOp> &ops, AVFrame *canvas,
                                          const AVFrame *color_src, std::vector<RectViewport> &held);
    /// Where a source frame's alpha may show (AvpRectLayer::occ): a map on the device, one byte
    /// per AVP_OCC_W x AVP_OCC_H pixels. Empty (map 0): unknown, every tile is drawn.
    struct AlphaOccupancy {
        CUdeviceptr map = 0;
        int stride = 0, rows = 0;
    };
    /// Reduces `frame`'s alpha into this instance's buffer number `buffer` (one per caller input,
    /// kept until unload) on `stream`, after the frame's producer: one read of its alpha. The
    /// result stays valid until the same buffer is reduced into again. Empty for a frame whose
    /// alpha it cannot read (a CUarray, a format without alpha, a YUV frame without alpha planes).
    AlphaOccupancy occupancy(CUstream stream, size_t buffer, const AVFrame *frame);
    /// The occupancy every later draw culls blended layers of these source frames with, until set
    /// again. Output is the same with it as without; it only skips tiles that draw nothing.
    void setOccupancy(std::vector<std::pair<const AVFrame *, AlphaOccupancy>> occupancy) { occupancy_ = std::move(occupancy); }

    /// Blended alpha layers left out because this canvas cannot draw them (a packed or other-format
    /// canvas, or a frame that lost its alpha planes): never drawn as an opaque box instead.
    uint64_t alphaLayersSkipped() const { return alpha_skipped_; }

    /// drawOver() gives up beyond this many separate rectangles (the default) or this share of the
    /// canvas; drawFlatten() then composes the whole canvas in one launch.
    static constexpr size_t kMaxViewports = 4;
    static constexpr int kMaxViewportPercent = 60;
    /// The rectangles a flatten buffer remembers (drawFlatten's `held`); past it, the whole canvas.
    static constexpr size_t kMaxHeldRects = 64;

    /// sw_format of a hardware frame, AV_PIX_FMT_NONE when it has no frames context.
    static AVPixelFormat frameSwFormat(const av::VideoFrame &f);
    static bool frameSupported(AVPixelFormat format);

private:
    std::shared_ptr<HWAccelDevice> hwaccel_;
    Canvas canvas_;
    const int max_layers_;
    const size_t max_viewports_;
    AVCUDADeviceContext *cuda_dev_ = nullptr;
    struct SharedModule;
    std::shared_ptr<SharedModule> shared_module_;   // the kernels' module, one per CUDA context (ensureKernels)
    CUmodule module_ = nullptr;
    CUfunction composite_kernel_ = nullptr;       // full: YUV, promote and RGB(A) layers
    CUfunction composite_yuv_kernel_ = nullptr;   // lean: no packed-RGB layers in the table
    CUfunction composite_packed_kernel_ = nullptr; // packed 4-byte RGB canvases
    CUfunction composite_opacity_kernel_ = nullptr; // full, plus faded RGBA layers (LayerSpec::opacity < 1)
    CUfunction composite_array_kernel_ = nullptr;
    CUfunction composite_yuv_array_kernel_ = nullptr;
    CUfunction composite_opacity_array_kernel_ = nullptr;
    // Tables with a layer whose filter is not bilinear or whose source is deeper than the canvas;
    // no other table reaches these.
    // The first two hold what the scaler's defaults use (demotion, the cubic at A = 0, 4 samples).
    CUfunction composite_yuv_filter_kernel_ = nullptr;        // no packed-RGB layers, linear sources
    CUfunction composite_yuv_array_filter_kernel_ = nullptr;  // no packed-RGB layers, some arrays
    CUfunction composite_yuv_wide_filter_kernel_ = nullptr;   // no packed-RGB layers, any storage and filter
    CUfunction composite_yuv_unit_filter_kernel_ = nullptr;   // the same, and CUarray planes' texture-unit taps
    CUfunction composite_filter_kernel_ = nullptr;            // any layer kind, fade, storage; packed layers bilinear
    CUfunction composite_rgb_filter_kernel_ = nullptr;        // the same, and packed-RGB layers under a filter
    CUfunction composite_linear_light_kernel_ = nullptr;      // rgb_filter's twin, for tables with a `linear_light` layer
    // Tables with a transformed layer (sub-pixel crop, rotation): YUV from linear buffers, and everything.
    CUfunction composite_yuv_affine_kernel_ = nullptr;
    CUfunction composite_affine_kernel_ = nullptr;
    // Tables holding an alpha layer: bilinear ones, lean and beside packed layers, beside YUV layers
    // under a filter, and everything, which also draws an alpha canvas (Canvas::alpha_out).
    CUfunction composite_yuva_kernel_ = nullptr, composite_yuva_rgb_kernel_ = nullptr, composite_yuva_filter_kernel_ = nullptr,
               composite_flatten_kernel_ = nullptr,
               composite_flatten_chroma_kernel_ = nullptr,   // the flatten pair: luma, chroma
               composite_flatten_lean_kernel_ = nullptr;     // an alpha canvas of bilinear, untransformed layers
    CUfunction occupancy_kernel_ = nullptr;   // alpha_occupancy
    std::vector<std::pair<CUdeviceptr, size_t>> occupancy_buffers_;   // device map, bytes; by caller buffer number
    std::vector<std::pair<const AVFrame *, AlphaOccupancy>> occupancy_;
    bool transform_warned_ = false; // a transformed layer on a packed canvas, drawn plain, logged once
    bool opacity_warned_ = false;   // an op with opacity < 1 on a kind that cannot blend, logged once
    bool filter_warned_ = false;    // an op naming a filter on a kind drawn bilinear, logged once
    uint64_t bad_sources_ = 0;      // layers left out because the driver did not know a plane (sourceProblem)
    uint64_t alpha_skipped_ = 0;    // blended alpha layers this canvas cannot draw (alphaLayerProblem)
    int64_t alpha_skip_logged_us_ = 0;
    // One table holds max_layers entries and the slot after them, where the flatten entry reads its
    // alpha planes (AvpRectAlphaOut). There is the whole-canvas table, one per viewport, and one
    // slot per viewport for drawFlatten's clearing launches, which have no layers.
    size_t tableStride() const { return size_t(max_layers_) + 1; }
    size_t tableEntries() const { return tableStride() * (1 + max_viewports_) + max_viewports_; }
    // Rect table: pinned host staging + device copy, one entry per op, reused every frame. The
    // upload reads the pinned staging when the stream reaches it, not when it is queued, so the
    // staging is not written again until the last draw's event or stream has completed.
    AvpRectLayer *table_host_ = nullptr;
    CUdeviceptr table_device_ = 0;
    CUevent table_done_ = nullptr;   // recorded after the last launch that reads the table
    const TableCompletion table_completion_;
    CUstream table_stream_ = nullptr;
    bool table_in_use_ = false;
    std::unique_ptr<RectArrayTextures> array_textures_;
    std::unique_ptr<RectLinearTextures> linear_textures_;   // filtering textures over packed frames in linear memory
    std::shared_ptr<avp::mixer::Retirement> retirement_;
    CUevent producer_ready_ = nullptr;
    std::vector<CUstream> waited_streams_;

    // Which kernel entry a table needs (cuda_rect_entries.h).
    using TableKinds = avp::mixer::TableKinds;
    std::vector<RectViewport> over_views_;   // drawOver's last rectangles, logged when they change

    void waitForTable();
    void tableQueued(CUstream stream);
    // `drawn`, when given, receives the index in `ops` of each op the table holds, in table order.
    int fillTable(CUstream stream, const std::vector<DrawOp> &ops, const AVFrame *canvas, TableKinds &kinds,
                  std::vector<size_t> *drawn = nullptr);
    void launch(CUstream stream, const TableKinds &kinds, CUdeviceptr table, int n, AVFrame *canvas,
                const AVFrame *color_src, const RectViewport &view);
    bool baseCoversCanvas(const DrawOp &op, const AVFrame *base) const;
    void fillTableEntry(const DrawOp &op, const AVFrame *canvas, AvpRectLayer &out);
    std::string alphaLayerProblem(const DrawOp &op) const;
    /// `ops` with every alpha layer that is placed 1:1 and names its rectangles (kAlphaRectsKey)
    /// replaced by one op per rectangle, in `split`; false when there is none to replace.
    bool splitAlphaLayers(const std::vector<DrawOp> &ops, std::vector<DrawOp> &split) const;
    void uploadAndLaunch(CUstream stream, const TableKinds &kinds, size_t first, int n, AVFrame *canvas,
                         const AVFrame *color_src, const RectViewport &view);
    std::string sourceProblem(const DrawOp &op, const AvpRectLayer &entry) const;
    void waitForProducer(const AVFrame *src, CUstream stream);
    void validateSourceColor(const av::VideoFrame &src, bool packed_rgb, const AVFrame *canvas) const;
};

}
