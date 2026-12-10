#include "cuda_rect_draw.hpp"
#include "../../frame_alpha_mode.hpp"
#include <map>
#include <mutex>
#include "cuda_rect_texture.h"
#include "../../mixer/primitives/compositor_color.hpp"
#ifdef HAVE_CUDA_RECT_SCALE
#include "../../../objs/src/nodes/hwaccel/cuda_rect_scale.ptx.h"
#endif

extern "C" {
#include <libavutil/dict.h>
#include <libavutil/pixdesc.h>
#include <libavutil/time.h>
}

#include <algorithm>
#include <cmath>
#include <cstdlib>
#include <cstring>
#include <sstream>
#include <string>
#include <utility>
#include "cuda_rect_array.hpp"
#include "cuda_linear_textures.hpp"

namespace avp::mixer {

class RectLinearTextures : public avp::cuda::LinearTextures<checkCu> {};

int checkCu(CUresult err, const char *func) {
    if (err == CUDA_SUCCESS)
        return 0;
    const char *err_name = nullptr;
    const char *err_string = nullptr;
    if (cuGetErrorName && cuGetErrorString) {
        cuGetErrorName(err, &err_name);
        cuGetErrorString(err, &err_string);
    }
    logstream << "cuda_rect_overlay: " << func << " failed: " << (err_name ? err_name : "?") << ": "
              << (err_string ? err_string : "?");
    return -1;
}

namespace {

/// Samples per lane group of plane 0: 1 for luma, the packed step for RGB canvases.
int plane0Lanes(AVPixelFormat fmt) {
    const AVPixFmtDescriptor *d = av_pix_fmt_desc_get(fmt);
    int lanes = 1;
    for (int c = 0; d && c < d->nb_components; ++c)
        if (d->comp[c].plane == 0) lanes = std::max(lanes, d->comp[c].step / sampleBytes(fmt));
    return lanes;
}

/// Table code of the filter that draws a resolved layer.
int tableFilter(const LayerSpec &layer) {
    switch (drawFilter(layer)) {
    case ScaleFilter::Bicubic:
        return layer.filter.bicubic_param == 0.f ? AVP_RECT_FILTER_BICUBIC_A0 : AVP_RECT_FILTER_BICUBIC;
    case ScaleFilter::Multisample:
        return layer.filter.samples == 8 ? AVP_RECT_FILTER_MULTISAMPLE8 : AVP_RECT_FILTER_MULTISAMPLE4;
    case ScaleFilter::Area:
        return AVP_RECT_FILTER_AREA;
    default:
        return AVP_RECT_FILTER_BILINEAR;
    }
}

} // namespace

/// The kernels' module, loaded once per CUDA context and shared by every CudaRectDraw on it until
/// the last one goes. Loading it JIT-compiles (or reads back) the PTX under the driver's context
/// lock, which holds back every launch in the context meanwhile: a compositor created while the
/// show runs (a scene flattened live) cost the compositors on air several deadlines doing it alone.
struct CudaRectDraw::SharedModule {
    CUcontext context = nullptr;
    CUmodule module = nullptr;
    ~SharedModule() {
        if (!module) return;
        cuCtxPushCurrent(context);
        AVP_CHECK_CU(cuModuleUnload(module));
        CUcontext popped;
        cuCtxPopCurrent(&popped);
    }

    static std::shared_ptr<SharedModule> get(CUcontext context, const std::string &image) {
        static std::mutex mutex;
        static std::map<CUcontext, std::weak_ptr<SharedModule>> loaded;
        std::lock_guard<std::mutex> lock(mutex);
        if (auto shared = loaded[context].lock()) return shared;
        auto shared = std::make_shared<SharedModule>();
        shared->context = context;
        if (AVP_CHECK_CU(cuModuleLoadDataEx(&shared->module, image.c_str(), 0, nullptr, nullptr))) {
            shared->module = nullptr;
            return nullptr;
        }
        loaded[context] = shared;
        return shared;
    }
};

CudaRectDraw::CudaRectDraw(std::shared_ptr<HWAccelDevice> hw, Canvas canvas, int max_layers,
                           TableCompletion table_completion, size_t max_viewports)
    : hwaccel_(std::move(hw)), canvas_(canvas), max_layers_(max_layers), max_viewports_(std::max<size_t>(max_viewports, 1)),
      table_completion_(table_completion) {
    if (canvas_.alpha_out && !yuvaCanvasFormat(canvas_.sw_fmt))
        throw Error("cuda_rect_overlay: an alpha canvas must be nv12, nv16, p010le or p210le");
}

CudaRectDraw::~CudaRectDraw() { unload(); }

bool CudaRectDraw::frameSupported(AVPixelFormat format) {
    return format == AV_PIX_FMT_CUDA || avp::cuda::isArrayFormat(format);
}

AVPixelFormat CudaRectDraw::frameSwFormat(const av::VideoFrame &f) {
    if (!f.raw() || !f.raw()->hw_frames_ctx || !f.raw()->hw_frames_ctx->data)
        return AV_PIX_FMT_NONE;
    AVHWFramesContext *ctx = (AVHWFramesContext *)f.raw()->hw_frames_ctx->data;
    return ctx ? ctx->sw_format : AV_PIX_FMT_NONE;
}

bool CudaRectDraw::canvasSupported(AVPixelFormat sw_fmt) {
    const AVPixFmtDescriptor *d = av_pix_fmt_desc_get(sw_fmt);
    // No alpha: the canvas clear has no opaque-alpha pattern for it (planeClearValue).
    if (!d || (d->flags & (AV_PIX_FMT_FLAG_BITSTREAM | AV_PIX_FMT_FLAG_ALPHA)))
        return false;
    const int planes = av_pix_fmt_count_planes(sw_fmt);
    if (d->flags & AV_PIX_FMT_FLAG_RGB)
        return planes == 1 && sampleBytes(sw_fmt) == 1 && plane0Lanes(sw_fmt) == 4;
    // The kernels write Cb before Cr in the chroma plane; NV21 and NV42 store Cr first.
    return planes == 2 && d->nb_components == 3 && d->comp[1].offset < d->comp[2].offset;
}

void CudaRectDraw::ensureDevice() {
    if (!hwaccel_ || !hwaccel_->deviceContext() || !hwaccel_->deviceContext()->data)
        throw Error("cuda_rect_overlay: invalid hwaccel device");
    AVHWDeviceContext *devctx = (AVHWDeviceContext *)hwaccel_->deviceContext()->data;
    cuda_dev_ = (AVCUDADeviceContext *)devctx->hwctx;
    if (!cuda_dev_ || !cuda_dev_->cuda_ctx)
        throw Error("cuda_rect_overlay: CUDA hwctx missing");
    if (AVP_CHECK_CU(cuCtxSetCurrent(cuda_dev_->cuda_ctx)))
        throw Error("cuda_rect_overlay: cuCtxSetCurrent failed");
}

void CudaRectDraw::ensureKernels() {
#ifdef HAVE_CUDA_RECT_SCALE
    if (composite_kernel_) return;
    ensureDevice();
    const std::string image(avpl_rect_scale_ptx, avpl_rect_scale_ptx + avpl_rect_scale_ptx_len);
    shared_module_ = SharedModule::get(cuda_dev_->cuda_ctx, image);
    module_ = shared_module_ ? shared_module_->module : nullptr;
    if (!module_ ||
        AVP_CHECK_CU(cuModuleGetFunction(&composite_kernel_, module_, "composite_planes")) ||
        AVP_CHECK_CU(cuModuleGetFunction(&composite_yuv_kernel_, module_, "composite_planes_yuv")) ||
        AVP_CHECK_CU(cuModuleGetFunction(&composite_packed_kernel_, module_, "composite_planes_packed4")) ||
        AVP_CHECK_CU(cuModuleGetFunction(&composite_opacity_kernel_, module_, "composite_planes_opacity")) ||
        AVP_CHECK_CU(cuModuleGetFunction(&composite_array_kernel_, module_, "composite_planes_array")) ||
        AVP_CHECK_CU(cuModuleGetFunction(&composite_yuv_array_kernel_, module_, "composite_planes_yuv_array")) ||
        AVP_CHECK_CU(cuModuleGetFunction(&composite_opacity_array_kernel_, module_, "composite_planes_opacity_array")) ||
        AVP_CHECK_CU(cuModuleGetFunction(&composite_yuv_filter_kernel_, module_, "composite_planes_yuv_filter")) ||
        AVP_CHECK_CU(cuModuleGetFunction(&composite_yuv_array_filter_kernel_, module_, "composite_planes_yuv_array_filter")) ||
        AVP_CHECK_CU(cuModuleGetFunction(&composite_yuv_wide_filter_kernel_, module_, "composite_planes_yuv_wide_filter")) ||
        AVP_CHECK_CU(cuModuleGetFunction(&composite_yuv_unit_filter_kernel_, module_, "composite_planes_yuv_unit_filter")) ||
        AVP_CHECK_CU(cuModuleGetFunction(&composite_filter_kernel_, module_, "composite_planes_filter")) ||
        AVP_CHECK_CU(cuModuleGetFunction(&composite_rgb_filter_kernel_, module_, "composite_planes_rgb_filter")) ||
        AVP_CHECK_CU(cuModuleGetFunction(&composite_linear_light_kernel_, module_, "composite_planes_linear_light")) ||
        AVP_CHECK_CU(cuModuleGetFunction(&composite_yuv_affine_kernel_, module_, "composite_planes_yuv_affine")) ||
        AVP_CHECK_CU(cuModuleGetFunction(&composite_affine_kernel_, module_, "composite_planes_affine")) ||
        AVP_CHECK_CU(cuModuleGetFunction(&composite_yuva_kernel_, module_, "composite_planes_yuva")) ||
        AVP_CHECK_CU(cuModuleGetFunction(&composite_yuva_rgb_kernel_, module_, "composite_planes_yuva_rgb")) ||
        AVP_CHECK_CU(cuModuleGetFunction(&composite_yuva_filter_kernel_, module_, "composite_planes_yuva_filter")) ||
        AVP_CHECK_CU(cuModuleGetFunction(&composite_flatten_kernel_, module_, "composite_planes_flatten")) ||
        AVP_CHECK_CU(cuModuleGetFunction(&composite_flatten_chroma_kernel_, module_, "composite_planes_flatten_chroma")) ||
        AVP_CHECK_CU(cuModuleGetFunction(&composite_flatten_lean_kernel_, module_, "composite_planes_flatten_lean")) ||
        AVP_CHECK_CU(cuModuleGetFunction(&occupancy_kernel_, module_, "alpha_occupancy")))
        throw Error("cuda_rect_overlay: cannot load the composite kernel");
    int shared_limit = 0;
    CUdevice device;
    if (AVP_CHECK_CU(cuCtxGetDevice(&device)) ||
        AVP_CHECK_CU(cuDeviceGetAttribute(&shared_limit, CU_DEVICE_ATTRIBUTE_MAX_SHARED_MEMORY_PER_BLOCK, device)) ||
        max_layers_ <= 0 || (size_t(max_layers_) + 31) / 32 * sizeof(unsigned int) > size_t(shared_limit))
        throw Error("cuda_rect_overlay: max_layers exceeds the kernel's shared memory capacity");
    const size_t bytes = sizeof(AvpRectLayer) * tableEntries();
    if (AVP_CHECK_CU(cuMemHostAlloc((void **)&table_host_, bytes, 0)) ||
        AVP_CHECK_CU(cuMemAlloc(&table_device_, bytes)))
        throw Error("cuda_rect_overlay: cannot allocate the rect table");
#else
    throw Error("cuda_rect_overlay: compositing requires a build with HAVE_NVCC=1");
#endif
}

void CudaRectDraw::unload() {
    if (module_) {
        cuCtxSetCurrent(cuda_dev_->cuda_ctx);
        AVP_CHECK_CU(cuStreamSynchronize(cuda_dev_->stream));
        if (producer_ready_) { AVP_CHECK_CU(cuEventDestroy(producer_ready_)); producer_ready_ = nullptr; }
        if (table_done_) { AVP_CHECK_CU(cuEventDestroy(table_done_)); table_done_ = nullptr; }
        table_in_use_ = false;
        array_textures_.reset();
        linear_textures_.reset();
        for (auto &buffer : occupancy_buffers_)
            if (buffer.first) AVP_CHECK_CU(cuMemFree(buffer.first));
        occupancy_buffers_.clear();
        occupancy_.clear();
        if (table_device_) { AVP_CHECK_CU(cuMemFree(table_device_)); table_device_ = 0; }
        if (table_host_) { AVP_CHECK_CU(cuMemFreeHost(table_host_)); table_host_ = nullptr; }
        shared_module_.reset();   // the last one unloads it
        module_ = nullptr;
        composite_kernel_ = composite_yuv_kernel_ = composite_packed_kernel_ = composite_opacity_kernel_ = nullptr;
        composite_array_kernel_ = composite_yuv_array_kernel_ = composite_opacity_array_kernel_ = nullptr;
        composite_yuv_filter_kernel_ = composite_yuv_array_filter_kernel_ = composite_filter_kernel_ = nullptr;
        composite_yuv_wide_filter_kernel_ = composite_yuv_unit_filter_kernel_ = composite_rgb_filter_kernel_ = nullptr;
        composite_linear_light_kernel_ = composite_yuva_kernel_ = composite_yuva_rgb_kernel_ = composite_yuva_filter_kernel_ = nullptr;
        composite_flatten_kernel_ = composite_flatten_chroma_kernel_ = composite_flatten_lean_kernel_ = nullptr;
        occupancy_kernel_ = nullptr;
    }
}

CudaRectDraw::AlphaOccupancy CudaRectDraw::occupancy(CUstream stream, size_t buffer, const AVFrame *src) {
    ensureKernels();
    if (!src || src->format != AV_PIX_FMT_CUDA || !src->hw_frames_ctx) return {};
    const AVPixelFormat fmt = ((const AVHWFramesContext *)src->hw_frames_ctx->data)->sw_format;
    unsigned long long data = 0;
    int textured = 0, pitch = 0, step = 0, rgb_step, r_off, g_off, b_off;
    unsigned int mask = 0;
    YuvaPlanes alpha;
    if (yuvaPlanes(src, &alpha)) {
        // An alpha layer is premultiplied over black: where A is 0 its colour is black.
        data = alpha.a;
        pitch = alpha.a_pitch;
        step = sampleBytes(fmt);
        mask = step == 2 ? 0xFFFFu : 0xFFu;
    } else if (isPackedRgb8(fmt, rgb_step, r_off, g_off, b_off) && rgb_step == 4 && packedAlphaOffset(fmt) >= 0) {
        bool premultiplied = false;
#if AVP_HAVE_FRAME_ALPHA_MODE
        premultiplied = src->alpha_mode == AVALPHA_MODE_PREMULTIPLIED;
#endif
        // Premultiplied colour is drawn even where alpha is 0 (it adds light): every byte counts.
        mask = premultiplied ? ~0u : 0xFFu << (8 * packedAlphaOffset(fmt));
        step = 4;
        if (const TextureFrameDesc *tex = textureFrameDesc(src)) {
            data = tex->tex;
            textured = 1;
        } else {
            data = (unsigned long long)(uintptr_t)src->data[0];
            pitch = src->linesize[0];
        }
    } else {
        return {};
    }
    int w = src->width, h = src->height;
    int stride = (w + AVP_OCC_W - 1) / AVP_OCC_W;
    const int rows = (h + AVP_OCC_H - 1) / AVP_OCC_H;
    const size_t bytes = size_t(stride) * rows;
    if (occupancy_buffers_.size() <= buffer) occupancy_buffers_.resize(buffer + 1, {0, 0});
    auto &[map, capacity] = occupancy_buffers_[buffer];
    if (capacity < bytes) {
        // The stream may still read the old map: wait before freeing it.
        if (map && (AVP_CHECK_CU(cuStreamSynchronize(stream)) || AVP_CHECK_CU(cuMemFree(map))))
            throw Error("cuda_rect_overlay: cannot free an occupancy map");
        map = 0;
        capacity = 0;
        if (AVP_CHECK_CU(cuMemAlloc(&map, bytes))) throw Error("cuda_rect_overlay: cannot allocate an occupancy map");
        capacity = bytes;
    }
    waitForProducer(src, stream);
    unsigned char *out = (unsigned char *)(uintptr_t)map;
    void *args[] = {&data, &textured, &pitch, &step, &mask, &w, &h, &out, &stride};
    if (AVP_CHECK_CU(cuLaunchKernel(occupancy_kernel_, stride, rows, 1, AVP_OCC_W, 8, 1, 0, stream, args, nullptr)))
        throw Error("cuda_rect_overlay: occupancy launch failed");
    return {map, stride, rows};
}

void CudaRectDraw::validateSourceColor(const av::VideoFrame &src, bool packed_rgb, const AVFrame *canvas) const {
    if (canvas_.transfer == AVCOL_TRC_UNSPECIFIED)
        return;
    const AVFrame *frame = src.raw();
    const bool valid = packed_rgb
        ? isSdrGraphicColor(*frame)
        : frame->color_trc == canvas->color_trc &&
          frame->color_primaries == canvas->color_primaries &&
          frame->colorspace == canvas->colorspace && frame->color_range == AVCOL_RANGE_MPEG;
    if (!valid)
        throw Error("cuda_rect_overlay: missing or mismatched source color metadata; "
                    "declare source color and normalize to the canvas before compositing");
}

// A transformed layer's plane `p` in its table entry (the affine entries read these).
static void setAffine(const avp::mixer::AffinePlane &plane, int p, const LayerSpec &L, AvpRectLayer &out) {
    out.affine = 1;
    out.transparency = L.opacity < 1.f && !L.blend ? 1.f - L.opacity : 0.f;
    std::copy(plane.m, plane.m + 6, out.m[p]);
    std::copy(plane.edge, plane.edge + 4, out.edge[p]);
    std::copy(plane.aa, plane.aa + 2, out.aa[p]);
    std::copy(plane.footprint, plane.footprint + 2, out.footprint[p]);
}

// One table entry from a resolved op. Per-plane geometry goes through lumaRectToPlaneRegion in
// bytes and then lane groups.
void CudaRectDraw::fillTableEntry(const DrawOp &op, const AVFrame *canvas, AvpRectLayer &out) {
    const AVPixelFormat sw_fmt = canvas_.sw_fmt;
    if (op.transform && av_pix_fmt_count_planes(sw_fmt) == 1) {
        // Packed canvases have no affine entry: the box, unrotated, from the enclosing crop.
        if (!std::exchange(transform_warned_, true))
            logstream << "cuda_rect_overlay: rotation, flips and sub-pixel crops need a YUV canvas; drawing it plain";
        DrawOp plain = op;
        plain.transform.reset();
        const auto &b = op.transform->box;
        Rect crop{op.layer.crop_x, op.layer.crop_y, op.layer.crop_w, op.layer.crop_h};
        Rect dst{int(std::lround(b.x)), int(std::lround(b.y)), int(std::lround(b.w)), int(std::lround(b.h))};
        if (!avp::mixer::clipLayer(crop, dst, op.transform->clip)) { out = AvpRectLayer{}; return; }
        plain.layer.crop_x = crop.x; plain.layer.crop_y = crop.y; plain.layer.crop_w = crop.w; plain.layer.crop_h = crop.h;
        plain.layer.dst_x = dst.x; plain.layer.dst_y = dst.y; plain.layer.dst_w = dst.w; plain.layer.dst_h = dst.h;
        return fillTableEntry(plain, canvas, out);
    }
    const LayerSpec &L = op.layer;
    const AVFrame *src = op.src->raw();
    const AVPixelFormat src_sw_fmt = frameSwFormat(*op.src);
    int rgb_step, r_off, g_off, b_off;
    const bool packed_rgb = isPackedRgb8(src_sw_fmt, rgb_step, r_off, g_off, b_off);
    validateSourceColor(*op.src, packed_rgb, canvas);
    const bool sized = L.dst_w > 0;
    const int dstw = sized ? L.dst_w : L.crop_w, dsth = sized ? L.dst_h : L.crop_h;
    const AVPixFmtDescriptor *dd = av_pix_fmt_desc_get(sw_fmt);
    const int dst_bytes = sampleBytes(sw_fmt);
    const int planes = av_pix_fmt_count_planes(sw_fmt);
    // Whether this layer may take its multisample or area taps from the texture unit, decided here
    // once (unitTapsAllowed); the textures are asked for only then. `source_hdr`: a YUV source's PQ
    // or HLG codes, which allow_hdr_depth_reduction can put on an 8-bit canvas.
    auto unitTaps = [&](bool source_hdr, float shrink_x, float shrink_y, bool linear_light = false) {
        return avp::mixer::unitTapsAllowed(dd->comp[0].depth, hdrTransferName(canvas_.transfer) || source_hdr, shrink_x,
                                           shrink_y, linear_light);
    };
    out = AvpRectLayer{};
    if (L.yuv_lut) {
        if (src_sw_fmt != AV_PIX_FMT_NV12 || sw_fmt != AV_PIX_FMT_NV12)
            throw Error("cuda_rect_overlay: yuv_lut requires NV12 source and canvas");
        out.yuv_lut = 1;
        for (size_t p = 0; p < 3; ++p)
            std::copy((*L.yuv_lut)[p].begin(), (*L.yuv_lut)[p].end(), out.lut[p]);
    }
    const bool array = avp::cuda::isArrayFormat(static_cast<AVPixelFormat>(src->format));
    if (array && packed_rgb)
        throw Error("cuda_rect_overlay: CUarray input must be semiplanar YUV");
    const TextureFrameDesc *texture = textureFrameDesc(src);
    if (texture && !(packed_rgb && src_sw_fmt != sw_fmt && isRgbToYuvConvertible(src_sw_fmt, sw_fmt)))
        throw Error("cuda_rect_overlay: texture-backed inputs (DMA-BUF imports) require RGB-to-YUV composition");

    if (packed_rgb && src_sw_fmt != sw_fmt && isRgbToYuvConvertible(src_sw_fmt, sw_fmt)) {
        const int a_off = packedAlphaOffset(src_sw_fmt);
        const bool blend = L.blend && a_off >= 0;
        out.step = rgb_step; out.r_off = r_off; out.g_off = g_off; out.b_off = b_off; out.a_off = a_off;
        out.mul = blend ? L.opacity : 1.f;
        // Only YUV canvases get here (isRgbToYuvConvertible), and only composite_planes_rgb_filter
        // and the affine entry draw a packed layer under a filter other than bilinear: the table's
        // rgb_filter kind selects the former.
        out.filter = tableFilter(L);
        out.filter_param = -L.filter.bicubic_param;
        // The kernel averages in linear light under the filters made of bilinear taps only (the same
        // rule as for the filtering textures below); a cubic's overshoot and the exact bilinear path
        // stay on the stored codes. So does a transformed layer, and every layer of a table that
        // holds one: the affine entries do not have this code (compositeEntry).
        out.linear_light = L.filter.linear_light && avp_rect_tap_filter(out.filter);
#if AVP_HAVE_FRAME_ALPHA_MODE
        out.premultiplied = src->alpha_mode == AVALPHA_MODE_PREMULTIPLIED;
#endif
        if (const TextureFrameDesc *tex = texture) {
            // DMA-BUF import: sample the mapped array through its texture object.
            if (rgb_step != 4 || tex->width != src->width || tex->height != src->height)
                throw Error("cuda_rect_overlay: texture-backed source must be 4-byte packed RGB at frame size");
            out.kind = blend ? AVP_RECT_KIND_RGBA_TEX : AVP_RECT_KIND_RGB_TEX;
            out.src[0] = tex->tex;
        } else {
            out.kind = blend ? AVP_RECT_KIND_RGBA : AVP_RECT_KIND_RGB;
            out.src[0] = (unsigned long long)(uintptr_t)src->data[0];
            out.src_pitch[0] = src->linesize[0];
        }
        out.sx[0] = L.crop_x; out.sy[0] = L.crop_y; out.sw[0] = L.crop_w; out.sh[0] = L.crop_h;
        out.dx[0] = L.dst_x; out.dy[0] = L.dst_y; out.dw[0] = dstw; out.dh[0] = dsth;
        // Chroma sites owned by this layer: the blocks whose (aligned) luma origin lies in the rect.
        const int bw = 1 << dd->log2_chroma_w, bh = 1 << dd->log2_chroma_h;
        out.dx[1] = L.dst_x >> dd->log2_chroma_w;
        out.dy[1] = L.dst_y >> dd->log2_chroma_h;
        out.dw[1] = (L.dst_x + dstw + bw - 1) / bw - out.dx[1];
        out.dh[1] = (L.dst_y + dsth + bh - 1) / bh - out.dy[1];
        if (L.dst_x + dstw <= 0) out.dw[1] = 0;
        if (L.dst_y + dsth <= 0) out.dh[1] = 0;
        if (op.transform) {
            // Every luma position maps through plane 0, chroma blocks included; dst and crop
            // already hold the bounds and taps.
            const auto plane = avp::mixer::affinePlane(*op.transform, 0, 0, 0, 0);
            if (!plane) { out = AvpRectLayer{}; return; }
            setAffine(*plane, 0, op.layer, out);
        }
        // The texture unit takes the bilinear taps of a multisample or area filter (8-bit tap
        // weights: cuda_rect_scale.cu, FilteredTexturePlane) where the plain mean of the stored
        // channels is the filter's result: an opaque layer, or one whose colour is premultiplied.
        // Straight alpha averages colour weighted by alpha, and the cubics and bilinear draw exact
        // texels. The shrink is a transformed layer's footprint (the affine entry samples with it), and
        // a rotated one keeps exact taps (axisAligned); a `linear_light` layer needs the larger shrink
        // unitTapsAllowed sets for it, for src[1] too.
        const bool unit_taps = rgb_step == 4 && (!blend || out.premultiplied) && avp_rect_tap_filter(out.filter) &&
                               (op.transform ? avp::mixer::axisAligned(out.m[0]) &&
                                                   unitTaps(false, out.footprint[0][0], out.footprint[0][1], out.linear_light)
                                             : unitTaps(false, float(L.crop_w) / dstw, float(L.crop_h) / dsth,
                                                        out.linear_light));
        if (!unit_taps) return;
        if (texture) {
            out.src[1] = filteredFrameTexture(src);
            // Only an opaque layer reads linear_tex: sRGB-decoded premultiplied texels would not give
            // premultiplied linear light, so keys convert texel by texel.
            if (out.linear_light && !blend) out.linear_tex = filteredFrameTexture(src, /*linear_light=*/true);
        } else {
            // Linear memory (uploads, packed_to_cuda): a texture bound to the frame's buffer.
            if (!linear_textures_) linear_textures_ = std::make_unique<RectLinearTextures>();
            out.src[1] = linear_textures_->get((CUdeviceptr)out.src[0], src->width, src->height, src->linesize[0]);
        }
        return;
    }

    const bool promote = src_sw_fmt != sw_fmt && isYuvPromoteConvertible(src_sw_fmt, sw_fmt);
    const bool demote = src_sw_fmt != sw_fmt && isYuvDemoteConvertible(src_sw_fmt, sw_fmt);
    if (!promote && !demote && src_sw_fmt != sw_fmt)
        throw Error("cuda_rect_overlay: source format " + std::string(av_get_pix_fmt_name(src_sw_fmt)) +
                    " cannot be drawn onto a " + av_get_pix_fmt_name(sw_fmt) + " canvas");
    // A canvas with a colour contract refused such a source above; one without must not turn
    // it into an SDR-looking frame either.
    if (demote && !canvas_.allow_hdr_depth_reduction)
        if (const char *hdr = hdrOnEightBitCanvas(src->color_trc, sw_fmt))
            throw Error(hdrOnEightBitError("cuda_rect_overlay", hdr));
    const AVPixelFormat geometry_fmt = promote || demote ? src_sw_fmt : sw_fmt;
    // Chosen here, once per layer; the kernel only follows the table. Packed canvases have no
    // filter entry and stay bilinear.
    out.filter = planes > 1 ? tableFilter(L) : AVP_RECT_FILTER_BILINEAR;
    out.filter_param = -L.filter.bicubic_param;
    const std::array<CUtexObject, 2> *textures = nullptr;
    if (array) {
        if (!array_textures_) array_textures_ = std::make_unique<RectArrayTextures>();
        textures = &array_textures_->get(src, cuda_dev_->cuda_ctx);
        // The texture unit takes the bilinear taps of a decoder surface's 8-sample or area filter
        // too (8-bit tap weights: cuda_rect_scale.cu, FilteredTexturePlane). It cannot pass codes
        // through a table before blending them, and the affine entries draw exact texels. Not under
        // 4 samples: the lean array entry those tables take has no texture path (kFilters 1). And
        // only where unitTapsAllowed lets the unit's weights near the exact taps.
        if ((out.filter == AVP_RECT_FILTER_MULTISAMPLE8 || out.filter == AVP_RECT_FILTER_AREA) && !out.yuv_lut &&
            !op.transform && unitTaps(hdrTransferName(src->color_trc), float(L.crop_w) / dstw, float(L.crop_h) / dsth)) {
            const auto &filtered = array_textures_->filtered(src, cuda_dev_->cuda_ctx);
            std::copy(filtered.begin(), filtered.end(), out.yuv_filtered);
        }
    }
    out.kind = demote ? AVP_RECT_KIND_DEMOTE : promote ? AVP_RECT_KIND_PROMOTE : AVP_RECT_KIND_YUV;
    // An alpha layer blends through its own planes, weighted by the layer's opacity. Not blended,
    // it is its colour planes, the fill over black: a YUV layer. fillTable() left out the ones this
    // canvas cannot blend (alphaLayerProblem), so the format is the canvas's here.
    YuvaPlanes alpha;
    const bool alpha_layer = L.blend && yuvaPlanes(src, &alpha);
    if (alpha_layer) {
        out.kind = AVP_RECT_KIND_YUVA;
        out.alpha_src[0] = alpha.a; out.alpha_src[1] = alpha.ac;
        out.alpha_pitch[0] = alpha.a_pitch; out.alpha_pitch[1] = alpha.ac_pitch;
    }
    out.yuv_texture = array;
    out.src_bytes = sampleBytes(geometry_fmt);
    out.src_shift = storageShift(geometry_fmt);
    const AVPixFmtDescriptor *sd = av_pix_fmt_desc_get(geometry_fmt);
    // 2^(canvas depth - source depth): 4 for NV12 on P010, 0.25 for P010 on NV12.
    if (alpha_layer && (array || out.yuv_filtered[0] || out.yuv_filtered[1]))
        throw Error("cuda_rect_overlay: an alpha layer must be in linear memory");
    out.mul = alpha_layer ? L.opacity : promote || demote ? std::ldexp(1.f, dd->comp[0].depth - sd->comp[0].depth) : 1.f;
    for (int p = 0; p < planes; ++p) {
        if (!array && !src->data[p])
            throw Error("cuda_rect_overlay: source frame lacks plane " + std::to_string(p));
        const int lanes = p ? 2 : plane0Lanes(sw_fmt);
        int sx, sy, sw, sh, dx, dy, dw, dh;
        lumaRectToPlaneRegion(geometry_fmt, L.crop_x, L.crop_y, L.crop_w, L.crop_h, p, sx, sy, sw, sh);
        lumaRectToPlaneRegion(sw_fmt, L.dst_x, L.dst_y, dstw, dsth, p, dx, dy, dw, dh);
        sx /= lanes * out.src_bytes; sw /= lanes * out.src_bytes;
        dx /= lanes * dst_bytes; dw /= lanes * dst_bytes;
        out.src[p] = array ? (*textures)[p] : (unsigned long long)(uintptr_t)src->data[p];
        out.src_pitch[p] = array ? 0 : src->linesize[p];
        out.sx[p] = sx; out.sy[p] = sy; out.sw[p] = sw; out.sh[p] = sh;
        out.dx[p] = dx; out.dy[p] = dy; out.dw[p] = dw; out.dh[p] = dh;
        if (op.transform) {
            // The plane's own map, taps and bounds (compositor_affine.hpp), in its units.
            const AVPixFmtDescriptor *gd = av_pix_fmt_desc_get(geometry_fmt);
            const auto plane = avp::mixer::affinePlane(*op.transform, p ? dd->log2_chroma_w : 0, p ? dd->log2_chroma_h : 0,
                                                       p ? gd->log2_chroma_w : 0, p ? gd->log2_chroma_h : 0);
            if (!plane) { out = AvpRectLayer{}; return; }
            setAffine(*plane, p, op.layer, out);
            out.sx[p] = plane->taps.x; out.sy[p] = plane->taps.y; out.sw[p] = plane->taps.w; out.sh[p] = plane->taps.h;
            out.dx[p] = plane->bounds.x; out.dy[p] = plane->bounds.y; out.dw[p] = plane->bounds.w; out.dh[p] = plane->bounds.h;
        }
    }
}

// Asks the driver about every plane the kernel will read: a texture handle must name a live
// texture object, a device pointer must lie in a live allocation that reaches the plane's last
// row. The kernel would otherwise read through it and fault the whole CUDA context. Empty when
// all is well, else why not.
std::string CudaRectDraw::sourceProblem(const DrawOp &op, const AvpRectLayer &entry) const {
    if (!cuMemGetAddressRange || !cuTexObjectGetResourceDesc) return {};
    const AVFrame *src = op.src->raw();
    const bool packed = entry.kind >= AVP_RECT_KIND_RGB;
    const bool textures = entry.kind == AVP_RECT_KIND_RGB_TEX || entry.kind == AVP_RECT_KIND_RGBA_TEX || entry.yuv_texture;
    // A packed layer has one plane. The texture in src[1] that filters the same pixels is not asked
    // about, as every call here queues behind the driver: its importer makes and destroys it
    // together with src[0]'s (cuda_rect_texture.h), so it is live whenever that one is. That holds
    // while the frame's buffer pins the importer's entry, as it does for every frame the importer
    // emits; a descriptor copied onto a frame without that buffer is as unsafe for src[0], whose
    // freed handle the driver may have given to another texture by the time it is asked. Over
    // linear memory, linear_textures_ has just matched it to the plane's allocation.
    const int planes = packed ? 1 : av_pix_fmt_count_planes(canvas_.sw_fmt);
    const AVPixFmtDescriptor *sd = av_pix_fmt_desc_get(frameSwFormat(*op.src));
    std::ostringstream why;
    for (int p = 0; p < planes; ++p) {
        const unsigned long long handle = entry.src[p];
        if (!handle) {
            why << "plane " << p << " is null";
            return why.str();
        }
        if (textures) {
            // A decoder surface's textures come from array_textures_, which made them and keeps
            // them for at least this draw: asking the driver on every draw only queues behind it.
            if (entry.yuv_texture) continue;
            CUDA_RESOURCE_DESC desc{};
            if (cuTexObjectGetResourceDesc(&desc, (CUtexObject)handle) != CUDA_SUCCESS) {
                why << "texture " << p << " (" << handle << ") is not a live texture object";
                return why.str();
            }
            continue;
        }
        if (isTextureDataTag(handle)) {
            why << "a texture-backed frame lost its descriptor (opaque_ref), data[0]=0x" << std::hex << handle;
            return why.str();
        }
        CUdeviceptr base = 0;
        size_t size = 0;
        if (cuMemGetAddressRange(&base, &size, (CUdeviceptr)handle) != CUDA_SUCCESS) {
            why << "plane " << p << " (0x" << std::hex << handle << ") is not in a live device allocation";
            return why.str();
        }
        const int shift = p && sd ? sd->log2_chroma_h : 0;
        const int rows = (src->height + (1 << shift) - 1) >> shift;
        const unsigned long long last_row =
            handle + (unsigned long long)std::max(rows - 1, 0) * (unsigned long long)std::abs(src->linesize[p]);
        if (last_row >= (unsigned long long)base + size) {
            why << "plane " << p << " row " << rows - 1 << " lies past its allocation (0x" << std::hex << base
                << std::dec << " + " << size << " bytes, pitch " << src->linesize[p] << ")";
            return why.str();
        }
    }
    for (int p = 0; entry.kind == AVP_RECT_KIND_YUVA && p < 2; ++p) {
        CUdeviceptr base = 0;
        size_t size = 0;
        const int shift = p && sd ? sd->log2_chroma_h : 0;
        const int rows = (src->height + (1 << shift) - 1) >> shift;
        const unsigned long long last_row = entry.alpha_src[p] + (unsigned long long)std::max(rows - 1, 0) * entry.alpha_pitch[p];
        if (cuMemGetAddressRange(&base, &size, (CUdeviceptr)entry.alpha_src[p]) != CUDA_SUCCESS ||
            last_row >= (unsigned long long)base + size) {
            why << "alpha plane " << p << " (0x" << std::hex << entry.alpha_src[p] << ") is not within a live device allocation";
            return why.str();
        }
    }
    return {};
}

// Why a blended alpha layer (yuva_frame.hpp) cannot be drawn here, empty when it can or `op` is not
// one. yuvaPlanes() names the layout, not who can draw it: the kernel blends an alpha layer only
// onto a canvas of its own semiplanar format. Left to the rest of fillTableEntry, a frame tagged
// premultiplied that lost its alpha planes (a copy through av_frame_make_writable, a filter) or one
// on another canvas would draw as an opaque box over the picture, or throw and cost the tick.
std::string CudaRectDraw::alphaLayerProblem(const DrawOp &op) const {
#if !AVP_HAVE_FRAME_ALPHA_MODE
    // Nothing can be tagged premultiplied, so a lost-planes frame cannot be told from video.
    (void)op;
    return {};
#else
    const AVFrame *src = op.src->raw();
    if (!op.layer.blend || src->format != AV_PIX_FMT_CUDA || src->alpha_mode != AVALPHA_MODE_PREMULTIPLIED) return {};
    const AVPixelFormat format = frameSwFormat(*op.src);
    if (!yuvaCanvasFormat(format)) return {};   // premultiplied packed RGBA: the packed layers' own path
    const std::string name = av_get_pix_fmt_name(format);
    if (!yuvaPlanes(src)) return "alpha layer " + name + " lost its alpha planes";
    if (format != canvas_.sw_fmt)
        return "alpha layer " + name + " cannot be drawn on a " + av_get_pix_fmt_name(canvas_.sw_fmt) + " canvas";
    return {};
#endif
}

bool CudaRectDraw::splitAlphaLayers(const std::vector<DrawOp> &ops, std::vector<DrawOp> &split) const {
    const AVPixFmtDescriptor *cd = av_pix_fmt_desc_get(canvas_.sw_fmt);
    if (av_pix_fmt_count_planes(canvas_.sw_fmt) != 2) return false;
    const int step_x = 1 << cd->log2_chroma_w, step_y = 1 << cd->log2_chroma_h;
    std::vector<RectViewport> rects;
    bool any = false;
    for (size_t i = 0; i < ops.size(); ++i) {
        const DrawOp &op = ops[i];
        const LayerSpec &L = op.layer;
        const AVDictionaryEntry *listed = nullptr;
        // Only a copy: every sample of a 1:1 bilinear draw is its source sample, so a part of the
        // layer drawn alone equals that part of the whole. A scaled layer's taps reach across a
        // cut, and a transformed one has no rect to cut. Chroma needs both ends on its grid.
        const bool copy = op.src && op.src->raw() && L.blend && !op.transform && !L.yuv_lut &&
                          (L.dst_w == 0 || (L.dst_w == L.crop_w && L.dst_h == L.crop_h)) &&
                          tableFilter(L) == AVP_RECT_FILTER_BILINEAR &&
                          L.crop_x % step_x == 0 && L.dst_x % step_x == 0 && L.crop_y % step_y == 0 && L.dst_y % step_y == 0 &&
                          frameSwFormat(*op.src) == canvas_.sw_fmt && yuvaPlanes(op.src->raw()) &&
                          (listed = av_dict_get(op.src->raw()->metadata, kAlphaRectsKey, nullptr, 0)) &&
                          parseViewports(listed->value, rects);
        if (!copy) {
            if (any) split.push_back(op);
            continue;
        }
        if (!std::exchange(any, true)) split.assign(ops.begin(), ops.begin() + i);
        for (const RectViewport &r : rects) {
            // The rectangle within the layer's crop, on the chroma grid (a producer's are already).
            const int x0 = std::max(r.x / step_x * step_x, L.crop_x), y0 = std::max(r.y / step_y * step_y, L.crop_y);
            const int x1 = std::min(r.x + r.w, L.crop_x + L.crop_w), y1 = std::min(r.y + r.h, L.crop_y + L.crop_h);
            if (x1 <= x0 || y1 <= y0) continue;
            DrawOp part = op;
            part.layer.dst_x = L.dst_x + (x0 - L.crop_x);
            part.layer.dst_y = L.dst_y + (y0 - L.crop_y);
            part.layer.crop_x = x0; part.layer.crop_y = y0;
            part.layer.crop_w = x1 - x0; part.layer.crop_h = y1 - y0;
            part.layer.dst_w = part.layer.dst_h = 0;   // the crop's size, as given
            split.push_back(std::move(part));
        }
    }
    // A node sized for exactly its layers (max_layers) draws the layer whole rather than fail.
    return any && split.size() <= size_t(max_layers_);
}

void CudaRectDraw::waitForProducer(const AVFrame *src, CUstream stream) {
    if (!src->hw_frames_ctx) return;
    const auto *frames = reinterpret_cast<const AVHWFramesContext *>(src->hw_frames_ctx->data);
    if (!frames || !frames->device_ctx || frames->device_ctx->type != AV_HWDEVICE_TYPE_CUDA) return;
    const auto *device = static_cast<const AVCUDADeviceContext *>(frames->device_ctx->hwctx);
    if (!device || device->stream == stream) return;
    // Filters retain their producer stream when converting opaque to linear
    // storage. AUX streams also need ordering against the default stream.
    if (device->cuda_ctx != cuda_dev_->cuda_ctx)
        throw Error("cuda_rect_overlay: source and compositor must share a CUDA context");
    if (std::find(waited_streams_.begin(), waited_streams_.end(), device->stream) != waited_streams_.end()) return;
    if (!producer_ready_ && AVP_CHECK_CU(cuEventCreate(&producer_ready_, CU_EVENT_DISABLE_TIMING)))
        throw Error("cuda_rect_overlay: cannot create producer readiness event");
    // Each wait captures the event's current record, so the next producer may
    // reuse this event. Inputs remain owned until the draw stream is synchronized.
    if (AVP_CHECK_CU(cuEventRecord(producer_ready_, device->stream)) ||
        AVP_CHECK_CU(cuStreamWaitEvent(stream, producer_ready_, 0)))
        throw Error("cuda_rect_overlay: cannot order producer and composition");
    waited_streams_.push_back(device->stream);
}

// Before the staging is written: the last upload must have read it and the last launch the
// device table. Free for callers that synchronize after every frame; for one that does not, this
// waits instead of letting the kernel read a half-written table.
void CudaRectDraw::waitForTable() {
    if (!table_in_use_) return;
    if (table_completion_ == TableCompletion::Stream) {
        // Also covers a previous draw that threw after uploading or launching.
        synchronize(table_stream_);
        return;
    }
    if (AVP_CHECK_CU(cuEventSynchronize(table_done_)))
        throw Error("cuda_rect_overlay: waiting for the previous draw's rect table failed");
    table_in_use_ = false;
}

// After each upload of the table and each launch that reads it, so a throw between the two still
// leaves the upload covered.
void CudaRectDraw::tableQueued(CUstream stream) {
    if (table_completion_ == TableCompletion::Event) {
        if (!table_done_ && AVP_CHECK_CU(cuEventCreate(&table_done_, CU_EVENT_DISABLE_TIMING)))
            throw Error("cuda_rect_overlay: cannot create the rect table event");
        if (AVP_CHECK_CU(cuEventRecord(table_done_, stream)))
            throw Error("cuda_rect_overlay: cannot record the rect table event");
    }
    table_stream_ = stream;
    table_in_use_ = true;
}

void CudaRectDraw::synchronize(CUstream stream) {
    if (AVP_CHECK_CU(cuStreamSynchronize(stream)))
        throw Error("cuda_rect_overlay: cuStreamSynchronize failed");
    if (table_stream_ == stream) table_in_use_ = false;
}

int CudaRectDraw::fillTable(CUstream stream, const std::vector<DrawOp> &ops, const AVFrame *canvas, TableKinds &kinds,
                            std::vector<size_t> *drawn) {
    waitForTable();
    waited_streams_.clear();
    if (array_textures_) array_textures_->begin();
    if (linear_textures_) linear_textures_->begin();
    int n = 0;
    for (const DrawOp &op : ops) {
        if (!op.src || !op.src->raw()) continue;
        if (n >= max_layers_)
            throw Error("cuda_rect_overlay: more than " + std::to_string(max_layers_) + " layers in one frame");
        AvpRectLayer &entry = table_host_[n];
        if (const std::string problem = alphaLayerProblem(op); !problem.empty()) {
            ++alpha_skipped_;
            const int64_t now = av_gettime_relative();
            if (now - alpha_skip_logged_us_ >= 1000000) {   // one line a second
                alpha_skip_logged_us_ = now;
                logstream << "cuda_rect_overlay: layer " << (&op - ops.data()) << ": " << problem << "; layer not drawn ("
                          << alpha_skipped_ << " so far)";
            }
            continue;
        }
        waitForProducer(op.src->raw(), stream);
        fillTableEntry(op, canvas, entry);
        const std::string problem = sourceProblem(op, entry);
        if (!problem.empty()) {
            if (bad_sources_++ % 100 == 0)
                logstream << "cuda_rect_overlay: layer " << (&op - ops.data()) << " (input " << op.layer.input
                          << ", kind " << entry.kind << ", pts " << op.src->pts() << ", format "
                          << op.src->raw()->format << "): " << problem << "; layer not drawn ("
                          << bad_sources_ << " so far)";
            continue;
        }
        if (!entry.affine && (entry.kind == AVP_RECT_KIND_RGBA || entry.kind == AVP_RECT_KIND_RGBA_TEX ||
                              entry.kind == AVP_RECT_KIND_YUVA))
            for (const auto &[frame, occ] : occupancy_)
                if (frame == op.src->raw()) {
                    entry.occ = occ.map;
                    entry.occ_stride = occ.stride;
                    entry.occ_rows = occ.rows;
                    break;
                }
        kinds.array = kinds.array || entry.yuv_texture;
        kinds.affine = kinds.affine || entry.affine;
        kinds.linear_light = kinds.linear_light || entry.linear_light;
        const bool alpha_layer = entry.kind == AVP_RECT_KIND_YUVA;
        kinds.yuva = kinds.yuva || alpha_layer;
        kinds.rgb = kinds.rgb || entry.kind >= AVP_RECT_KIND_RGB;
        kinds.rgb_filter = kinds.rgb_filter || (entry.kind >= AVP_RECT_KIND_RGB && entry.filter != AVP_RECT_FILTER_BILINEAR);
        const bool fades = entry.kind >= AVP_RECT_KIND_RGB && entry.mul < 1.f;   // only a blended RGBA mul is below 1
        kinds.fade = kinds.fade || fades;
        // Not an error: a key without alpha (or on a packed canvas) still cuts cleanly.
        if (op.layer.opacity < 1.f && !fades && !entry.affine && !alpha_layer && !std::exchange(opacity_warned_, true))
            logstream << "cuda_rect_overlay: a faded layer is neither a blended RGBA source nor an alpha layer; drawing it opaque";
        // A demoted layer needs the filter entries' code limit whatever its filter.
        kinds.filter = kinds.filter || entry.yuv_lut || entry.filter != AVP_RECT_FILTER_BILINEAR || entry.kind == AVP_RECT_KIND_DEMOTE;
        // The 4x4 cubic, the 8 samples and the area are left out of the two lean filter entries.
        kinds.wide = kinds.wide || entry.filter == AVP_RECT_FILTER_BICUBIC || entry.filter == AVP_RECT_FILTER_MULTISAMPLE8 ||
                     entry.filter == AVP_RECT_FILTER_AREA;
        kinds.unit_taps = kinds.unit_taps || entry.yuv_filtered[0] || entry.yuv_filtered[1];
        // Not an error either; `auto` is not named here, it simply finds nothing to choose.
        const ScaleFilter asked = op.layer.filter.mode;
        if ((asked == ScaleFilter::Bicubic || asked == ScaleFilter::Multisample || asked == ScaleFilter::Area) &&
            entry.filter == AVP_RECT_FILTER_BILINEAR && !std::exchange(filter_warned_, true))
            logstream << "cuda_rect_overlay: a layer's filter applies on YUV canvases only; drawing it bilinear";
        if (drawn) drawn->push_back(size_t(&op - ops.data()));
        ++n;
    }
    if (array_textures_)
        array_textures_->prune([this](auto pool) { if (retirement_) retirement_->retire(std::move(pool)); });
    return n;
}

// One launch over `view`, which the kernel takes for its canvas: plane pointers at the viewport's
// origin, the viewport's size, and a table whose destinations are relative to that origin.
void CudaRectDraw::launch(CUstream stream, const TableKinds &kinds, CUdeviceptr table, int n, AVFrame *canvas,
                          const AVFrame *color_src, const RectViewport &view) {
    const AVPixelFormat sw_fmt = canvas_.sw_fmt;
    const int planes = av_pix_fmt_count_planes(sw_fmt);
    uint16_t clear0 = 0, clear1 = 0;
    if (!planeClearValue(sw_fmt, color_src, 0, clear0) || (planes > 1 && !planeClearValue(sw_fmt, color_src, 1, clear1)))
        throw Error("cuda_rect_overlay: unsupported sw_format for canvas clear");

    const AVPixFmtDescriptor *cd = av_pix_fmt_desc_get(sw_fmt);
    int dst_sb = sampleBytes(sw_fmt), dst_shift = storageShift(sw_fmt);
    int canvas_w = view.w, canvas_h = view.h;   // plane 0 in lane groups
    int chroma_w = 0, chroma_h = 0;
    if (planes > 1) {
        int cx, cy;
        lumaRectToPlaneRegion(sw_fmt, 0, 0, view.w, view.h, 1, cx, cy, chroma_w, chroma_h);
        chroma_w /= 2 * dst_sb;
    }
    int dst_scale = 1 << (cd->comp[0].depth - 8), sub_x = cd->log2_chroma_w, sub_y = cd->log2_chroma_h;
    int clear0_i = clear0, clear1_i = clear1;
    int transfer = kernelTransfer(canvas_.transfer);
    float sdr_white = canvas_.sdr_white, hdr_peak = canvas_.hdr_peak;
    int pitch0 = canvas->linesize[0], pitch1 = planes > 1 ? canvas->linesize[1] : 0;
    if (!canvas->data[0] || (planes > 1 && !canvas->data[1]) || (n > 0 && !table))
        throw Error("cuda_rect_overlay: null canvas plane or rect table at launch");
    CUdeviceptr plane0 = (CUdeviceptr)canvas->data[0] + (CUdeviceptr)view.y * pitch0 +
                         (CUdeviceptr)view.x * plane0Lanes(sw_fmt) * dst_sb;
    CUdeviceptr plane1 = planes > 1 ? (CUdeviceptr)canvas->data[1] + (CUdeviceptr)(view.y >> sub_y) * pitch1 +
                                          (CUdeviceptr)(view.x >> sub_x) * 2 * dst_sb : 0;
    void *args[] = {&table, &n, &plane0, &pitch0, &plane1, &pitch1,
                    &canvas_w, &canvas_h, &chroma_w, &chroma_h,
                    &dst_sb, &dst_shift, &dst_scale, &sub_x, &sub_y,
                    &clear0_i, &clear1_i, &transfer, &sdr_white, &hdr_peak};
    // A table without a transformed, filtered or demoted layer takes the entries it always took.
    using Entry = avp::mixer::CompositeEntry;
    CUfunction kernel = nullptr;
    const Entry entry = avp::mixer::compositeEntry(kinds, planes);
    switch (entry) {
    case Entry::Packed4: kernel = composite_packed_kernel_; break;
    case Entry::Yuv: kernel = composite_yuv_kernel_; break;
    case Entry::YuvArray: kernel = composite_yuv_array_kernel_; break;
    case Entry::Full: kernel = composite_kernel_; break;
    case Entry::Array: kernel = composite_array_kernel_; break;
    case Entry::Opacity: kernel = composite_opacity_kernel_; break;
    case Entry::OpacityArray: kernel = composite_opacity_array_kernel_; break;
    case Entry::YuvFilter: kernel = composite_yuv_filter_kernel_; break;
    case Entry::YuvArrayFilter: kernel = composite_yuv_array_filter_kernel_; break;
    case Entry::YuvWideFilter: kernel = composite_yuv_wide_filter_kernel_; break;
    case Entry::YuvUnitFilter: kernel = composite_yuv_unit_filter_kernel_; break;
    case Entry::Filter: kernel = composite_filter_kernel_; break;
    case Entry::RgbFilter: kernel = composite_rgb_filter_kernel_; break;
    case Entry::LinearLight: kernel = composite_linear_light_kernel_; break;
    case Entry::YuvAffine: kernel = composite_yuv_affine_kernel_; break;
    case Entry::Affine: kernel = composite_affine_kernel_; break;
    case Entry::Yuva: kernel = composite_yuva_kernel_; break;
    case Entry::YuvaRgb: kernel = composite_yuva_rgb_kernel_; break;
    case Entry::YuvaFilter: kernel = composite_yuva_filter_kernel_; break;
    case Entry::Flatten: kernel = composite_flatten_kernel_; break;
    case Entry::FlattenLean: kernel = composite_flatten_lean_kernel_; break;
    }
    // 128x8 luma tiles per block; gridDim.z spans the planes, except for the entries whose rows
    // interleave them (cuda_rect_table.h), and for the flatten pair, one kernel per plane.
    const bool interleaved = avp::mixer::interleavedGrid(entry), per_plane = avp::mixer::perPlaneGrid(entry);
    for (CUfunction function : {kernel, per_plane ? composite_flatten_chroma_kernel_ : nullptr}) {
        if (function && AVP_CHECK_CU(cuLaunchKernel(function,
                                                 (canvas_w + 32 * AVP_RECT_PX - 1) / (32 * AVP_RECT_PX),
                                                 interleaved ? avp_rect_interleaved_rows(canvas_h, sub_y) : (canvas_h + 7) / 8,
                                                 interleaved || per_plane ? 1 : planes, 32, 8, 1,
                                                 (unsigned(n) + 31) / 32 * sizeof(unsigned int), stream, args, nullptr)))
            throw Error("cuda_rect_overlay: composite launch failed");
    }
}

void CudaRectDraw::draw(CUstream stream, const std::vector<DrawOp> &whole_ops, AVFrame *canvas, const AVFrame *color_src) {
    ensureKernels();
    if (canvas_.alpha_out) throw Error("cuda_rect_overlay: an alpha canvas is drawn by drawFlatten()");
    std::vector<DrawOp> split;
    const std::vector<DrawOp> &ops = splitAlphaLayers(whole_ops, split) ? split : whole_ops;
    TableKinds kinds;
    const int n = fillTable(stream, ops, canvas, kinds);
    if (n > 0) {
        // The slot after the layers, empty: the one entry that reads it (an alpha layer under a
        // filter or transformed) then draws an ordinary canvas. Tables without an alpha layer are
        // uploaded as they always were.
        table_host_[n] = AvpRectLayer{};
        if (AVP_CHECK_CU(cuMemcpyHtoDAsync(table_device_, table_host_, sizeof(AvpRectLayer) * (size_t(n) + kinds.yuva), stream)))
            throw Error("cuda_rect_overlay: rect table upload failed");
        tableQueued(stream);
    }
    launch(stream, kinds, table_device_, n, canvas, color_src, {0, 0, canvas_.width, canvas_.height});
    if (n > 0) tableQueued(stream);
}

bool CudaRectDraw::baseCoversCanvas(const DrawOp &op, const AVFrame *base) const {
    if (!op.src || op.src->raw() != base) return false;
    const LayerSpec &L = op.layer;
    const bool sized = L.dst_w > 0;
    const int dstw = sized ? L.dst_w : L.crop_w, dsth = sized ? L.dst_h : L.crop_h;
    return base->format == AV_PIX_FMT_CUDA && frameSwFormat(*op.src) == canvas_.sw_fmt &&
           base->width == canvas_.width && base->height == canvas_.height &&
           L.crop_x == 0 && L.crop_y == 0 && L.crop_w == base->width && L.crop_h == base->height &&
           L.dst_x == 0 && L.dst_y == 0 && dstw == canvas_.width && dsth == canvas_.height &&
           tableFilter(L) == AVP_RECT_FILTER_BILINEAR;
}

bool CudaRectDraw::drawOver(CUstream stream, const std::vector<DrawOp> &whole_ops, AVFrame *canvas, const AVFrame *color_src,
                            const AVFrame *base) {
    const AVPixelFormat sw_fmt = canvas_.sw_fmt;
    const int planes = av_pix_fmt_count_planes(sw_fmt);
    if (planes != 2 || canvas_.alpha_out || !base || !base->data[0] || !base->data[1]) return false;
    // A key that is a flattened scene covers what its graphics cover, not its whole frame.
    std::vector<DrawOp> split;
    const std::vector<DrawOp> &ops = splitAlphaLayers(whole_ops, split) ? split : whole_ops;
    // A transformed layer's viewport would need its map shifted (viewportLayer): one launch instead.
    if (std::any_of(ops.begin(), ops.end(), [](const DrawOp &op) { return op.src && op.transform; })) return false;
    // The base is the bottom layer and is an exact copy of its frame: the same format, the whole
    // frame on the whole canvas, unscaled. Bilinear sampling at 1:1 returns each sample as stored.
    std::vector<RectViewport> views;
    bool first = true;
    for (const DrawOp &op : ops) {
        if (!op.src || !op.src->raw()) continue;
        if (std::exchange(first, false)) {
            if (!baseCoversCanvas(op, base)) return false;
            continue;
        }
        const LayerSpec &L = op.layer;
        const bool sized = L.dst_w > 0;
        const RectViewport view = alignViewport(L.dst_x, L.dst_y, sized ? L.dst_w : L.crop_w, sized ? L.dst_h : L.crop_h,
                                                canvas_.width, canvas_.height);
        if (!view.empty()) views.push_back(view);
    }
    if (first) return false;
    mergeViewports(views);
    long long covered = 0;
    for (const RectViewport &view : views) covered += (long long)view.w * view.h;
    // Past this the copy costs what one launch over the canvas does.
    if (covered * 100 > (long long)kMaxViewportPercent * canvas_.width * canvas_.height) return false;

    ensureKernels();
    TableKinds kinds;
    const uint64_t bad_before = bad_sources_;
    const int n = fillTable(stream, ops, canvas, kinds);   // also orders this stream after every producer
    // A layer left out may be the base this path copies from: draw the whole canvas instead.
    if (bad_sources_ != bad_before) return false;
    // A table with an alpha layer is drawn by entries that can leave the tiles only the base
    // reaches (AvpRectAlphaOut::keep): one launch over the copy, however many rectangles. The
    // others take a launch per rectangle, and past a few of them one launch over the canvas.
    const bool one_launch = kinds.yuva;
    if (!one_launch && views.size() > max_viewports_) return false;
    const AVPixFmtDescriptor *cd = av_pix_fmt_desc_get(sw_fmt);
    const int sub_x = cd->log2_chroma_w, sub_y = cd->log2_chroma_h;
    for (int p = 0; p < planes; ++p) {
        int bx, by, bytes, rows;
        lumaRectToPlaneRegion(sw_fmt, 0, 0, canvas_.width, canvas_.height, p, bx, by, bytes, rows);
        CUDA_MEMCPY2D copy{};
        copy.srcMemoryType = copy.dstMemoryType = CU_MEMORYTYPE_DEVICE;
        copy.srcDevice = (CUdeviceptr)base->data[p];
        copy.srcPitch = base->linesize[p];
        copy.dstDevice = (CUdeviceptr)canvas->data[p];
        copy.dstPitch = canvas->linesize[p];
        copy.WidthInBytes = bytes;
        copy.Height = rows;
        if (AVP_CHECK_CU(cuMemcpy2DAsync(&copy, stream)))
            throw Error("cuda_rect_overlay: cannot copy the base frame");
    }
    if (one_launch) {
        AvpRectAlphaOut slot{};
        slot.keep = 2;   // layer 0 is the base, which the copy above put on the canvas
        table_host_[n] = AvpRectLayer{};
        std::memcpy(&table_host_[n], &slot, sizeof(slot));
        uploadAndLaunch(stream, kinds, 0, n, canvas, color_src, {0, 0, canvas_.width, canvas_.height});
    }
    for (size_t v = 0; !one_launch && v < views.size(); ++v) {
        AvpRectLayer *host = table_host_ + tableStride() * (v + 1);
        const CUdeviceptr device = table_device_ + sizeof(AvpRectLayer) * tableStride() * (v + 1);
        // Only the layers that reach this rectangle: with many keys, each viewport's table stays
        // as small as what it draws (the kernel would cull the others per tile anyway).
        const RectViewport &view = views[v];
        int m = 0;
        for (int i = 0; i < n; ++i) {
            const AvpRectLayer &L = table_host_[i];
            if (L.dx[0] < view.x + view.w && view.x < L.dx[0] + L.dw[0] && L.dy[0] < view.y + view.h && view.y < L.dy[0] + L.dh[0])
                host[m++] = viewportLayer(L, view, sub_x, sub_y);
        }
        host[m] = AvpRectLayer{};   // as in draw()
        if (AVP_CHECK_CU(cuMemcpyHtoDAsync(device, host, sizeof(AvpRectLayer) * (size_t(m) + kinds.yuva), stream)))
            throw Error("cuda_rect_overlay: rect table upload failed");
        tableQueued(stream);
        launch(stream, kinds, device, m, canvas, color_src, view);
        tableQueued(stream);
    }
    if (views != over_views_) {
        over_views_ = views;
        std::ostringstream text;
        for (const RectViewport &view : views) text << " " << view.w << "x" << view.h << "+" << view.x << "+" << view.y;
        logstream << "cuda_rect_overlay: drawing over the base in " << views.size() << " rectangle(s)"
                  << (one_launch ? " by one launch, " : ", ")
                  << covered * 100 / ((long long)canvas_.width * canvas_.height) << " % of the canvas:" << text.str();
    }
    return true;
}

// One launch whose table carries the slot after its layers (AvpRectAlphaOut): the `n` entries
// staged at entry `first` and that slot, then the launch over `view`.
void CudaRectDraw::uploadAndLaunch(CUstream stream, const TableKinds &kinds, size_t first, int n, AVFrame *canvas,
                                   const AVFrame *color_src, const RectViewport &view) {
    const CUdeviceptr device = table_device_ + sizeof(AvpRectLayer) * first;
    if (AVP_CHECK_CU(cuMemcpyHtoDAsync(device, table_host_ + first, sizeof(AvpRectLayer) * (size_t(n) + 1), stream)))
        throw Error("cuda_rect_overlay: rect table upload failed");
    tableQueued(stream);
    launch(stream, kinds, device, n, canvas, color_src, view);
    tableQueued(stream);
}

std::vector<RectViewport> CudaRectDraw::drawFlatten(CUstream stream, const std::vector<DrawOp> &whole_ops, AVFrame *canvas,
                                                    const AVFrame *color_src, std::vector<RectViewport> &held) {
    YuvaPlanes alpha;
    if (!canvas_.alpha_out || !yuvaPlanes(canvas, &alpha))
        throw Error("cuda_rect_overlay: drawFlatten() needs an alpha canvas and a frame with alpha planes");
    ensureKernels();
    // A nested alpha layer placed 1:1 is cut to its rectangles here too, so these cover less.
    std::vector<DrawOp> split;
    const std::vector<DrawOp> &ops = splitAlphaLayers(whole_ops, split) ? split : whole_ops;
    const RectViewport whole{0, 0, canvas_.width, canvas_.height};
    // A blended member that spans half the canvas or more (a full-frame clip or page that shows a
    // lower third) is culled by the occupancy of its alpha, reduced here on every draw; a tick whose
    // members stand is not drawn at all. A smaller member gains less than its reduction and the
    // writing of every tile below cost.
    std::vector<std::pair<const AVFrame *, AlphaOccupancy>> culling;
    for (size_t i = 0; i < ops.size(); ++i) {
        const DrawOp &op = ops[i];
        const LayerSpec &L = op.layer;
        const AVFrame *src = op.src ? op.src->raw() : nullptr;
        const int64_t w = L.dst_w > 0 ? L.dst_w : L.crop_w, h = L.dst_w > 0 ? L.dst_h : L.crop_h;
        if (!src || !L.blend || op.transform || 2 * w * h < int64_t(canvas_.width) * canvas_.height ||
            std::any_of(culling.begin(), culling.end(), [&](const auto &held_map) { return held_map.first == src; }))
            continue;
        if (const AlphaOccupancy occ = occupancy(stream, i, src); occ.map) culling.emplace_back(src, occ);
    }
    TableKinds kinds;
    kinds.alpha_out = true;
    std::vector<size_t> drawn;
    std::swap(occupancy_, culling);
    int n = 0;
    try {
        n = fillTable(stream, ops, canvas, kinds, &drawn);
    } catch (...) {
        std::swap(occupancy_, culling);
        throw;
    }
    std::swap(occupancy_, culling);
    // Where each layer the table holds may write: outside these the buffer is clear once this draw
    // is done. Only those: a layer fillTable left out (a frame it cannot draw) writes nothing, so its
    // place must be cleared like any other this draw leaves, or the pool buffer's older picture
    // would show there.
    std::vector<RectViewport> rects;
    for (size_t index : drawn) {
        const LayerSpec &L = ops[index].layer;   // a transformed layer's dst is its bounds (resolveDrawOps)
        const bool sized = L.dst_w > 0;
        const RectViewport view = alignViewport(L.dst_x, L.dst_y, sized ? L.dst_w : L.crop_w, sized ? L.dst_h : L.crop_h,
                                                canvas_.width, canvas_.height);
        if (!view.empty()) rects.push_back(view);
    }
    // A tile whose layers the occupancy culled counts as not reached, and would keep what the
    // buffer's last use left there, which the clearing below takes for redrawn: a draw with culled
    // members writes every tile instead.
    bool culled = false;
    for (int i = 0; i < n; ++i) culled = culled || table_host_[i].occ;
    const AVPixFmtDescriptor *cd = av_pix_fmt_desc_get(canvas_.sw_fmt);
    const int sub_x = cd->log2_chroma_w, sub_y = cd->log2_chroma_h, bytes = sampleBytes(canvas_.sw_fmt);
    // Where the flatten entry writes A and Ac for a launch over `view`: at its origin, like the colour planes.
    const auto alphaSlot = [&](AvpRectLayer &slot, const RectViewport &view, int keep) {
        AvpRectAlphaOut out{};
        out.dst[0] = alpha.a + (unsigned long long)view.y * alpha.a_pitch + (unsigned long long)view.x * bytes;
        out.dst[1] = alpha.ac + (unsigned long long)(view.y >> sub_y) * alpha.ac_pitch + (unsigned long long)(view.x >> sub_x) * bytes;
        out.pitch[0] = alpha.a_pitch;
        out.pitch[1] = alpha.ac_pitch;
        out.keep = keep;
        slot = AvpRectLayer{};
        std::memcpy(&slot, &out, sizeof(out));
    };
    // What this buffer still shows from its last use where no layer writes now. A layer's tiles
    // are written whole, so what one of this draw's rectangles holds needs no clearing.
    std::vector<RectViewport> stale;
    for (const RectViewport &old : held) {
        const bool redrawn = std::any_of(rects.begin(), rects.end(), [&](const RectViewport &v) {
            return v.x <= old.x && v.y <= old.y && v.x + v.w >= old.x + old.w && v.y + v.h >= old.y + old.h;
        });
        if (!redrawn && !old.empty()) stale.push_back(old);
    }
    // One launch over the canvas draws every layer; the tiles no layer reaches it leaves, clear as
    // they are (AvpRectAlphaOut::keep). A launch per rectangle cost more: the device runs them
    // one after another, each as long as its slowest tile (doc/mixer.md). With more
    // to clear than a few rectangles, or with culled members, the one launch writes every tile instead.
    const bool write_all = culled || stale.size() > max_viewports_;
    if (write_all) stale.clear();
    const size_t clear_slots = tableStride() * (1 + max_viewports_);
    // Every table is staged before the first upload is queued: an upload reads the staging when the
    // stream reaches it. A launch without layers leaves black and alpha 0: the clear, by the lean entry.
    for (size_t c = 0; c < stale.size(); ++c) alphaSlot(table_host_[clear_slots + c], stale[c], 0);
    alphaSlot(table_host_[n], whole, write_all ? 0 : 1);
    TableKinds clearing;
    clearing.alpha_out = true;
    for (size_t c = 0; c < stale.size(); ++c) uploadAndLaunch(stream, clearing, clear_slots + c, 0, canvas, color_src, stale[c]);
    if (n > 0 || write_all) uploadAndLaunch(stream, kinds, 0, n, canvas, color_src, whole);
    // The buffer's rectangles stay one per layer: merged, a layer that moved inside the merged
    // box would leave its old place undrawn and uncleared.
    held = rects.size() > kMaxHeldRects ? std::vector<RectViewport>{whole} : rects;
    // What consumers are told (kAlphaRectsKey) must not overlap, and few rectangles keep their tables small.
    mergeViewports(rects);
    long long covered = 0;
    for (const RectViewport &view : rects) covered += (long long)view.w * view.h;
    if (rects.size() > max_viewports_ || covered * 100 > (long long)kMaxViewportPercent * canvas_.width * canvas_.height)
        rects = {whole};
    return rects;
}

}
