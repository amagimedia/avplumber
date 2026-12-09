#include "MetalRectDraw.hpp"

#include "MetalContext.hpp"
#include "vt_frame.hpp"
#include "../instance_shared.hpp"

#import <CoreVideo/CoreVideo.h>
#import <Metal/Metal.h>

extern "C" {
#include <libavutil/hwcontext.h>
}

#include <algorithm>
#include <cmath>
#include <stdexcept>

namespace avp::metal {
namespace {

constexpr const char *kShader = R"METAL(
#include <metal_stdlib>
using namespace metal;

struct VertexOut {
    float4 position [[position]];
    float2 uv;
};

vertex VertexOut v_main(const device float4 *vertices [[buffer(0)]], uint vid [[vertex_id]]) {
    float4 v = vertices[vid];
    VertexOut out;
    out.position = float4(v.xy, 0.0, 1.0);
    out.uv = v.zw;
    return out;
}

fragment float4 f_main(VertexOut in [[stage_in]],
                       texture2d<float> tex [[texture(0)]],
                       constant float &opacity [[buffer(0)]]) {
    constexpr sampler s(filter::linear, address::clamp_to_edge);
    float4 c = tex.sample(s, in.uv);
    return float4(c.rgb, c.a * opacity);
}

struct KeyParams {
    float4 color;
    float similarity;
    float softness;
    float spill;
    float luma_min;
    float luma_max;
    float luma_softness;
    int mode;
    float pad;
};

fragment float4 f_key(VertexOut in [[stage_in]],
                      texture2d<float> tex [[texture(0)]],
                      constant float &opacity [[buffer(0)]],
                      constant KeyParams &key [[buffer(1)]]) {
    constexpr sampler s(filter::linear, address::clamp_to_edge);
    float4 c = tex.sample(s, in.uv);
    float alpha = c.a;
    if (key.mode == 1) {
        const float d = distance(c.rgb, key.color.rgb);
        alpha *= smoothstep(key.similarity, key.similarity + max(key.softness, 1e-4), d);
        const float m = max(c.r, c.b);
        c.g = mix(c.g, min(c.g, m), key.spill);
    } else if (key.mode == 2) {
        const float luma = dot(c.rgb, float3(0.2126, 0.7152, 0.0722));
        const float soft = max(key.luma_softness, 1e-4);
        alpha *= smoothstep(key.luma_min, key.luma_min + soft, luma);
        alpha *= 1.0 - smoothstep(key.luma_max - soft, key.luma_max, luma);
    }
    return float4(c.rgb, alpha * opacity);
}

struct YuvParams {
    float m[9];
    float max_value;  // 1023 for P010, 255 for NV12
    float y_offset, y_scale, c_offset, c_scale;
    float transfer;   // 0 sdr, 1 hlg, 2 pq
    float sdr_white;
    float hdr_peak;
    float opacity;
};

fragment float4 f_yuv(VertexOut in [[stage_in]],
                      texture2d<float> luma [[texture(0)]],
                      texture2d<float> chroma [[texture(1)]],
                      constant float &opacity [[buffer(0)]],
                      constant YuvParams &p [[buffer(1)]]) {
    constexpr sampler s(filter::linear, address::clamp_to_edge);
    const float y = luma.sample(s, in.uv).r * p.max_value;
    const float2 c = chroma.sample(s, in.uv).rg * p.max_value;
    const float3 ycbcr = float3((y - p.y_offset) * p.y_scale,
                                (c.x - p.c_offset) * p.c_scale,
                                (c.y - p.c_offset) * p.c_scale);
    float3 rgb = float3(dot(float3(p.m[0], p.m[1], p.m[2]), ycbcr),
                        dot(float3(p.m[3], p.m[4], p.m[5]), ycbcr),
                        dot(float3(p.m[6], p.m[7], p.m[8]), ycbcr));
    if (p.transfer > 0.5) {
        float3 lin;
        if (p.transfer < 1.5) {
            lin = select(rgb * rgb / 3.0,
                         (exp((rgb - 0.55991073) / 0.17883277) + 0.28466892) / 12.0,
                         rgb > 0.5);
            lin *= p.hdr_peak / p.sdr_white;
        } else {
            const float m1 = 0.1593017578125, m2 = 78.84375;
            const float c1 = 0.8359375, c2 = 18.8515625, c3 = 18.6875;
            const float3 e = pow(max(rgb, 0.0), float3(1.0 / m2));
            lin = pow(max(e - c1, 0.0) / max(c2 - c3 * e, 1e-6), float3(1.0 / m1));
            lin *= 10000.0 / p.sdr_white;
        }
        lin = lin / (1.0 + lin);
        rgb = pow(lin, float3(1.0 / 2.2));
    }
    return float4(rgb, opacity);
}

struct MixParams {
    float alpha;
    float dip;
    float color[3];
};

fragment float4 f_mix(VertexOut in [[stage_in]],
                      texture2d<float> a [[texture(0)]],
                      texture2d<float> b [[texture(1)]],
                      constant MixParams &p [[buffer(0)]]) {
    constexpr sampler s(filter::linear, address::clamp_to_edge);
    const float4 ca = a.sample(s, in.uv);
    const float4 cb = b.sample(s, in.uv);
    if (p.dip > 0.5) {
        const float3 c = float3(p.color[0], p.color[1], p.color[2]);
        if (p.alpha < 0.5) return float4(mix(ca.rgb, c, p.alpha * 2.0), 1.0);
        return float4(mix(c, cb.rgb, (p.alpha - 0.5) * 2.0), 1.0);
    }
    return mix(ca, cb, p.alpha);
}
)METAL";

struct KeyParams {
    float color[4] = {0.f, 1.f, 0.f, 0.f};
    float similarity = 0.2f;
    float softness = 0.1f;
    float spill = 0.f;
    float luma_min = 0.f;
    float luma_max = 1.f;
    float luma_softness = 0.05f;
    int32_t mode = 0;
    float pad = 0.f;
};

struct YuvParams {
    float m[9] = {1, 0, 0, 0, 1, 0, 0, 0, 1};
    float max_value = 255.f;
    float y_offset = 16.f, y_scale = 1.f / 219.f, c_offset = 128.f, c_scale = 1.f / 224.f;
    float transfer = 0.f;
    float sdr_white = 203.f;
    float hdr_peak = 1000.f;
    float opacity = 1.f;
};

struct MixParams {
    float alpha = 0.f;
    float dip = 0.f;
    float color[3] = {0.f, 0.f, 0.f};
};

struct Quad {
    double x = 0, y = 0, w = 0, h = 0;
    double crop_x = 0, crop_y = 0, crop_w = 0, crop_h = 0;
    double rotation = 0, pivot_x = 0, pivot_y = 0;
    bool flip_h = false, flip_v = false;
    int clip_x = 0, clip_y = 0, clip_w = 0, clip_h = 0;
};

Quad quadFor(const avp::mixer::DrawOp &op, const Canvas &canvas) {
    Quad q;
    if (op.transform) {
        const auto &t = *op.transform;
        q = {t.box.x, t.box.y, t.box.w, t.box.h, t.crop.x, t.crop.y, t.crop.w, t.crop.h,
             t.rotation_deg, t.pivot_x, t.pivot_y, t.flip_h, t.flip_v,
             t.clip.x, t.clip.y, t.clip.w, t.clip.h};
    } else {
        const auto &l = op.layer;
        q = {double(l.dst_x), double(l.dst_y), double(l.dst_w), double(l.dst_h),
             double(l.crop_x), double(l.crop_y), double(l.crop_w), double(l.crop_h),
             0.0, l.dst_x + l.dst_w / 2.0, l.dst_y + l.dst_h / 2.0, false, false,
             0, 0, canvas.width, canvas.height};
    }
    return q;
}

AVPixelFormat frameSwFormat(const av::VideoFrame &frame) {
    if (frame.raw() == nullptr || frame.raw()->hw_frames_ctx == nullptr) return AV_PIX_FMT_NONE;
    const auto *context = reinterpret_cast<const AVHWFramesContext *>(frame.raw()->hw_frames_ctx->data);
    return context->sw_format;
}

// The luma/chroma matrix, range and transfer for the source's storage and tags.
void yuvParams(const av::VideoFrame &frame, AVPixelFormat sw, YuvParams &params) {
    const AVFrame *raw = frame.raw();
    const bool tenbit = sw == AV_PIX_FMT_P010LE;
    const float depth_scale = tenbit ? 4.f : 1.f;   // 1 << (depth - 8)
    params.max_value = tenbit ? 1023.f : 255.f;
    params.y_offset = 16.f * depth_scale;
    params.y_scale = 1.f / (219.f * depth_scale);
    params.c_offset = 128.f * depth_scale;
    params.c_scale = 1.f / (224.f * depth_scale);
    const bool bt2020 = raw->color_primaries == AVCOL_PRI_BT2020 ||
                        raw->color_trc == AVCOL_TRC_ARIB_STD_B67 ||
                        raw->color_trc == AVCOL_TRC_SMPTE2084;
    static const float kBt2020[9] = {1.f, 0.f, 1.4746f,
                                     1.f, -0.16455f, -0.57135f,
                                     1.f, 1.8814f, 0.f};
    static const float kBt709[9] = {1.f, 0.f, 1.5748f,
                                    1.f, -0.1873f, -0.4681f,
                                    1.f, 1.8556f, 0.f};
    const float *m = bt2020 ? kBt2020 : kBt709;
    for (int i = 0; i < 9; ++i) params.m[i] = m[i];
    params.transfer = raw->color_trc == AVCOL_TRC_ARIB_STD_B67 ? 1.f
                    : raw->color_trc == AVCOL_TRC_SMPTE2084 ? 2.f : 0.f;
}

}  // namespace

struct MetalRectDraw::Impl {
    MetalContext *context = nullptr;
    id<MTLRenderPipelineState> blit = nil;
    id<MTLRenderPipelineState> blend = nil;
    id<MTLRenderPipelineState> key_blend = nil;
    id<MTLRenderPipelineState> yuv_blit = nil;
    id<MTLRenderPipelineState> yuv_blend = nil;
    id<MTLRenderPipelineState> mix = nil;

    explicit Impl(InstanceData &instance) {
        context = InstanceSharedObjects<MetalContext>::get(instance, "metal").get();
        if (context == nullptr) throw std::runtime_error("MetalRectDraw: no Metal context");
    }

    id<MTLRenderPipelineState> makePipeline(id<MTLLibrary> library, NSString *fragment, bool blending) {
        NSError *error = nil;
        MTLRenderPipelineDescriptor *descriptor = [MTLRenderPipelineDescriptor new];
        descriptor.vertexFunction = [library newFunctionWithName:@"v_main"];
        descriptor.fragmentFunction = [library newFunctionWithName:fragment];
        descriptor.colorAttachments[0].pixelFormat = MTLPixelFormatBGRA8Unorm;
        if (blending) {
            MTLRenderPipelineColorAttachmentDescriptor *attachment = descriptor.colorAttachments[0];
            attachment.blendingEnabled = YES;
            attachment.sourceRGBBlendFactor = MTLBlendFactorSourceAlpha;
            attachment.destinationRGBBlendFactor = MTLBlendFactorOneMinusSourceAlpha;
            attachment.sourceAlphaBlendFactor = MTLBlendFactorOne;
            attachment.destinationAlphaBlendFactor = MTLBlendFactorOneMinusSourceAlpha;
        }
        id<MTLRenderPipelineState> pipeline =
            [context->device() newRenderPipelineStateWithDescriptor:descriptor error:&error];
        if (pipeline == nil) throw std::runtime_error("MetalRectDraw: pipeline creation failed");
        return pipeline;
    }

    void ensurePipelines() {
        if (blit != nil) return;
        NSError *error = nil;
        id<MTLLibrary> library = context->library();
        if (library == nil) {
            library = [context->device()
                newLibraryWithSource:[NSString stringWithUTF8String:kShader]
                             options:nil
                               error:&error];
            if (library == nil) throw std::runtime_error("MetalRectDraw: shader compilation failed");
            context->setLibrary(library);
        }
        blit = makePipeline(library, @"f_main", false);
        blend = makePipeline(library, @"f_main", true);
        key_blend = makePipeline(library, @"f_key", true);
        yuv_blit = makePipeline(library, @"f_yuv", false);
        yuv_blend = makePipeline(library, @"f_yuv", true);
        mix = makePipeline(library, @"f_mix", false);
    }
};

MetalRectDraw::MetalRectDraw(InstanceData &instance, Canvas canvas, int max_layers)
    : impl_(std::make_unique<Impl>(instance)), canvas_(canvas) {
    (void)max_layers;
    if (!canvasSupported(canvas_.sw_fmt))
        throw std::runtime_error("MetalRectDraw: canvas format must be bgra");
    impl_->ensurePipelines();
}

MetalRectDraw::~MetalRectDraw() = default;

bool MetalRectDraw::canvasSupported(AVPixelFormat sw_fmt) { return sw_fmt == AV_PIX_FMT_BGRA; }

void MetalRectDraw::draw(const std::vector<avp::mixer::DrawOp> &ops, const av::VideoFrame &output,
                         const av::VideoFrame *color_src) {
    (void)color_src;
    CVPixelBufferRef destination = pixelBufferFromFrame(output);
    if (destination == nullptr) return;
    CVMetalTextureCacheRef cache = impl_->context->textureCache();
    CVMetalTextureRef canvas_texture = nullptr;
    if (CVMetalTextureCacheCreateTextureFromImage(kCFAllocatorDefault, cache, destination, nil,
                                                  MTLPixelFormatBGRA8Unorm, canvas_.width,
                                                  canvas_.height, 0, &canvas_texture) !=
        kCVReturnSuccess)
        return;

    id<MTLCommandBuffer> commands = [impl_->context->queue() commandBuffer];
    MTLRenderPassDescriptor *pass = [MTLRenderPassDescriptor renderPassDescriptor];
    pass.colorAttachments[0].texture = CVMetalTextureGetTexture(canvas_texture);
    pass.colorAttachments[0].loadAction = MTLLoadActionClear;
    pass.colorAttachments[0].clearColor = MTLClearColorMake(0, 0, 0, 1);
    pass.colorAttachments[0].storeAction = MTLStoreActionStore;
    id<MTLRenderCommandEncoder> encoder = [commands renderCommandEncoderWithDescriptor:pass];

    std::vector<CVMetalTextureRef> held;
    for (const auto &op : ops) {
        if (op.src == nullptr) continue;
        CVPixelBufferRef source = pixelBufferFromFrame(*op.src);
        if (source == nullptr || op.src_w <= 0 || op.src_h <= 0) continue;
        const Quad q = quadFor(op, canvas_);
        if (q.w <= 0 || q.h <= 0 || q.crop_w <= 0 || q.crop_h <= 0) continue;

        double u0 = q.crop_x / op.src_w, u1 = (q.crop_x + q.crop_w) / op.src_w;
        double v0 = q.crop_y / op.src_h, v1 = (q.crop_y + q.crop_h) / op.src_h;
        if (q.flip_h) std::swap(u0, u1);
        if (q.flip_v) std::swap(v0, v1);
        const double corners[4][2] = {{q.x, q.y}, {q.x + q.w, q.y}, {q.x + q.w, q.y + q.h},
                                      {q.x, q.y + q.h}};
        const double uvs[4][2] = {{u0, v0}, {u1, v0}, {u1, v1}, {u0, v1}};
        double sine = 0, cosine = 1;
        avp::mixer::rotationSinCos(q.rotation, sine, cosine);
        float vertices[6][4];
        const int order[6] = {0, 1, 2, 0, 2, 3};
        for (int i = 0; i < 6; ++i) {
            const int c = order[i];
            const double X = q.pivot_x + cosine * (corners[c][0] - q.pivot_x) -
                             sine * (corners[c][1] - q.pivot_y);
            const double Y = q.pivot_y + sine * (corners[c][0] - q.pivot_x) +
                             cosine * (corners[c][1] - q.pivot_y);
            vertices[i][0] = float(2.0 * X / canvas_.width - 1.0);
            vertices[i][1] = float(1.0 - 2.0 * Y / canvas_.height);
            vertices[i][2] = float(uvs[c][0]);
            vertices[i][3] = float(uvs[c][1]);
        }
        const int clip_x = std::max(0, q.clip_x);
        const int clip_y = std::max(0, q.clip_y);
        const int clip_w = std::max(0, std::min(q.clip_w, canvas_.width - clip_x));
        const int clip_h = std::max(0, std::min(q.clip_h, canvas_.height - clip_y));
        if (clip_w == 0 || clip_h == 0) continue;
        [encoder setScissorRect:MTLScissorRect{NSUInteger(clip_x), NSUInteger(clip_y),
                                               NSUInteger(clip_w), NSUInteger(clip_h)}];
        float opacity = op.layer.opacity;
        [encoder setVertexBytes:vertices length:sizeof(vertices) atIndex:0];
        [encoder setFragmentBytes:&opacity length:sizeof(opacity) atIndex:0];

        const AVPixelFormat sw = frameSwFormat(*op.src);
        if (sw == AV_PIX_FMT_P010LE || sw == AV_PIX_FMT_NV12) {
            const bool tenbit = sw == AV_PIX_FMT_P010LE;
            const MTLPixelFormat luma_format = tenbit ? MTLPixelFormatR16Unorm : MTLPixelFormatR8Unorm;
            const MTLPixelFormat chroma_format = tenbit ? MTLPixelFormatRG16Unorm : MTLPixelFormatRG8Unorm;
            CVMetalTextureRef luma = nullptr, chroma = nullptr;
            if (CVMetalTextureCacheCreateTextureFromImage(kCFAllocatorDefault, cache, source, nil,
                                                          luma_format, op.src_w, op.src_h, 0,
                                                          &luma) != kCVReturnSuccess)
                continue;
            if (CVMetalTextureCacheCreateTextureFromImage(kCFAllocatorDefault, cache, source, nil,
                                                          chroma_format, op.src_w / 2, op.src_h / 2,
                                                          1, &chroma) != kCVReturnSuccess) {
                CFRelease(luma);
                continue;
            }
            held.push_back(luma);
            held.push_back(chroma);
            YuvParams params;
            yuvParams(*op.src, sw, params);
            params.opacity = opacity;
            const bool blended = op.layer.blend || op.layer.opacity < 1.f;
            [encoder setRenderPipelineState:blended ? impl_->yuv_blend : impl_->yuv_blit];
            [encoder setFragmentTexture:CVMetalTextureGetTexture(luma) atIndex:0];
            [encoder setFragmentTexture:CVMetalTextureGetTexture(chroma) atIndex:1];
            [encoder setFragmentBytes:&params length:sizeof(params) atIndex:1];
        } else {
            CVMetalTextureRef source_texture = nullptr;
            if (CVMetalTextureCacheCreateTextureFromImage(kCFAllocatorDefault, cache, source, nil,
                                                          MTLPixelFormatBGRA8Unorm, op.src_w,
                                                          op.src_h, 0, &source_texture) !=
                kCVReturnSuccess)
                continue;
            held.push_back(source_texture);
            const bool keyed = op.layer.key.mode != avp::mixer::KeySpec::Mode::None;
            const bool blended = op.layer.blend || op.layer.opacity < 1.f;
            [encoder setRenderPipelineState:keyed ? impl_->key_blend
                                                  : (blended ? impl_->blend : impl_->blit)];
            [encoder setFragmentTexture:CVMetalTextureGetTexture(source_texture) atIndex:0];
            if (keyed) {
                KeyParams params;
                for (int i = 0; i < 3; ++i) params.color[i] = op.layer.key.color[i];
                params.similarity = op.layer.key.similarity;
                params.softness = op.layer.key.softness;
                params.spill = op.layer.key.spill;
                params.luma_min = op.layer.key.luma_min;
                params.luma_max = op.layer.key.luma_max;
                params.luma_softness = op.layer.key.luma_softness;
                params.mode = op.layer.key.mode == avp::mixer::KeySpec::Mode::Chroma ? 1 : 2;
                [encoder setFragmentBytes:&params length:sizeof(params) atIndex:1];
            }
        }
        [encoder drawPrimitives:MTLPrimitiveTypeTriangle vertexStart:0 vertexCount:6];
    }

    [encoder endEncoding];
    [commands commit];
    [commands waitUntilCompleted];
    for (CVMetalTextureRef texture : held) CFRelease(texture);
    CFRelease(canvas_texture);
}

void MetalRectDraw::mix(const av::VideoFrame &a, const av::VideoFrame &b,
                        const av::VideoFrame &output, float alpha, const float dip_color[3],
                        bool dip) {
    CVPixelBufferRef destination = pixelBufferFromFrame(output);
    CVPixelBufferRef pa = pixelBufferFromFrame(a);
    CVPixelBufferRef pb = pixelBufferFromFrame(b);
    if (destination == nullptr || pa == nullptr || pb == nullptr) return;
    CVMetalTextureCacheRef cache = impl_->context->textureCache();
    CVMetalTextureRef canvas_texture = nullptr, a_texture = nullptr, b_texture = nullptr;
    if (CVMetalTextureCacheCreateTextureFromImage(kCFAllocatorDefault, cache, destination, nil,
                                                  MTLPixelFormatBGRA8Unorm, canvas_.width,
                                                  canvas_.height, 0, &canvas_texture) !=
        kCVReturnSuccess)
        return;
    if (CVMetalTextureCacheCreateTextureFromImage(kCFAllocatorDefault, cache, pa, nil,
                                                  MTLPixelFormatBGRA8Unorm, a.width(), a.height(),
                                                  0, &a_texture) != kCVReturnSuccess) {
        CFRelease(canvas_texture);
        return;
    }
    if (CVMetalTextureCacheCreateTextureFromImage(kCFAllocatorDefault, cache, pb, nil,
                                                  MTLPixelFormatBGRA8Unorm, b.width(), b.height(),
                                                  0, &b_texture) != kCVReturnSuccess) {
        CFRelease(canvas_texture);
        CFRelease(a_texture);
        return;
    }
    id<MTLCommandBuffer> commands = [impl_->context->queue() commandBuffer];
    MTLRenderPassDescriptor *pass = [MTLRenderPassDescriptor renderPassDescriptor];
    pass.colorAttachments[0].texture = CVMetalTextureGetTexture(canvas_texture);
    pass.colorAttachments[0].loadAction = MTLLoadActionClear;
    pass.colorAttachments[0].clearColor = MTLClearColorMake(0, 0, 0, 1);
    pass.colorAttachments[0].storeAction = MTLStoreActionStore;
    id<MTLRenderCommandEncoder> encoder = [commands renderCommandEncoderWithDescriptor:pass];
    float vertices[6][4] = {{-1, 1, 0, 0}, {1, 1, 1, 0}, {1, -1, 1, 1},
                            {-1, 1, 0, 0}, {1, -1, 1, 1}, {-1, -1, 0, 1}};
    MixParams params;
    params.alpha = alpha;
    params.dip = dip ? 1.f : 0.f;
    for (int i = 0; i < 3; ++i) params.color[i] = dip_color[i];
    [encoder setRenderPipelineState:impl_->mix];
    [encoder setVertexBytes:vertices length:sizeof(vertices) atIndex:0];
    [encoder setFragmentTexture:CVMetalTextureGetTexture(a_texture) atIndex:0];
    [encoder setFragmentTexture:CVMetalTextureGetTexture(b_texture) atIndex:1];
    [encoder setFragmentBytes:&params length:sizeof(params) atIndex:0];
    [encoder drawPrimitives:MTLPrimitiveTypeTriangle vertexStart:0 vertexCount:6];
    [encoder endEncoding];
    [commands commit];
    [commands waitUntilCompleted];
    CFRelease(a_texture);
    CFRelease(b_texture);
    CFRelease(canvas_texture);
}

}  // namespace avp::metal
