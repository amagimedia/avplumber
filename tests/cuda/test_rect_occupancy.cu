// NVIDIA integration test of alpha occupancy culling (AvpRectLayer::occ, the keyer's
// CudaRectDraw::occupancy):
//   - alpha_occupancy writes, per 32x16 tile, whether any pixel's masked bits are set: the alpha
//     byte of straight packed RGBA, every byte of premultiplied RGBA (colour where alpha is 0 is
//     drawn), the alpha plane of an alpha layer at 8 and 16 bits; read through a pointer or a
//     texture, it equals a CPU reference;
//   - a canvas keyed with the occupancy equals the same canvas keyed without it, byte for byte,
//     for mostly transparent graphics with isolated pixels near tile edges, at 1:1, 2:1, 1:1.5
//     and 8:1, under bilinear, area, 8 samples and the 4x4 cubic, faded and not, on NV12, NV16,
//     P010 and P210, in one launch over the canvas and in viewport launches;
//   - the kernel does read it: an occupancy that claims nothing leaves the background as it was.
//   nvcc -std=c++17 -O2 -gencode arch=compute_89,code=compute_89 -I/usr/local/include \
//        tests/cuda/test_rect_occupancy.cu -lcuda -o /tmp/test_rect_occupancy
#include <cuda.h>
#include <algorithm>
#include <cstdio>
#include <iostream>
#include <random>
#include <string>
#include <vector>
#include "../../src/nodes/hwaccel/cuda_rect_scale.cu"
#include "../../src/nodes/hwaccel/cuda_rect_sampler.h"
#include "rect_test_harness.cuh"

static constexpr int kW = 640, kH = 360;   // the canvas

static int failures = 0;
static void expect(bool ok, const std::string &what) {
    if (ok) return;
    ++failures;
    std::cerr << "FAIL: " << what << "\n";
}

// Mostly transparent graphics, the shape of a lower third: a soft band, small blobs, and single
// pixels just inside and just outside tile edges, so a footprint one pixel short shows.
static std::vector<int> graphicAlpha(int w, int h, int max, std::mt19937 &rng) {
    std::vector<int> a(size_t(w) * h, 0);
    const int top = h * 7 / 10, bottom = h * 17 / 20;
    for (int y = top; y < bottom; ++y)
        for (int x = w / 10; x < w * 6 / 10; ++x) {
            const int edge = std::min({y - top, bottom - 1 - y, x - w / 10, w * 6 / 10 - 1 - x});
            a[size_t(y) * w + x] = edge >= 4 ? max : int(rng() % (max + 1));
        }
    for (int k = 0; k < 24; ++k) {
        const int bx = int(rng() % unsigned(w)), by = int(rng() % unsigned(h / 2));
        for (int y = by; y < std::min(h, by + 3); ++y)
            for (int x = bx; x < std::min(w, bx + 2); ++x) a[size_t(y) * w + x] = 1 + int(rng() % unsigned(max));
    }
    for (int k = 0; k < 60; ++k)   // single faint pixels anywhere
        a[size_t(rng() % unsigned(h)) * w + rng() % unsigned(w)] = 1 + int(rng() % 3u);
    for (int t = 0; t < 6; ++t) {   // at tile corners
        const int x = std::min(w - 1, (1 + int(rng() % 8u)) * AVP_OCC_W - (t & 1)), y = std::min(h - 1, (1 + t) * AVP_OCC_H - (t >> 1 & 1));
        a[size_t(y) * w + x] = 1;
    }
    return a;
}

static Rgba graphicRgba(int w, int h, bool premultiplied, std::mt19937 &rng) {
    const std::vector<int> a = graphicAlpha(w, h, 255, rng);
    return Rgba(w, h, premultiplied, [&](int x, int y, unsigned char *px) {
        for (int c = 0; c < 3; ++c) px[c] = static_cast<unsigned char>(rng());
        px[3] = static_cast<unsigned char>(a[size_t(y) * w + x]);
    });
}

// An alpha layer premultiplied over black: black colour and Ac 0 wherever its block's A is 0.
static void graphicSurface(Surface &s, std::mt19937 &rng) {
    const int max = s.maxCode(), bh = 1 << s.format.sub_y;
    const std::vector<int> a = graphicAlpha(s.width, s.height, max, rng);
    s.fill([&](int p, int x, int y, int) {
        if (p == 2) return a[size_t(y) * s.width + x];
        int top = 0;
        if (p == 0) top = a[size_t(y) * s.width + x];
        else for (int j = 0; j < bh; ++j) for (int i = 0; i < 2; ++i) top = std::max(top, a[size_t(y * bh + j) * s.width + x * 2 + i]);
        if (p == 3) return top;
        const int k = s.black(p);
        return top ? int(std::lround(k + double(top) / max * (int(rng() % unsigned(max + 1)) - k))) : k;
    });
}

// The occupancy of a source on the device, and its CPU reference.
struct Occupancy {
    int stride, rows;
    CUdeviceptr map = 0;
    std::vector<unsigned char> host;
    Occupancy(int w, int h) : stride((w + AVP_OCC_W - 1) / AVP_OCC_W), rows((h + AVP_OCC_H - 1) / AVP_OCC_H),
                              host(size_t(stride) * rows) {
        check(cuMemAlloc(&map, host.size()), "allocate occupancy");
        check(cuMemsetD8(map, 0xcc, host.size()), "poison occupancy");   // every byte must be written
    }
    ~Occupancy() { cuMemFree(map); }
    void reduce(unsigned long long src, int textured, int pitch, int step, unsigned mask, int w, int h) {
        alpha_occupancy<<<dim3(stride, rows), dim3(AVP_OCC_W, 8)>>>(src, textured, pitch, step, mask, w, h,
                                                                     reinterpret_cast<unsigned char *>(map), stride);
        check(cuCtxSynchronize(), "reduce");
        check(cuMemcpyDtoH(host.data(), map, host.size()), "download occupancy");
    }
    template <class Value> bool matches(int w, int h, const Value &value) const {
        for (int v = 0; v < rows; ++v)
            for (int u = 0; u < stride; ++u) {
                bool any = false;
                for (int y = v * AVP_OCC_H; y < std::min(h, (v + 1) * AVP_OCC_H); ++y)
                    for (int x = u * AVP_OCC_W; x < std::min(w, (u + 1) * AVP_OCC_W); ++x) any = any || value(x, y);
                if (host[size_t(v) * stride + u] != (any ? 1 : 0)) return false;
            }
        return true;
    }
    AvpRectLayer &attach(AvpRectLayer &layer) const {
        layer.occ = map;
        layer.occ_stride = stride;
        layer.occ_rows = rows;
        return layer;
    }
};

static unsigned rgbaMask(const Rgba &s) { return s.premultiplied ? ~0u : 0xFFu << 24; }

static void reductions(std::mt19937 &rng) {
    for (bool premultiplied : {false, true}) {
        Rgba rgba = graphicRgba(kW, kH, premultiplied, rng);
        // A premultiplied pixel that adds light where its alpha is 0 is occupied too.
        if (premultiplied) {
            rgba.host[size_t(5) * rgba.pitch + 600 * 4 + 1] = 9;
            check(cuMemcpyHtoD(rgba.device, rgba.host.data(), rgba.host.size()), "upload rgba");
        }
        const auto value = [&](int x, int y) {
            const unsigned char *px = &rgba.host[size_t(y) * rgba.pitch + x * 4];
            return premultiplied ? (px[0] | px[1] | px[2] | px[3]) != 0 : px[3] != 0;
        };
        Occupancy pointer(kW, kH);
        pointer.reduce(rgba.device, 0, rgba.pitch, 4, rgbaMask(rgba), kW, kH);
        expect(pointer.matches(kW, kH, value), std::string("packed RGBA occupancy, ") + (premultiplied ? "premultiplied" : "straight"));
        // The same through a texture over a CUDA array, as a browser page arrives.
        CUarray array = nullptr;
        CUDA_ARRAY_DESCRIPTOR desc{};
        desc.Width = kW;
        desc.Height = kH;
        desc.Format = CU_AD_FORMAT_UNSIGNED_INT8;
        desc.NumChannels = 4;
        check(cuArrayCreate(&array, &desc), "create rgba array");
        CUDA_MEMCPY2D copy{};
        copy.srcMemoryType = CU_MEMORYTYPE_HOST;
        copy.srcHost = rgba.host.data();
        copy.srcPitch = rgba.pitch;
        copy.dstMemoryType = CU_MEMORYTYPE_ARRAY;
        copy.dstArray = array;
        copy.WidthInBytes = size_t(kW) * 4;
        copy.Height = kH;
        check(cuMemcpy2D(&copy), "upload rgba array");
        CUDA_RESOURCE_DESC resource;
        CUDA_TEXTURE_DESC sampler;
        avp::mixer::rectTextureDesc(array, resource, sampler);
        CUtexObject texture = 0;
        check(cuTexObjectCreate(&texture, &resource, &sampler, nullptr), "create rgba texture");
        Occupancy textured(kW, kH);
        textured.reduce(texture, 1, 0, 4, rgbaMask(rgba), kW, kH);
        expect(textured.host == pointer.host, "packed RGBA occupancy through a texture equals the pointer's");
        cuTexObjectDestroy(texture);
        cuArrayDestroy(array);
    }
    for (const Format *format : {&NV12, &NV16, &P010, &P210}) {
        Surface s(*format, kW, kH, true);
        graphicSurface(s, rng);
        Occupancy occ(kW, kH);
        occ.reduce(s.device[2], 0, s.pitch, format->bytes, format->bytes == 2 ? 0xFFFFu : 0xFFu, kW, kH);
        expect(occ.matches(kW, kH, [&](int x, int y) { return s.code(2, x, y) != 0; }),
               std::string("alpha layer occupancy, ") + format->name);
    }
}

struct Scale { const char *name; int sw, sh; };   // source size for the key's box below
// Box: x, y not aligned to tiles; w x h on the canvas.
static constexpr Box kBox{10, 6, 600, 336};
static const Scale kScales[] = {{"1:1", 600, 336}, {"2:1", 1200, 672}, {"1:1.5", 400, 224}, {"8:1", 4800, 2688}};
struct Filter { const char *name; int code; float param; };   // param: the table's (the cubic's A)
static const Filter kFilters[] = {{"bilinear", AVP_RECT_FILTER_BILINEAR, 0.f}, {"area", AVP_RECT_FILTER_AREA, 0.f},
                                  {"ms8", AVP_RECT_FILTER_MULTISAMPLE8, 0.f}, {"bicubic", AVP_RECT_FILTER_BICUBIC, -0.5f}};

// The canvas keyed three ways: whole without occupancy (the reference), whole with it, and in
// viewports with it; also with an occupancy that claims nothing, which must draw no key.
static void equalities(const Format &format, const std::string &what, Kernel kernel, const AvpRectLayer &base,
                       AvpRectLayer key, const Occupancy &occ, const Occupancy &none) {
    Surface reference(format, kW, kH, false), culled(format, kW, kH, false), split(format, kW, kH, false),
        background(format, kW, kH, false), empty(format, kW, kH, false);
    compose(kernel, reference, {base, key});
    compose(kernel, background, {base});
    AvpRectLayer with = key;
    occ.attach(with);
    compose(kernel, culled, {base, with});
    // Two viewports side by side, the split off the tile grid, as the keyer's drawOver launches them.
    const RectViewport left{0, 0, 252, kH}, right{252, 0, kW - 252, kH};
    compose(kernel, split, {base, with}, 2, &left);
    compose(kernel, split, {base, with}, 2, &right);
    AvpRectLayer nothing = key;
    none.attach(nothing);
    compose(kernel, empty, {base, nothing});
    for (Surface *s : {&reference, &culled, &split, &background, &empty}) s->download();
    expect(!reference.sameAs(background), what + ": the key draws something");
    expect(culled.sameAs(reference), what + ": with occupancy, one launch");
    expect(split.sameAs(reference), what + ": with occupancy, viewports");
    expect(empty.sameAs(background), what + ": an empty occupancy culls the whole key");
}

static void culling(std::mt19937 &rng) {
    for (const Format *format : {&NV12, &NV16, &P010, &P210}) {
        Surface program(*format, kW, kH, false);
        program.noise(rng);
        const AvpRectLayer base = surfaceEntry(program, {0, 0, kW, kH}, {0, 0, kW, kH}, false);
        for (const Scale &scale : kScales) {
            // Packed RGBA, straight and premultiplied.
            for (bool premultiplied : {false, true}) {
                Rgba rgba = graphicRgba(scale.sw, scale.sh, premultiplied, rng);
                Occupancy occ(scale.sw, scale.sh), none(scale.sw, scale.sh);
                occ.reduce(rgba.device, 0, rgba.pitch, 4, rgbaMask(rgba), scale.sw, scale.sh);
                check(cuMemsetD8(none.map, 0, none.host.size()), "clear occupancy");
                for (const Filter &filter : kFilters)
                    for (float opacity : {1.f, 0.6f}) {
                        const Kernel kernel = filter.code != AVP_RECT_FILTER_BILINEAR ? Kernel(composite_planes_rgb_filter)
                                            : opacity < 1 ? Kernel(composite_planes_opacity) : Kernel(composite_planes);
                        AvpRectLayer key = rgbaEntry(rgba, {0, 0, scale.sw, scale.sh}, kBox, *format, true, opacity, filter.code);
                        key.filter_param = filter.param;
                        equalities(*format, std::string(format->name) + " packed " + (premultiplied ? "premultiplied " : "straight ") +
                                   scale.name + " " + filter.name + (opacity < 1 ? " faded" : ""), kernel, base, key, occ, none);
                    }
            }
            // An alpha layer in the canvas format (a flattened scene, a converted clip).
            Surface layer(*format, scale.sw, scale.sh, true);
            graphicSurface(layer, rng);
            Occupancy occ(scale.sw, scale.sh), none(scale.sw, scale.sh);
            occ.reduce(layer.device[2], 0, layer.pitch, format->bytes, format->bytes == 2 ? 0xFFFFu : 0xFFu, scale.sw, scale.sh);
            check(cuMemsetD8(none.map, 0, none.host.size()), "clear occupancy");
            for (const Filter &filter : kFilters)
                for (float opacity : {1.f, 0.6f}) {
                    // As compositeEntry: bilinear alpha layers have their own entry, filtered ones the flatten entry.
                    const Kernel kernel = filter.code != AVP_RECT_FILTER_BILINEAR ? Kernel(composite_planes_flatten)
                                                                                  : Kernel(composite_planes_yuva);
                    const AvpRectLayer key = surfaceEntry(layer, {0, 0, scale.sw, scale.sh}, kBox, true, opacity, filter.code,
                                                          filter.param);
                    equalities(*format, std::string(format->name) + " alpha layer " + scale.name + " " + filter.name +
                               (opacity < 1 ? " faded" : ""), kernel, base, key, occ, none);
                }
        }
    }
}

int main() {
    try {
        CUcontext context = nullptr;
        check(cuInit(0), "initialize CUDA");
        check(cuDevicePrimaryCtxRetain(&context, 0), "retain primary context");
        check(cuCtxSetCurrent(context), "set context");
        std::mt19937 rng(20261128);
        reductions(rng);
        culling(rng);
        check(cuCtxSynchronize(), "finish");
        cuDevicePrimaryCtxRelease(0);
    } catch (const std::exception &e) {
        std::cerr << "error: " << e.what() << "\n";
        return 2;
    }
    if (failures) {
        std::cerr << failures << " failure(s)\n";
        return 1;
    }
    std::puts("rect occupancy: ok");
    return 0;
}
