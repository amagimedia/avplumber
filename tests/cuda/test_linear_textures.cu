// NVIDIA integration test of the filtering textures the compositor keeps over packed frames in
// linear device memory (src/nodes/hwaccel/cuda_linear_textures.hpp): one texture per buffer, reused
// while the buffer lives and whatever is written to it; a new one when the driver hands the same
// address to another allocation; none, asked for once, for a buffer the driver cannot bind; none
// for memory the driver does not know; and idle ones destroyed. The texture must blend the four
// texels around a position as the compositor's kernel expects.
//   nvcc -std=c++17 -O2 tests/cuda/test_linear_textures.cu -lcuda -o /tmp/test_linear_textures
#include <cuda.h>
#include <cuda_runtime.h>
#include <cmath>
#include <cstdio>
#include <iostream>
#include <memory>
#include <stdexcept>
#include <string>
#include <vector>
#include "../../src/nodes/hwaccel/cuda_linear_textures.hpp"

static int g_reported = 0;   // failures the cache reported
static int report(CUresult result, const char *) {
    if (result == CUDA_SUCCESS) return 0;
    ++g_reported;
    return -1;
}
using Textures = avp::cuda::LinearTextures<report>;

static void check(CUresult result, const char *what) {
    if (result == CUDA_SUCCESS) return;
    const char *message = nullptr;
    cuGetErrorString(result, &message);
    throw std::runtime_error(std::string(what) + ": " + (message ? message : "CUDA error"));
}
static void expect(bool ok, const std::string &what) {
    if (!ok) throw std::runtime_error(what);
    std::printf("PASS %s\n", what.c_str());
}

__global__ void sample_texture(unsigned long long texture, float x, float y, float *out) {
    const float4 v = tex2D<float4>(texture, x, y);
    out[0] = v.x; out[1] = v.y; out[2] = v.z; out[3] = v.w;
}

static const int W = 64, H = 16, kPitch = W * 4 + 64;   // a padded pitch, a multiple of 32 as textures need

// Channel c of texel (x, y) of the picture `seed` selects.
static unsigned char texel(int seed, int x, int y, int c) { return static_cast<unsigned char>(seed + x * 7 + y * 31 + c * 53); }

struct Buffer {
    CUdeviceptr data = 0;
    explicit Buffer(int seed) {
        check(cuMemAlloc(&data, size_t(kPitch) * H), "allocate buffer");
        fill(seed);
    }
    ~Buffer() { if (data) cuMemFree(data); }
    void fill(int seed) {
        std::vector<unsigned char> host(size_t(kPitch) * H, 0xee);
        for (int y = 0; y < H; ++y)
            for (int x = 0; x < W; ++x)
                for (int c = 0; c < 4; ++c) host[size_t(y) * kPitch + x * 4 + c] = texel(seed, x, y, c);
        check(cuMemcpyHtoD(data, host.data(), host.size()), "upload buffer");
    }
};

// The texture must return picture `seed`: a texel at its centre, and between four texels their mean
// (the unit's weights have 8 fractional bits; a half is exact).
static bool shows(CUtexObject texture, int seed) {
    CUdeviceptr device = 0;
    check(cuMemAlloc(&device, 4 * sizeof(float)), "allocate result");
    bool ok = true;
    for (bool between : {false, true}) {
        const int x = 5, y = 3;
        sample_texture<<<1, 1>>>(texture, x + (between ? 1.f : 0.5f), y + (between ? 1.f : 0.5f),
                                 reinterpret_cast<float *>(device));
        float got[4];
        check(cuCtxSynchronize(), "sample");
        check(cuMemcpyDtoH(got, device, sizeof(got)), "download result");
        for (int c = 0; c < 4; ++c) {
            const double want = between ? (texel(seed, x, y, c) + texel(seed, x + 1, y, c) + texel(seed, x, y + 1, c) +
                                           texel(seed, x + 1, y + 1, c)) / 4. : texel(seed, x, y, c);
            ok = ok && std::abs(got[c] * 255. - want) < 1e-3;
        }
    }
    cuMemFree(device);
    return ok;
}

int main() {
    CUcontext context = nullptr;
    try {
        check(cuInit(0), "initialize CUDA");
        check(cuDevicePrimaryCtxRetain(&context, 0), "retain primary context");
        check(cuCtxSetCurrent(context), "set context");
        {
            Textures textures;
            auto buffer = std::make_unique<Buffer>(1);
            textures.begin();
            const CUtexObject first = textures.get(buffer->data, W, H, kPitch);
            expect(first && shows(first, 1), "a buffer's texture blends its texels");
            textures.begin();
            expect(textures.get(buffer->data, W, H, kPitch) == first && textures.made() == 1 && textures.size() == 1,
                   "the next draw gets the same texture");
            buffer->fill(2);
            expect(textures.get(buffer->data, W, H, kPitch) == first && shows(first, 2) && textures.made() == 1,
                   "a buffer written again (a pool frame reused) keeps its texture, which shows the new picture");

            // The pool frees the buffer and the driver gives its address to the next allocation.
            const CUdeviceptr address = buffer->data;
            buffer.reset();
            buffer = std::make_unique<Buffer>(3);
            if (buffer->data != address) {
                std::printf("SKIP the driver did not hand the freed address out again\n");
            } else {
                textures.begin();
                const CUtexObject again = textures.get(buffer->data, W, H, kPitch);
                expect(again && textures.made() == 2 && textures.size() == 1 && shows(again, 3) && !g_reported,
                       "another allocation at the same address gets a texture of its own");
            }

            // The same buffer read as a narrower picture: a texture for that geometry.
            textures.begin();
            const CUtexObject narrow = textures.get(buffer->data, W / 2, H, kPitch);
            expect(narrow && textures.size() == 1 && shows(narrow, 3), "another geometry of a buffer gets a texture of its own");

            // What the driver cannot bind: a pitch or a pointer not aligned as textures need.
            Buffer odd(4);
            const uint64_t made = textures.made();
            expect(!textures.get(odd.data, W, H, W * 4 + 4) && g_reported == 1, "an unaligned pitch has no texture, reported once");
            expect(!textures.get(odd.data, W, H, W * 4 + 4) && textures.made() == made + 1 && g_reported == 1,
                   "the driver is not asked again for a buffer it refused");
            expect(!textures.get(odd.data + 4, W - 1, H, kPitch) && g_reported == 1,
                   "an unaligned pointer has no texture, and further refusals are not reported");
            const size_t kept = textures.size();
            expect(!textures.get(0x1000, W, H, kPitch) && textures.size() == kept, "memory the driver does not know has no texture");

            // Sources that left: gone within two idle periods, the one still drawn kept.
            for (uint64_t draw = 0; draw < 2 * Textures::kIdleDraws; ++draw) {
                textures.begin();
                textures.get(buffer->data, W / 2, H, kPitch);
            }
            expect(textures.size() == 1 && textures.get(buffer->data, W / 2, H, kPitch) == narrow, "idle textures are destroyed, used ones kept");
            // A texture outlives its buffer here: destroying it afterwards must not fail.
            buffer.reset();
        }
        expect(g_reported == 1, "destroying a texture after its buffer was freed is accepted");
        check(cuDevicePrimaryCtxRelease(0), "release context");
        std::cout << "ALL PASS\n";
        return 0;
    } catch (const std::exception &error) {
        std::cerr << "FAIL: " << error.what() << '\n';
        if (context) cuDevicePrimaryCtxRelease(0);
        return 1;
    }
}
