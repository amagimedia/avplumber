// Standalone nvJPEG cache smoke test, built against the same FFmpeg, avcpp,
// CUDA loader and generated rgba.ptx.h as clip_cache. Requires JPEG hardware.
// After building with HAVE_CUDA=1 HAVE_NVCC=1 HAVE_NVJPEG=1, use the same
// compiler include and library paths and run the resulting executable.
// g++ -std=c++17 -O1 -DHAVE_CUDA=1 -DHAVE_GL=1 -Ideps/include -Isrc/nodes/clip_cache \
//   tests/cuda/test_nvjpeg_cache.cpp deps/avcpp/build/src/libavcpp.a \
//   deps/cuda_loader/cuda_drvapi_dynlink.o -lavformat -lavcodec -lavutil \
//   -lswresample -lswscale -lnvjpeg -lcudart -o /tmp/test_nvjpeg_cache
#ifdef NDEBUG
#error Enable assertions for the nvJPEG smoke test
#endif
#include "NvjpegCache.hpp"
#include <cassert>
#include <cmath>
#include <iostream>
#include <thread>

void print_stack_trace() {}

using namespace avp::clipcache;

int main() {
    constexpr int width = 1080, height = 1920;
    assert(cuInit_drvapi(0, __CUDA_API_VERSION) == CUDA_SUCCESS);
    AVBufferRef* device = nullptr;
    assert(av_hwdevice_ctx_create(&device, AV_HWDEVICE_TYPE_CUDA, "0", nullptr, 0) >= 0);
    auto* ref = av_hwframe_ctx_alloc(device);
    assert(ref);
    auto* ctx = reinterpret_cast<AVHWFramesContext*>(ref->data);
    ctx->width = width;
    ctx->height = height;
    ctx->format = AV_PIX_FMT_CUDA;
    ctx->sw_format = AV_PIX_FMT_RGBA;
    assert(av_hwframe_ctx_init(ref) >= 0);
    std::shared_ptr<NvjpegCache> codec;
    ClipCache cache;
    cache.requestFormat("nvjpeg");
    cache.setBudget(8 * 1024 * 1024);
    cache.begin("wipe");
    using Clock = std::chrono::steady_clock;
    auto image = [](int frame, int x, int y, int c) -> uint8_t {
        if (c == 3) return frame == 0 ? 0 : frame == 1 ? 255 : (x+y+frame) % 256;
        return frame == 0 ? 0 : (x / 8 + y / 12 + c * 64 + frame * 17) % 256;
    };
    for (int i = 0; i < 5; ++i) {
        av::VideoFrame host(AV_PIX_FMT_RGBA, width, height), in;
        for (int y = 0; y < height; ++y)
            for (int x = 0; x < width; ++x)
                for (int c = 0; c < 4; ++c)
                    host.data(0)[y*host.raw()->linesize[0]+4*x+c] = image(i, x, y, c);
        assert(av_hwframe_get_buffer(ref, in.raw(), 0) == 0);
        assert(av_hwframe_transfer_data(in.raw(), host.raw(), 0) == 0);
        in.setTimeBase({1, 90000});
        in.setPts(av::Timestamp(1200 + i * 1800 + i * i, in.timeBase()));
        in.raw()->color_primaries = AVCOL_PRI_BT709;
        auto packed = NvjpegCache::pack(codec, in);
        assert(cache.append("wipe", in, width*height*4, packed));
        assert(packed->pts == in.pts());
        const size_t bytes = packed->bytes;
        std::cout << "frame " << i << " bytes " << bytes << std::endl;
        assert(i == 0 ? bytes == 0 : i == 1 ? bytes < width*height : bytes > width*height);
        std::this_thread::sleep_for(std::chrono::milliseconds(100));
    }
    cache.finish("wipe");
    auto entries = cache.take("wipe");
    assert(entries.size() == 5);
    assert(cache.status()["cache_format"] == "nvjpeg");
    assert(cache.status()["raw_bytes"] == 5*width*height*4);
    assert(cache.status()["bytes"] < 8*1024*1024);
    assert(av_buffer_get_ref_count(ref) == 1);
    cache.forget("wipe");
    assert(cache.status()["bytes"] == 0);
    codec.reset();
    av_buffer_unref(&ref);
    av_buffer_unref(&device);
    std::vector<av::VideoFrame> held;
    for (int i : {4, 0, 3, 1, 2, 4}) {
        auto start = Clock::now();
        auto result = entries[i].picture();
        auto elapsed = std::chrono::duration<double, std::milli>(Clock::now()-start).count();
        assert(result.pts() == entries[i].pts());
        assert(result.raw()->color_primaries == AVCOL_PRI_BT709);
        held.push_back(result);
        if (held.size() > 2) held.erase(held.begin());
        av::VideoFrame host(AV_PIX_FMT_RGBA, width, height);
        assert(av_hwframe_transfer_data(host.raw(), result.raw(), 0) == 0);
        double error = 0;
        for (int y = 0; y < height; ++y)
            for (int x = 0; x < width; ++x)
                for (int c = 0; c < 4; ++c) {
                    const int delta = int(host.data(0)[y*host.raw()->linesize[0]+4*x+c]) - image(i, x, y, c);
                    if (c == 3) assert(delta == 0);
                    else error += std::abs(delta);
                }
        error /= 3. * width * height;
        std::cout << "play " << i << " ms " << elapsed << " MAE " << error << std::endl;
        assert(error < 3.);
        std::this_thread::sleep_for(std::chrono::milliseconds(65));
    }
}
