// nvJPEG clip cache tests, built against the same FFmpeg, avcpp, CUDA loader
// and generated rgba.ptx.h as clip_cache. Requires JPEG decoding hardware.
// After building with HAVE_CUDA=1 HAVE_NVCC=1 HAVE_NVJPEG=1, from the repo root:
// g++ -std=c++17 -O1 -pthread -DHAVE_CUDA=1 -DHAVE_GL=1 -Ideps/include -Isrc/nodes/clip_cache \
//   tests/cuda/test_nvjpeg_cache.cpp deps/avcpp/build/src/libavcpp.a \
//   deps/cuda_loader/cuda_drvapi_dynlink.o -lavformat -lavcodec -lavutil \
//   -lswresample -lswscale -lnvjpeg -lcudart -ldl -o /tmp/test_nvjpeg_cache
// /tmp/test_nvjpeg_cache [test ...]   (all tests without arguments)
//
//   smoke      every tick kept (transparent, opaque, translucent), exact alpha,
//              JPEG within MAE 3, timestamps and properties kept, slab bytes
//              equal to what the device lost
//   order      the payload is written on the codec's stream and nowhere else:
//              with that stream gated after the payload is reserved, the host
//              sees it untouched; released, the frame decodes
//   reject     a persistent rejection under fallback none fails the clip with
//              its frame and reason, no raw frame, no memory, no retry;
//              fallback raw keeps that one frame raw; a budget or VRAM
//              shortage under none fails the clip without evicting another
#ifdef NDEBUG
#error Enable assertions for the nvJPEG cache tests
#endif
#define AVP_CLIP_CACHE_TEST_HOOKS 1
#include "NvjpegCache.hpp"
#include <atomic>
#include <cassert>
#include <cmath>
#include <cstring>
#include <dlfcn.h>
#include <iostream>
#include <set>
#include <thread>

void print_stack_trace() {}

using namespace avp::clipcache;
using Clock = std::chrono::steady_clock;

namespace {

constexpr int width = 1080, height = 1920;
AVBufferRef* device = nullptr;
AVBufferRef* frames_ref = nullptr;

CUcontext deviceContext() {
    auto* hw = reinterpret_cast<AVHWDeviceContext*>(device->data);
    return static_cast<AVCUDADeviceContext*>(hw->hwctx)->cuda_ctx;
}

struct Current {
    Current() { assert(cuCtxPushCurrent(deviceContext()) == CUDA_SUCCESS); }
    ~Current() { CUcontext old; cuCtxPopCurrent(&old); }
};

size_t freeBytes() {
    Current current;
    size_t free = 0, total = 0;
    assert(cuMemGetInfo(&free, &total) == CUDA_SUCCESS);
    return free;
}

// frame 0: fully transparent; 1: opaque; others: translucent.
uint8_t image(int frame, int x, int y, int c) {
    if (c == 3) return frame == 0 ? 0 : frame == 1 ? 255 : (x + y + frame) % 256;
    return frame == 0 ? 0 : (x / 8 + y / 12 + c * 64 + frame * 17) % 256;
}

av::VideoFrame upload(int i) {
    av::VideoFrame host(AV_PIX_FMT_RGBA, width, height), in;
    for (int y = 0; y < height; ++y)
        for (int x = 0; x < width; ++x)
            for (int c = 0; c < 4; ++c)
                host.data(0)[y * host.raw()->linesize[0] + 4 * x + c] = image(i, x, y, c);
    assert(av_hwframe_get_buffer(frames_ref, in.raw(), 0) == 0);
    assert(av_hwframe_transfer_data(in.raw(), host.raw(), 0) == 0);
    in.setTimeBase({1, 90000});
    in.setPts(av::Timestamp(1200 + i * 1800 + i * i, in.timeBase()));
    in.raw()->color_primaries = AVCOL_PRI_BT709;
    return in;
}

/// Mean absolute RGB error against image(i); alpha must be exact.
double compare(const av::VideoFrame& out, int i) {
    av::VideoFrame host(AV_PIX_FMT_RGBA, width, height);
    assert(av_hwframe_transfer_data(host.raw(), out.raw(), 0) == 0);
    double error = 0;
    for (int y = 0; y < height; ++y)
        for (int x = 0; x < width; ++x)
            for (int c = 0; c < 4; ++c) {
                const int delta = int(host.data(0)[y * host.raw()->linesize[0] + 4 * x + c]) - image(i, x, y, c);
                if (c == 3) assert(delta == 0);
                else error += std::abs(delta);
            }
    return error / (3. * width * height);
}

StoreResult offer(ClipCache& cache, const std::string& key, size_t index, const av::VideoFrame& in,
                  Fallback fallback, bool& raw_for_clip, std::shared_ptr<NvjpegCache>& codec,
                  NvjpegCache::Arena& arena) {
    return storePicture(cache, key, index, in, size_t(width) * height * 4, fallback, raw_for_clip,
                        [&] { return NvjpegCache::pack(codec, in, arena); });
}

void smoke() {
    std::shared_ptr<NvjpegCache> codec;
    {   // open the codec and pay nvJPEG's first-use allocations outside the measurement
        NvjpegCache::Arena warm;
        NvjpegCache::pack(codec, upload(2), warm);
    }
    ClipCache cache;
    cache.requestFormat("nvjpeg");
    cache.setFallback(Fallback::None);
    cache.setBudget(64u << 20);
    cache.begin("wipe");
    NvjpegCache::Arena arena;
    bool raw = false;
    std::vector<av::VideoFrame> inputs;
    for (int i = 0; i < 8; ++i) inputs.push_back(upload(i));
    const size_t before = freeBytes();
    for (int i = 0; i < 8; ++i) {
        auto result = offer(cache, "wipe", i, inputs[i], Fallback::None, raw, codec, arena);
        assert(result.stored == Stored::Appended && !result.raw && result.note.empty());
    }
    arena.reset();
    const size_t after = freeBytes();
    cache.finish("wipe");
    auto status = cache.status();
    const size_t bytes = status["bytes"].get<size_t>(), payload = status["payload_bytes"].get<size_t>();
    const long long lost = (long long)before - (long long)after;
    std::cout << "smoke: payload " << payload << " bytes, slabs " << bytes << " bytes, device lost " << lost
              << " bytes" << std::endl;
    assert(bytes % NvjpegCache::kGranule == 0 && bytes >= payload);
    // Another process on the GPU can move free memory by whole pages meanwhile.
    assert(std::llabs(lost - (long long)bytes) <= (long long)NvjpegCache::kGranule);
    assert(status["cache_format"] == "nvjpeg" && status["raw_frames"] == 0 && status["rejections"] == 0);
    assert(status["raw_bytes"].get<size_t>() == size_t(8) * width * height * 4);
    auto entries = cache.take("wipe");
    assert(entries.size() == 8);
    for (int i = 0; i < 8; ++i) {
        const auto& packed = *std::get<Frame::Packed>(entries[i].data);
        assert(packed.pts == inputs[i].pts());
        if (i == 0) assert(packed.payload == 0 && packed.bytes == 0);
        if (i == 1) assert(packed.payload > 0 && packed.payload < size_t(width) * height);   // JPEG only
        if (i > 1) assert(packed.payload > size_t(width) * height);                         // JPEG + alpha
    }
    inputs.clear();
    assert(av_buffer_get_ref_count(frames_ref) == 1);   // no loader frame kept
    cache.forget("wipe");
    assert(cache.status()["bytes"].get<size_t>() == 0);
    std::vector<av::VideoFrame> held;
    for (int i : {4, 0, 3, 1, 2, 7, 4}) {
        const auto start = Clock::now();
        auto result = entries[i].picture();
        const double ms = std::chrono::duration<double, std::milli>(Clock::now() - start).count();
        assert(result.pts() == entries[i].pts());
        assert(result.raw()->color_primaries == AVCOL_PRI_BT709);
        const double error = compare(result, i);
        std::cout << "smoke: play " << i << " ms " << ms << " MAE " << error << std::endl;
        assert(error < 3.);
        held.push_back(result);
        if (held.size() > 2) held.erase(held.begin());
    }
    held.clear();
    entries.clear();   // the last frames release their slabs
    codec.reset();
    std::cout << "smoke: ok" << std::endl;
}

using HostFn = void (*)(void*);
using LaunchHostFunc = CUresult (*)(CUstream, HostFn, void*);

struct Gate {
    std::atomic<bool> entered{false}, open{false};
    static void wait(void* self) {
        auto* gate = static_cast<Gate*>(self);
        gate->entered = true;
        while (!gate->open) std::this_thread::sleep_for(std::chrono::microseconds(200));
    }
};

void order() {
    void* cuda = dlopen("libcuda.so.1", RTLD_LAZY | RTLD_LOCAL);
    assert(cuda);
    auto launch = reinterpret_cast<LaunchHostFunc>(dlsym(cuda, "cuLaunchHostFunc"));
    assert(launch);
    std::shared_ptr<NvjpegCache> codec;
    for (int frame : {1, 5}) {   // JPEG only, then JPEG + alpha
        auto in = upload(frame);
        Gate gate;
        std::vector<std::pair<CUdeviceptr, size_t>> regions;   // the JPEG, then the alpha plane
        NvjpegCache::test_before_store = [&](CUstream stream, CUdeviceptr at, size_t size) {
            assert(cuMemsetD8(at, 0xA5, size) == CUDA_SUCCESS);   // stream is idle here: synchronous
            if (regions.empty()) assert(launch(stream, &Gate::wait, &gate) == CUDA_SUCCESS);
            regions.emplace_back(at, size);
        };
        NvjpegCache::Arena arena;
        Frame::Packed packed;
        std::thread loader([&] { packed = NvjpegCache::pack(codec, in, arena); });
        const auto deadline = Clock::now() + std::chrono::seconds(20);
        while (!gate.entered) {
            assert(Clock::now() < deadline);
            std::this_thread::sleep_for(std::chrono::milliseconds(1));
        }
        // Whatever was enqueued behind the gate has had time to run if it were not behind it.
        std::this_thread::sleep_for(std::chrono::milliseconds(100));
        assert(regions.size() == (frame == 1 ? 1u : 2u));
        size_t bytes = 0, touched = 0;
        for (auto [at, size] : regions) {
            std::vector<uint8_t> seen(size);
            Current current;
            assert(cuMemcpyDtoH(seen.data(), at, size) == CUDA_SUCCESS);   // legacy stream: not ordered after the gate
            for (auto b : seen) touched += b != 0xA5;
            bytes += size;
        }
        std::cout << "order: frame " << frame << " payload " << bytes << " bytes, " << touched
                  << " written before the gate opened" << std::endl;
        assert(touched == 0);
        assert(!packed);
        gate.open = true;
        loader.join();
        NvjpegCache::test_before_store = nullptr;
        assert(packed && packed->payload == bytes);
        {
            Current current;
            uint8_t head[2];
            assert(cuMemcpyDtoH(head, regions[0].first, 2) == CUDA_SUCCESS);
            assert(head[0] == 0xFF && head[1] == 0xD8);
        }
        const double error = compare(packed->decode(), frame);
        std::cout << "order: frame " << frame << " MAE " << error << std::endl;
        assert(error < 3.);
    }
    std::cout << "order: ok" << std::endl;
}

void reject() {
    std::shared_ptr<NvjpegCache> codec;
    std::vector<av::VideoFrame> inputs;
    for (int i = 0; i < 5; ++i) inputs.push_back(upload(i));
    {   // open the codec outside the measurements below
        NvjpegCache::Arena warm;
        NvjpegCache::pack(codec, inputs[2], warm);
    }
    {   // persistent rejection, fallback none: the clip fails at its first visible frame
        ClipCache cache;
        cache.requestFormat("nvjpeg");
        cache.setFallback(Fallback::None);
        cache.begin("bad");
        int decodes = 0;
        NvjpegCache::test_reject = [&] { ++decodes; return true; };
        NvjpegCache::Arena arena;
        bool raw = false;
        const size_t before = freeBytes();
        StoreResult result;
        size_t index = 0;
        for (; index < inputs.size(); ++index) {
            result = offer(cache, "bad", index, inputs[index], Fallback::None, raw, codec, arena);
            if (result.stored != Stored::Appended) break;
        }
        NvjpegCache::test_reject = nullptr;
        assert(index == 1 && result.stored == Stored::Failed && !result.raw && !raw);
        assert(decodes == 1);   // rejected once, never retried
        assert(!arena.jpeg.current);   // the slab the rejected frame opened is gone with it
        cache.finish("bad");
        auto status = cache.status();
        std::cout << "reject: " << status.dump() << std::endl;
        assert(status["rejections"] == 1 && status["raw_frames"] == 0 && status["bytes"].get<size_t>() == 0);
        assert(status["clips"].empty() && status["failed_clips"].size() == 1);
        assert(status["failed_clips"][0]["path"] == "bad" && status["failed_clips"][0]["frame"] == 1);
        assert(status["failed_clips"][0]["error"].get<std::string>().find("status 3") != std::string::npos);
        assert(cache.take("bad").empty() && !cache.cached("bad"));
        assert(cache.unavailable("bad").rfind("failed to cache at frame 1: ", 0) == 0);
        assert(std::llabs((long long)before - (long long)freeBytes()) <= (long long)NvjpegCache::kGranule);
        cache.begin("bad");   // a new load clears the failure
        assert(cache.status()["failed_clips"].empty());
    }
    {   // one rejection, fallback raw: that frame alone stays raw, at its index and PTS
        ClipCache cache;
        cache.requestFormat("nvjpeg");
        cache.begin("mixed");
        int decodes = 0;
        NvjpegCache::test_reject = [&] { return ++decodes == 2; };   // the second visible frame
        NvjpegCache::Arena arena;
        bool raw = false;
        for (size_t i = 0; i < inputs.size(); ++i) {
            auto result = offer(cache, "mixed", i, inputs[i], Fallback::Raw, raw, codec, arena);
            assert(result.stored == Stored::Appended && result.raw == (i == 2));
        }
        NvjpegCache::test_reject = nullptr;
        cache.finish("mixed");
        auto status = cache.status();
        assert(status["rejections"] == 1 && status["raw_frames"] == 1 && status["cache_format"] == "mixed");
        auto entries = cache.take("mixed");
        assert(entries.size() == inputs.size() && std::holds_alternative<av::VideoFrame>(entries[2].data));
        assert(entries[2].pts() == inputs[2].pts());
    }
    {   // fallback none never evicts: the clip that does not fit fails, the one before stays
        ClipCache cache;
        cache.requestFormat("nvjpeg");
        cache.setFallback(Fallback::None);
        bool raw = false;
        NvjpegCache::Arena arena;
        cache.begin("first");
        for (size_t i = 0; i < 3; ++i)
            assert(offer(cache, "first", i, inputs[i], Fallback::None, raw, codec, arena).stored == Stored::Appended);
        cache.finish("first");
        arena.reset();
        // Room for one more granule: the second clip needs at least two (a JPEG and an alpha slab).
        cache.setBudget(cache.status()["bytes"].get<size_t>() + NvjpegCache::kGranule);
        cache.begin("second");
        StoreResult result;
        for (size_t i = 0; i < inputs.size() && result.stored == Stored::Appended; ++i)
            result = offer(cache, "second", i, inputs[i], Fallback::None, raw, codec, arena);
        assert(result.stored == Stored::Failed && result.note.find("budget") != std::string::npos);
        assert(cache.cached("first") && !cache.cached("second"));
        assert(cache.unavailable("second").find("does not fit the cache budget") != std::string::npos);
        arena.reset();
        // No VRAM to spare: a slab that would leave less than the headroom is never allocated.
        size_t free = freeBytes();
        arena.headroom_bytes = free;
        cache.begin("third");
        result = offer(cache, "third", 0, inputs[2], Fallback::None, raw, codec, arena);
        assert(result.stored == Stored::Failed);
        std::cout << "reject: " << cache.unavailable("third") << std::endl;
        assert(cache.unavailable("third").find("not enough free VRAM") != std::string::npos);
        assert(cache.cached("first"));
    }
    std::cout << "reject: ok" << std::endl;
}

}  // namespace

int main(int argc, char** argv) {
    assert(cuInit_drvapi(0, __CUDA_API_VERSION) == CUDA_SUCCESS);
    assert(av_hwdevice_ctx_create(&device, AV_HWDEVICE_TYPE_CUDA, "0", nullptr, 0) >= 0);
    frames_ref = av_hwframe_ctx_alloc(device);
    assert(frames_ref);
    auto* ctx = reinterpret_cast<AVHWFramesContext*>(frames_ref->data);
    ctx->width = width;
    ctx->height = height;
    ctx->format = AV_PIX_FMT_CUDA;
    ctx->sw_format = AV_PIX_FMT_RGBA;
    assert(av_hwframe_ctx_init(frames_ref) >= 0);
    std::set<std::string> run(argv + 1, argv + argc);
    auto wanted = [&](const char* name) { return run.empty() || run.count(name); };
    if (wanted("smoke")) smoke();
    if (wanted("order")) order();
    if (wanted("reject")) reject();
    av_buffer_unref(&frames_ref);
    av_buffer_unref(&device);
    std::cout << "all ok" << std::endl;
}
