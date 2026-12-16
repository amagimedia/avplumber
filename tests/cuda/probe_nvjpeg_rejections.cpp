// Counts the frames clip_cache's nvJPEG path cannot store, on real wipe art,
// beside whatever else runs on the GPU. Each frame goes through
// NvjpegCache::pack exactly as the node calls it: encode, store, and the
// verify decode by the playback decoder.
//
// Build like tests/cuda/test_nvjpeg_cache.cpp. -DPROBE_CONTROL_HEADER='"X.hpp"'
// builds the same loop against an older NvjpegCache.hpp (its two-argument
// pack, its InvalidBitstream) for a control arm in the same session.
//
// probe FRAMES.rgba WIDTH HEIGHT COUNT [CLIP_FRAMES=30] [HELD=12]
//   FRAMES.rgba  packed RGBA frames (ffmpeg -pix_fmt rgba -f rawvideo)
//   COUNT        frames to store, cycling through the file
//   CLIP_FRAMES  frames per clip: the slab arena restarts as on a new load
//   HELD         stored frames kept alive at once (device memory churn)
// Prints one JSON line per 500 frames and a final line with "done".
// Environment: PROBE_PRIMARY_CTX=1 uses the device's primary context (FFmpeg's
// primary_ctx; the engine creates its own); PROBE_BG=1 adds 8 MiB copies and
// memsets on another stream of the same context, every 5 ms.
#ifdef PROBE_CONTROL_HEADER
#include PROBE_CONTROL_HEADER
#else
#include "NvjpegCache.hpp"
#endif
#include <atomic>
#include <deque>
#include <thread>
#include <fstream>
#include <iostream>
#include <sys/mman.h>
#include <sys/stat.h>
#include <fcntl.h>
#include <unistd.h>

void print_stack_trace() {}

using namespace avp::clipcache;

int main(int argc, char** argv) {
    if (argc < 5) {
        std::cerr << "usage: probe FRAMES.rgba WIDTH HEIGHT COUNT [CLIP_FRAMES] [HELD]\n";
        return 2;
    }
    const int width = std::atoi(argv[2]), height = std::atoi(argv[3]);
    const long count = std::atol(argv[4]);
    const long clip_frames = argc > 5 ? std::atol(argv[5]) : 30;
    const size_t keep = argc > 6 ? std::atol(argv[6]) : 12;
    const size_t frame_bytes = size_t(width) * height * 4;
    const int fd = open(argv[1], O_RDONLY);
    struct stat st{};
    if (fd < 0 || fstat(fd, &st) != 0 || st.st_size < (off_t)frame_bytes) { std::cerr << "bad frames file\n"; return 2; }
    const size_t frames = size_t(st.st_size) / frame_bytes;
    auto* data = static_cast<const uint8_t*>(mmap(nullptr, st.st_size, PROT_READ, MAP_PRIVATE, fd, 0));
    if (data == MAP_FAILED) { std::cerr << "mmap failed\n"; return 2; }

    if (cuInit_drvapi(0, __CUDA_API_VERSION) != CUDA_SUCCESS) { std::cerr << "cuInit failed\n"; return 2; }
    AVBufferRef* device = nullptr;
    AVDictionary* options = nullptr;
    const bool primary = getenv("PROBE_PRIMARY_CTX") && std::string(getenv("PROBE_PRIMARY_CTX")) == "1";
    if (primary) av_dict_set(&options, "primary_ctx", "1", 0);
    if (av_hwdevice_ctx_create(&device, AV_HWDEVICE_TYPE_CUDA, "0", options, 0) < 0) return 2;
    av_dict_free(&options);
    const CUcontext cuda = static_cast<AVCUDADeviceContext*>(
        reinterpret_cast<AVHWDeviceContext*>(device->data)->hwctx)->cuda_ctx;
    std::atomic<bool> stop{false};
    std::thread background;
    const bool bg = getenv("PROBE_BG") && std::string(getenv("PROBE_BG")) == "1";
    if (bg) background = std::thread([&] {
        cuCtxPushCurrent(cuda);
        CUstream s;
        CUdeviceptr a, b;
        cuStreamCreate(&s, 1);
        cuMemAlloc(&a, 8u << 20);
        cuMemAlloc(&b, 8u << 20);
        while (!stop) {
            cuMemcpyDtoDAsync(b, a, 8u << 20, s);
            cuMemsetD2D32Async(a, 4096, 7, 1024, 512, s);
            cuStreamSynchronize(s);
            std::this_thread::sleep_for(std::chrono::milliseconds(5));
        }
        cuMemFree(a);
        cuMemFree(b);
        cuStreamDestroy(s);
        CUcontext old;
        cuCtxPopCurrent(&old);
    });
    AVBufferRef* pool = av_hwframe_ctx_alloc(device);
    auto* ctx = reinterpret_cast<AVHWFramesContext*>(pool->data);
    ctx->width = width;
    ctx->height = height;
    ctx->format = AV_PIX_FMT_CUDA;
    ctx->sw_format = AV_PIX_FMT_RGBA;
    if (av_hwframe_ctx_init(pool) < 0) return 2;

#ifdef PROBE_CONTROL_HEADER
    const char* arm = "control";
#else
    const char* arm = "host-retrieve";
    NvjpegCache::Arena arena;
#endif
    std::shared_ptr<NvjpegCache> codec;
    std::deque<Frame::Packed> held;
    long stored = 0, rejected = 0, host_check = 0, transparent = 0, other = 0;
    std::string first_error;
    av::VideoFrame host(AV_PIX_FMT_RGBA, width, height);
    const auto t0 = std::chrono::steady_clock::now();
    auto report = [&](bool done) {
        const double secs = std::chrono::duration<double>(std::chrono::steady_clock::now() - t0).count();
        std::cout << "{\"arm\":\"" << arm << "\",\"primary_ctx\":" << primary << ",\"bg\":" << bg << ",\"frames\":" << stored + rejected + other
                  << ",\"stored\":" << stored << ",\"rejected\":" << rejected << ",\"host_check\":" << host_check
                  << ",\"other_errors\":" << other << ",\"transparent\":" << transparent
                  << ",\"secs\":" << secs << (done ? ",\"done\":true" : "")
                  << (first_error.empty() ? "" : ",\"first_error\":\"" + first_error + "\"") << "}" << std::endl;
    };
    for (long n = 0; n < count; ++n) {
        const size_t index = size_t(n) % frames;
#ifndef PROBE_CONTROL_HEADER
        if (n % clip_frames == 0) arena.reset();
#endif
        const uint8_t* src = data + index * frame_bytes;
        for (int y = 0; y < height; ++y)
            std::memcpy(host.data(0) + size_t(y) * host.raw()->linesize[0], src + size_t(y) * width * 4, size_t(width) * 4);
        av::VideoFrame in;
        if (av_hwframe_get_buffer(pool, in.raw(), 0) != 0 || av_hwframe_transfer_data(in.raw(), host.raw(), 0) != 0) {
            std::cerr << "upload failed\n";
            return 1;
        }
        in.setTimeBase({1, 50});
        in.setPts(av::Timestamp(n, in.timeBase()));
        try {
#ifdef PROBE_CONTROL_HEADER
            auto packed = NvjpegCache::pack(codec, in);
#else
            auto packed = NvjpegCache::pack(codec, in, arena);
#endif
            transparent += packed->payload == 0 && packed->bytes == 0;
            held.push_back(packed);
            if (held.size() > keep) held.pop_front();
            ++stored;
#ifdef PROBE_CONTROL_HEADER
        } catch (const NvjpegCache::InvalidBitstream& e) {
#else
        } catch (const Rejected& e) {
            // The host check of the bitstream, before any upload, versus the decoder.
            if (std::string(e.what()).rfind("clip_cache: ", 0) == 0) ++host_check;
#endif
            ++rejected;
            if (first_error.empty()) first_error = e.what();
        } catch (const std::exception& e) {
            ++other;
            if (first_error.empty()) first_error = e.what();
            codec.reset();
        }
        if ((n + 1) % 500 == 0) report(false);
    }
    report(true);
    stop = true;
    if (background.joinable()) background.join();
    held.clear();
    codec.reset();
    av_buffer_unref(&pool);
    av_buffer_unref(&device);
    return 0;
}
