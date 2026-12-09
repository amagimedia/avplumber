// Capacity helper: push paced BGRA frames into N iosurface_source sockets, one thread per socket,
// copying each frame into a pooled IOSurface like the Electron addon does.
// usage: iosurface_bench_producer <width> <height> <fps> <seconds> <socket>...
#include "ipc/MachPortChannel.hpp"
#include "ipc/SurfaceInfo.hpp"
#include "ipc/SurfaceSocket.hpp"

#include <CoreFoundation/CoreFoundation.h>

#include <atomic>
#include <chrono>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <deque>
#include <string>
#include <thread>
#include <unordered_map>
#include <vector>

using namespace avp::ipc;

static IOSurfaceRef makeSurface(int width, int height) {
    CFMutableDictionaryRef properties = CFDictionaryCreateMutable(
        kCFAllocatorDefault, 0, &kCFTypeDictionaryKeyCallBacks, &kCFTypeDictionaryValueCallBacks);
    int bpe = 4;
    CFNumberRef nw = CFNumberCreate(nullptr, kCFNumberIntType, &width);
    CFNumberRef nh = CFNumberCreate(nullptr, kCFNumberIntType, &height);
    CFNumberRef nb = CFNumberCreate(nullptr, kCFNumberIntType, &bpe);
    CFDictionarySetValue(properties, kIOSurfaceWidth, nw);
    CFDictionarySetValue(properties, kIOSurfaceHeight, nh);
    CFDictionarySetValue(properties, kIOSurfaceBytesPerElement, nb);
    CFDictionarySetValue(properties, kIOSurfacePixelFormat, CFSTR("BGRA"));
    IOSurfaceRef surface = IOSurfaceCreate(properties);
    CFRelease(nw);
    CFRelease(nh);
    CFRelease(nb);
    CFRelease(properties);
    return surface;
}

struct Stats {
    std::atomic<uint64_t> sent{0}, dropped{0}, acks{0};
};

static void run(const std::string &path, int width, int height, int fps, double seconds,
                const std::vector<uint8_t> &frame, Stats &stats) {
    SurfaceFd fd;
    for (int i = 0; i < 2000 && !fd; ++i) {
        fd = connectTo(path);
        if (!fd) usleep(5000);
    }
    if (!fd) {
        std::fprintf(stderr, "connect %s failed\n", path.c_str());
        return;
    }
    SurfaceHello hello{};
    if (!readExact(fd.get(), &hello, sizeof(hello), 5000) ||
        !isSurfaceHello(reinterpret_cast<const uint8_t *>(&hello), sizeof(hello))) {
        std::fprintf(stderr, "hello %s failed\n", path.c_str());
        return;
    }
    SurfacePortSender sender;
    if (!sender.connect(hello.service)) {
        std::fprintf(stderr, "sender %s failed\n", path.c_str());
        return;
    }

    std::vector<IOSurfaceRef> pool;
    std::deque<IOSurfaceRef> free;
    for (int i = 0; i < 4; ++i) {
        IOSurfaceRef surface = makeSurface(width, height);
        if (surface == nullptr) return;
        pool.push_back(surface);
        free.push_back(surface);
    }
    std::unordered_map<uint64_t, IOSurfaceRef> held;
    AckReader reader;
    uint64_t sequence = 0;
    const auto start = std::chrono::steady_clock::now();
    const std::chrono::duration<double> duration(seconds);
    const auto period = std::chrono::microseconds(1000000 / fps);
    auto next = start;
    const size_t row = size_t(width) * 4;
    while (std::chrono::steady_clock::now() - start < duration) {
        for (;;) {
            uint64_t token = 0;
            DmabufAckKind kind;
            bool invalid = false;
            if (!reader.read(fd.get(), token, kind, invalid)) {
                if (invalid) return;
                break;
            }
            const auto it = held.find(token);
            if (it != held.end()) {
                free.push_back(it->second);
                held.erase(it);
                ++stats.acks;
            }
        }
        if (free.empty()) {
            ++stats.dropped;
        } else {
            IOSurfaceRef surface = free.front();
            free.pop_front();
            if (IOSurfaceLock(surface, 0, nullptr) != kIOReturnSuccess) {
                free.push_front(surface);
                break;
            }
            uint8_t *destination = static_cast<uint8_t *>(IOSurfaceGetBaseAddress(surface));
            const size_t stride = IOSurfaceGetBytesPerRow(surface);
            for (int y = 0; y < height; ++y)
                std::memcpy(destination + y * stride, frame.data() + y * row, row);
            IOSurfaceUnlock(surface, 0, nullptr);

            const uint64_t token = ++sequence;
            const auto now = std::chrono::steady_clock::now().time_since_epoch();
            SurfaceInfo info{};
            info.magic = SURFACE_INFO_MAGIC;
            info.version = SURFACE_INFO_VERSION;
            info.handle_kind = static_cast<uint16_t>(SurfaceHandleKind::IOSurfacePort);
            info.width = static_cast<uint32_t>(width);
            info.height = static_cast<uint32_t>(height);
            info.stride = static_cast<uint32_t>(stride);
            info.fourcc = TEXINFO_PIX_FMT_BGRA;
            info.planes = 1;
            info.timestamp_ns = static_cast<uint64_t>(
                std::chrono::duration_cast<std::chrono::nanoseconds>(now).count());
            info.token = token;
            if (writeExact(fd.get(), &info, sizeof(info)) && sender.send(surface, token)) {
                held[token] = surface;
                ++stats.sent;
            } else {
                free.push_back(surface);
                break;
            }
        }
        next += period;
        std::this_thread::sleep_until(next);
    }
    // Drain the last ACKs so the source-side stats settle.
    const auto drain_until = std::chrono::steady_clock::now() + std::chrono::milliseconds(500);
    while (std::chrono::steady_clock::now() < drain_until && !held.empty()) {
        uint64_t token = 0;
        DmabufAckKind kind;
        bool invalid = false;
        if (!reader.read(fd.get(), token, kind, invalid)) {
            if (invalid) break;
            usleep(2000);
            continue;
        }
        const auto it = held.find(token);
        if (it != held.end()) {
            free.push_back(it->second);
            held.erase(it);
            ++stats.acks;
        }
    }
    for (IOSurfaceRef surface : pool) CFRelease(surface);
}

int main(int argc, char **argv) {
    if (argc < 6) {
        std::fprintf(stderr, "usage: %s <width> <height> <fps> <seconds> <socket>...\n", argv[0]);
        return 2;
    }
    const int width = std::atoi(argv[1]);
    const int height = std::atoi(argv[2]);
    const int fps = std::atoi(argv[3]);
    const double seconds = std::atof(argv[4]);
    std::vector<std::string> sockets;
    for (int i = 5; i < argc; ++i) sockets.emplace_back(argv[i]);

    std::vector<uint8_t> frame(size_t(width) * 4 * size_t(height));
    for (int y = 0; y < height; ++y) {
        for (int x = 0; x < width; ++x) {
            uint8_t *p = frame.data() + (size_t(y) * width + x) * 4;
            p[0] = static_cast<uint8_t>(x);
            p[1] = static_cast<uint8_t>(y);
            p[2] = 64;
            p[3] = 255;
        }
    }

    Stats stats;
    std::vector<std::thread> threads;
    for (const auto &socket : sockets)
        threads.emplace_back([&, socket] { run(socket, width, height, fps, seconds, frame, stats); });
    for (auto &thread : threads) thread.join();
    std::printf("SENT %llu DROPPED %llu ACKS %llu\n",
                static_cast<unsigned long long>(stats.sent.load()),
                static_cast<unsigned long long>(stats.dropped.load()),
                static_cast<unsigned long long>(stats.acks.load()));
    return 0;
}
