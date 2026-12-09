// A stand-in for the Electron addon, used by tests/test_iosurface_source.py: connect to an
// iosurface_source, read its SurfaceHello, publish N BGRA frames and wait for each ACK.
#include "ipc/MachPortChannel.hpp"
#include "ipc/SurfaceInfo.hpp"
#include "ipc/SurfaceSocket.hpp"

#include <CoreFoundation/CoreFoundation.h>

#include <chrono>
#include <cstdio>
#include <cstdlib>
#include <unistd.h>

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

int main(int argc, char **argv) {
    if (argc < 5) {
        std::fprintf(stderr, "usage: %s <socket> <frames> <width> <height>\n", argv[0]);
        return 2;
    }
    const std::string path = argv[1];
    const int frames = std::atoi(argv[2]);
    const int width = std::atoi(argv[3]);
    const int height = std::atoi(argv[4]);

    SurfaceFd fd;
    for (int i = 0; i < 400 && !fd; ++i) {
        fd = connectTo(path);
        if (!fd) usleep(5000);
    }
    if (!fd) {
        std::fprintf(stderr, "connect failed\n");
        return 1;
    }
    SurfaceHello hello{};
    if (!readExact(fd.get(), &hello, sizeof(hello), 5000) ||
        !isSurfaceHello(reinterpret_cast<const uint8_t *>(&hello), sizeof(hello))) {
        std::fprintf(stderr, "bad SurfaceHello\n");
        return 1;
    }
    SurfacePortSender sender;
    if (!sender.connect(hello.service)) {
        std::fprintf(stderr, "bootstrap_look_up failed\n");
        return 1;
    }
    IOSurfaceRef surface = makeSurface(width, height);
    if (surface == nullptr) {
        std::fprintf(stderr, "IOSurfaceCreate failed\n");
        return 1;
    }
    if (IOSurfaceLock(surface, 0, nullptr) != kIOReturnSuccess) {
        std::fprintf(stderr, "IOSurfaceLock failed\n");
        return 1;
    }
    uint8_t *base = static_cast<uint8_t *>(IOSurfaceGetBaseAddress(surface));
    const size_t stride = IOSurfaceGetBytesPerRow(surface);
    for (int y = 0; y < height; ++y) {
        for (int x = 0; x < width; ++x) {
            uint8_t *p = base + y * stride + x * 4;
            p[0] = static_cast<uint8_t>(x);
            p[1] = static_cast<uint8_t>(y);
            p[2] = 64;
            p[3] = 255;
        }
    }
    IOSurfaceUnlock(surface, 0, nullptr);

    for (int i = 0; i < frames; ++i) {
        const auto now = std::chrono::steady_clock::now().time_since_epoch();
        SurfaceInfo info{};
        info.magic = SURFACE_INFO_MAGIC;
        info.version = SURFACE_INFO_VERSION;
        info.handle_kind = static_cast<uint16_t>(SurfaceHandleKind::IOSurfacePort);
        info.width = width;
        info.height = height;
        info.stride = static_cast<uint32_t>(stride);
        info.fourcc = TEXINFO_PIX_FMT_BGRA;
        info.planes = 1;
        info.timestamp_ns = static_cast<uint64_t>(
            std::chrono::duration_cast<std::chrono::nanoseconds>(now).count());
        info.token = static_cast<uint64_t>(i + 1);
        if (!writeExact(fd.get(), &info, sizeof(info)) || !sender.send(surface, info.token)) {
            std::fprintf(stderr, "send %d failed\n", i);
            return 1;
        }
        uint64_t token = 0;
        DmabufAckKind kind;
        AckRead result = AckRead::None;
        for (int t = 0; t < 1000 && result == AckRead::None; ++t) {
            result = readAck(fd.get(), token, kind);
            if (result == AckRead::None) usleep(2000);
        }
        if (result != AckRead::Ok || token != info.token || kind != DmabufAckKind::Frame) {
            std::fprintf(stderr, "ack %d failed (read=%d token=%llu)\n", i, static_cast<int>(result),
                         static_cast<unsigned long long>(token));
            return 1;
        }
    }
    CFRelease(surface);
    std::printf("PRODUCED %d\n", frames);
    return 0;
}
