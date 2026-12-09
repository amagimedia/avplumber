// A headless stand-in for the viewer, used by tests/test_iosurface_sink.py: connect to an
// iosurface_sink, receive N frames over the socket + Mach port, and acknowledge each one.
#include "ipc/MachPortChannel.hpp"
#include "ipc/SurfaceInfo.hpp"
#include "ipc/SurfaceSocket.hpp"

#include <CoreFoundation/CoreFoundation.h>

#include <cstdio>
#include <cstdlib>
#include <unistd.h>

using namespace avp::ipc;

int main(int argc, char **argv) {
    if (argc < 3) {
        std::fprintf(stderr, "usage: %s <socket> <frames>\n", argv[0]);
        return 2;
    }
    const std::string path = argv[1];
    const int frames = std::atoi(argv[2]);

    SurfaceFd fd;
    for (int i = 0; i < 400 && !fd; ++i) {
        fd = connectTo(path);
        if (!fd) usleep(5000);
    }
    if (!fd) {
        std::fprintf(stderr, "connect failed\n");
        return 1;
    }
    SurfacePortReceiver receiver(surfaceServiceName("consumer"));
    const auto hello = makeSurfaceHello(receiver.name());
    if (!writeExact(fd.get(), &hello, sizeof(hello))) {
        std::fprintf(stderr, "hello failed\n");
        return 1;
    }
    for (int i = 0; i < frames; ++i) {
        SurfaceInfo info{};
        if (!readExact(fd.get(), &info, sizeof(info), 5000) ||
            !isSurfaceInfo(reinterpret_cast<const uint8_t *>(&info), sizeof(info))) {
            std::fprintf(stderr, "no SurfaceInfo at frame %d\n", i);
            return 1;
        }
        uint64_t token = 0;
        IOSurfaceRef surface = receiver.receive(token, 5000);
        if (surface == nullptr) {
            std::fprintf(stderr, "no IOSurface at frame %d\n", i);
            return 1;
        }
        if (token != info.token) {
            std::fprintf(stderr, "token mismatch at frame %d\n", i);
            CFRelease(surface);
            return 1;
        }
        if (IOSurfaceGetWidth(surface) != info.width || IOSurfaceGetHeight(surface) != info.height) {
            std::fprintf(stderr, "size mismatch at frame %d\n", i);
            CFRelease(surface);
            return 1;
        }
        CFRelease(surface);
        if (!writeAck(fd.get(), info.token)) {
            std::fprintf(stderr, "ack failed at frame %d\n", i);
            return 1;
        }
    }
    std::printf("CONSUMED %d\n", frames);
    return 0;
}
