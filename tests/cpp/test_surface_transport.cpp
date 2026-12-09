// macOS: the whole transport in one process — a stream socket carries SurfaceHello + SurfaceInfo,
// a Mach message carries the IOSurface right, and the 16-byte ACK comes back.
#include "ipc/MachPortChannel.hpp"
#include "ipc/SurfaceInfo.hpp"
#include "ipc/SurfaceSocket.hpp"

#include <CoreFoundation/CoreFoundation.h>

#include <atomic>
#include <cassert>
#include <thread>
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

int main() {
    const std::string path = "/tmp/avp-surface-transport-" + std::to_string(getpid()) + ".sock";
    SurfaceListener listener(path, 0600);

    std::atomic<bool> client_ok{false};
    std::thread client([&] {
        SurfaceFd fd;
        for (int i = 0; i < 200 && !fd; ++i) {
            fd = connectTo(path);
            if (!fd) usleep(5000);
        }
        assert(fd);
        SurfacePortReceiver receiver(surfaceServiceName("transport"));
        const auto hello = makeSurfaceHello(receiver.name());
        assert(writeExact(fd.get(), &hello, sizeof(hello)));

        SurfaceInfo info{};
        assert(readExact(fd.get(), &info, sizeof(info), 2000));
        assert(isSurfaceInfo(reinterpret_cast<const uint8_t *>(&info), sizeof(info)));
        uint64_t token = 0;
        IOSurfaceRef surface = receiver.receive(token, 2000);
        assert(surface != nullptr && token == info.token);
        assert(IOSurfaceGetWidth(surface) == int(info.width));
        assert(IOSurfaceGetHeight(surface) == int(info.height));
        CFRelease(surface);
        assert(writeAck(fd.get(), info.token));
        client_ok = true;
    });

    SurfaceFd peer;
    for (int i = 0; i < 200 && !peer; ++i) {
        peer = listener.acceptPeer();
        if (!peer) usleep(5000);
    }
    assert(peer);
    SurfaceHello hello{};
    assert(readExact(peer.get(), &hello, sizeof(hello), 2000));
    assert(isSurfaceHello(reinterpret_cast<const uint8_t *>(&hello), sizeof(hello)));

    SurfacePortSender sender;
    assert(sender.connect(hello.service));
    IOSurfaceRef surface = makeSurface(32, 24);
    assert(surface != nullptr);

    SurfaceInfo info{};
    info.magic = SURFACE_INFO_MAGIC;
    info.version = SURFACE_INFO_VERSION;
    info.handle_kind = static_cast<uint16_t>(SurfaceHandleKind::IOSurfacePort);
    info.width = 32;
    info.height = 24;
    info.stride = 32 * 4;
    info.fourcc = TEXINFO_PIX_FMT_BGRA;
    info.planes = 1;
    info.token = 5;
    assert(writeExact(peer.get(), &info, sizeof(info)));
    assert(sender.send(surface, info.token));

    uint64_t token = 0;
    DmabufAckKind kind;
    AckRead result = AckRead::None;
    for (int i = 0; i < 200 && result == AckRead::None; ++i) {
        result = readAck(peer.get(), token, kind);
        if (result == AckRead::None) usleep(5000);
    }
    assert(result == AckRead::Ok && token == 5 && kind == DmabufAckKind::Frame);

    client.join();
    assert(client_ok.load());
    CFRelease(surface);
}
