// macOS: an IOSurface send right reaches a receive port registered with the bootstrap server, and
// the receiver can look it up again. Loopback in one process, so no second binary is needed.
#include "ipc/MachPortChannel.hpp"

#include <CoreFoundation/CoreFoundation.h>

#include <cassert>
#include <cstring>

using namespace avp::ipc;

static void setNumber(CFMutableDictionaryRef dict, CFStringRef key, int value) {
    CFNumberRef number = CFNumberCreate(kCFAllocatorDefault, kCFNumberIntType, &value);
    CFDictionarySetValue(dict, key, number);
    CFRelease(number);
}

static IOSurfaceRef makeSurface(int width, int height) {
    CFMutableDictionaryRef properties = CFDictionaryCreateMutable(
        kCFAllocatorDefault, 0, &kCFTypeDictionaryKeyCallBacks, &kCFTypeDictionaryValueCallBacks);
    setNumber(properties, kIOSurfaceWidth, width);
    setNumber(properties, kIOSurfaceHeight, height);
    setNumber(properties, kIOSurfaceBytesPerElement, 4);
    CFDictionarySetValue(properties, kIOSurfacePixelFormat, CFSTR("BGRA"));
    IOSurfaceRef surface = IOSurfaceCreate(properties);
    CFRelease(properties);
    return surface;
}

int main() {
    const std::string name = surfaceServiceName("test");
    SurfacePortReceiver receiver(name);

    SurfacePortSender sender;
    assert(sender.connect(name));
    assert(sender.connected());

    IOSurfaceRef surface = makeSurface(64, 48);
    assert(surface != nullptr);
    assert(sender.send(surface, 42));

    uint64_t token = 0;
    IOSurfaceRef received = receiver.receive(token, 1000);
    assert(received != nullptr);
    assert(token == 42);
    assert(IOSurfaceGetWidth(received) == 64 && IOSurfaceGetHeight(received) == 48);
    assert(IOSurfaceLock(received, kIOSurfaceLockReadOnly, nullptr) == kIOReturnSuccess);
    assert(IOSurfaceGetBaseAddress(received) != nullptr);
    IOSurfaceUnlock(received, kIOSurfaceLockReadOnly, nullptr);
    CFRelease(received);

    // Nothing queued: a short timeout returns without a surface.
    assert(receiver.receive(token, 10) == nullptr);

    // A second frame reuses the same channel.
    assert(sender.send(surface, 43));
    received = receiver.receive(token, 1000);
    assert(received != nullptr && token == 43);
    CFRelease(received);

    CFRelease(surface);

    const SurfaceHello hello = makeSurfaceHello(name);
    assert(isSurfaceHello(reinterpret_cast<const uint8_t *>(&hello), sizeof(hello)));
    assert(!isSurfaceHello(reinterpret_cast<const uint8_t *>(&hello), sizeof(hello) - 1));
}
