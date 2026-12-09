// macOS producer for the avplumber surface transport. A Node/Electron addon that connects to an
// iosurface_source, copies each BGRA frame into a pooled IOSurface and hands the surface over with
// an IOSurface Mach right. The surface is held until the source acknowledges its release.
//
//   const addon = require('./build/Release/iosurface_browser.node');
//   const publisher = addon.open(socketPath);
//   addon.push(publisher, bgraBuffer, width, height, timestampNs);
//   addon.poll(publisher);   // returns { sent, dropped, held }
//   addon.close(publisher);
//
// A standard Electron addon cannot reach Chromium's SharedImage/GpuMemoryBuffer, so the frame is
// copied once here (render -> readback -> IOSurface); the hand-off to avplumber is zero-copy. This
// is the same shape as dma-buf on Linux, where Chromium copies into its capture pool first.
#include <node_api.h>

#include <CoreFoundation/CoreFoundation.h>
#include <IOSurface/IOSurface.h>

#include <cstdint>
#include <cstring>
#include <deque>
#include <string>
#include <unordered_map>
#include <vector>

#include "ipc/MachPortChannel.hpp"
#include "ipc/SurfaceInfo.hpp"
#include "ipc/SurfaceSocket.hpp"

namespace {

constexpr unsigned kPoolSize = 4;

IOSurfaceRef createSurface(int width, int height) {
    CFMutableDictionaryRef properties = CFDictionaryCreateMutable(
        kCFAllocatorDefault, 0, &kCFTypeDictionaryKeyCallBacks, &kCFTypeDictionaryValueCallBacks);
    int bpe = 4;
    uint32_t fourcc = 'BGRA';
    CFNumberRef nw = CFNumberCreate(nullptr, kCFNumberIntType, &width);
    CFNumberRef nh = CFNumberCreate(nullptr, kCFNumberIntType, &height);
    CFNumberRef nb = CFNumberCreate(nullptr, kCFNumberIntType, &bpe);
    CFNumberRef nf = CFNumberCreate(nullptr, kCFNumberSInt32Type, &fourcc);
    CFDictionarySetValue(properties, kIOSurfaceWidth, nw);
    CFDictionarySetValue(properties, kIOSurfaceHeight, nh);
    CFDictionarySetValue(properties, kIOSurfaceBytesPerElement, nb);
    CFDictionarySetValue(properties, kIOSurfacePixelFormat, nf);
    IOSurfaceRef surface = IOSurfaceCreate(properties);
    CFRelease(nw);
    CFRelease(nh);
    CFRelease(nb);
    CFRelease(nf);
    CFRelease(properties);
    return surface;
}

class Publisher {
    avp::ipc::SurfaceFd fd_;
    avp::ipc::SurfacePortSender sender_;
    int width_ = 0;
    int height_ = 0;
    std::vector<IOSurfaceRef> pool_;
    std::deque<IOSurfaceRef> free_;
    std::unordered_map<uint64_t, IOSurfaceRef> held_;
    avp::ipc::AckReader ack_reader_;
    uint64_t sequence_ = 0;
    uint64_t sent_ = 0;
    uint64_t dropped_ = 0;

    void releasePool() {
        for (IOSurfaceRef surface : pool_) CFRelease(surface);
        pool_.clear();
        free_.clear();
        held_.clear();
    }
    bool ensurePool(int width, int height) {
        if (!pool_.empty()) {
            if (width_ == width && height_ == height) return true;
            releasePool();
        }
        width_ = width;
        height_ = height;
        for (unsigned i = 0; i < kPoolSize; ++i) {
            IOSurfaceRef surface = createSurface(width, height);
            if (surface == nullptr) {
                releasePool();
                return false;
            }
            pool_.push_back(surface);
            free_.push_back(surface);
        }
        return true;
    }

public:
    bool connect(const std::string &path) {
        fd_ = avp::ipc::connectTo(path);
        if (!fd_) return false;
        avp::ipc::SurfaceHello hello{};
        if (!avp::ipc::readExact(fd_.get(), &hello, sizeof(hello), 2000) ||
            !avp::ipc::isSurfaceHello(reinterpret_cast<const uint8_t *>(&hello), sizeof(hello)) ||
            !sender_.connect(hello.service)) {
            close();
            return false;
        }
        return true;
    }
    void poll() {
        if (!fd_) return;
        for (unsigned i = 0; i < kPoolSize; ++i) {
            uint64_t token = 0;
            DmabufAckKind kind;
            bool invalid = false;
            if (!ack_reader_.read(fd_.get(), token, kind, invalid)) {
                if (invalid) close();
                return;
            }
            if (kind != DmabufAckKind::Frame) continue;
            const auto it = held_.find(token);
            if (it == held_.end()) continue;
            free_.push_back(it->second);
            held_.erase(it);
        }
    }
    bool push(const uint8_t *bgra, size_t size, int width, int height, uint64_t timestamp_ns) {
        poll();
        if (!fd_ || width <= 0 || height <= 0) return false;
        if (size < size_t(width) * 4 * size_t(height)) return false;
        if (!ensurePool(width, height)) return false;
        if (free_.empty()) {
            ++dropped_;
            return false;   // pool full: drop, never overwrite an un-ACKed surface
        }
        IOSurfaceRef surface = free_.front();
        free_.pop_front();
        if (IOSurfaceLock(surface, 0, nullptr) != kIOReturnSuccess) {
            free_.push_front(surface);
            return false;
        }
        uint8_t *destination = static_cast<uint8_t *>(IOSurfaceGetBaseAddress(surface));
        const size_t destination_stride = IOSurfaceGetBytesPerRow(surface);
        const size_t row_bytes = size_t(width) * 4;
        for (int y = 0; y < height; ++y)
            std::memcpy(destination + y * destination_stride, bgra + y * row_bytes, row_bytes);
        IOSurfaceUnlock(surface, 0, nullptr);

        const uint64_t token = ++sequence_;
        avp::ipc::SurfaceInfo info{};
        info.magic = avp::ipc::SURFACE_INFO_MAGIC;
        info.version = avp::ipc::SURFACE_INFO_VERSION;
        info.handle_kind = static_cast<uint16_t>(avp::ipc::SurfaceHandleKind::IOSurfacePort);
        info.width = static_cast<uint32_t>(width);
        info.height = static_cast<uint32_t>(height);
        info.stride = static_cast<uint32_t>(destination_stride);
        info.fourcc = TEXINFO_PIX_FMT_BGRA;
        info.planes = 1;
        info.timestamp_ns = timestamp_ns;
        info.token = token;
        if (!avp::ipc::writeExact(fd_.get(), &info, sizeof(info)) || !sender_.send(surface, token)) {
            free_.push_front(surface);
            close();
            return false;
        }
        held_[token] = surface;
        ++sent_;
        return true;
    }
    void close() {
        releasePool();
        sender_.reset();
        fd_.reset();
        ack_reader_.clear();
    }
    uint64_t sent() const { return sent_; }
    uint64_t dropped() const { return dropped_; }
    size_t held() const { return held_.size(); }
};

struct Handle {
    Publisher publisher;
};

void finalize(napi_env, void *data, void *) { delete static_cast<Handle *>(data); }

napi_value open(napi_env env, napi_callback_info info) {
    size_t argc = 1;
    napi_value argv[1];
    napi_get_cb_info(env, info, &argc, argv, nullptr, nullptr);
    char path[1024];
    size_t length = 0;
    if (argc < 1 || napi_get_value_string_utf8(env, argv[0], path, sizeof(path), &length) != napi_ok) {
        napi_throw_type_error(env, nullptr, "open(socketPath)");
        return nullptr;
    }
    auto *handle = new Handle();
    if (!handle->publisher.connect(path)) {
        delete handle;
        napi_throw_error(env, nullptr, "could not connect to the iosurface_source");
        return nullptr;
    }
    napi_value external;
    napi_create_external(env, handle, finalize, nullptr, &external);
    return external;
}

napi_value push(napi_env env, napi_callback_info info) {
    size_t argc = 5;
    napi_value argv[5];
    napi_get_cb_info(env, info, &argc, argv, nullptr, nullptr);
    void *data = nullptr;
    void *buffer = nullptr;
    size_t size = 0;
    int32_t width = 0;
    int32_t height = 0;
    double timestamp = 0;
    if (argc < 5 || napi_get_value_external(env, argv[0], &data) != napi_ok ||
        napi_get_buffer_info(env, argv[1], &buffer, &size) != napi_ok ||
        napi_get_value_int32(env, argv[2], &width) != napi_ok ||
        napi_get_value_int32(env, argv[3], &height) != napi_ok ||
        napi_get_value_double(env, argv[4], &timestamp) != napi_ok) {
        napi_throw_type_error(env, nullptr, "push(publisher, buffer, width, height, timestampNs)");
        return nullptr;
    }
    auto *handle = static_cast<Handle *>(data);
    const bool ok = handle->publisher.push(static_cast<const uint8_t *>(buffer), size, width, height,
                                           static_cast<uint64_t>(timestamp));
    napi_value result;
    napi_get_boolean(env, ok, &result);
    return result;
}

napi_value poll(napi_env env, napi_callback_info info) {
    size_t argc = 1;
    napi_value argv[1];
    napi_get_cb_info(env, info, &argc, argv, nullptr, nullptr);
    void *data = nullptr;
    if (argc < 1 || napi_get_value_external(env, argv[0], &data) != napi_ok) {
        napi_throw_type_error(env, nullptr, "poll(publisher)");
        return nullptr;
    }
    auto *handle = static_cast<Handle *>(data);
    handle->publisher.poll();
    napi_value result, sent, dropped, held;
    napi_create_object(env, &result);
    napi_create_double(env, static_cast<double>(handle->publisher.sent()), &sent);
    napi_create_double(env, static_cast<double>(handle->publisher.dropped()), &dropped);
    napi_create_double(env, static_cast<double>(handle->publisher.held()), &held);
    napi_set_named_property(env, result, "sent", sent);
    napi_set_named_property(env, result, "dropped", dropped);
    napi_set_named_property(env, result, "held", held);
    return result;
}

napi_value close(napi_env env, napi_callback_info info) {
    size_t argc = 1;
    napi_value argv[1];
    napi_get_cb_info(env, info, &argc, argv, nullptr, nullptr);
    void *data = nullptr;
    if (argc >= 1 && napi_get_value_external(env, argv[0], &data) == napi_ok)
        static_cast<Handle *>(data)->publisher.close();
    napi_value undefined;
    napi_get_undefined(env, &undefined);
    return undefined;
}

}  // namespace

NAPI_MODULE_INIT() {
    napi_property_descriptor properties[] = {
        {"open", nullptr, open, nullptr, nullptr, nullptr, napi_default, nullptr},
        {"push", nullptr, push, nullptr, nullptr, nullptr, napi_default, nullptr},
        {"poll", nullptr, poll, nullptr, nullptr, nullptr, napi_default, nullptr},
        {"close", nullptr, close, nullptr, nullptr, nullptr, napi_default, nullptr},
    };
    napi_define_properties(env, exports, 4, properties);
    return exports;
}
