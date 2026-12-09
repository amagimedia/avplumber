#pragma once
// IOSurface hand-off over a Mach port (macOS only). The consumer (a viewer or the source node)
// allocates a receive port and registers it with the bootstrap server; the producer looks that
// name up and sends one IOSurface send right per frame in a Mach message. The frame token travels
// with the port so the consumer can name it in the 16-byte release acknowledgement.
//
// The socket still carries the SurfaceInfo header, the SurfaceHello handshake and the ACKs; only
// the handle itself goes over Mach. This is the path that works for Chromium's surfaces, which are
// not created with kIOSurfaceIsGlobal and therefore cannot be found by IOSurfaceLookup(id).
//
// bootstrap_register/bootstrap_look_up are deprecated but need no launchd plist and work for
// non-sandboxed same-user processes. If that changes, this helper can move to an XPC Mach service
// (a launchd MachServices entry) without touching the nodes.
#ifdef __APPLE__

#include <IOSurface/IOSurface.h>
#include <mach/mach.h>
#include <servers/bootstrap.h>
#include <unistd.h>

#include <atomic>
#include <cstddef>
#include <cstdint>
#include <cstring>
#include <stdexcept>
#include <string>

namespace avp::ipc {

constexpr uint32_t SURFACE_HELLO_MAGIC =
    static_cast<uint32_t>('A') |
    (static_cast<uint32_t>('V') << 8) |
    (static_cast<uint32_t>('P') << 16) |
    (static_cast<uint32_t>('H') << 24);
constexpr uint16_t SURFACE_HELLO_VERSION = 1;

// The first datagram a consumer sends on the socket: where its receive port is registered.
struct SurfaceHello {
    uint32_t magic;
    uint16_t version;
    uint16_t reserved;
    char service[64];
};

static_assert(sizeof(SurfaceHello) == 72, "SurfaceHello is a fixed wire header");

inline SurfaceHello makeSurfaceHello(const std::string &service) {
    SurfaceHello hello{};
    hello.magic = SURFACE_HELLO_MAGIC;
    hello.version = SURFACE_HELLO_VERSION;
    std::strncpy(hello.service, service.c_str(), sizeof(hello.service) - 1);
    return hello;
}

inline bool isSurfaceHello(const uint8_t *data, size_t size) {
    return size == sizeof(SurfaceHello) &&
           (static_cast<uint32_t>(data[0]) | (static_cast<uint32_t>(data[1]) << 8) |
            (static_cast<uint32_t>(data[2]) << 16) | (static_cast<uint32_t>(data[3]) << 24)) ==
               SURFACE_HELLO_MAGIC;
}

// One IOSurface send right plus its token. Packed to 4 so the inline token starts exactly where
// the kernel places inline data, right after the port descriptor.
#pragma pack(push, 4)
struct SurfacePortMessage {
    mach_msg_header_t header;
    mach_msg_body_t body;
    mach_msg_port_descriptor_t port;
    uint64_t token;
};
#pragma pack(pop)

static_assert(sizeof(SurfacePortMessage) == 48, "SurfacePortMessage layout");
static_assert(offsetof(SurfacePortMessage, token) == 40, "token follows the port descriptor");

// A bootstrap name unique to this process; the consumer tells the producer through SurfaceHello.
inline std::string surfaceServiceName(const std::string &suffix = {}) {
    static std::atomic<uint32_t> counter{0};
    std::string name = "com.avplumber.surface." + std::to_string(getpid()) + "." +
                       std::to_string(counter.fetch_add(1));
    for (const char ch : suffix) {
        if (name.size() >= 100) break;
        name += (ch == '.' || ch == '-' || ch == '_' || (ch >= 'a' && ch <= 'z') ||
                 (ch >= 'A' && ch <= 'Z') || (ch >= '0' && ch <= '9'))
                    ? ch
                    : '_';
    }
    return name;
}

class SurfacePortReceiver {
    mach_port_t port_ = MACH_PORT_NULL;
    std::string name_;

    void release() {
        if (port_ == MACH_PORT_NULL) return;
        // Drop the MAKE_SEND right inserted for the bootstrap server, then destroy the receive
        // right (which also removes the registered name).
        mach_port_mod_refs(mach_task_self(), port_, MACH_PORT_RIGHT_SEND, -1);
        mach_port_mod_refs(mach_task_self(), port_, MACH_PORT_RIGHT_RECEIVE, -1);
        port_ = MACH_PORT_NULL;
    }

public:
    explicit SurfacePortReceiver(std::string name) : name_(std::move(name)) {
        name_t service{};
        std::strncpy(service, name_.c_str(), sizeof(service) - 1);
        kern_return_t kr = mach_port_allocate(mach_task_self(), MACH_PORT_RIGHT_RECEIVE, &port_);
        if (kr != KERN_SUCCESS) throw std::runtime_error("MachPortChannel: receive port allocation failed");
        kr = mach_port_insert_right(mach_task_self(), port_, port_, MACH_MSG_TYPE_MAKE_SEND);
        if (kr != KERN_SUCCESS) {
            release();
            throw std::runtime_error("MachPortChannel: send right insertion failed");
        }
#pragma clang diagnostic push
#pragma clang diagnostic ignored "-Wdeprecated-declarations"
        kr = bootstrap_register(bootstrap_port, service, port_);
#pragma clang diagnostic pop
        if (kr != KERN_SUCCESS) {
            release();
            throw std::runtime_error("MachPortChannel: bootstrap_register failed for " + name_);
        }
    }
    ~SurfacePortReceiver() { release(); }
    SurfacePortReceiver(const SurfacePortReceiver &) = delete;
    SurfacePortReceiver &operator=(const SurfacePortReceiver &) = delete;

    const std::string &name() const { return name_; }

    // Returns a retained IOSurfaceRef, or nullptr on timeout/error. `token` is the frame number.
    IOSurfaceRef receive(uint64_t &token, int timeout_ms) {
        // The kernel writes a message trailer after the body; the receive buffer must hold both.
        struct {
            SurfacePortMessage message;
            mach_msg_trailer_t trailer;
        } buffer{};
        const kern_return_t kr =
            mach_msg(&buffer.message.header, MACH_RCV_MSG | MACH_RCV_TIMEOUT, 0, sizeof(buffer),
                     port_, timeout_ms, MACH_PORT_NULL);
        if (kr != KERN_SUCCESS) return nullptr;
        token = buffer.message.token;
        IOSurfaceRef surface = IOSurfaceLookupFromMachPort(buffer.message.port.name);
        mach_port_deallocate(mach_task_self(), buffer.message.port.name);
        return surface;
    }
};

class SurfacePortSender {
    mach_port_t peer_ = MACH_PORT_NULL;

public:
    SurfacePortSender() = default;
    ~SurfacePortSender() { reset(); }
    SurfacePortSender(const SurfacePortSender &) = delete;
    SurfacePortSender &operator=(const SurfacePortSender &) = delete;

    void reset() {
        if (peer_ != MACH_PORT_NULL) mach_port_deallocate(mach_task_self(), peer_);
        peer_ = MACH_PORT_NULL;
    }

    bool connect(const std::string &name) {
        name_t service{};
        std::strncpy(service, name.c_str(), sizeof(service) - 1);
        mach_port_t peer = MACH_PORT_NULL;
#pragma clang diagnostic push
#pragma clang diagnostic ignored "-Wdeprecated-declarations"
        const kern_return_t kr = bootstrap_look_up(bootstrap_port, service, &peer);
#pragma clang diagnostic pop
        if (kr != KERN_SUCCESS || peer == MACH_PORT_NULL) return false;
        if (peer_ != MACH_PORT_NULL) mach_port_deallocate(mach_task_self(), peer_);
        peer_ = peer;
        return true;
    }
    bool connected() const { return peer_ != MACH_PORT_NULL; }

    bool send(IOSurfaceRef surface, uint64_t token) {
        if (peer_ == MACH_PORT_NULL || surface == nullptr) return false;
        const mach_port_t port = IOSurfaceCreateMachPort(surface);
        if (port == MACH_PORT_NULL) return false;
        SurfacePortMessage message{};
        message.header.msgh_bits =
            MACH_MSGH_BITS(MACH_MSG_TYPE_COPY_SEND, 0) | MACH_MSGH_BITS_COMPLEX;
        message.header.msgh_size = sizeof(message);
        message.header.msgh_remote_port = peer_;
        message.header.msgh_local_port = MACH_PORT_NULL;
        message.header.msgh_id = 0;
        message.body.msgh_descriptor_count = 1;
        message.port.name = port;
        message.port.disposition = MACH_MSG_TYPE_COPY_SEND;
        message.port.type = MACH_MSG_PORT_DESCRIPTOR;
        message.token = token;
        const kern_return_t kr =
            mach_msg(&message.header, MACH_SEND_MSG, sizeof(message), 0, MACH_PORT_NULL,
                     MACH_MSG_TIMEOUT_NONE, MACH_PORT_NULL);
        mach_port_deallocate(mach_task_self(), port);
        return kr == KERN_SUCCESS;
    }
};

}  // namespace avp::ipc

#endif  // __APPLE__
