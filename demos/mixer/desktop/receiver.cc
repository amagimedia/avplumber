// Node's stream API cannot receive SCM_RIGHTS, and Electron's sharedTexture needs a native handle
// in the main process. Linux passes a DMA-BUF fd; macOS looks the Mach right our iosurface_sink
// sends up to an IOSurfaceRef and hands its pointer to sharedTexture.importSharedTexture.
#include <node_api.h>
#include <cerrno>
#include <poll.h>
#include <vector>

#ifdef __APPLE__
#include <CoreFoundation/CoreFoundation.h>
#include <IOSurface/IOSurface.h>

#include <cstring>
#include <memory>
#include <string>
#include <unordered_map>

#include "ipc/MachPortChannel.hpp"
#include "ipc/SurfaceInfo.hpp"
#include "ipc/SurfaceSocket.hpp"
#else
#include <sys/un.h>
#include "../../../src/nodes/hwaccel/TexInfoMessage.hpp"
#endif

namespace {
napi_value number(napi_env env, int value) {
    napi_value result;
    napi_create_int32(env, value, &result);
    return result;
}

#ifdef __APPLE__
// One connection: the socket, the Mach receive port advertised in SurfaceHello, and the bytes of
// a SurfaceInfo that has arrived but whose Mach right has not yet.
struct MacFeed {
    avp::ipc::SurfaceFd socket;
    std::unique_ptr<avp::ipc::SurfacePortReceiver> receiver;
    std::vector<uint8_t> buffer;
};
std::unordered_map<int, std::unique_ptr<MacFeed>> feeds;

napi_value connectFeed(napi_env env, napi_callback_info call) {
    napi_value arg;
    size_t count = 1, length = 0;
    napi_get_cb_info(env, call, &count, &arg, nullptr, nullptr);
    char path[1024];
    if (!count || napi_get_value_string_utf8(env, arg, path, sizeof(path), &length) != napi_ok ||
        length == 0)
        return number(env, -1);
    avp::ipc::SurfaceFd socket = avp::ipc::connectTo(path);
    if (!socket) return number(env, -1);
    auto receiver = std::make_unique<avp::ipc::SurfacePortReceiver>(
        avp::ipc::surfaceServiceName("electron"));
    const auto hello = avp::ipc::makeSurfaceHello(receiver->name());
    if (!avp::ipc::writeExact(socket.get(), &hello, sizeof(hello))) return number(env, -1);
    const int fd = socket.get();
    auto feed = std::make_unique<MacFeed>();
    feed->socket = std::move(socket);
    feed->receiver = std::move(receiver);
    feeds[fd] = std::move(feed);
    return number(env, fd);
}

// Returns an 8-byte Buffer holding the IOSurfaceRef pointer, -1 when nothing is ready, or -2 on
// error. On success the SurfaceInfo is copied into the caller's header buffer.
napi_value receive(napi_env env, napi_callback_info call) {
    napi_value args[2];
    size_t count = 2, size = 0;
    void *header = nullptr;
    int32_t sock;
    napi_get_cb_info(env, call, &count, args, nullptr, nullptr);
    if (count != 2 || napi_get_value_int32(env, args[0], &sock) != napi_ok ||
        napi_get_buffer_info(env, args[1], &header, &size) != napi_ok ||
        size != sizeof(avp::ipc::SurfaceInfo))
        return number(env, -2);
    const auto it = feeds.find(sock);
    if (it == feeds.end()) return number(env, -2);
    MacFeed &feed = *it->second;

    uint8_t chunk[4096];
    while (true) {
        const ssize_t n = recv(sock, chunk, sizeof(chunk), MSG_DONTWAIT);
        if (n > 0) {
            feed.buffer.insert(feed.buffer.end(), chunk, chunk + n);
            continue;
        }
        if (n == 0) return number(env, -2);
        if (errno == EAGAIN || errno == EWOULDBLOCK) break;
        if (errno == EINTR) continue;
        return number(env, -2);
    }
    if (feed.buffer.size() < sizeof(avp::ipc::SurfaceInfo)) return number(env, -1);
    avp::ipc::SurfaceInfo info{};
    std::memcpy(&info, feed.buffer.data(), sizeof(info));
    if (!avp::ipc::isSurfaceInfo(feed.buffer.data(), feed.buffer.size())) return number(env, -2);

    uint64_t token = 0;
    IOSurfaceRef surface = feed.receiver->receive(token, 1);
    if (surface == nullptr) return number(env, -1);   // the Mach right has not arrived yet
    feed.buffer.erase(feed.buffer.begin(), feed.buffer.begin() + sizeof(info));
    if (token != info.token) {
        CFRelease(surface);
        return number(env, -2);
    }
    std::memcpy(header, &info, sizeof(info));
    const uintptr_t pointer = reinterpret_cast<uintptr_t>(surface);
    napi_value result;
    napi_create_buffer_copy(env, sizeof(pointer), &pointer, nullptr, &result);
    return result;
}

// Electron's importSharedTexture retains the IOSurface, so the receiver's reference can go at once.
napi_value releaseSurface(napi_env env, napi_callback_info call) {
    napi_value arg;
    size_t count = 1, size = 0;
    void *data = nullptr;
    napi_get_cb_info(env, call, &count, &arg, nullptr, nullptr);
    if (count >= 1 && napi_get_buffer_info(env, arg, &data, &size) == napi_ok &&
        size == sizeof(uintptr_t)) {
        uintptr_t pointer = 0;
        std::memcpy(&pointer, data, sizeof(pointer));
        if (pointer) CFRelease(reinterpret_cast<IOSurfaceRef>(pointer));
    }
    napi_value undefined;
    napi_get_undefined(env, &undefined);
    return undefined;
}

napi_value closeFeed(napi_env env, napi_callback_info call) {
    napi_value arg;
    size_t count = 1;
    int32_t sock = -1;
    napi_get_cb_info(env, call, &count, &arg, nullptr, nullptr);
    if (count >= 1) napi_get_value_int32(env, arg, &sock);
    feeds.erase(sock);   // closes the socket and destroys the receive port
    napi_value undefined;
    napi_get_undefined(env, &undefined);
    return undefined;
}
#else
napi_value connectFeed(napi_env env, napi_callback_info call) {
    napi_value arg;
    size_t count = 1, length = 0;
    napi_get_cb_info(env, call, &count, &arg, nullptr, nullptr);
    sockaddr_un address{};
    address.sun_family = AF_UNIX;
    if (!count || napi_get_value_string_utf8(env, arg, nullptr, 0, &length) != napi_ok ||
        length == 0 || length >= sizeof(address.sun_path)) return number(env, -1);
    napi_get_value_string_utf8(env, arg, address.sun_path, sizeof(address.sun_path), &length);
    int fd = socket(AF_UNIX, SOCK_SEQPACKET | SOCK_NONBLOCK | SOCK_CLOEXEC, 0);
    if (fd >= 0 && connect(fd, reinterpret_cast<const sockaddr*>(&address), sizeof(address)) < 0) {
        close(fd);
        fd = -1;
    }
    return number(env, fd);
}

napi_value receive(napi_env env, napi_callback_info call) {
    napi_value args[2];
    size_t count = 2, size = 0;
    void *header = nullptr;
    int32_t sock;
    napi_get_cb_info(env, call, &count, args, nullptr, nullptr);
    if (count != 2 || napi_get_value_int32(env, args[0], &sock) != napi_ok ||
        napi_get_buffer_info(env, args[1], &header, &size) != napi_ok || size != sizeof(TexInfo))
        return number(env, -2);
    TexInfoMessage message;
    errno = 0;
    const auto result = recvTexInfoMessage(sock, message);
    if (result == TexInfoRecvStatus::Closed && (errno == EAGAIN || errno == EWOULDBLOCK || errno == EINTR))
        return number(env, -1);
    if (result != TexInfoRecvStatus::Ok) return number(env, -2);
    std::memcpy(header, &message.info, size);
    return number(env, message.plane_fd);
}
#endif

// Resolves once any socket is readable or closed, or after the timeout. The poll runs on a libuv
// pool thread, so the main process sees a frame as soon as it is sent instead of at its next timer.
struct Wait {
    napi_async_work work = nullptr;
    napi_deferred deferred = nullptr;
    std::vector<pollfd> fds;
    int timeout = 0;
};

napi_value wait(napi_env env, napi_callback_info call) {
    napi_value args[2], promise;
    size_t count = 2;
    uint32_t length = 0;
    auto *job = new Wait;
    napi_get_cb_info(env, call, &count, args, nullptr, nullptr);
    bool valid = count == 2 && napi_get_array_length(env, args[0], &length) == napi_ok &&
                 napi_get_value_int32(env, args[1], &job->timeout) == napi_ok;
    for (uint32_t i = 0; valid && i < length; ++i) {
        napi_value item;
        int32_t fd;
        valid = napi_get_element(env, args[0], i, &item) == napi_ok &&
                napi_get_value_int32(env, item, &fd) == napi_ok && fd >= 0;
        if (valid) job->fds.push_back({fd, POLLIN, 0});
    }
    if (!valid) {
        delete job;
        napi_throw_type_error(env, nullptr, "wait(fds, timeoutMs)");
        return nullptr;
    }
    napi_value name;
    napi_create_string_utf8(env, "monitorWait", NAPI_AUTO_LENGTH, &name);
    napi_create_promise(env, &job->deferred, &promise);
    napi_create_async_work(env, nullptr, name,
        [](napi_env, void *data) {
            auto *job = static_cast<Wait*>(data);
            poll(job->fds.data(), job->fds.size(), job->timeout);
        },
        [](napi_env env, napi_status, void *data) {
            auto *job = static_cast<Wait*>(data);
            napi_value undefined;
            napi_get_undefined(env, &undefined);
            napi_resolve_deferred(env, job->deferred, undefined);
            napi_delete_async_work(env, job->work);
            delete job;
        }, job, &job->work);
    napi_queue_async_work(env, job->work);
    return promise;
}
}

NAPI_MODULE_INIT() {
#ifdef __APPLE__
    napi_property_descriptor props[] = {
        {"connectFeed", nullptr, connectFeed, nullptr, nullptr, nullptr, napi_default, nullptr},
        {"receive", nullptr, receive, nullptr, nullptr, nullptr, napi_default, nullptr},
        {"wait", nullptr, wait, nullptr, nullptr, nullptr, napi_default, nullptr},
        {"releaseSurface", nullptr, releaseSurface, nullptr, nullptr, nullptr, napi_default, nullptr},
        {"closeFeed", nullptr, closeFeed, nullptr, nullptr, nullptr, napi_default, nullptr},
    };
    napi_define_properties(env, exports, 5, props);
#else
    napi_property_descriptor props[] = {
        {"connectFeed", nullptr, connectFeed, nullptr, nullptr, nullptr, napi_default, nullptr},
        {"receive", nullptr, receive, nullptr, nullptr, nullptr, napi_default, nullptr},
        {"wait", nullptr, wait, nullptr, nullptr, nullptr, napi_default, nullptr},
    };
    napi_define_properties(env, exports, 3, props);
#endif
    return exports;
}
