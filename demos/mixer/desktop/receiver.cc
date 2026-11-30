// Node's stream API cannot receive SCM_RIGHTS. Keep the small Linux-specific
// part here and use the same descriptor validation as the AVP input node.
#include <node_api.h>
#include <cerrno>
#include <poll.h>
#include <sys/un.h>
#include <vector>
#include "../../../src/nodes/hwaccel/TexInfoMessage.hpp"

namespace {
napi_value number(napi_env env, int value) {
    napi_value result;
    napi_create_int32(env, value, &result);
    return result;
}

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
    napi_property_descriptor props[] = {
        {"connectFeed", nullptr, connectFeed, nullptr, nullptr, nullptr, napi_default, nullptr},
        {"receive", nullptr, receive, nullptr, nullptr, nullptr, napi_default, nullptr},
        {"wait", nullptr, wait, nullptr, nullptr, nullptr, napi_default, nullptr},
    };
    napi_define_properties(env, exports, 3, props);
    return exports;
}
