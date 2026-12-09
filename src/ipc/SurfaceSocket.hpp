#pragma once
// A one-peer AF_UNIX stream socket for the macOS surface transport. macOS has neither
// SOCK_SEQPACKET nor accept4, so messages are framed by their fixed size on a SOCK_STREAM:
// SurfaceHello, SurfaceInfo and the 16-byte ACK are each read/written in full.
//
// This is deliberately separate from src/nodes/hwaccel/UnixPacketSocket.hpp, which is Linux-only
// (SOCK_SEQPACKET + accept4) and stays untouched.
#include <cerrno>
#include <cstdint>
#include <cstring>
#include <fcntl.h>
#include <optional>
#include <poll.h>
#include <stdexcept>
#include <string>
#include <sys/file.h>
#include <sys/socket.h>
#include <sys/stat.h>
#include <sys/un.h>
#include <unistd.h>
#include <utility>
#include <vector>

#include "../../deps/dma-browser/addons/fdpass/dmabuf_ack.h"

namespace avp::ipc {

// The macOS counterpart of UnixPacketSocket.hpp's Fd (kept separate: that header uses
// SOCK_SEQPACKET and accept4, which macOS lacks).
class SurfaceFd {
    int fd_ = -1;

public:
    SurfaceFd() = default;
    explicit SurfaceFd(int fd) : fd_(fd) {}
    SurfaceFd(SurfaceFd &&other) noexcept : fd_(std::exchange(other.fd_, -1)) {}
    SurfaceFd &operator=(SurfaceFd &&other) noexcept {
        SurfaceFd old(std::move(*this));
        fd_ = std::exchange(other.fd_, -1);
        return *this;
    }
    ~SurfaceFd() { if (fd_ >= 0) ::close(fd_); }
    int get() const { return fd_; }
    explicit operator bool() const { return fd_ >= 0; }
    void reset(int fd = -1) {
        if (fd_ >= 0) ::close(fd_);
        fd_ = fd;
    }
};

inline sockaddr_un surfaceSocketAddress(const std::string &path) {
    sockaddr_un address{};
    address.sun_family = AF_UNIX;
    if (path.empty() || path.front() != '/' || path.size() >= sizeof(address.sun_path))
        throw std::runtime_error("SurfaceSocket: socket must be a short absolute path");
    std::memcpy(address.sun_path, path.c_str(), path.size() + 1);
    return address;
}

inline SurfaceFd surfaceStreamSocket() {
    const int fd = socket(AF_UNIX, SOCK_STREAM, 0);
    if (fd < 0) throw std::runtime_error("SurfaceSocket: cannot create a Unix stream socket");
    fcntl(fd, F_SETFD, FD_CLOEXEC);
    return SurfaceFd(fd);
}

inline void setNonBlocking(int fd) {
    const int flags = fcntl(fd, F_GETFL, 0);
    if (flags >= 0) fcntl(fd, F_SETFL, flags | O_NONBLOCK);
}

// A listener owns the socket path and a lock file, exactly like the Linux PacketListener.
class SurfaceListener {
    std::string path_;
    SurfaceFd lock_, listener_;

public:
    explicit SurfaceListener(std::string path, std::optional<mode_t> mode = {})
        : path_(std::move(path)), listener_(surfaceStreamSocket()) {
        const auto address = surfaceSocketAddress(path_);
        lock_ = SurfaceFd(open((path_ + ".lock").c_str(), O_CREAT | O_RDWR | O_CLOEXEC | O_NOFOLLOW, 0600));
        if (!lock_ || flock(lock_.get(), LOCK_EX | LOCK_NB) != 0)
            throw std::runtime_error("SurfaceSocket: socket is already owned: " + path_);
        struct stat existing{};
        if (lstat(path_.c_str(), &existing) == 0 && S_ISSOCK(existing.st_mode)) {
            const int probe = socket(AF_UNIX, SOCK_STREAM, 0);
            if (probe >= 0) {
                if (connect(probe, reinterpret_cast<const sockaddr *>(&address), sizeof(address)) < 0 &&
                    errno == ECONNREFUSED)
                    unlink(path_.c_str());
                close(probe);
            }
        }
        if (bind(listener_.get(), reinterpret_cast<const sockaddr *>(&address), sizeof(address)) != 0)
            throw std::runtime_error("SurfaceSocket: bind " + path_ + ": " + std::strerror(errno));
        if ((mode && chmod(path_.c_str(), *mode) != 0) || listen(listener_.get(), 1) != 0) {
            unlink(path_.c_str());
            throw std::runtime_error("SurfaceSocket: listen failed on " + path_);
        }
        // acceptPeer() must never block a node's process(): a stop has to be able to return.
        setNonBlocking(listener_.get());
    }
    ~SurfaceListener() { unlink(path_.c_str()); }
    SurfaceListener(const SurfaceListener &) = delete;
    SurfaceListener &operator=(const SurfaceListener &) = delete;

    void waitForPeer(int timeout_ms) const {
        pollfd fd{listener_.get(), POLLIN, 0};
        poll(&fd, 1, timeout_ms);
    }
    SurfaceFd acceptPeer() const {
        const int fd = accept(listener_.get(), nullptr, nullptr);
        if (fd < 0) return SurfaceFd();
        fcntl(fd, F_SETFD, FD_CLOEXEC);
        setNonBlocking(fd);
        return SurfaceFd(fd);
    }
};

// Connects as a client; the caller retries on failure. The socket is left non-blocking.
inline SurfaceFd connectTo(const std::string &path) {
    const auto address = surfaceSocketAddress(path);
    SurfaceFd fd = surfaceStreamSocket();
    if (connect(fd.get(), reinterpret_cast<const sockaddr *>(&address), sizeof(address)) != 0)
        return SurfaceFd();
    setNonBlocking(fd.get());
    return fd;
}

// Reads exactly `size` bytes, waiting up to `timeout_ms` in total. False on EOF/timeout/error.
inline bool readExact(int fd, void *data, size_t size, int timeout_ms) {
    auto *bytes = static_cast<uint8_t *>(data);
    size_t done = 0;
    while (done < size) {
        pollfd p{fd, POLLIN, 0};
        const int ready = poll(&p, 1, timeout_ms);
        if (ready <= 0) return false;
        const ssize_t n = recv(fd, bytes + done, size - done, 0);
        if (n <= 0) return false;
        done += static_cast<size_t>(n);
    }
    return true;
}

// Writes exactly `size` bytes, waiting for the socket to drain when it is full.
inline bool writeExact(int fd, const void *data, size_t size) {
    const auto *bytes = static_cast<const uint8_t *>(data);
    size_t done = 0;
    while (done < size) {
        const ssize_t n = send(fd, bytes + done, size - done, MSG_NOSIGNAL);
        if (n > 0) {
            done += static_cast<size_t>(n);
            continue;
        }
        if (n < 0 && (errno == EAGAIN || errno == EWOULDBLOCK)) {
            pollfd p{fd, POLLOUT, 0};
            if (poll(&p, 1, 100) <= 0) return false;
            continue;
        }
        return false;
    }
    return true;
}

inline bool writeAck(int fd, uint64_t token, DmabufAckKind kind = DmabufAckKind::Frame) {
    uint8_t ack[DMABUF_RELEASE_ACK_BYTES];
    dmabufEncodeReleaseAck(ack, token, kind);
    return writeExact(fd, ack, sizeof(ack));
}

enum class AckRead {
    None,     // nothing queued
    Ok,       // one valid 16-byte ACK
    Invalid,  // EOF, a short read or a malformed ACK: the connection is not usable
};

// Reads one 16-byte ACK if it is already there. A stream may split a record, so nodes use
// AckReader below; this is for a single known message (tests, a peer that writes once).
inline AckRead readAck(int fd, uint64_t &token, DmabufAckKind &kind) {
    uint8_t ack[DMABUF_RELEASE_ACK_BYTES];
    const ssize_t n = recv(fd, ack, sizeof(ack), MSG_DONTWAIT | MSG_TRUNC);
    if (n < 0 && (errno == EAGAIN || errno == EWOULDBLOCK || errno == EINTR)) return AckRead::None;
    if (n != static_cast<ssize_t>(sizeof(ack)) || !dmabufDecodeReleaseAck(ack, token, kind))
        return AckRead::Invalid;
    return AckRead::Ok;
}

// Reassembles 16-byte ACK records from a stream socket.
class AckReader {
    std::vector<uint8_t> buffer_;

public:
    // Returns true when a full ACK is ready. `invalid` is set on EOF or a malformed record.
    bool read(int fd, uint64_t &token, DmabufAckKind &kind, bool &invalid) {
        invalid = false;
        uint8_t chunk[64];
        while (true) {
            const ssize_t n = recv(fd, chunk, sizeof(chunk), MSG_DONTWAIT);
            if (n > 0) {
                buffer_.insert(buffer_.end(), chunk, chunk + n);
                continue;
            }
            if (n == 0) {
                invalid = true;
                return false;
            }
            if (errno == EAGAIN || errno == EWOULDBLOCK) break;
            if (errno == EINTR) continue;
            invalid = true;
            return false;
        }
        if (buffer_.size() < DMABUF_RELEASE_ACK_BYTES) return false;
        if (!dmabufDecodeReleaseAck(buffer_.data(), token, kind)) {
            buffer_.clear();
            invalid = true;
            return false;
        }
        buffer_.erase(buffer_.begin(), buffer_.begin() + DMABUF_RELEASE_ACK_BYTES);
        return true;
    }
    void clear() { buffer_.clear(); }
};

}  // namespace avp::ipc
