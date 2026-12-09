#pragma once
// The release side of one macOS surface connection. Frames retain this channel, so an ACK can
// never reach a later connection. It mirrors DmabufReleaseAckQueue's hold pacing without eventfd
// (macOS has none): a frame destructor only enqueues, and the node flushes in process().
#include <cerrno>
#include <cstdint>
#include <cstring>
#include <deque>
#include <mutex>
#include <utility>
#include <vector>

#include "SurfaceSocket.hpp"

namespace avp::ipc {

class SurfaceAckChannel {
    SurfaceFd fd_;
    mutable std::mutex mutex_;
    std::vector<uint8_t> pending_;  // encoded ACKs not yet on the socket
    std::deque<uint64_t> queued_;   // released frames waiting for outstanding_ > hold_
    size_t front_offset_ = 0;
    size_t outstanding_ = 0;
    size_t hold_ = 0;
    bool retired_ = false;
    uint64_t released_ = 0;
    uint64_t sent_ = 0;

    void append(uint64_t token, DmabufAckKind kind) {
        uint8_t ack[DMABUF_RELEASE_ACK_BYTES];
        dmabufEncodeReleaseAck(ack, token, kind);
        pending_.insert(pending_.end(), ack, ack + sizeof(ack));
    }
    // Acknowledge waiting frames while more than hold_ are out. Caller holds mutex_.
    void returnBeyondHold() {
        while (outstanding_ > hold_ && !queued_.empty()) {
            append(queued_.front(), DmabufAckKind::Frame);
            queued_.pop_front();
            --outstanding_;
        }
    }

public:
    SurfaceAckChannel(SurfaceFd fd, size_t hold) : fd_(std::move(fd)), hold_(hold) {}
    SurfaceAckChannel(const SurfaceAckChannel &) = delete;
    SurfaceAckChannel &operator=(const SurfaceAckChannel &) = delete;

    int fd() const { return fd_.get(); }

    // The producer handed out a buffer for a new frame: one more is out, so one waiting frame may
    // go back.
    void frameArrived() {
        std::lock_guard<std::mutex> lock(mutex_);
        if (retired_) return;
        ++outstanding_;
        returnBeyondHold();
    }
    // A frame that was never handed to the graph (invalid header): return its buffer at once,
    // without touching the hold accounting.
    void reject(uint64_t token) {
        std::lock_guard<std::mutex> lock(mutex_);
        append(token, DmabufAckKind::Frame);
    }
    // The last downstream reference let the frame go.
    void release(uint64_t token) {
        std::lock_guard<std::mutex> lock(mutex_);
        ++released_;
        if (retired_ || !hold_) {
            append(token, DmabufAckKind::Frame);
            if (outstanding_) --outstanding_;
        } else {
            queued_.push_back(token);
            returnBeyondHold();
        }
    }
    // Non-blocking: writes what fits, keeps the rest for the next call.
    void flush() {
        std::lock_guard<std::mutex> lock(mutex_);
        while (!pending_.empty()) {
            const ssize_t n = send(fd_.get(), pending_.data() + front_offset_,
                                   pending_.size() - front_offset_, MSG_DONTWAIT | MSG_NOSIGNAL);
            if (n > 0) {
                front_offset_ += static_cast<size_t>(n);
                if (front_offset_ >= pending_.size()) {
                    sent_ += pending_.size() / DMABUF_RELEASE_ACK_BYTES;
                    pending_.clear();
                    front_offset_ = 0;
                }
            } else if (n < 0 && errno == EINTR) {
                continue;
            } else {
                return;
            }
        }
    }
    void retire() {
        {
            std::lock_guard<std::mutex> lock(mutex_);
            if (retired_) return;
            retired_ = true;
            for (const uint64_t token : queued_) append(token, DmabufAckKind::Frame);
            queued_.clear();
            outstanding_ = 0;
            append(0, DmabufAckKind::Drain);
        }
        flush();
    }
    ~SurfaceAckChannel() {
        {
            std::lock_guard<std::mutex> lock(mutex_);
            if (!retired_) append(0, DmabufAckKind::Drain);
            append(0, DmabufAckKind::Drained);
        }
        flush();
    }

    struct Stats {
        uint64_t released, sent;
        size_t queued, outstanding;
    };
    Stats stats() const {
        std::lock_guard<std::mutex> lock(mutex_);
        return {released_, sent_, queued_.size(), outstanding_};
    }
};

}  // namespace avp::ipc
