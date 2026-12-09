#pragma once
#include <poll.h>
#include <unistd.h>
#include <atomic>
#include <cerrno>
#include <cstdint>
#include <fcntl.h>
#ifndef __APPLE__
#include <sys/eventfd.h>
#endif

class Event {
    friend class MultiEventWait;
private:
#ifdef __APPLE__
    // macOS has no eventfd: a pipe carries the same "counter with a readable descriptor". The read
    // end is what poll() and kqueue watch, and what the coalescing table below is keyed by.
    int fd_ = -1;
    int write_fd_ = -1;
#else
    int fd_;
#endif
    bool coalesce_ = false;
    // One flag per descriptor number: set by a coalescing signal() that wrote, cleared by the
    // reader after its read(). Numbers past the table are never coalesced.
    static constexpr int kFlagCount = 1 << 20;
    static std::atomic<uint8_t>* written() {
        static std::atomic<uint8_t> flags[kFlagCount];
        return flags;
    }
public:
    // A coalescing event writes its descriptor only when the last write has been read: a queue
    // that signals on every push and pop then costs a system call per wake of the other side,
    // not per frame. Whoever waits re-checks what it waits for after reading, so a signal that
    // found the last write unread is seen by that check.
    enum Coalesce { coalesce };
    Event(uint64_t initial = 0) {
#ifdef __APPLE__
        int fds[2];
        if (pipe(fds) == 0) {
            fd_ = fds[0];
            write_fd_ = fds[1];
            for (int fd : fds) {
                fcntl(fd, F_SETFL, fcntl(fd, F_GETFL, 0) | O_NONBLOCK);
                fcntl(fd, F_SETFD, FD_CLOEXEC);
            }
            if (initial) {
                ssize_t ignored = write(write_fd_, &initial, sizeof initial);
                (void) ignored;
            }
        }
#else
        fd_ = eventfd(initial, EFD_NONBLOCK);
#endif
        if (fd_ >= 0 && fd_ < kFlagCount) written()[fd_].store(0, std::memory_order_relaxed);
    }
    Event(Coalesce, uint64_t initial = 0): Event(initial) {
        coalesce_ = true;
    }
    Event(const Event &copyfrom) = delete;
    Event(Event &&movefrom) {
        this->fd_ = movefrom.fd_;
#ifdef __APPLE__
        this->write_fd_ = movefrom.write_fd_;
        movefrom.write_fd_ = -1;
#endif
        this->coalesce_ = movefrom.coalesce_;
        movefrom.fd_ = -1;
    }
    ~Event() {
#ifdef __APPLE__
        if (write_fd_ >= 0) close(write_fd_);
#endif
        if (fd_<0) return;
        close(fd_);
        fd_ = -1;
    }
    // Every reader of an event's descriptor calls this after its read(): the next signal writes.
    static void consumed(int fd) {
        if (fd >= 0 && fd < kFlagCount) written()[fd].exchange(0, std::memory_order_acq_rel);
    }
    uint64_t wait(int timeout_ms = -1, bool poll_only = false) {
        struct pollfd pfd;
        int64_t val = 0;
        pfd.fd = this->fd_;
        pfd.events = POLLIN;
        pfd.revents = 0;
        //do {
        poll(&pfd, 1, timeout_ms);
        //} while(!(pfd.revents & POLLIN));
        if (!poll_only) {
            if (pfd.revents & POLLIN) {
                if (read(this->fd_, &val, sizeof val) < 0) {
                    val = 0;   // non-blocking and drained meanwhile
                }
                consumed(this->fd_);
            }
        }
        return val;
    }
    void signal(uint64_t val = 1) {
        if (coalesce_ && fd_ >= 0 && fd_ < kFlagCount && written()[fd_].exchange(1, std::memory_order_acq_rel)) return;
#ifdef __APPLE__
        // A full pipe already holds wake-ups the reader has not taken: dropping one is safe, every
        // waiter re-checks its condition after reading.
        ssize_t ignored = write(write_fd_, &val, sizeof val);
        (void) ignored;
#else
        write(this->fd_, &val, sizeof val);
#endif
    }
    int fd() const {
        return fd_;
    }
};
