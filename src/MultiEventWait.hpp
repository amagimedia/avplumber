#pragma once
#include <cerrno>
#include <chrono>
#include <vector>
#include <stdexcept>
#ifdef __APPLE__
#include <sys/event.h>
#else
#include <sys/epoll.h>
#endif
#include "Event.hpp"
#include "util.hpp"

// Waits for any of a fixed set of events. The set is registered with the kernel once, so a wait
// costs the events that fired and not the size of the set: a mixer compositor waits on one event
// per source and is woken a few thousand times a second.
class MultiEventWait {
private:
#ifdef __APPLE__
    int kq_ = -1;
    std::vector<struct kevent> ready_;
#else
    int epoll_fd_ = -1;
    std::vector<struct epoll_event> ready_;
#endif
    std::vector<int> fds_;   // by place in the list given at construction
public:
    MultiEventWait(const std::vector<Event*> &events) {
#ifdef __APPLE__
        kq_ = kqueue();
        if (kq_ < 0) throw Error("wait: kqueue error");
        size_t count = 0;
        fds_.reserve(events.size());
        for (Event* event: events) {
            fds_.push_back(event->fd_);
            if (event->fd_ < 0) continue;
            // The same event listed twice is one registration, reported at its first place.
            bool duplicate = false;
            for (size_t i = 0; i + 1 < fds_.size(); ++i) {
                duplicate = duplicate || fds_[i] == event->fd_;
            }
            if (duplicate) continue;
            struct kevent registration;
            EV_SET(&registration, event->fd_, EVFILT_READ, EV_ADD | EV_ENABLE, 0, 0,
                   reinterpret_cast<void*>(static_cast<uintptr_t>(fds_.size() - 1)));
            if (kevent(kq_, &registration, 1, nullptr, 0, nullptr) != 0) {
                close(kq_);
                throw Error("wait: kevent error");
            }
            count++;
        }
        ready_.resize(count ? count : 1);
#else
        epoll_fd_ = epoll_create1(EPOLL_CLOEXEC);
        if (epoll_fd_ < 0) throw Error("wait: epoll_create1 error");
        size_t count = 0;
        fds_.reserve(events.size());
        for (Event* event: events) {
            fds_.push_back(event->fd_);
            if (event->fd_ < 0) continue;
            struct epoll_event registration = {};
            registration.events = EPOLLIN;   // level-triggered, as poll() was
            registration.data.u32 = static_cast<uint32_t>(fds_.size() - 1);
            if (epoll_ctl(epoll_fd_, EPOLL_CTL_ADD, event->fd_, &registration) == 0) {
                count++;
            } else if (errno != EEXIST) {    // the same event listed twice is one registration
                close(epoll_fd_);
                throw Error("wait: epoll_ctl error");
            }
        }
        ready_.resize(count ? count : 1);
#endif
    }
    MultiEventWait(const MultiEventWait &copyfrom) = delete;
    MultiEventWait& operator=(const MultiEventWait &copyfrom) = delete;
    ~MultiEventWait() {
#ifdef __APPLE__
        if (kq_ >= 0) close(kq_);
#else
        if (epoll_fd_ >= 0) close(epoll_fd_);
#endif
    }
    // returns false for timeout, true if at least 1 event was signalled.
    // `signalled`, when given, receives the places (in the list given at construction) of the
    // events that were; an event listed more than once is reported at its first place.
    bool wait(int timeout_ms = -1, std::vector<uint32_t> *signalled = nullptr) {
        if (signalled) signalled->clear();
        // A process stopped and resumed (SIGSTOP, a debugger, a frozen container) or a signal handler
        // makes the wait return EINTR, and it is never restarted: wait out the rest of the timeout.
        const auto deadline = std::chrono::steady_clock::now() + std::chrono::milliseconds(timeout_ms);
        int ret;
        while ((ret = waitOnce(timeout_ms)) < 0) {
            if (errno != EINTR) throw Error("wait: poll error");
            if (timeout_ms > 0) {
                const auto left = std::chrono::duration_cast<std::chrono::milliseconds>(deadline - std::chrono::steady_clock::now()).count();
                timeout_ms = left > 0 ? static_cast<int>(left) : 0;
            }
        }
        int64_t blackhole;
        for (int i=0; i<ret; i++) {
            const uint32_t place = placeOf(i);
            read(fds_[place], &blackhole, sizeof blackhole);
            Event::consumed(fds_[place]);
            if (signalled) signalled->push_back(place);
        }
        return ret>0;
    }
private:
    int waitOnce(int timeout_ms) {
#ifdef __APPLE__
        struct timespec ts;
        struct timespec *tsp = nullptr;
        if (timeout_ms >= 0) {
            ts.tv_sec = timeout_ms / 1000;
            ts.tv_nsec = (timeout_ms % 1000) * 1000000L;
            tsp = &ts;
        }
        return kevent(kq_, nullptr, 0, ready_.data(), static_cast<int>(ready_.size()), tsp);
#else
        return epoll_wait(epoll_fd_, ready_.data(), static_cast<int>(ready_.size()), timeout_ms);
#endif
    }
    uint32_t placeOf(int i) const {
#ifdef __APPLE__
        return static_cast<uint32_t>(reinterpret_cast<uintptr_t>(ready_[i].udata));
#else
        return ready_[i].data.u32;
#endif
    }
};
