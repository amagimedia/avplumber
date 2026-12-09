#pragma once
#include "util.hpp"
#include "avutils.hpp"
#include <cerrno>
#include <string>
#include <fcntl.h>
#ifndef __APPLE__
#include <asm-generic/errno-base.h>
#include <sys/eventfd.h>
#endif
#include <sys/poll.h>
#include <unistd.h>

// Reads a file that another process writes in bursts, and can be interrupted while it waits:
// interrupt() makes the current or next read() return false.
class InterruptibleReader {
protected:
    std::string path_;
    int pipe_fd_ = -2;
    int event_fd_ = -2;
#ifdef __APPLE__
    int event_write_fd_ = -2;
#endif
    struct pollfd pollfds_[2];
    static constexpr size_t PIPE_INDEX = 0;
    static constexpr size_t EVENT_INDEX = 1;
public:
    InterruptibleReader(const std::string path): path_(path) {
#ifdef __APPLE__
        // No eventfd on macOS: a non-blocking pipe, one value pending from the start as the eventfd
        // used to be initialized.
        int fds[2];
        if (pipe(fds) != 0) throw Error("eventfd failed");
        event_fd_ = fds[0];
        event_write_fd_ = fds[1];
        for (int fd : fds) {
            fcntl(fd, F_SETFL, fcntl(fd, F_GETFL, 0) | O_NONBLOCK);
            fcntl(fd, F_SETFD, FD_CLOEXEC);
        }
        uint64_t initial = 1;
        ssize_t ignored = write(event_write_fd_, &initial, sizeof initial);
        (void) ignored;
#else
        event_fd_ = eventfd(1, 0);
#endif
        pollfds_[0].events = POLLIN;
        pollfds_[0].revents = 0;
        pollfds_[1].events = POLLIN;
        pollfds_[1].revents = 0;
        pollfds_[EVENT_INDEX].fd = event_fd_;
    }
    bool read(void* _buffer, size_t size) {
        uint8_t* buffer = (uint8_t*)_buffer;
        if (pipe_fd_ <= 0) {
            pipe_fd_ = open(path_.c_str(), O_RDONLY | O_NONBLOCK);
            if (pipe_fd_ <= 0) {
                if (errno==EAGAIN) {
                    logstream << "pipe " << path_ << " not ready to open";
                    wallclock.sleepms(500);
                    return false;
                }
                throw Error("pipe " + path_ + " open failed");
            }
            pollfds_[PIPE_INDEX].fd = pipe_fd_;
        }
        while (size > 0) {
            int ret = poll(pollfds_, 2, -1);
            if (ret<0) {
                if (errno == EINTR) continue;   // stopped and resumed, or a signal handler ran
                throw Error("wait: poll error");
            }
            if (pollfds_[PIPE_INDEX].revents & POLLIN) {
                pollfds_[PIPE_INDEX].revents = 0;
                ret = ::read(pipe_fd_, buffer, size);
                if (ret > 0) {
                    size -= ret;
                    buffer += ret;
                } else if (ret < 0) {
                    logstream << "read failed, closing pipe";
                    close(pipe_fd_);
                    pipe_fd_ = -2;
                    return false;
                }
            } else if (pollfds_[EVENT_INDEX].revents & POLLIN) {
                pollfds_[EVENT_INDEX].revents = 0;
                int64_t blackhole;
                ::read(event_fd_, &blackhole, sizeof blackhole);
                return false;
            }
        }
        return true;
    }
    void interrupt() {
        uint64_t val = 1;
#ifdef __APPLE__
        ssize_t ignored = write(event_write_fd_, &val, sizeof val);
        (void) ignored;
#else
        write(event_fd_, &val, sizeof val);
#endif
    }
    ~InterruptibleReader() {
        if (pipe_fd_ > 0) {
            close(pipe_fd_);
        }
#ifdef __APPLE__
        if (event_write_fd_ >= 0) close(event_write_fd_);
#endif
        close(event_fd_);
    }
};
