#pragma once
// Which fill frame goes with which key frame, for a key and fill pair that reaches the mixer as
// two inputs (cuda_alpha_layer). Pure: timestamps in, pairs out, so the rule is tested without a
// GPU or a graph (tests/mixer/test_alpha_pairing.cpp).
//
// Pts: two files (or two feeds of one clock) whose frames carry the same timestamps. A fill frame
// is paired with the key frame of its own timestamp and with no other, so a key never slides
// against its fill; a frame whose partner never comes is dropped and counted.
//
// Latest: two live feeds whose clocks are not each other's. A fill frame takes the newest key
// frame that is not later than it, and keeps the previous one while no newer has come.
#include <algorithm>
#include <cstdint>
#include <cstdlib>
#include <deque>
#include <utility>

namespace avp::mixer {

struct AlphaPairingStats {
    uint64_t paired = 0;
    uint64_t dropped_fill = 0, dropped_key = 0;   // frames that left without a partner
    uint64_t waiting_key = 0, waiting_fill = 0;   // times a side had frames and the other none
    uint64_t resets = 0;                          // timestamps went back (a seek, a restart)
    int64_t skew_max = 0;                         // the largest |fill - key| of a pair, in the caller's unit
};

enum class AlphaPairingMode { Pts, Latest };

/// `Frame` is whatever the caller pairs (a frame reference); timestamps are in one unit of the
/// caller's choice for both sides.
template <typename Frame> class AlphaPairing {
    struct Entry {
        int64_t pts;
        Frame frame;
    };
    AlphaPairingMode mode_;
    int64_t tolerance_;   // two timestamps this close are the same instant: half a frame
    size_t max_skew_;     // frames a side may wait for the other
    std::deque<Entry> fill_, key_;
    bool has_last_[2] = {false, false};
    int64_t last_[2] = {0, 0};
    bool has_held_ = false;   // Latest: the key in use until a newer one is due
    bool held_used_ = false;  // ... and whether a fill frame took it
    Entry held_{};
    AlphaPairingStats stats_;

    void clear() {
        fill_.clear();
        key_.clear();
        has_held_ = false;
        held_ = Entry{};
        has_last_[0] = has_last_[1] = false;
    }
    void paired(int64_t fill, int64_t key) {
        ++stats_.paired;
        stats_.skew_max = std::max<int64_t>(stats_.skew_max, std::llabs(fill - key));
    }
    // A side with frames whose other side has none: wait, unless it has waited `max_skew_` frames.
    // Then its oldest goes: a feed that stopped must not hold the other for good.
    bool waited(std::deque<Entry> &side, uint64_t &waiting, uint64_t &dropped) {
        ++waiting;
        if (side.size() <= max_skew_) return false;
        side.pop_front();
        ++dropped;
        return true;
    }
    bool popPts(Frame &fill, Frame &key) {
        while (true) {
            if (fill_.empty() && key_.empty()) return false;
            if (key_.empty()) {
                if (!waited(fill_, stats_.waiting_key, stats_.dropped_fill)) return false;
                continue;
            }
            if (fill_.empty()) {
                if (!waited(key_, stats_.waiting_fill, stats_.dropped_key)) return false;
                continue;
            }
            const int64_t f = fill_.front().pts, k = key_.front().pts;
            if (std::llabs(f - k) <= tolerance_) {
                fill = std::move(fill_.front().frame);
                key = std::move(key_.front().frame);
                fill_.pop_front();
                key_.pop_front();
                paired(f, k);
                return true;
            }
            // Timestamps only rise on a side: the older front has no partner left to come.
            if (f < k) {
                fill_.pop_front();
                ++stats_.dropped_fill;
            } else {
                key_.pop_front();
                ++stats_.dropped_key;
            }
        }
    }
    bool popLatest(Frame &fill, Frame &key) {
        while (!fill_.empty()) {
            const int64_t f = fill_.front().pts;
            // Every key due by this fill frame replaces the held one; a superseded key was never shown.
            while (!key_.empty() && key_.front().pts <= f + tolerance_) {
                if (has_held_ && !held_used_) ++stats_.dropped_key;
                held_ = std::move(key_.front());
                key_.pop_front();
                has_held_ = true;
                held_used_ = false;
            }
            if (!has_held_) {
                // No key yet (or only later ones): wait for it, a few frames at most.
                if (!key_.empty()) {
                    fill_.pop_front();   // the fill is older than every key there will be
                    ++stats_.dropped_fill;
                    continue;
                }
                if (!waited(fill_, stats_.waiting_key, stats_.dropped_fill)) return false;
                continue;
            }
            fill = std::move(fill_.front().frame);
            key = held_.frame;   // kept: the next fill frame may need it again
            fill_.pop_front();
            held_used_ = true;
            paired(f, held_.pts);
            return true;
        }
        // Keys without fill: all but what a late fill frame could still take are let go.
        while (key_.size() > max_skew_ + 1) {
            key_.pop_front();
            ++stats_.dropped_key;
            ++stats_.waiting_fill;
        }
        return false;
    }

public:
    /// `tolerance`: half a frame's duration. `max_skew`: frames a side may wait for the other.
    AlphaPairing(AlphaPairingMode mode, int64_t tolerance, size_t max_skew):
        mode_(mode), tolerance_(tolerance), max_skew_(std::max<size_t>(max_skew, 1)) {}

    /// A frame of the fill (`key` false) or the key side. A timestamp behind its side's last one is
    /// a seek or a restart: everything waiting belongs to the timeline left, and goes.
    void push(bool key, int64_t pts, Frame frame) {
        const int side = key ? 1 : 0;
        if (has_last_[side] && pts < last_[side]) {
            clear();
            ++stats_.resets;
        }
        has_last_[side] = true;
        last_[side] = pts;
        (key ? key_ : fill_).push_back(Entry{pts, std::move(frame)});
    }

    /// The next pair, oldest first; false when none is complete yet.
    bool pop(Frame &fill, Frame &key) { return mode_ == AlphaPairingMode::Pts ? popPts(fill, key) : popLatest(fill, key); }

    /// The other side has ended: what waits for it will never be paired.
    void finish() {
        stats_.dropped_fill += fill_.size();
        stats_.dropped_key += key_.size();
        clear();
    }

    const AlphaPairingStats &stats() const { return stats_; }
    size_t waitingFill() const { return fill_.size(); }
    size_t waitingKey() const { return key_.size(); }
};

}  // namespace avp::mixer
