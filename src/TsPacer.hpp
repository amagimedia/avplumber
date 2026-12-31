#pragma once
// A constant-rate MPEG-TS queue for a paced sender: packets go in as the muxer writes them (in lumps),
// and come out one datagram at a time, at the mux rate, on the caller's clock.
//
// The muxer must write a CBR stream (mpegts `muxrate`): it then pads with null packets, and those are
// what this queue trades in when the two sides drift apart:
//
//   underrun   the queue was empty when a datagram was due. Nulls are sent to hold the rate; each one
//              adds to the standing delay, so the delay grows to what the muxer's lumps need.
//   excess     the queue has held more than the margin for several seconds (a startup dump, or the
//              source clock running ahead of ours). Nulls are skipped until the delay is the margin.
//   overflow   more than the hard cap is queued (the sender is not sending). The oldest packets go,
//              media included; this is the only loss, and it is counted.
//
// Every inserted or skipped null moves the packets after it against the PCRs the muxer stamped, so each
// PCR is restamped on the way out from the position it actually leaves at. PTS and DTS are not touched:
// pacing does not change A/V sync, only how far ahead of its DTS a packet is sent (`pcr_slip_ms`).
//
// Nulls sent in an underrun carry no PCR, so a long one would leave the receiver without a clock
// reference for longer than DVB allows (40 ms): a PCR-only packet is sent in their place whenever
// the PCR PID has had none for `kPcrFillSeconds`.
//
// No libav here, so the logic is testable on its own. Thread-safe: one writer, one reader.

#include <algorithm>
#include <cstdint>
#include <cstring>
#include <deque>
#include <map>
#include <mutex>
#include <vector>

namespace avp {

class TsPacer {
public:
    static constexpr size_t kPacket = 188;
    static constexpr size_t kDatagram = 7 * kPacket;
    static constexpr int64_t kPcrHz = 27000000;
    static constexpr int64_t kPcrWrap = (int64_t(1) << 33) * 300;
    // In an underrun, the longest the PCR PID goes without a PCR. The muxer's own period is 20 ms.
    static constexpr double kPcrFillSeconds = 0.02;

    struct Limits {
        size_t margin;   // standing delay kept, in packets
        size_t hard;     // most packets ever queued
    };
    static Limits limitsFor(int64_t muxrate, double margin_seconds) {
        const double packets_per_second = double(muxrate) / 8 / kPacket;
        const size_t margin = std::max<size_t>(50, size_t(margin_seconds * packets_per_second + 0.5));
        return {margin, std::max<size_t>(margin * 4, size_t(packets_per_second + 0.5))};
    }

    // Decides how many nulls to skip to bring the standing delay down. The standing delay is the
    // queue's floor: what is still queued at its emptiest moment. It is reduced only when it has
    // stayed above the margin for the whole horizon, so one early lump does not strip the delay a
    // later, slower lump needs. Half the excess goes per second; all of it when the queue is more
    // than half full, which is a dump and has to drain quickly.
    class DelayController {
        size_t margin_, hard_, horizon_;
        std::deque<size_t> floors_;
        bool have_floor_ = false;
        size_t floor_ = 0;
    public:
        DelayController(size_t margin, size_t hard, size_t horizon = 5): margin_(margin), hard_(hard), horizon_(horizon) {}
        void observe(size_t depth) {
            if (!have_floor_ || depth < floor_) floor_ = depth;
            have_floor_ = true;
        }
        /// Closes a one-second window. `floor` is -1 when nothing was observed. Returns nulls to skip.
        size_t tick(int64_t &floor) {
            if (!have_floor_) {
                floor = -1;
                return 0;
            }
            have_floor_ = false;
            floor = int64_t(floor_);
            floors_.push_back(floor_);
            if (floors_.size() > horizon_) floors_.pop_front();
            if (floor_ > hard_ / 2) return floor_ - margin_;
            if (floors_.size() < horizon_) return 0;
            const size_t lowest = *std::min_element(floors_.begin(), floors_.end());
            return lowest > margin_ ? (lowest - margin_) / 2 : 0;
        }
    };

    struct Stats {
        // since the start
        uint64_t in_packets = 0, out_packets = 0, null_dropped = 0, media_dropped = 0, resyncs = 0;
        uint64_t underrun_packets = 0, shed_packets = 0, pcr_fill_packets = 0;
        // the last closed one-second window
        int64_t floor_packets = -1;
        uint64_t max_packets = 0, window_underrun = 0, window_shed = 0, window_media_dropped = 0;
        // now
        uint64_t queued_packets = 0;
        double pcr_slip_ms = 0;
    };

    TsPacer(int64_t muxrate, double margin_seconds = 0.04):
        muxrate_(muxrate), limits_(limitsFor(muxrate, margin_seconds)), controller_(limits_.margin, limits_.hard) {
        std::memset(null_, 0xff, kPacket);
        null_[0] = 0x47; null_[1] = 0x1f; null_[2] = 0xff; null_[3] = 0x10;
    }

    int64_t muxrate() const { return muxrate_; }
    Limits limits() const { return limits_; }
    double packetsPerSecond() const { return double(muxrate_) / 8 / kPacket; }

    /// The muxer's bytes, in any chunking. Never waits.
    void push(const uint8_t *data, size_t size) {
        std::lock_guard<std::mutex> lock(mutex_);
        pending_.insert(pending_.end(), data, data + size);
        size_t start = 0;
        while (pending_.size() - start >= kPacket) {
            if (pending_[start] != 0x47) {
                // Lost sync: skip to the next sync byte.
                ++stats_.resyncs;
                do ++start; while (start < pending_.size() && pending_[start] != 0x47);
                continue;
            }
            queue_.emplace_back();
            std::memcpy(queue_.back().bytes, pending_.data() + start, kPacket);
            start += kPacket;
            ++stats_.in_packets;
        }
        pending_.erase(pending_.begin(), pending_.begin() + start);
        window_max_ = std::max(window_max_, queue_.size());
        while (queue_.size() > limits_.hard) {
            if (isNull(queue_.front().bytes)) ++stats_.null_dropped;
            else {
                ++stats_.media_dropped;
                ++window_media_dropped_;
            }
            queue_.pop_front();
        }
    }

    /// One datagram (`kDatagram` bytes), always full: nulls fill what the queue lacks.
    void pop(uint8_t *out) {
        std::lock_guard<std::mutex> lock(mutex_);
        size_t filled = 0;
        while (filled < 7 && !queue_.empty()) {
            const uint8_t *packet = queue_.front().bytes;
            if (shed_budget_ > 0 && isNull(packet)) {
                --shed_budget_;
                ++stats_.shed_packets;
                ++stats_.null_dropped;
                ++window_shed_;
                queue_.pop_front();
                continue;
            }
            uint8_t *slot = out + filled * kPacket;
            std::memcpy(slot, packet, kPacket);
            queue_.pop_front();
            restamp(slot);
            ++filled;
            ++stats_.out_packets;
        }
        if (stats_.in_packets) controller_.observe(queue_.size());
        for (; filled < 7; ++filled) {
            uint8_t *slot = out + filled * kPacket;
            if (pcrIsDue()) {
                writePcrOnly(slot);
                ++stats_.pcr_fill_packets;
            } else {
                std::memcpy(slot, null_, kPacket);
            }
            ++stats_.out_packets;
            if (stats_.in_packets) {
                ++stats_.underrun_packets;
                ++window_underrun_;
            }
        }
    }

    /// Call once a second: closes the statistics window and lets the controller act.
    void tick() {
        std::lock_guard<std::mutex> lock(mutex_);
        int64_t floor;
        shed_budget_ = controller_.tick(floor);
        stats_.floor_packets = floor;
        stats_.max_packets = window_max_;
        stats_.window_underrun = window_underrun_;
        stats_.window_shed = window_shed_;
        stats_.window_media_dropped = window_media_dropped_;
        window_max_ = queue_.size();
        window_underrun_ = window_shed_ = window_media_dropped_ = 0;
    }

    Stats stats() {
        std::lock_guard<std::mutex> lock(mutex_);
        Stats copy = stats_;
        copy.queued_packets = queue_.size();
        copy.pcr_slip_ms = pcr_slip_ * 1000.0 / kPcrHz;
        return copy;
    }

    static bool isNull(const uint8_t *packet) {
        return (((packet[1] & 0x1f) << 8) | packet[2]) == 0x1fff;
    }
    static bool hasPcr(const uint8_t *packet) {
        return (packet[3] & 0x20) && packet[4] >= 7 && (packet[5] & 0x10);
    }
    static int64_t readPcr(const uint8_t *packet) {
        const int64_t base = (int64_t(packet[6]) << 25) | (int64_t(packet[7]) << 17) | (int64_t(packet[8]) << 9)
                           | (int64_t(packet[9]) << 1) | (packet[10] >> 7);
        const int64_t ext = (int64_t(packet[10] & 1) << 8) | packet[11];
        return base * 300 + ext;
    }
    static void writePcr(uint8_t *packet, int64_t pcr) {
        const int64_t base = pcr / 300, ext = pcr % 300;
        packet[6] = uint8_t(base >> 25);
        packet[7] = uint8_t(base >> 17);
        packet[8] = uint8_t(base >> 9);
        packet[9] = uint8_t(base >> 1);
        packet[10] = uint8_t(((base & 1) << 7) | 0x7e | (ext >> 8));
        packet[11] = uint8_t(ext);
    }

private:
    struct Packet { uint8_t bytes[kPacket]; };

    // The PCR a packet leaving now carries: the PID's first PCR plus the stream time of every packet
    // sent since, at the mux rate. 128 bits: packets * 1504 * 27e6 passes 2^63 within hours.
    void restamp(uint8_t *packet) {
        const int pid = ((packet[1] & 0x1f) << 8) | packet[2];
        if (pid == pcr_pid_) pcr_pid_counter_ = packet[3] & 0x0f;
        if (hasPcr(packet)) {
            // The first PID seen with a PCR is the one kept alive in an underrun. Another program's
            // clock is restamped too, but not filled in.
            if (pcr_pid_ < 0) {
                pcr_pid_ = pid;
                pcr_pid_counter_ = packet[3] & 0x0f;
            }
            if (pid == pcr_pid_) last_pcr_packet_ = stats_.out_packets;
            const int64_t original = readPcr(packet);
            auto found = pcr_origin_.find(pid);
            if (found == pcr_origin_.end()) {
                found = pcr_origin_.emplace(pid, Origin{original, stats_.out_packets}).first;
            }
            const unsigned __int128 bits = (unsigned __int128)(stats_.out_packets - found->second.packet) * kPacket * 8;
            const int64_t elapsed = int64_t(bits * kPcrHz / muxrate_ % kPcrWrap);
            const int64_t stamped = (found->second.pcr + elapsed) % kPcrWrap;
            writePcr(packet, stamped);
            if (pid == pcr_pid_) pcr_origin_fill_ = found->second;
            // How far the wire has fallen behind (+) or run ahead (-) of the muxer's own schedule.
            int64_t slip = (stamped - original) % kPcrWrap;
            if (slip > kPcrWrap / 2) slip -= kPcrWrap;
            if (slip < -kPcrWrap / 2) slip += kPcrWrap;
            pcr_slip_ = slip;
        }
    }

    struct Origin { int64_t pcr; uint64_t packet; };

    bool pcrIsDue() const {
        if (pcr_pid_ < 0) return false;
        const double since = double(stats_.out_packets - last_pcr_packet_) * kPacket * 8 / double(muxrate_);
        return since >= kPcrFillSeconds;
    }
    // A packet of the PCR PID with an adaptation field and no payload: it does not advance the
    // continuity counter, so the PID's own packets stay in sequence around it.
    void writePcrOnly(uint8_t *packet) {
        std::memset(packet, 0xff, kPacket);
        packet[0] = 0x47;
        packet[1] = uint8_t(pcr_pid_ >> 8);
        packet[2] = uint8_t(pcr_pid_);
        packet[3] = uint8_t(0x20 | pcr_pid_counter_);
        packet[4] = kPacket - 5;
        packet[5] = 0x10;
        const unsigned __int128 bits = (unsigned __int128)(stats_.out_packets - pcr_origin_fill_.packet) * kPacket * 8;
        writePcr(packet, (pcr_origin_fill_.pcr + int64_t(bits * kPcrHz / muxrate_ % kPcrWrap)) % kPcrWrap);
        last_pcr_packet_ = stats_.out_packets;
    }

    const int64_t muxrate_;
    const Limits limits_;
    std::mutex mutex_;
    std::deque<Packet> queue_;
    std::vector<uint8_t> pending_;
    DelayController controller_;
    std::map<int, Origin> pcr_origin_;
    int pcr_pid_ = -1;
    uint8_t pcr_pid_counter_ = 0;
    uint64_t last_pcr_packet_ = 0;
    Origin pcr_origin_fill_{0, 0};
    Stats stats_;
    size_t shed_budget_ = 0;
    size_t window_max_ = 0;
    uint64_t window_underrun_ = 0, window_shed_ = 0, window_media_dropped_ = 0;
    int64_t pcr_slip_ = 0;
    uint8_t null_[kPacket];
};

} // namespace avp
