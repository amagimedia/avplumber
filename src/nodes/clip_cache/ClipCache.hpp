#pragma once

#include "../../instance_shared.hpp"
#include "../../avutils.hpp"

#include <atomic>
#include <chrono>
#include <map>
#include <memory>
#include <mutex>
#include <string>
#include <variant>
#include <vector>

namespace avp::clipcache {

/// A compressed frame keeps its original timestamp even when it needs no
/// payload (a transparent frame). The decoder and its pool outlive eviction
/// while another node still holds the clip for replay.
struct CompressedFrame {
    virtual ~CompressedFrame() = default;
    virtual av::VideoFrame decode(bool transparent = false) const = 0;
    av::Timestamp pts;
    size_t bytes = 0;
    explicit CompressedFrame(av::Timestamp timestamp): pts(timestamp) {}
};

struct Frame {
    using Packed = std::shared_ptr<const CompressedFrame>;
    std::variant<av::VideoFrame, Packed> data;
    av::Timestamp pts() const {
        if (auto* p = std::get_if<Packed>(&data)) return (*p)->pts;
        return std::get<av::VideoFrame>(data).pts();
    }
    av::VideoFrame picture() const {
        if (auto* p = std::get_if<Packed>(&data)) return (*p)->decode();
        return std::get<av::VideoFrame>(data);
    }
};

/// Clips in device memory, keyed by source path. A take shares the stored
/// frames and only unpacks the image due on the current tick.
struct Clip {
    std::vector<Frame> frames;
    size_t bytes = 0;
    size_t raw_bytes = 0;
    size_t packed = 0;
    bool complete = false;
    int64_t last_used_ms = 0;
};

class ClipCache : public InstanceShared<ClipCache> {
    std::mutex mutex_;
    std::map<std::string, Clip> clips_;
    size_t budget_bytes_ = 1024u * 1024u * 1024u;   // a wipe library, not a video server
    size_t bytes_ = 0;
    std::string requested_ = "raw";

    static int64_t nowMs() {
        return std::chrono::duration_cast<std::chrono::milliseconds>(
            std::chrono::steady_clock::now().time_since_epoch()).count();
    }

    /// Caller holds the lock.
    void drop(std::map<std::string, Clip>::iterator it) {
        bytes_ -= it->second.bytes;
        clips_.erase(it);
    }

    /// Caller holds the lock. Drops whole clips, least recently used first,
    /// never the one being written.
    void evictFor(size_t incoming, const std::string& keep) {
        while (bytes_ + incoming > budget_bytes_) {
            auto oldest = clips_.end();
            for (auto it = clips_.begin(); it != clips_.end(); ++it) {
                if (it->first == keep || !it->second.complete) continue;
                if (oldest == clips_.end() || it->second.last_used_ms < oldest->second.last_used_ms)
                    oldest = it;
            }
            if (oldest == clips_.end()) return;   // nothing evictable; the caller decides
            drop(oldest);
        }
    }

public:
    std::atomic<uint64_t> decode_errors{0};

    void requestFormat(const std::string& format) {
        std::lock_guard<std::mutex> lock(mutex_);
        requested_ = format;
    }

    void setBudget(size_t bytes) {
        std::lock_guard<std::mutex> lock(mutex_);
        budget_bytes_ = bytes;
    }

    /// The cached frames for *key*, or an empty vector when it is not cached yet.
    std::vector<Frame> take(const std::string& key) {
        std::lock_guard<std::mutex> lock(mutex_);
        auto it = clips_.find(key);
        if (it == clips_.end() || !it->second.complete) return {};
        it->second.last_used_ms = nowMs();
        return it->second.frames;
    }

    /// *key* is held whole: take() returns its frames.
    bool cached(const std::string& key) {
        std::lock_guard<std::mutex> lock(mutex_);
        const auto it = clips_.find(key);
        return it != clips_.end() && it->second.complete;
    }

    void begin(const std::string& key) {
        std::lock_guard<std::mutex> lock(mutex_);
        auto& clip = clips_[key];
        bytes_ -= clip.bytes;
        clip = Clip{};
        clip.last_used_ms = nowMs();
    }

    /// Returns false when the clip would not fit even after eviction; the
    /// caller then keeps passing frames through without caching them.
    bool append(const std::string& key, const av::VideoFrame& frame, size_t raw_bytes,
                const Frame::Packed& packed) {
        const size_t bytes = packed ? packed->bytes : raw_bytes;
        std::lock_guard<std::mutex> lock(mutex_);
        auto it = clips_.find(key);
        if (it == clips_.end()) return false;
        evictFor(bytes, key);
        if (bytes_ + bytes > budget_bytes_) {
            drop(it);
            return false;
        }
        it->second.frames.push_back(packed ? Frame{packed} : Frame{frame});
        it->second.packed += bool(packed);
        it->second.raw_bytes += raw_bytes;
        it->second.bytes += bytes;
        bytes_ += bytes;
        return true;
    }

    void finish(const std::string& key) {
        std::lock_guard<std::mutex> lock(mutex_);
        auto it = clips_.find(key);
        if (it != clips_.end()) it->second.complete = !it->second.frames.empty();
    }

    /// Removes *key*, complete or not. Frames a replay already took stay with it.
    void forget(const std::string& key) {
        std::lock_guard<std::mutex> lock(mutex_);
        auto it = clips_.find(key);
        if (it != clips_.end()) drop(it);
    }

    Parameters status() {
        std::lock_guard<std::mutex> lock(mutex_);
        Parameters clips = Parameters::array();
        size_t count = 0, packed = 0, raw_bytes = 0;
        auto format = [&](size_t n, size_t compressed) -> std::string {
            if (!n) return requested_;
            return !compressed ? "raw" : compressed == n ? "nvjpeg" : "mixed";
        };
        for (const auto& [key, clip] : clips_) {
            count += clip.frames.size();
            packed += clip.packed;
            raw_bytes += clip.raw_bytes;
            clips.push_back(Parameters({{"path", key}, {"frames", clip.frames.size()},
                                        {"bytes", clip.bytes}, {"complete", clip.complete},
                                        {"raw_bytes", clip.raw_bytes},
                                        {"format", format(clip.frames.size(), clip.packed)}}));
        }
        return Parameters({{"clips", clips}, {"bytes", bytes_}, {"budget_bytes", budget_bytes_},
                           {"raw_bytes", raw_bytes}, {"requested_format", requested_},
                           {"cache_format", format(count, packed)}, {"decode_errors", decode_errors.load()}});
    }
};

}  // namespace avp::clipcache
