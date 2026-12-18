#pragma once

#include "../../instance_shared.hpp"
#include "../../avutils.hpp"

#include <atomic>
#include <chrono>
#include <map>
#include <memory>
#include <mutex>
#include <optional>
#include <stdexcept>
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
    /// Device memory this frame added to its clip: whole allocations, as the
    /// driver hands them out, charged to the frame that opened them.
    size_t bytes = 0;
    /// Bitstream and alpha bytes the frame occupies inside those allocations.
    size_t payload = 0;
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

/// What a clip whose frame cannot be compressed becomes.
/// Raw: that frame (a rejected bitstream) or the rest of the clip (any other
/// codec failure) is kept decoded. None: the clip fails and holds nothing.
enum class Fallback { Raw, None };

inline Fallback parseFallback(const std::string& name) {
    if (name == "raw") return Fallback::Raw;
    if (name == "none") return Fallback::None;
    throw std::runtime_error("clip_cache: fallback must be raw or none, not " + name);
}

inline const char* fallbackName(Fallback fallback) { return fallback == Fallback::Raw ? "raw" : "none"; }

/// The playback decoder rejected a bitstream the codec just stored, or the
/// stored bitstream is not a whole JPEG of the frame's size.
struct Rejected : std::runtime_error {
    using std::runtime_error::runtime_error;
};

/// Storing the frame would take device memory the GPU does not have to spare.
struct NoRoom : std::runtime_error {
    using std::runtime_error::runtime_error;
};

/// Clips in device memory, keyed by source path. A take shares the stored
/// frames and only unpacks the image due on the current tick.
struct Clip {
    std::vector<Frame> frames;
    size_t bytes = 0;
    size_t payload_bytes = 0;
    size_t raw_bytes = 0;
    size_t packed = 0;
    bool complete = false;
    int64_t last_used_ms = 0;
};

/// A clip that cannot be held: where its load stopped and why. It holds no
/// frames and no memory; a take of it is refused with this reason.
struct Failure {
    size_t frame = 0;
    std::string error;
};

class ClipCache : public InstanceShared<ClipCache> {
    std::mutex mutex_;
    std::map<std::string, Clip> clips_;
    std::map<std::string, Failure> failed_;
    /// Unset: no fixed budget. The library takes what it needs and only the free
    /// device memory each new slab must leave (headroom_bytes_) bounds it.
    std::optional<size_t> budget_bytes_ = size_t(1024u * 1024u * 1024u);   // a wipe library, not a video server
    size_t headroom_bytes_ = 0;   // vram_headroom_mb of the node filling the cache, for status
    size_t bytes_ = 0;
    std::string requested_ = "raw";
    Fallback fallback_ = Fallback::Raw;

    static int64_t nowMs() {
        return std::chrono::duration_cast<std::chrono::milliseconds>(
            std::chrono::steady_clock::now().time_since_epoch()).count();
    }

    /// Caller holds the lock. Without a fixed budget nothing is ever over it.
    bool overBudget(size_t incoming) const { return budget_bytes_ && bytes_ + incoming > *budget_bytes_; }

    /// Caller holds the lock.
    void drop(std::map<std::string, Clip>::iterator it) {
        bytes_ -= it->second.bytes;
        clips_.erase(it);
    }

    /// Caller holds the lock. Drops whole clips, least recently used first,
    /// never the one being written.
    void evictFor(size_t incoming, const std::string& keep) {
        while (overBudget(incoming)) {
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
    /// Frames the playback decoder rejected while a clip was loading.
    std::atomic<uint64_t> rejections{0};

    void requestFormat(const std::string& format) {
        std::lock_guard<std::mutex> lock(mutex_);
        requested_ = format;
    }

    /// With Fallback::None a clip that does not fit fails instead of evicting
    /// clips loaded before it: a library is held whole or its gaps are named.
    void setFallback(Fallback fallback) {
        std::lock_guard<std::mutex> lock(mutex_);
        fallback_ = fallback;
    }

    /// std::nullopt: no fixed budget (clip_cache budget_mb 0, fallback none only).
    void setBudget(std::optional<size_t> bytes) {
        std::lock_guard<std::mutex> lock(mutex_);
        budget_bytes_ = bytes;
    }

    /// The free device memory the codec leaves on every allocation; reported, not enforced here.
    void setHeadroom(size_t bytes) {
        std::lock_guard<std::mutex> lock(mutex_);
        headroom_bytes_ = bytes;
    }

    /// The cached frames for *key*, or an empty vector when it is not cached.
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

    /// Why *key* cannot be replayed, empty when it can.
    std::string unavailable(const std::string& key) {
        std::lock_guard<std::mutex> lock(mutex_);
        const auto it = clips_.find(key);
        if (it != clips_.end()) return it->second.complete ? std::string() : "still loading";
        const auto failed = failed_.find(key);
        if (failed != failed_.end())
            return "failed to cache at frame " + std::to_string(failed->second.frame) + ": " + failed->second.error;
        return "not cached";
    }

    void begin(const std::string& key) {
        std::lock_guard<std::mutex> lock(mutex_);
        failed_.erase(key);
        auto& clip = clips_[key];
        bytes_ -= clip.bytes;
        clip = Clip{};
        clip.last_used_ms = nowMs();
    }

    /// Returns false when the clip would not fit even after eviction (without
    /// eviction under Fallback::None); the clip is then dropped.
    bool append(const std::string& key, const av::VideoFrame& frame, size_t raw_bytes,
                const Frame::Packed& packed) {
        const size_t bytes = packed ? packed->bytes : raw_bytes;
        std::lock_guard<std::mutex> lock(mutex_);
        auto it = clips_.find(key);
        if (it == clips_.end()) return false;
        if (fallback_ == Fallback::Raw) evictFor(bytes, key);
        if (overBudget(bytes)) {
            drop(it);
            return false;
        }
        it->second.frames.push_back(packed ? Frame{packed} : Frame{frame});
        it->second.packed += bool(packed);
        it->second.raw_bytes += raw_bytes;
        it->second.payload_bytes += packed ? packed->payload : raw_bytes;
        it->second.bytes += bytes;
        bytes_ += bytes;
        return true;
    }

    /// The load of *key* stopped at *frame*: its frames go, the reason stays.
    void fail(const std::string& key, size_t frame, const std::string& error) {
        std::lock_guard<std::mutex> lock(mutex_);
        auto it = clips_.find(key);
        if (it != clips_.end()) drop(it);
        failed_[key] = Failure{frame, error};
    }

    void finish(const std::string& key) {
        std::lock_guard<std::mutex> lock(mutex_);
        auto it = clips_.find(key);
        if (it != clips_.end()) it->second.complete = !it->second.frames.empty();
    }

    /// Removes *key*, complete, loading or failed. Frames a replay already took stay with it.
    void forget(const std::string& key) {
        std::lock_guard<std::mutex> lock(mutex_);
        failed_.erase(key);
        auto it = clips_.find(key);
        if (it != clips_.end()) drop(it);
    }

    Parameters status() {
        std::lock_guard<std::mutex> lock(mutex_);
        Parameters clips = Parameters::array();
        size_t count = 0, packed = 0, raw_bytes = 0, payload = 0;
        auto format = [&](size_t n, size_t compressed) -> std::string {
            if (!n) return requested_;
            return !compressed ? "raw" : compressed == n ? "nvjpeg" : "mixed";
        };
        for (const auto& [key, clip] : clips_) {
            count += clip.frames.size();
            packed += clip.packed;
            raw_bytes += clip.raw_bytes;
            payload += clip.payload_bytes;
            clips.push_back(Parameters({{"path", key}, {"frames", clip.frames.size()},
                                        {"bytes", clip.bytes}, {"payload_bytes", clip.payload_bytes},
                                        {"complete", clip.complete}, {"raw_bytes", clip.raw_bytes},
                                        {"raw_frames", clip.frames.size() - clip.packed},
                                        {"format", format(clip.frames.size(), clip.packed)}}));
        }
        Parameters failed = Parameters::array();
        for (const auto& [key, failure] : failed_)
            failed.push_back(Parameters({{"path", key}, {"frame", failure.frame}, {"error", failure.error}}));
        return Parameters({{"clips", clips}, {"failed_clips", failed}, {"bytes", bytes_},
                           {"payload_bytes", payload},
                           // "fixed": budget_bytes is the cap. "library": no fixed budget, budget_bytes is
                           // null and the cache may grow while every slab leaves headroom_bytes free.
                           {"budget", budget_bytes_ ? "fixed" : "library"},
                           {"budget_bytes", budget_bytes_ ? Parameters(*budget_bytes_) : Parameters(nullptr)},
                           {"headroom_bytes", headroom_bytes_},
                           {"raw_bytes", raw_bytes}, {"raw_frames", count - packed},
                           {"requested_format", requested_}, {"fallback", fallbackName(fallback_)},
                           {"cache_format", format(count, packed)}, {"decode_errors", decode_errors.load()},
                           {"rejections", rejections.load()}});
    }
};

/// How offering one picture to a loading clip went.
enum class Stored {
    Appended,     // in the clip, compressed or raw
    Failed,       // Fallback::None: the clip failed here (ClipCache::fail) and holds nothing
    Dropped,      // Fallback::Raw: over the budget or out of VRAM; the clip is not cached
};

struct StoreResult {
    Stored stored = Stored::Appended;
    bool raw = false;              // appended decoded
    bool codec_failed = false;     // the codec threw something other than a rejection; reopen it
    std::string note;              // what to log, empty when nothing went wrong
};

/// Stores picture *index* of the clip *key* is loading, applying *fallback*.
/// *pack* compresses it (an empty pointer: store it raw); *raw_for_clip* set
/// skips compression for the rest of the clip (Fallback::Raw after a codec
/// failure). A rejection is counted; under Fallback::None no picture is ever
/// stored raw and the cache is never asked to evict for the clip.
template<class Pack>
StoreResult storePicture(ClipCache& cache, const std::string& key, size_t index, const av::VideoFrame& in,
                         size_t raw_bytes, Fallback fallback, bool& raw_for_clip, Pack&& pack) {
    StoreResult result;
    Frame::Packed packed;
    auto fail = [&](const std::string& error) {
        cache.fail(key, index, error);
        result.stored = fallback == Fallback::None ? Stored::Failed : Stored::Dropped;
        result.note = "failed at frame " + std::to_string(index) + ": " + error;
        if (fallback == Fallback::Raw) cache.forget(key);   // a dropped clip leaves no failure behind
        return result;
    };
    if (!raw_for_clip) {
        try {
            packed = pack();
        } catch (const Rejected& e) {
            ++cache.rejections;
            if (fallback == Fallback::None) return fail(e.what());
            result.note = "storing raw frame " + std::to_string(index) + ": " + e.what();
        } catch (const NoRoom& e) {
            return fail(e.what());
        } catch (const std::exception& e) {
            result.codec_failed = true;
            if (fallback == Fallback::None) return fail(e.what());
            raw_for_clip = true;
            result.note = "storing raw from frame " + std::to_string(index) + " through the end: " + e.what();
        }
    }
    if (!cache.append(key, in, raw_bytes, packed)) {
        auto error = std::string("does not fit the cache budget");
        if (fallback == Fallback::None) return fail(error);
        result.stored = Stored::Dropped;
        result.note = error + "; not cached";
        return result;
    }
    result.raw = !packed;
    return result;
}

}  // namespace avp::clipcache
