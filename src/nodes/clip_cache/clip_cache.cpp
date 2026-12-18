#include "../node_common.hpp"
#include "ClipCache.hpp"
#if HAVE_CLIP_NVJPEG
#include "NvjpegCache.hpp"
#endif
#include "../../MultiEventWait.hpp"
#include "../../mixer/primitives/ClipScrub.hpp"
#include "../../mixer/primitives/MonotonicClock.hpp"
#include "../../mixer/primitives/TakeClock.hpp"
#include "../../mixer/primitives/TickGrid.hpp"

extern "C" {
#include <libavutil/imgutils.h>
#include <libavutil/hwcontext.h>
}

#include <chrono>
#include <mutex>
#include <optional>
#include <thread>

/// Replay a short clip from GPU memory, filling the cache on a loading pass.
///
/// The node runs for the life of the graph; nothing is created, started or
/// stopped for a take. "load" <path> reads that clip from the decode chain
/// upstream into the cache; "play" <path> replays a cached clip from its first
/// frame; "scrub" replays one at the frame a schedule shows on each tick (the
/// lever's wipe); "stop" ends a replay; "forget" <path> drops a clip, cached or
/// loading. Between clips the thread waits on its events.
///
/// A load ends when the decode chain's end-of-stream marker arrives (realtime
/// passes it on with forward_eof), and on nothing else: a producer stalled for
/// seconds looks exactly like the end of a clip to anyone timing the silence.
/// The marker says the chain ended, not that every frame got here, so whoever
/// asked for the load compares the frame count with the decoder's.
///
/// A replay is stamped on the output tick grid from the tick after it was
/// armed and each frame is pushed when its tick begins, so a clocked compositor
/// downstream matches frame k to tick T0+k with its whole deadline to draw it,
/// and rejects anything stamped before the arm with one reset. A scrub pushes
/// every tick `scrub_delay_ms` after it begins, nearer the compositor's
/// deadline, so a change of the schedule reaches an earlier tick; a change
/// applies from its floor on (avp::mixer::RampHistory), so the ticks before it
/// show what the program and the keys see there.
static constexpr int IDLE_WAKE_MS = 200;

class ClipCacheNode : public NodeSISO<av::VideoFrame, av::VideoFrame>,
                      public IInputsObjects, public IReturnsObjects,
                      public IFrameRateSource, public ITimeBaseSource {
protected:
    std::shared_ptr<avp::clipcache::ClipCache> cache_;
    avp::clipcache::Fallback fallback_ = avp::clipcache::Fallback::Raw;
    bool raw_for_clip_ = false;
#if HAVE_CLIP_NVJPEG
    bool compress_ = false;
    std::shared_ptr<avp::clipcache::NvjpegCache> codec_;
    avp::clipcache::NvjpegCache::Arena arena_;   // slabs of the clip being loaded
#endif
    av::Rational fps_{60, 1};
    avp::mixer::TickGrid grid_{av::Rational(60, 1)};
    Event wake_;                               // a play or load request
    std::unique_ptr<MultiEventWait> events_;   // a frame from upstream or wake_

    // Both the node thread and setObject() touch the state below. Holding the
    // mutex across a frame push makes a stop and a push exclusive: no frame is
    // pushed after stop returns, so the downstream reset that follows a stop
    // sees only frames stamped before it.
    std::mutex mutex_;
    std::string loading_key_;                  // clip being read from upstream, empty when none
    size_t loaded_frames_ = 0;
    int logged_first_ = 0;
    std::string key_;                          // clip being replayed
    std::vector<avp::clipcache::Frame> playback_;
    std::vector<int64_t> offsets_;             // each frame's elapsedNs()
    int64_t length_ns_ = 0;
    size_t index_ = 0;
    int64_t start_tick_ = 0;
    bool playing_ = false;
    // Scrubbing: the frame on each tick is the one the schedule's progress shows there.
    bool scrub_ = false;
    avp::mixer::RampHistory schedule_;
    size_t scrub_frame_ = 0;                   // the frame pushed last
    int64_t next_tick_ = 0;
    int64_t scrub_delay_ns_ = 0;
    uint64_t scrub_late_ = 0;                  // ticks pushed too late, skipped

    static size_t frameBytes(const av::VideoFrame& frame) {
        const AVFrame* raw = frame.raw();
        if (!raw) return 0;
        if (raw->hw_frames_ctx && raw->hw_frames_ctx->data) {
            auto* ctx = (AVHWFramesContext*)raw->hw_frames_ctx->data;
            const int size = av_image_get_buffer_size(ctx->sw_format, ctx->width, ctx->height, 1);
            return size > 0 ? (size_t)size : 0;
        }
        const int size = av_image_get_buffer_size((AVPixelFormat)raw->format, raw->width, raw->height, 1);
        return size > 0 ? (size_t)size : 0;
    }

    /// Nanoseconds from the clip's first frame to frame *index*, from the
    /// timestamps the frames were decoded with.
    int64_t elapsedNs(size_t index) {
        if (index == 0 || index >= playback_.size()) return 0;
        const av::Timestamp first = playback_.front().pts(), current = playback_[index].pts();
        if (!first.isValid() || !current.isValid())
            return grid_.time((int64_t)index);   // no timestamps: fall back to the output grid
        return rescaleTS(addTS(current, negateTS(first)), {1, 1000000000}).timestamp();
    }

    /// Caller holds mutex_. The load of loading_key_ is over, whole or not.
    void endLoad() {
        loading_key_.clear();
        loaded_frames_ = 0;
#if HAVE_CLIP_NVJPEG
        arena_.reset();   // its frames hold their slabs; nothing else may
#endif
    }

    /// Caller holds mutex_.
    void finishLoad() {
        cache_->finish(loading_key_);
        logstream << "clip_cache: cached " << loaded_frames_ << " frame(s) of " << loading_key_;
        endLoad();
    }

    void load(const std::string& key) {
        if (!cache_->take(key).empty()) {
            logstream << "clip_cache: " << key << " is already cached";
            return;
        }
        std::lock_guard<std::mutex> lock(mutex_);
        endLoad();
        loading_key_ = key;
        logged_first_ = 0;
        raw_for_clip_ = false;
        cache_->begin(key);
        logstream << "clip_cache: loading " << key;
        wake_.signal();
    }

    /// Replays cached `clip` from the first tick still ahead: from its first frame
    /// on, or (`scrub` set) at the frame that schedule shows on each tick.
    void arm(const std::string& clip, std::optional<avp::mixer::RampNs> scrub) {
        std::vector<avp::clipcache::Frame> frames = cache_->take(clip);
        if (frames.empty()) throw Error("clip_cache: cannot replay " + clip + ": " + cache_->unavailable(clip));
        std::lock_guard<std::mutex> lock(mutex_);
        playback_ = std::move(frames);
        key_ = clip;
        offsets_.resize(playback_.size());
        for (size_t i = 0; i < playback_.size(); ++i) offsets_[i] = elapsedNs(i);
        length_ns_ = avp::mixer::clipLengthNs(offsets_, grid_.time(1));
        index_ = 0;
        start_tick_ = next_tick_ = grid_.atOrBefore(avp::mixer::monotonicNs()) + 1;   // the first tick still ahead
        scrub_ = scrub.has_value();
        if (scrub_) schedule_ = avp::mixer::RampHistory(*scrub);
        scrub_frame_ = 0;
        playing_ = true;
        wake_.signal();
        logstream << "clip_cache: " << (scrub_ ? "scrubbing " : "replaying ") << playback_.size()
                  << " cached frame(s) of " << clip << " from tick " << start_tick_;
    }

    /// True when a replay frame was pushed or the thread should come back at once.
    bool replay() {
        std::unique_lock<std::mutex> lock(mutex_);
        if (!playing_) return false;
        if (!scrub_ && index_ >= playback_.size()) {
            playing_ = false;
            playback_.clear();
            logstream << "clip_cache: finished replaying " << key_;
            return false;
        }
        const int64_t now = avp::mixer::monotonicNs();
        // A scrub never ends: parked at either end it pushes that frame on every tick, and after
        // a stall it goes on from the tick due now instead of pushing the ones it missed.
        const int64_t tick = scrub_ ? std::max(next_tick_, grid_.atOrBefore(now - scrub_delay_ns_))
                                    : start_tick_ + grid_.nearestIndex(elapsedNs(index_));
        const int64_t due = grid_.time(tick) + (scrub_ ? scrub_delay_ns_ : 0);
        if (now < due) {
            lock.unlock();
            std::this_thread::sleep_for(std::chrono::nanoseconds(std::min<int64_t>(due - now, grid_.time(1))));
            return true;
        }
        const size_t frame = scrub_ ? avp::mixer::frameAt(offsets_, length_ns_,
                                          avp::mixer::rampAt(schedule_, grid_.time(tick)), grid_)
                                    : index_;
        if (auto out = picture(frame)) {
            out->setTimeBase(timeBase());
            out->setPts(av::Timestamp(tick, timeBase()));
            out->setComplete(true);
            // Never block a stop behind a full consumer queue.
            this->sink_->put(*out, true);
        }
        if (scrub_) {
            scrub_late_ += uint64_t(tick - next_tick_);
            next_tick_ = tick + 1;
            scrub_frame_ = frame;
        } else {
            ++index_;
        }
        return true;
    }

    std::optional<av::VideoFrame> picture(size_t frame) {
        const auto& stored = playback_[frame];
        auto* packed = std::get_if<avp::clipcache::Frame::Packed>(&stored.data);
        if (!packed) return stored.picture();
        try {
            return (*packed)->decode();
        } catch (const std::exception& e) {
            ++cache_->decode_errors;
            logstream << "clip_cache: " << key_ << " frame " << frame << " failed: " << e.what();
        }
        // Never repeat a stale graphic or hold the clock on a decode error.
        // Generate a transparent image with this tick's properties. If the
        // CUDA context itself failed, let the compositor miss this tick.
        try {
            return (*packed)->decode(true);
        } catch (const std::exception& e) {
            logstream << "clip_cache: transparent fallback failed: " << e.what();
            return std::nullopt;
        }
    }

    static avp::mixer::RampNs schedule(const Parameters& value) {
        return {value.at("start_ns").get<int64_t>(), value.at("duration_ns").get<int64_t>(),
                value.at("floor_ns").get<int64_t>(), value.at("ceiling_ns").get<int64_t>()};
    }

public:
    using NodeSISO::NodeSISO;

    av::Rational frameRate() override { return fps_; }
    av::Rational timeBase() override { return {fps_.getDenominator(), fps_.getNumerator()}; }

    void process() override {
        if (replay()) return;

        // The frame leaves the edge under the mutex, so it is either dropped before a
        // load is accepted or belongs to that load, never taken before and stored after.
        std::unique_lock<std::mutex> lock(mutex_);
        av::VideoFrame in;
        if (!this->source_->tryGet(in, 0)) {
            lock.unlock();
            events_->wait(IDLE_WAKE_MS);
            return;
        }
        if (loading_key_.empty()) return;   // upstream only runs to fill the cache; nothing here is on air
        if (isEofMarker(in)) {
            finishLoad();   // without a single picture the clip stays incomplete
            return;
        }
        // A picture is anything with real dimensions and a timestamp; the
        // completeness flag is not reliable across every producer.
        const bool picture = in.raw() && in.width() > 0 && in.height() > 0 && in.pts().isValid();
        if (loaded_frames_ == 0 && logged_first_ < 3) {
            ++logged_first_;
            logstream << "clip_cache: input frame " << in.width() << "x" << in.height()
                      << " pts_valid=" << in.pts().isValid() << " complete=" << in.isComplete()
                      << " -> " << (picture ? "picture" : "ignored");
        }
        if (!picture) return;
        auto pack = [&]() -> avp::clipcache::Frame::Packed {
#if HAVE_CLIP_NVJPEG
            if (compress_) return avp::clipcache::NvjpegCache::pack(codec_, in, arena_);
#endif
            return {};
        };
        const auto result = avp::clipcache::storePicture(*cache_, loading_key_, loaded_frames_, in, frameBytes(in),
                                                         fallback_, raw_for_clip_, pack);
#if HAVE_CLIP_NVJPEG
        if (result.codec_failed) codec_.reset();
#endif
        if (!result.note.empty()) logstream << "clip_cache: " << loading_key_ << ": " << result.note;
        if (result.stored != avp::clipcache::Stored::Appended) {
            // Failed: the clip holds nothing and a take of it is refused with the reason
            // (status failed_clips). Dropped: it is not cached. Either way the rest of the
            // clip passes by, and the end marker finds no load.
            logstream << "clip_cache: " << (result.stored == avp::clipcache::Stored::Failed ? "FAILED " : "dropped ")
                      << loading_key_ << " after " << loaded_frames_ << " frame(s)";
            endLoad();
            return;
        }
        ++loaded_frames_;
        if (loaded_frames_ % 16 == 0)
            logstream << "clip_cache: " << loaded_frames_ << " frame(s) so far of " << loading_key_;
    }

    /// A clip still loading when the node goes away never reached its end: it is
    /// dropped, not completed.
    ~ClipCacheNode() override {
        if (!loading_key_.empty() && cache_) {
            logstream << "clip_cache: torn down while loading " << loading_key_ << " after "
                      << loaded_frames_ << " frame(s); dropping the partial clip";
            cache_->forget(loading_key_);
        }
    }

    void setObject(const std::string key, const Parameters& value) override {
        if (key == "play") {
            arm(value.get<std::string>(), std::nullopt);
        } else if (key == "scrub") {
            // {"path"?, "start_ns", "duration_ns", "floor_ns", "ceiling_ns"}: the schedule
            // (avp::mixer::RampNs, on the output's clock) whose progress picks each tick's frame;
            // with "path" it arms that clip, without it the schedule changes from its floor on.
            if (value.contains("path")) {
                arm(value.at("path").get<std::string>(), schedule(value));
            } else {
                std::lock_guard<std::mutex> lock(mutex_);
                schedule_.change(schedule(value));
            }
        } else if (key == "stop") {
            std::lock_guard<std::mutex> lock(mutex_);
            if (!playing_) return;
            logstream << "clip_cache: stopped replaying " << key_ << " at frame " << (scrub_ ? scrub_frame_ : index_);
            playing_ = scrub_ = false;
            playback_.clear();
        } else if (key == "load") {
            load(value.get<std::string>());
        } else if (key == "forget") {
            const std::string clip = value.get<std::string>();
            std::lock_guard<std::mutex> lock(mutex_);
            if (loading_key_ == clip) endLoad();
            cache_->forget(clip);
            logstream << "clip_cache: forgot " << clip;
        } else {
            throw Error("clip_cache: unknown object key: " + key);
        }
    }

    /// "status": the cache's, plus "loading", the clip being read ("" when none: a load
    /// that ended shows there and in its clip's "complete"), "playing" and "start_tick",
    /// the output tick of the last replay's first frame, which is where that replay's
    /// output begins; "length_ns", that clip's length; "scrub", whether it is scrubbed,
    /// "scrub_delay_ns" and "scrub_late", the ticks a scrub pushed too late and skipped.
    Parameters getObject(const std::string key) override {
        if (key != "status") throw Error("clip_cache: unknown object key: " + key);
        // Locked before the cache is read: finishLoad() completes the clip and clears
        // loading_key_ under mutex_, and a reader between the two would see a load that
        // ended with its clip incomplete.
        std::lock_guard<std::mutex> lock(mutex_);
        Parameters status = cache_->status();
        status["loading"] = loading_key_;
        status["playing"] = playing_;
        status["start_tick"] = start_tick_;
        status["length_ns"] = length_ns_;
        status["scrub"] = scrub_;
        status["scrub_delay_ns"] = scrub_delay_ns_;
        status["scrub_late"] = scrub_late_;
        return status;
    }

    static std::shared_ptr<ClipCacheNode> create(NodeCreationInfo& nci) {
        const Parameters& params = nci.params;
        auto r = NodeSISO<av::VideoFrame, av::VideoFrame>::createCommon<ClipCacheNode>(nci.edges, params);
        r->cache_ = InstanceSharedObjects<avp::clipcache::ClipCache>::get(
            nci.instance, params.value("cache", std::string("clips")));
        const std::string format = params.value("cache_format", "raw");
        if (format != "raw" && format != "nvjpeg")
            throw Error("clip_cache: cache_format must be raw or nvjpeg");
        r->cache_->requestFormat(format);
        // "none": a clip that cannot be held compressed fails whole (status failed_clips) and
        // is refused at its take; nothing is ever kept raw and no clip is evicted for another.
        r->fallback_ = avp::clipcache::parseFallback(params.value("fallback", std::string("raw")));
        if (r->fallback_ == avp::clipcache::Fallback::None && format != "nvjpeg")
            throw Error("clip_cache: fallback none requires cache_format nvjpeg");
        r->cache_->setFallback(r->fallback_);
#if HAVE_CLIP_NVJPEG
        r->compress_ = format == "nvjpeg";
        r->arena_.headroom_bytes = size_t(params.value("vram_headroom_mb", 0.0) * 1048576.0);
        if (r->compress_) r->cache_->setHeadroom(r->arena_.headroom_bytes);
#else
        if (format == "nvjpeg" && r->fallback_ == avp::clipcache::Fallback::None)
            throw Error("clip_cache: fallback none requires a build with nvJPEG support");
        if (format == "nvjpeg") logstream << "clip_cache: built without nvJPEG support, using raw";
#endif
        if (params.count("fps")) r->fps_ = parseRatio(params["fps"]);
        r->grid_ = avp::mixer::TickGrid(r->fps_);
        const double scrub_delay_ms = params.value("scrub_delay_ms", 0.0);
        if (!(scrub_delay_ms >= 0)) throw Error("clip_cache: scrub_delay_ms must be >= 0");
        r->scrub_delay_ns_ = int64_t(scrub_delay_ms * 1e6);
        if (params.count("budget_mb")) {
            const double budget_mb = params["budget_mb"].get<double>();
            if (!(budget_mb >= 0)) throw Error("clip_cache: budget_mb must be >= 0");
            // 0 under fallback none: no fixed budget. The library takes what it needs and every
            // allocation must leave vram_headroom_mb of the device free, or its clip fails.
            if (budget_mb == 0 && r->fallback_ != avp::clipcache::Fallback::None)
                throw Error("clip_cache: budget_mb 0 (the library's own size) requires fallback none");
            r->cache_->setBudget(budget_mb == 0 ? std::nullopt
                                                : std::optional<size_t>(size_t(budget_mb * 1024.0 * 1024.0)));
        }
        // End-of-stream markers from the decode chain are clip boundaries, not this
        // node's end; forwarding one would end the compositor's clip input.
        r->auto_eof_ = false;
        r->events_ = make_unique<MultiEventWait>(
            std::vector<Event*>{&r->edgeSource()->edge()->producedEvent(), &r->wake_});
        // "url" names the clip the decode chain delivers when the group holding
        // both starts, which is how a preload without a running node fills the cache.
        const std::string url = params.value("url", std::string());
        if (!url.empty()) r->load(url);
        return r;
    }
};

DECLNODE(clip_cache, ClipCacheNode);
