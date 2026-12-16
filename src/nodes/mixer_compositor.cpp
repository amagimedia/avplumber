#include "hwaccel/cuda_rect_compositor.hpp"
#include "../frame_alpha_mode.hpp"
#ifdef HAVE_CUDA_VMM_IPC
#include "hwaccel/CudaVmmFrames.hpp"
#endif
#include "hwaccel/cuda_stream.hpp"
#include "hwaccel/yuva_pool.hpp"
#include "../decoder_surfaces.hpp"
#include "../mixer/Playout.hpp"
#include "../mixer/primitives/MonitorPeerDemand.hpp"
#include "../mixer/Retirement.hpp"
#include "../mixer/primitives/MixerState.hpp"
#include "../mixer/primitives/MonotonicClock.hpp"
#include "../mixer/primitives/TickTimes.hpp"
#include "../mixer/primitives/held_picture.hpp"
#include "../mixer/primitives/layer_fades.hpp"
#include "../mixer/primitives/layer_move.hpp"
#include "../mixer/primitives/layer_zoom.hpp"
#include "../mixer/primitives/source_picture.hpp"

#include <algorithm>
#include <array>
#include <atomic>
#include <cstdint>
#include <exception>
#include <iomanip>
#include <memory>
#include <mutex>
#include <optional>
#include <sstream>
#include <string>
#include <utility>
#include <vector>
#include "../ClockOrigin.hpp"

/// The mixer's clocked compositor: the scene slots, the wipe overlay, with `aux_mode` the AUX
/// buses, and with `flatten` a flattened scene: an AUX bus whose canvas is an alpha layer
/// (yuva_frame.hpp) of the scene's own size, composed only where its layers are, which every
/// consumer of the scene then draws as one layer. Live, monotonic-PTS inputs go through a shared Playout, which picks each input's
/// frame for every `fps` output tick; prewarm, warm resets and staged compositions (an AUX
/// bus's, and a scene slot's while it is drawing) are controlled here.
class MixerCompositor : public CudaRectCompositor,
                        public IInputReset,
                        public IReturnsObjects,
                        public IFlushable {
    std::optional<Parameters> pending_composition_;
    std::optional<Parameters> staged_composition_; // render thread only; latest request replaces it
    avp::mixer::SourceMask staged_mask_;
    // A drawing scene slot warms its staged composition's inputs beside the drawn ones (render thread).
    avp::mixer::SourceMask staging_inputs_;
    int64_t staged_deadline_ns_ = 0;
    // `silent_input_ms`, 0 for off: an input read for this long without giving a frame, of which
    // the playout has no picture, is silent (Playout::markSilent): no tick and no scene load waits
    // for it. A scene slot's default is the time a staged load waits, so a dead or restarting
    // source in a scene, drawn or faded off, costs a cold cut that long once and a warm cut
    // nothing; every other node waits as before unless it is given a value.
    int64_t silent_input_ns_ = 0;
    // When each input last gave a frame, or began to be read (render thread).
    std::vector<int64_t> heard_ns_;
    avp::mixer::SourceMask heard_watched_;      // the inputs read by the previous pass
    std::vector<int64_t> silent_logged_ns_;     // per input: at most one line in ten seconds
    std::optional<int64_t> silence_due_ns_;     // when the next input still waited for turns silent
    // `never_ends` (Playout::setNeverEnds): the output goes on when every input drawn has ended.
    // Whether they have now (render thread), and how often that came about, for the status.
    bool inputs_ended_ = false;
    std::atomic<uint64_t> outlived_ends_{0};
    std::atomic<bool> composition_preparing_{false};
    std::string composition_error_; // protected by layers_mutex_
    std::string composition_revision_; // of the composition being drawn; protected by layers_mutex_
    // The slot's layer zoom (layer_zoom.hpp): set with its composition, on the render thread; the
    // take's on-air message waits under layers_mutex_ until the render thread takes it.
    avp::mixer::SlotZoom zoom_;
    std::optional<std::pair<uint64_t, int64_t>> zoom_on_air_;   // (generation, start_ns), layers_mutex_
    Parameters zoom_status_;                                     // published, under layers_mutex_
    int64_t zoom_error_logged_ns_ = 0;
    // The slot's move transition (layer_move.hpp): set with its composition, drawn on the render
    // thread from the mixer's published take clock (`mixer`, the keyer's source of it too).
    avp::mixer::SlotMove move_;
    std::shared_ptr<avp::mixer::MixerState> mixer_;
    Parameters move_status_;                                     // published, under layers_mutex_
    bool aux_ = false;
    // `flatten`: the frames it draws into, and what the status tells of them.
    std::shared_ptr<avp::mixer::YuvaPool> flat_pool_;
    std::shared_ptr<std::atomic<uint64_t>> flat_pool_exhausted_ = std::make_shared<std::atomic<uint64_t>>(0);
    std::vector<avp::mixer::RectViewport> content_rects_;   // render thread: where the last frame drew, merged
    // `flatten`, render thread: the frame last handed on, and what it was drawn from. A tick whose
    // layers and member pictures are those again hands the same frame on (unchangedOutput): a combo
    // of stills, or of clips that stand, costs no draw, and its consumers see an unchanged buffer.
    bool reuse_unchanged_ = true;
    av::VideoFrame flat_last_;
    std::vector<DrawOp> flat_ops_;                       // compared, their `src` never read
    std::vector<avp::mixer::HeldPicture> flat_sources_;  // per op with a source, in order
    // `consumers`: the subscriptions of everything that may draw this flattened scene. While none
    // is enabled no tick is drawn; the playout goes on, so the first tick a consumer asks for
    // finds its members' frames. Empty: drawn every tick.
    std::vector<std::shared_ptr<avp::mixer::FrameSubscription>> consumers_;
    bool flat_idle_ = false;
    uint64_t flat_rendered_ = 0, flat_reused_ = 0, flat_idle_ticks_ = 0;                        // render thread
    uint64_t published_rendered_ = 0, published_reused_ = 0, published_idle_ticks_ = 0;         // playout_stats_mutex_
    bool published_idle_ = false;

    bool flatWanted() const {
        return consumers_.empty() ||
               std::any_of(consumers_.begin(), consumers_.end(), [](const auto &c) { return c->enabled(); });
    }
    /// What an idle flattened scene must not keep: its last frame (a pool buffer) and its members' frames.
    void dropFlatFrames() {
        flat_last_ = av::VideoFrame();
        flat_ops_.clear();
        flat_sources_.clear();
        draw_.ensureDevice();
        finishPreviousDraw();
    }
    std::string published_rects_;            // under playout_stats_mutex_, like the counters
    uint64_t published_alpha_skipped_ = 0;   // CudaRectDraw::alphaLayersSkipped(), every mode
    // Named scene items' fade state (layer_fades.hpp): the whole map, whatever this node draws;
    // under layers_mutex_. Resolved into each layer's opacity at the start of every tick.
    avp::mixer::LayerFades layer_fades_;
    std::shared_ptr<avp::mixer::MonitorPeerDemand> peer_demand_;
    int64_t peer_session_ = 0;            // render thread, stamped onto its output
    bool first_peer_frame_ = true;
    avp::mixer::SourceMask peer_ended_inputs_;
    std::atomic<uint64_t> output_drops_{0};
    int64_t no_canvas_logged_ns_ = 0;
    // Set by `reset_counters`; the output thread zeroes its counters before its next tick.
    std::atomic<bool> reset_counters_{false};
    // Playout counters snapshotted every 60 frames for the status object; the
    // control thread never touches playout_ itself.
    std::mutex playout_stats_mutex_;
    std::vector<std::array<uint64_t, 3>> playout_stats_published_;   // repeats, discarded, overflow
    uint64_t published_missed_deadlines_ = 0;
    uint64_t published_frames_ = 0;
    avp::SyncTrace sync_trace_;   // per tick: which input frames it showed, when AVP_SYNC_TRACE=1
    // Where each drawn tick's time went, for the status object: the whole draw; its two halves,
    // queueing it (our work and the CUDA library's locking) and waiting for the GPU; and the
    // wait for room downstream. Counted on the output thread, published with the counters above.
    struct TickTiming {
        avp::mixer::TickTimes draw, issue, gpu_wait, downstream;
        explicit TickTiming(int64_t period_ns = 0)
            : draw(period_ns), issue(period_ns), gpu_wait(period_ns), downstream(period_ns) {}
    };
    TickTiming timing_, published_timing_;

    static Parameters timesObject(const avp::mixer::TickTimes &times) {
        Parameters counts = Parameters::array();
        for (const auto count : times.counts()) counts.push_back(count);
        return {{"counts", counts}, {"count", times.count()},
                {"mean_ms", times.count() ? static_cast<double>(times.sumNs()) / 1e6 / static_cast<double>(times.count()) : 0.0},
                {"max_ms", static_cast<double>(times.maxNs()) / 1e6},
                {"recent", times.recentCount()},
                {"p95_ms", static_cast<double>(times.recentQuantileNs(0.95)) / 1e6},
                {"p99_ms", static_cast<double>(times.recentQuantileNs(0.99)) / 1e6}};
    }

    avp::mixer::SourceMask prewarm_inputs_;   // under masks_mutex_
    std::vector<size_t> released_inputs_;     // under masks_mutex_; see "release_input"
    const InstanceData *instance_ = nullptr;  // for the show's decoder counters in `status`
    std::pair<avp::mixer::SourceMask, avp::mixer::SourceMask> inputMasks() const {
        std::lock_guard<std::mutex> lock(masks_mutex_);
        return {active_inputs_, prewarm_inputs_};
    }

    std::unique_ptr<avp::mixer::Playout<av::VideoFrame>> playout_;
    av::Rational frame_rate_{0, 1};
    std::atomic<uint64_t> input_generation_{0};
    std::atomic<int64_t> input_valid_from_ns_{0};
    std::atomic<bool> preserve_warm_input_{false};
    uint64_t applied_generation_ = 0;
    avp::mixer::SourceMask applied_active_mask_;
    avp::mixer::SourceMask applied_prewarm_mask_;

    // The inputs whose edges may hold frames: all of them until an edge was seen empty, then
    // the ones whose edge has signalled since. A pass takes frames from these only, so a wake
    // for one source's frame does not touch every other source's queue.
    std::vector<char> may_hold_frames_;
    std::vector<uint32_t> signalled_;
    bool waited_ = false;   // the last thing the previous pass did was wait for input
    // 0: the output thread is woken by every frame a source gives. Above 0: it sleeps until
    // the next deadline, a control change, or this many milliseconds, and then takes in
    // whatever the sources have queued. The playout draws a tick at its deadline and no
    // sooner, so with many sources the first only wakes the thread to move frames from one
    // queue to another, thousands of times a second. The edges must hold what arrives
    // within one interval.
    int input_poll_ms_ = 0;
    std::unique_ptr<MultiEventWait> control_wait_;   // stop() and control changes, no source
    uint64_t input_passes_ = 0, published_input_passes_ = 0;
    void noteSignalled() {
        for (const uint32_t i : signalled_)
            if (i < may_hold_frames_.size()) may_hold_frames_[i] = 1;
    }
    void waitForFrames(int timeout_ms = -1) {
        if (input_poll_ms_ > 0) {
            control_wait_->wait(timeout_ms < 0 ? -1 : std::min(timeout_ms, input_poll_ms_));
            return;
        }
        this->waitForInput(timeout_ms, signalled_);
        noteSignalled();
        waited_ = true;
    }
    /// Wakes the output thread to apply a control change, whichever way it waits.
    void wake() { stop_event_.signal(); }

    // Where the output thread's time went since it took up the previous tick; a skipped tick logs it.
    int64_t taken_up_ns_ = 0;            // when the previous tick's decision was taken
    int64_t compose_ns_ = 0;             // that tick's draw
    int64_t put_ns_ = 0;                 // and its wait for room downstream
    int64_t longest_input_wait_ns_ = 0;
    int64_t skip_logged_ns_ = 0;         // at most one line a second
    int64_t skips_unlogged_ = 0;

    /// One line for output frames that were never composed. Called with a decision pending,
    /// before its draw replaces the previous tick's timings.
    void logSkippedTicks(int64_t tick) {
        const int64_t now = avp::mixer::monotonicNs();
        if (const int64_t skipped = playout_->skippedByPending()) {
            std::ostringstream cause;
            cause << std::fixed << std::setprecision(1) << "skipped " << skipped
                  << " tick(s) before tick " << tick << ": " << (now - taken_up_ns_) / 1e6
                  << " ms since the previous tick was taken up; its draw took " << compose_ns_ / 1e6
                  << " ms, its wait for room downstream " << put_ns_ / 1e6
                  << " ms, the longest wait for input since " << longest_input_wait_ns_ / 1e6 << " ms";
            if (const auto input = playout_->heldBackBy()) cause << "; held back by input " << *input;
            avp::timeline::mark(cause.str());   // every one: the log below is limited to one a second
            if (now - skip_logged_ns_ < 1000000000) {
                skips_unlogged_ += skipped;
            } else {
                std::ostringstream line;
                line << "mixer_compositor: " << cause.str();
                if (skips_unlogged_) line << " (" << skips_unlogged_ << " more since the last line, not logged)";
                logstream << line.str();
                skip_logged_ns_ = now;
                skips_unlogged_ = 0;
            }
        }
        taken_up_ns_ = now;
        compose_ns_ = put_ns_ = longest_input_wait_ns_ = 0;
    }

    void composite(av::Timestamp pts, const std::vector<const av::VideoFrame *> &sources,
                   const av::VideoFrame *metadata_src) {
        const int64_t started = avp::mixer::monotonicNs();
        av::VideoFrame frame;
        try {
            frame = compose(pts, sources, metadata_src);
        } catch (const avp::mixer::NoCanvasFrame &e) {
            // A full device costs this tick, not the output: a node that ended would stay dark.
            ++output_drops_;
            if (started - no_canvas_logged_ns_ > 1000000000) {
                no_canvas_logged_ns_ = started;
                logstream << "Warning: tick dropped, no canvas frame: " << e.what();
            }
            return;
        }
        if (!aux_ && !composition_revision_.empty())
            av_dict_set(&frame.raw()->metadata, "avp.mixer.scene", composition_revision_.c_str(), 0);
        if (flat_pool_) {
            // compose() gave the frame a member's properties; what it is, it says itself.
#if AVP_HAVE_FRAME_ALPHA_MODE
            frame.raw()->alpha_mode = AVALPHA_MODE_PREMULTIPLIED;
#endif
            av_dict_set(&frame.raw()->metadata, avp::mixer::kAlphaRectsKey,
                        avp::mixer::formatViewports(content_rects_).c_str(), 0);
            flat_last_ = frame;
        }
        const int64_t composed = avp::mixer::monotonicNs();
        {
            avp::timeline::Scope put("put downstream");
            if (peer_demand_ && av_dict_set_int(&frame.raw()->metadata, peer_demand_->frame_key, peer_session_, 0) < 0)
                throw Error("mixer_compositor: cannot identify the monitor frame");
            if (!this->sink_->put(frame, aux_)) ++output_drops_;
            else if (peer_demand_) first_peer_frame_ = false;
        }
        compose_ns_ = composed - started;
        put_ns_ = avp::mixer::monotonicNs() - composed;
        timing_.draw.add(compose_ns_);
        timing_.issue.add(issue_ns_);
        timing_.gpu_wait.add(gpu_wait_ns_);
        timing_.downstream.add(put_ns_);
    }

    void auxInputs(avp::mixer::SourceMask active, avp::mixer::SourceMask preparing = {}) {
        const bool deliver = !peer_demand_ || peer_session_;
        const auto keep = active | preparing;
        for (size_t i = 0; i < subscriptions_.size(); ++i) {
            if (!deliver || !keep.test(i)) subscriptions_[i]->enable(false);
            if (!keep.test(i)) source_edges_[i]->clear();
            // Promote a warmed input without discarding its eligible frames.
            playout_->setPrewarm(i, keep.test(i));
            playout_->setActive(i, active.test(i));
            playout_->setPrewarm(i, preparing.test(i));
            if (deliver && !stopping_ && keep.test(i)) subscriptions_[i]->enable(true);
        }
        std::lock_guard<std::mutex> lock(masks_mutex_);
        sent_eof_ = false;
        active_inputs_ = applied_active_mask_ = active;
        prewarm_inputs_ = applied_prewarm_mask_ = preparing;
    }

    /// How long a staged composition waits for its new inputs: its own `stage_timeout_ms`, else
    /// two playout latencies and at least 250 ms.
    int64_t stageTimeoutNs(const Parameters &value) const {
        if (value.contains("stage_timeout_ms")) return int64_t(value.at("stage_timeout_ms").get<double>() * 1e6);
        return std::max<int64_t>(250000000, 2 * playout_->latencyNs());
    }

    void logSilent(size_t input, int64_t now_ns, const char *how) {
        if (silent_logged_ns_.size() != source_edges_.size()) silent_logged_ns_.assign(source_edges_.size(), 0);
        if (silent_logged_ns_[input] && now_ns - silent_logged_ns_[input] < 10000000000) return;
        silent_logged_ns_[input] = now_ns;
        logstream << "mixer_compositor: input " << input << " " << how
                  << ": no tick or scene load waits for it until it gives a frame";
    }

    /// The passes that take frames in call this with the inputs they read; a pass that reads none
    /// (nothing to draw, an output that ended) calls it with none, so an input read again later
    /// starts its silence anew instead of counting the time nobody listened.
    void watchInputs(avp::mixer::SourceMask watched, int64_t now_ns) {
        if (heard_ns_.size() != source_edges_.size()) heard_ns_.assign(source_edges_.size(), now_ns);
        for (size_t i = 0; i < source_edges_.size(); ++i)
            if (watched.test((int)i) && !heard_watched_.test((int)i)) heard_ns_[i] = now_ns;
        heard_watched_ = watched;
    }

    /// After a pass took in what the inputs had: an input read for `silent_input_ms` without a
    /// frame, with no picture held or queued, is dead or stalled (a graphic that never connected,
    /// a feed whose group restarts every two seconds and gives one frame each time). It becomes
    /// silent in the playout: the tick being waited for is drawn without it, and so is every scene
    /// loaded later, until its next frame shows at that frame's own tick. An input with a picture
    /// is never waited for, it repeats, so this takes nothing off the screen. The inputs a staged
    /// load is warming are left to that load's own timeout, whose outcome (the new layout, or the
    /// previous one kept) must not depend on which of two equal waits ends first.
    void markSilentInputs(avp::mixer::SourceMask watched, int64_t now_ns) {
        silence_due_ns_.reset();
        if (silent_input_ns_ <= 0) return;
        if (staged_composition_) watched &= ~(staged_mask_ & ~applied_active_mask_);
        for (size_t i = 0; i < source_edges_.size(); ++i) {
            if (!watched.test((int)i) || playout_->silent(i) || playout_->released(i) || playout_->hasPicture(i)) continue;
            const int64_t due = heard_ns_[i] + silent_input_ns_;
            if (now_ns < due) {
                if (!silence_due_ns_ || due < *silence_due_ns_) silence_due_ns_ = due;
                continue;
            }
            playout_->markSilent(i);
            std::ostringstream how;
            how << "gave no frame for " << (now_ns - heard_ns_[i]) / 1000000 << " ms";
            logSilent(i, now_ns, how.str().c_str());
        }
    }

    void applyAuxComposition(const Parameters &value, avp::mixer::SourceMask mask) {
        auxInputs(mask);
        std::lock_guard<std::mutex> lock(layers_mutex_);
        default_layers_ = avp::mixer::parseLayersArray(value.at("layers"));
        composition_revision_ = value.value("revision", std::string());
    }

    void drainPeerInput(size_t i) {
        auto &edge = source_edges_[i];
        while (auto *frame = edge->peek()) {
            peer_ended_inputs_.set(i, isEofMarker(*frame));
            edge->pop();
        }
        if (peer_ended_inputs_.test(i)) playout_->endInput(i);
    }

    void updatePeerSession() {
        const auto session = peer_demand_->current();
        if (session == peer_session_) return;
        // A fast disconnect/reconnect can be observed as a change directly from
        // one live session to another. In either case discard the old pictures.
        if (draw_pending_) {
            draw_.ensureDevice();
            finishPreviousDraw();
        }
        for (size_t i = 0; i < subscriptions_.size(); ++i) {
            subscriptions_[i]->enable(false);  // acknowledges any publisher already enqueuing
            playout_->resetInput(i);
            drainPeerInput(i);
        }
        peer_session_ = session;
        first_peer_frame_ = true;
        may_hold_frames_.assign(source_edges_.size(), 1);
        warmup_started_pts_ = wallclock.pts();
        if (staged_composition_) {
            applyAuxComposition(*staged_composition_, staged_mask_);
            staged_composition_.reset();
            composition_preparing_ = false;
        } else {
            const auto [active, prewarm] = inputMasks();
            auxInputs(active, prewarm);
        }
    }

    /// A scene slot draws `value` from the next tick. `warm`: its inputs were warmed beside
    /// the previous layout and keep their frames; otherwise they restart (warm or cold reset).
    void applySlotComposition(const Parameters &value, bool staged_warm) {
        const auto mask = avp::mixer::parseSourceMask(value.at("active_inputs"));
        {
            std::lock_guard<std::mutex> lock(layers_mutex_);
            default_layers_ = avp::mixer::parseLayersArray(value.at("layers"));
            composition_revision_ = value.at("revision").get<std::string>();
            // A composition carries its zoom or clears the last one, in the same step as its layers.
            zoom_.set(value.contains("zoom") ? std::optional(avp::mixer::parseZoomSpec(value.at("zoom"))) : std::nullopt);
            move_.set(value.contains("move") ? std::optional(avp::mixer::parseMoveSpec(value.at("move"))) : std::nullopt);
            if (!move_.spec) move_status_ = Parameters();
        }
        if (staged_warm) {
            // Promote the warmed inputs without discarding their eligible frames, as auxInputs does.
            const auto prewarm = inputMasks().second;
            for (size_t i = 0; i < source_edges_.size(); ++i) {
                playout_->setPrewarm(i, (mask | prewarm).test((int)i));
                playout_->setActive(i, mask.test((int)i));
                playout_->setPrewarm(i, prewarm.test((int)i));
            }
            setActiveInputs(mask);
            applied_active_mask_ = mask;
            applied_prewarm_mask_ = prewarm;
        } else {
            setActiveInputs(mask);
            if (value.value("warm", false)) setObject("warm_reset", true);
            else resetInput();
        }
    }

public:
    explicit MixerCompositor(const Config &config) : CudaRectCompositor("mixer_compositor", config) {}

    ~MixerCompositor() override {
        try {
            MixerCompositor::flush();
        } catch (const std::exception &e) {
            logstream << type_ << ": flushing during destruction: " << e.what();
        } catch (...) {
            logstream << type_ << ": unknown error flushing during destruction";
        }
    }

    void flush() override {
        if (!aux_ || !playout_) return;
        for (auto &subscription : subscriptions_) subscription->close();
        std::exception_ptr failure;
        try {
            draw_.ensureDevice();
            draw_.synchronize(draw_.stream());
            finishPreviousDraw();
        } catch (...) {
            // The base still owns the frames of the queued draw through destruction.
            failure = std::current_exception();
        }
        flat_last_ = av::VideoFrame();
        flat_sources_.clear();
        for (auto &edge : source_edges_) edge->clear();
        playout_.reset();
        if (failure) std::rethrow_exception(failure);
    }

    void drawOps(CUstream stream, const std::vector<DrawOp> &ops, av::VideoFrame &outf, const AVFrame *color_src,
                 const av::VideoFrame *base) override {
        if (!flat_pool_) return CudaRectCompositor::drawOps(stream, ops, outf, color_src, base);
        flat_last_ = av::VideoFrame();   // composite() sets it once this frame is whole
        flat_ops_ = ops;
        flat_sources_.clear();
        for (const DrawOp &op : ops)
            if (op.src) flat_sources_.emplace_back(*op.src);
        ++flat_rendered_;
        // Should the draw throw part-way, the buffer counts as drawn everywhere.
        auto &drawn = flat_pool_->drawn();
        std::vector<avp::mixer::RectViewport> held =
            std::exchange(drawn, {{0, 0, draw_.canvas().width, draw_.canvas().height}});
        content_rects_ = draw_.drawFlatten(stream, ops, outf.raw(), color_src, held);
        drawn = std::move(held);
    }

    av::VideoFrame unchangedOutput(const std::vector<DrawOp> &ops) override {
        if (!reuse_unchanged_ || !flat_last_.isValid() || !(ops == flat_ops_)) return {};
        size_t held = 0;
        for (const DrawOp &op : ops)
            if (op.src && !flat_sources_[held++].shows(op.src->raw())) return {};
        ++flat_reused_;
        return flat_last_;
    }

    void adjustLayers(std::vector<LayerSpec> &layers, av::Timestamp pts,
                      const std::vector<const av::VideoFrame *> &sources) override {
        const int64_t pts_ns = pts.timestamp({1, 1000000000});
        // Fade levels become opacity first: the move and the zoom below then see layers that
        // differ in appearance only, and a level never depends on which node draws the scene.
        std::optional<std::vector<LayerSpec>> move_from;   // scene A's layers as described
        {
            std::lock_guard<std::mutex> lock(layers_mutex_);
            layer_fades_.advance(pts_ns / 1e9, 1. / frame_rate_.getDouble(), avp::mixer::monotonicNs() / 1e9);
            layer_fades_.resolve(layers);
            if (move_.spec) {
                move_from = move_.spec->from;
                layer_fades_.resolve(move_.spec->from);
            }
        }
        adjustZoom(layers, pts_ns, sources);
        const bool resolved = move_.spec && adjustMove(layers, pts_ns, sources);
        if (move_.spec && move_from) move_.spec->from = std::move(*move_from);
        if (!resolved)
            avp::mixer::applySourcePictures(layers, sources,
                zoom_.spec && zoom_.error.empty() ? zoom_.spec->input : -1);
        // A layer at level 0 is not drawn; its input stays subscribed, so it can fade in on the
        // next tick. The others keep their inputs, which the legacy order takes from the position.
        if (std::any_of(layers.begin(), layers.end(), [](const LayerSpec &l) { return !(l.opacity > 0.f); })) {
            for (size_t i = 0; i < layers.size(); ++i) layers[i].input = int(layers[i].sourceIndex(i));
            layers.erase(std::remove_if(layers.begin(), layers.end(), [](const LayerSpec &l) { return !(l.opacity > 0.f); }),
                         layers.end());
        }
    }

    /// The move's layers for this tick; a failure draws the scene's own layers and drops the move.
    bool adjustMove(std::vector<LayerSpec> &layers, int64_t pts_ns, const std::vector<const av::VideoFrame *> &sources) {
        const uint64_t generation = move_.spec->generation;
        const auto clock = mixer_ ? mixer_->clock() : nullptr;
        std::string error;
        bool resolved = false;
        try {
            move_.apply(layers, clock.get(), pts_ns, sources, draw_.canvas().sw_fmt, &resolved);
        } catch (const std::exception &e) {
            error = e.what();
            move_.set(std::nullopt);
            logstream << type_ << " move: " << error;
        }
        std::lock_guard<std::mutex> lock(layers_mutex_);
        move_status_ = {{"generation", generation}, {"progress", move_.spec ? move_.drawn : 1.},
                        {"running", bool(move_.spec)}, {"error", error}, {"tick_ns", pts_ns}};
        return resolved;
    }

    void adjustZoom(std::vector<LayerSpec> &layers, int64_t pts_ns, const std::vector<const av::VideoFrame *> &sources) {
        {
            std::lock_guard<std::mutex> lock(layers_mutex_);
            if (zoom_on_air_) zoom_.onAir(zoom_on_air_->first, zoom_on_air_->second, pts_ns);
            if (!zoom_.spec) return;
        }
        const uint64_t generation = zoom_.spec->generation;
        try {
            zoom_.apply(layers, sources, pts_ns);
        } catch (const std::exception &e) {   // the frame draws the scene's own layers
            zoom_.error = e.what();
            zoom_.set(std::nullopt);
        }
        if (!zoom_.error.empty() && avp::mixer::monotonicNs() - zoom_error_logged_ns_ > 1000000000) {
            zoom_error_logged_ns_ = avp::mixer::monotonicNs();
            logstream << type_ << " zoom: " << zoom_.error;
        }
        std::lock_guard<std::mutex> lock(layers_mutex_);
        zoom_status_ = {{"generation", generation}, {"progress", zoom_.spec ? zoom_.progress(pts_ns) : 1.},
                        {"held_metadata", zoom_.state.held}, {"error", zoom_.error}, {"tick_ns", pts_ns},
                        {"on_air_ns", zoom_on_air_ ? zoom_on_air_->second : 0},
                        {"start_ns", zoom_.spec && zoom_.spec->start_ns ? *zoom_.spec->start_ns : 0}};
    }

    Parameters getObject(const std::string key) override {
        if (key == "sync_trace") {
            // [tick index, handed on at (monotonic ns), [per input: the timestamp in ns of its
            // frame when on air, -2 - timestamp when held warm off air, -1 for none]], oldest
            // first. Empty unless AVP_SYNC_TRACE=1.
            Parameters rows = Parameters::array();
            for (const auto &entry : sync_trace_.snapshot())
                rows.push_back({entry.key, entry.at_ns, entry.detail});
            return {{"fps", std::to_string(frame_rate_.getNumerator()) + "/" + std::to_string(frame_rate_.getDenominator())},
                    {"ticks", rows}};
        }
        if (key == "per_input") {
            // Which input repeats, discards or overflows: a question for a diagnosis, not for a
            // page that polls the status of every bus several times a second.
            std::lock_guard<std::mutex> lock(playout_stats_mutex_);
            Parameters per_input = Parameters::array();
            for (const auto &st : playout_stats_published_)
                per_input.push_back({{"repeats", st[0]}, {"discarded", st[1]}, {"overflow", st[2]}});
            return per_input;
        }
        // The debug overlay: whether it is on, the frames it drew on, the last frame's items and tiles.
        if (key == "debug_overlay") return debugOverlayStatus();
        if (key == "layer_fades") {
            // [{key, level, target, opacity, moving}]: every item state this node holds.
            std::lock_guard<std::mutex> lock(layers_mutex_);
            return layer_fades_.status();
        }
        if (key != "status") throw Error("mixer_compositor: unknown object " + key);
        Parameters result = {{"output_drops", output_drops_.load()}};
        {
            std::lock_guard<std::mutex> lock(playout_stats_mutex_);
            Parameters playout = Parameters::object();
            playout["frames"] = published_frames_;
            playout["input_poll_ms"] = input_poll_ms_;
            playout["input_passes"] = published_input_passes_;
            playout["missed_deadlines"] = published_missed_deadlines_;
            // How often every input drawn had ended and the output went on (`never_ends`).
            playout["outlived_ends"] = outlived_ends_.load();
            uint64_t repeats = 0, discarded = 0, overflow = 0;
            for (const auto &st : playout_stats_published_) {
                repeats += st[0]; discarded += st[1]; overflow += st[2];
            }
            playout["repeats"] = repeats;
            playout["discarded"] = discarded;
            playout["overflow"] = overflow;
            // Blended alpha layers this canvas could not draw and left out (CudaRectDraw's guard).
            result["yuva_unsupported"] = published_alpha_skipped_;
            if (flat_pool_)
                // Ticks by what they cost: drawn, handed on unchanged (no draw), and passed with no
                // consumer (no draw, no frame). `on_demand`: whether it has consumers to follow.
                result["flatten"] = {{"rects", published_rects_}, {"pool_frames", flat_pool_->allocated()},
                                     {"pool_cap", flat_pool_->cap()}, {"pool_exhausted", flat_pool_exhausted_->load()},
                                     {"rendered", published_rendered_}, {"reused", published_reused_},
                                     {"idle_ticks", published_idle_ticks_}, {"idle", published_idle_},
                                     {"on_demand", !consumers_.empty()}};
            // Bucket bounds in milliseconds, then one histogram per part of a tick; the last
            // bucket of each has no bound.
            Parameters bounds = Parameters::array();
            const double period_ms = static_cast<double>(published_timing_.draw.periodNs()) / 1e6;
            for (const int quarters : avp::mixer::TickTimes::kBoundQuarters) bounds.push_back(period_ms * quarters / 4);
            playout["timing"] = {{"period_ms", period_ms}, {"bounds_ms", bounds},
                                 {"draw", timesObject(published_timing_.draw)},
                                 {"issue", timesObject(published_timing_.issue)},
                                 {"gpu_wait", timesObject(published_timing_.gpu_wait)},
                                 {"downstream", timesObject(published_timing_.downstream)}};
            result["playout"] = playout;
        }
        // The show's decoders, for the operator page: the same numbers from every compositor.
        if (auto ledger = InstanceSharedObjects<avp::DecoderPoolLedger>::getIfExists(*instance_, "decoder_pools")) {
            const auto [exhaustions, exhausted_now] = ledger->exhaustion();
            Parameters decoders = {{"degraded_now", ledger->degradedNow()}, {"surface_exhaustions", exhaustions},
                                   {"surface_exhausted_now", exhausted_now}, {"surface_repeats", ledger->repeats()},
                                   {"pools_mib", ledger->total() >> 20}};
            if (auto parking = InstanceSharedObjects<avp::DecoderParking>::getIfExists(*instance_, "decoder_parking")) {
                const auto parked = parking->status();
                decoders["parked"] = parked.parked;
                decoders["parked_mib"] = parked.bytes >> 20;
                decoders["parked_total"] = parked.parked_total;
                decoders["parked_freed"] = parked.freed;
                decoders["parked_reused"] = parked.reused;
            }
            result["decoders"] = decoders;
        }
        if (!aux_) {
            std::lock_guard<std::mutex> lock(layers_mutex_);
            if (!zoom_status_.is_null()) result["zoom"] = zoom_status_;
            if (!move_status_.is_null()) result["move"] = move_status_;
        }
        {
            // A scene slot's too: a live edit of the scene on air stages like an AUX layout.
            std::lock_guard<std::mutex> lock(layers_mutex_);
            result["composition_pending"] = pending_composition_.has_value() || composition_preparing_.load();
            result["composition_error"] = composition_error_;
            result["composition_revision"] = composition_revision_;
        }
        return result;
    }

    void process() override {
        if (peer_demand_) updatePeerSession();
        if (reset_counters_.exchange(false, std::memory_order_acq_rel) && playout_) {
            playout_->resetCounters();
            timing_ = TickTiming(timing_.draw.periodNs());
            output_drops_ = 0;
            std::lock_guard<std::mutex> lock(playout_stats_mutex_);
            for (auto &st : playout_stats_published_) st = {};
            published_missed_deadlines_ = 0;
            published_timing_ = timing_;
        }
        {
            std::optional<Parameters> update;
            {
                std::lock_guard<std::mutex> lock(layers_mutex_);
                update.swap(pending_composition_);
            }
            if (update && !aux_ && frame_counter_ && applied_active_mask_.any() && !update->value("warm", false)) {
                // A drawing slot (program, or the incoming side of a transition) keeps drawing its
                // current layout and revision while the new layout's inputs warm up, then switches
                // at one tick, as a switcher's crosspoint does; an input reset would leave the
                // slot, and a transition reading it, without frames for the warm-up.
                staged_mask_ = avp::mixer::parseSourceMask(update->at("active_inputs"));
                staging_inputs_ = staged_mask_ & ~applied_active_mask_;
                staged_deadline_ns_ = avp::mixer::monotonicNs() + stageTimeoutNs(*update);
                staged_composition_ = std::move(update);
                composition_preparing_ = true;
            } else if (update && !aux_) {
                staged_composition_.reset();
                staging_inputs_.reset();
                composition_preparing_ = false;
                applySlotComposition(*update, false);
            } else if (update) {
                const auto mask = avp::mixer::parseSourceMask(update->at("active_inputs"));
                staged_composition_.reset();
                composition_preparing_ = false;
                if (!frame_counter_ || (peer_demand_ && first_peer_frame_)) {
                    applyAuxComposition(*update, mask);
                    warmup_started_pts_ = wallclock.pts();
                } else {
                    staged_mask_ = mask;
                    staged_deadline_ns_ = avp::mixer::monotonicNs() + stageTimeoutNs(*update);
                    staged_composition_ = std::move(update);
                    composition_preparing_ = true;
                    auxInputs(applied_active_mask_, mask);
                }
            }
        }
        if (peer_demand_ && !peer_session_) {
            // Publishers are disabled. Direct or late entries can still carry EOF.
            for (size_t i = 0; i < source_edges_.size(); ++i) drainPeerInput(i);
            if (!sent_eof_ && playout_->finished()) {
                this->sink_->put(createEofMarker<av::VideoFrame>());
                sent_eof_ = true;
            }
            watchInputs({}, avp::mixer::monotonicNs());
            if (!stopping_) this->waitForInput();
            return;
        }
        const int64_t now = avp::mixer::monotonicNs();
        {
            std::vector<size_t> released;
            {
                std::lock_guard<std::mutex> lock(masks_mutex_);
                released.swap(released_inputs_);
            }
            for (const size_t input : released) playout_->releaseInput(input);
        }
        auto [active, prewarm] = inputMasks();
        prewarm |= staging_inputs_;
        const auto generation = input_generation_.load(std::memory_order_acquire);
        if (generation != applied_generation_ || active != applied_active_mask_ || prewarm != applied_prewarm_mask_) {
            for (size_t i = 0; i < source_edges_.size(); ++i) {
                playout_->setPrewarm(i, prewarm.test((int)i));
                playout_->setActive(i, active.test((int)i));
                if (generation != applied_generation_) {
                    const auto from = input_valid_from_ns_.load(std::memory_order_acquire);
                    const bool was_silent = playout_->silent(i);
                    playout_->resetInput(i, from ? std::optional<int64_t>(from) : std::nullopt,
                                         preserve_warm_input_.load(std::memory_order_acquire));
                    if (!was_silent && playout_->silent(i) && active.test((int)i))
                        logSilent(i, now, "stopped while the slot kept it warm");
                    if (peer_demand_ && peer_ended_inputs_.test(i)) playout_->endInput(i);
                }
            }
            applied_generation_ = generation;
            applied_active_mask_ = active;
            applied_prewarm_mask_ = prewarm;
            warmup_started_pts_ = wallclock.pts();
            sent_eof_ = false;
            may_hold_frames_.assign(source_edges_.size(), 1);
        }
        if (sent_eof_) {
            // Nothing left to draw until an input change above resets it; returning at once would
            // spin the thread. The node's own wait, which input polling also uses.
            watchInputs({}, now);
            waitForFrames();
            return;
        }
        if (!(active | prewarm).any()) {
            watchInputs({}, now);
            waitForFrames();
            return;
        }
        ++input_passes_;
        if (input_poll_ms_ > 0 || may_hold_frames_.size() != source_edges_.size()) {
            may_hold_frames_.assign(source_edges_.size(), 1);
        } else if (!std::exchange(waited_, false)) {
            // A pass that did not come from a wait collects the signals raised meanwhile.
            this->waitForInput(0, signalled_);
            noteSignalled();
        }
        bool more_queued = false;   // an input still holds frames beyond this pass's bound
        const int64_t pass_ns = avp::mixer::monotonicNs();
        watchInputs(active | prewarm, pass_ns);
        for (size_t i = 0; i < source_edges_.size(); ++i) {
            if (!may_hold_frames_[i] || !(active | prewarm).test((int)i)) continue;
            // Bound ingestion as well as storage; an unpaced producer must not
            // monopolize the output thread before it reaches its deadline.
            size_t received = 0;
            bool emptied = false;
            for (; received < 8; ++received) {
                auto *frame = source_edges_[i]->peek();
                if (!frame) {
                    emptied = true;
                    break;
                }
                if (peer_demand_) peer_ended_inputs_.set(i, isEofMarker(*frame));
                if (isEofMarker(*frame)) {
                    playout_->endInput(i);
                    source_edges_[i]->pop();
                    break;
                }
                heard_ns_[i] = pass_ns;
                if (frameUsable(*frame)) {
                    requireDrawable(*frame);
                    const auto timestamp = frame->pts().timestamp({1, 1000000000});
                    playout_->push(i, std::move(*frame), timestamp);
                }
                source_edges_[i]->pop();
            }
            if (received == 8 && source_edges_[i]->peek()) more_queued = true;
            // Seen empty: a frame given from here on signals the edge.
            else if (emptied || received == 8) may_hold_frames_[i] = 0;
        }
        markSilentInputs(active | prewarm, pass_ns);
        if (staged_composition_ && !aux_ && active.none()) {
            // The slot was taken off duty meanwhile (a dropped transition); whoever needs it
            // next loads it again.
            staged_composition_.reset();
            staging_inputs_.reset();
            composition_preparing_ = false;
        }
        if (staged_composition_) {
            const auto now_ns = avp::mixer::monotonicNs();
            bool ready = true;
            for (size_t i = 0; i < source_edges_.size(); ++i)
                if (staged_mask_.test(i) && !playout_->readyAtNextTick(i, now_ns)) ready = false;
            if (!aux_ && !ready && now_ns >= staged_deadline_ns_ && staged_composition_->value("keep_on_timeout", false)) {
                // A live edit of the scene on air (MixerOrchestrator::recomposeScenes): the slot
                // keeps drawing what it drew, as an AUX bus does, rather than restart its inputs.
                staging_inputs_.reset();
                {
                    std::lock_guard<std::mutex> lock(layers_mutex_);
                    if (!pending_composition_)
                        composition_error_ = "Scene inputs not ready; keeping the previous layout";
                }
                avp::timeline::mark("scene kept, inputs not warm");
                staged_composition_.reset();
                composition_preparing_ = false;
            } else if (!aux_ && (ready || now_ns >= staged_deadline_ns_)) {
                // Inputs that never warmed restart like a load into an idle slot.
                staging_inputs_.reset();
                applySlotComposition(*staged_composition_, ready);
                avp::timeline::mark(ready ? "scene loaded" : "scene loaded, inputs not warm");
                if (ready) active = staged_mask_;
                staged_composition_.reset();
                composition_preparing_ = false;
            } else if (ready || now_ns >= staged_deadline_ns_) {
                if (ready) {
                    applyAuxComposition(*staged_composition_, staged_mask_);
                    avp::timeline::mark("aux layout applied");
                    active = staged_mask_;
                } else {
                    auxInputs(active);
                    std::lock_guard<std::mutex> lock(layers_mutex_);
                    if (!pending_composition_)
                        composition_error_ = "Aux inputs not ready; keeping the previous layout";
                }
                staged_composition_.reset();
                composition_preparing_ = false;
            }
        }
        if (playout_->finished()) {
            av::VideoFrame eof;
            eof.setPts(NOTS);
            this->sink_->put(eof, aux_);
            sent_eof_ = true;
            return;
        }
        // A node that never ends (a show's scene slot or AUX bus) is not finished when the stream of
        // every input it draws has ended, as when the one camera of the scene on air restarts: it draws
        // their last pictures at every tick until their frames return. Its end-of-stream marker
        // stopped the nodes after it, and nothing started them again when the camera was back.
        // Said once per occasion: the output is alive while its pictures stand still.
        if (const bool ended = playout_->everyInputEnded(); ended != inputs_ended_) {
            inputs_ended_ = ended;
            if (ended) ++outlived_ends_;
            logstream << "mixer_compositor: " << (ended
                ? "every input drawn has ended: the output goes on with their last pictures"
                : "the inputs drawn have not all ended any more");
        }
        const bool require_all = (!aux_ || !frame_counter_ || (peer_demand_ && first_peer_frame_)) &&
            (warmup_timeout_ms_ <= 0 || wallclock.pts() - warmup_started_pts_ < warmup_timeout_ms_);
        // What no tick can show any more goes back to its source's pool now, not when the next
        // tick is drawn: a compositor waiting for its last input would otherwise hold a full
        // queue of every other input.
        playout_->discardSuperseded(avp::mixer::monotonicNs());
        const auto *decision = playout_->prepare(avp::mixer::monotonicNs(), require_all);
        if (!decision) {
            const int64_t waiting = avp::mixer::monotonicNs();
            // The pass above took in every input, so there is nothing to look for: sleep until
            // a source signals a frame or the next deadline. An event keeps its signal until it
            // is read, so a frame that arrived after the pass ends the wait at once.
            if (!more_queued && !stopping_) {
                avp::timeline::Scope wait("wait inputs");
                // No later than an input waited for turns silent: with the others silent too, or
                // drawn from held pictures, no frame would wake this thread to find that out.
                int timeout_ms = avp::mixer::waitMilliseconds(playout_->nextDeadline(), waiting);
                if (silence_due_ns_) timeout_ms = std::min(timeout_ms, avp::mixer::waitMilliseconds(silence_due_ns_, waiting));
                waitForFrames(timeout_ms);
            }
            longest_input_wait_ns_ = std::max(longest_input_wait_ns_, avp::mixer::monotonicNs() - waiting);
            return;
        }
        logSkippedTicks(decision->index);
        avp::timeline::Scope tick(int64_t(decision->index));
        std::vector<const av::VideoFrame *> sources;
        const av::VideoFrame *metadata = nullptr;
        for (size_t i = 0; i < decision->frames.size(); ++i) {
            const auto &frame = decision->frames[i];
            const bool visible = active.test((int)i);
            sources.push_back(visible && frame ? &*frame : nullptr);
            if (visible && frame) metadata = &*frame;
        }
        // A flattened scene nothing draws passes its ticks: the playout advances as for a warm
        // slot, so the tick a consumer first asks for is drawn from current frames.
        const bool wanted = !flat_pool_ || flatWanted();
        if (!wanted) {
            if (!std::exchange(flat_idle_, true)) dropFlatFrames();
            ++flat_idle_ticks_;
            ++frame_counter_;   // a tick it answered: the start-up's "every bus draws" counts these
        } else {
            flat_idle_ = false;
        }
        // Warm inputs advance their bounded reference queues without allocating
        // an output surface or issuing any CUDA composition for an idle slot.
        const bool peer_ready = !peer_demand_ || (peer_demand_->current() == peer_session_ && (!first_peer_frame_ || metadata));
        if (active.any() && wanted && peer_ready) {
            // A full aux output costs this tick's frame only: the playout still advances, so the
            // next tick the encoder has room for draws current pictures.
            if (aux_ && output_edge_->occupied() >= int(output_edge_->capacity()))
                ++output_drops_;
            else
                composite(av::Timestamp(decision->index, av_inv_q(frame_rate_.getValue())), sources, metadata);
            if (avp::SyncTrace::enabled()) {
                std::vector<int64_t> shown;
                shown.reserve(decision->frames.size());
                // On air: the frame's timestamp. Present but not in the picture (kept warm for
                // a cut): -2 - timestamp, so a change of sign between ticks is a cut.
                for (size_t i = 0; i < decision->frames.size(); ++i) {
                    const auto &frame = decision->frames[i];
                    if (!frame || !frame->pts().isValid()) { shown.push_back(-1); continue; }
                    const int64_t ns = frame->pts().timestamp({1, 1000000000});
                    shown.push_back(active.test((int)i) ? ns : -2 - ns);
                }
                sync_trace_.add(decision->index, avp::monotonicNowNs(), std::move(shown));
            }
        }
        {
            avp::timeline::Scope commit("commit");
            playout_->commit();
        }
        // Every 60 frames, and at once when a deadline was missed: a reader waiting for the
        // start-up to settle must not see a two-second-old zero.
        // And when a flattened scene starts or stops being drawn (only this thread writes the published copy).
        if (frame_counter_ % 60 == 0 || playout_->missedDeadlines() != published_missed_deadlines_ || flat_idle_ != published_idle_) {
            std::vector<std::array<uint64_t, 3>> snapshot;
            snapshot.reserve(sources.size());
            for (size_t i = 0; i < sources.size(); ++i) {
                const auto &st = playout_->stats(i);
                snapshot.push_back({st.repeats, st.discarded, st.overflow});
            }
            std::lock_guard<std::mutex> lock(playout_stats_mutex_);
            playout_stats_published_ = std::move(snapshot);
            published_missed_deadlines_ = playout_->missedDeadlines();
            published_frames_ = frame_counter_;
            published_input_passes_ = input_passes_;
            published_timing_ = timing_;
            published_alpha_skipped_ = draw_.alphaLayersSkipped();
            if (flat_pool_ && flat_pool_->allocated()) published_rects_ = avp::mixer::formatViewports(content_rects_);
            published_rendered_ = flat_rendered_;
            published_reused_ = flat_reused_;
            published_idle_ticks_ = flat_idle_ticks_;
            published_idle_ = flat_idle_;
        }
        if (debug_log_every_n_ > 0 && frame_counter_ % debug_log_every_n_ == 0) {
            std::ostringstream stats;
            stats << "mixer_compositor: frames=" << frame_counter_
                  << " missed_deadlines=" << playout_->missedDeadlines();
            for (size_t i = 0; i < sources.size(); ++i) {
                if (!active.test((int)i)) continue;
                stats << " input" << i << "_reuse=" << playout_->stats(i).repeats
                      << " input" << i << "_discarded=" << playout_->stats(i).discarded;
            }
            logstream << stats.str();
        }
    }

    void resetInput() override {
        if (!playout_) return;
        preserve_warm_input_.store(false, std::memory_order_release);
        input_valid_from_ns_.store(avp::mixer::monotonicNs(), std::memory_order_release);
        input_generation_.fetch_add(1, std::memory_order_release);
        wake();
    }

    void setObject(const std::string key, const Parameters& value) override {
        if (key == "composition") {
            auto layers = avp::mixer::parseLayersArray(value.at("layers"));
            if (layers.size() > size_t(draw_.maxLayers())) throw Error("aux: too many layers");
            const auto mask = avp::mixer::parseSourceMask(value.at("active_inputs"));
            if (value.contains("revision") && !value.at("revision").is_string()) throw Error("aux: revision must be a string");
            if (value.contains("stage_timeout_ms") &&
                    (!value.at("stage_timeout_ms").is_number() || value.at("stage_timeout_ms").get<double>() < 0))
                throw Error("mixer_compositor: stage_timeout_ms must be a number of milliseconds");
            for (size_t i = 0; i < layers.size(); ++i)
                if ((aux_ && layers[i].input < 0) || layers[i].sourceIndex(i) >= source_edges_.size())
                    throw Error("mixer_compositor: invalid input index");
            if (value.contains("move")) {
                // Scene A's layers draw beside B's while the move runs.
                if (aux_ || !mixer_) throw Error("mixer_compositor: a move needs a scene slot with `mixer`");
                const auto move = avp::mixer::parseMoveSpec(value.at("move"));
                for (size_t i = 0; i < move.from.size(); ++i)
                    if (move.from[i].sourceIndex(i) >= source_edges_.size()) throw Error("move: invalid input index");
                if (layers.size() + move.from.size() > size_t(draw_.maxLayers()))
                    throw Error("move: scene A's and B's layers together exceed max_layers");
            }
            for (int i = static_cast<int>(source_edges_.size()); i < avp::mixer::kSourceMaskBits; ++i)
                if (mask.test(i)) throw Error("aux: active input out of range");
            {
                std::lock_guard<std::mutex> lock(layers_mutex_);
                pending_composition_ = value;
                composition_error_.clear();
            }
            wake();
        } else if (key == "layer_fades") {
            // One command or a list of them (layer_fades.hpp), all or none; the render thread
            // starts the fades at its next tick.
            const double now_s = avp::mixer::monotonicNs() / 1e9;
            std::lock_guard<std::mutex> lock(layers_mutex_);
            avp::mixer::LayerFades updated = layer_fades_;
            if (value.is_array()) for (const auto &command : value) updated.apply(command, now_s);
            else updated.apply(value, now_s);
            layer_fades_ = std::move(updated);
        } else if (key == "reset_counters") {
            // The show's start-up is over: count missed deadlines, repeats and drops from here.
            reset_counters_.store(true, std::memory_order_release);
            wake();
        } else if (key == "zoom_on_air") {
            // The take carrying this slot's zoom completed with its first frame at start_ns.
            std::lock_guard<std::mutex> lock(layers_mutex_);
            zoom_on_air_ = std::make_pair(value.at("generation").get<uint64_t>(), value.at("start_ns").get<int64_t>());
        } else if (key == "active_inputs") {
            setActiveInputs(avp::mixer::parseSourceMask(value));
            wake();
        } else if (key == "prewarm_inputs") {
            if (!playout_) throw Error("mixer_compositor: prewarm_inputs requires clocked playout");
            {
                std::lock_guard<std::mutex> lock(masks_mutex_);
                prewarm_inputs_ = avp::mixer::parseSourceMask(value);
            }
            wake();
        } else if (key == "release_input") {
            // A source left the show: let go of its frames instead of holding the last picture.
            if (!playout_) throw Error("mixer_compositor: release_input requires clocked playout");
            const auto input = value.get<size_t>();
            if (input >= source_edges_.size()) throw Error("mixer_compositor: invalid input index");
            {
                std::lock_guard<std::mutex> lock(masks_mutex_);
                released_inputs_.push_back(input);
            }
            wake();
        } else if (key == "free_parked_decoder") {
            // One parked decoder (DecoderParking) is destroyed now, on the control thread: the
            // operator picks a moment the show can afford the driver lock, one at a time.
            auto parking = InstanceSharedObjects<avp::DecoderParking>::getIfExists(*instance_, "decoder_parking");
            if (!parking || !parking->freeOne()) throw Error("mixer_compositor: no parked decoder to free");
        } else if (key == "warm_reset") {
            if (!playout_) throw Error("mixer_compositor: warm_reset requires clocked playout");
            const auto period = avp::mixer::TickGrid(frame_rate_).time(1);
            input_valid_from_ns_.store(avp::mixer::monotonicNs() - playout_->latencyNs() - period,
                                       std::memory_order_release);
            preserve_warm_input_.store(true, std::memory_order_release);
            input_generation_.fetch_add(1, std::memory_order_release);
            wake();
        } else {
            CudaRectCompositor::setObject(key, value);
        }
    }

    av::Rational frameRate() override { return frame_rate_; }

    static std::shared_ptr<MixerCompositor> create(NodeCreationInfo &nci);
};
std::shared_ptr<MixerCompositor> MixerCompositor::create(NodeCreationInfo &nci) {
    const Parameters &params = nci.params;
    Config config = parseConfig(nci, "mixer_compositor");
    config.hand_off = params.value("gpu_handoff", config.vmm_slots == 0);
    // A flattened scene is an AUX bus in everything but its canvas: its own stream, subscribed
    // inputs, a staged `composition`, an output that never waits.
    const bool flatten = params.value("flatten", false);
    const bool aux = params.value("aux_mode", false) || flatten;
    if (flatten && (config.vmm_slots || params.contains("vmm_pool") || params.contains("mixer")))
        throw Error("mixer_compositor: flatten takes neither a VMM pool nor `mixer`");
    config.canvas.alpha_out = flatten;
    if (aux) {
        config.hw = avp::mixer::makeCudaStreamDevice(config.hw, params.value("name", params.at("output_hwaccel").get<std::string>()));
        InstanceSharedObjects<HWAccelDevice>::put(nci.instance, params.at("output_hwaccel"), config.hw);
    }
    if (config.vmm_slots || params.contains("vmm_pool")) {
#ifdef HAVE_CUDA_VMM_IPC
        if (config.hand_off) throw Error("vmm_slots requires synchronous compositor output");
        const auto &canvas = config.canvas;
        std::shared_ptr<avp::vmm::FramePool> pool;
        if (params.contains("vmm_pool")) {
            const auto name = params.at("vmm_pool").get<std::string>();
            if (!config.vmm_slots || name.empty() || name.front() == '@')
                throw Error("mixer_compositor: vmm_pool needs a local name and vmm_slots");
            using Pools = InstanceSharedObjects<avp::vmm::FramePool>;
            Pools::emplace(nci.instance, name, Pools::PolicyIfExists::Ignore,
                           config.hw, canvas.sw_fmt, canvas.width, canvas.height, config.vmm_slots);
            pool = Pools::get(nci.instance, name);
            pool->requireLayout(config.hw, canvas.sw_fmt, canvas.width, canvas.height, config.vmm_slots);
        } else {
            pool = std::make_shared<avp::vmm::FramePool>(
                config.hw, canvas.sw_fmt, canvas.width, canvas.height, config.vmm_slots);
        }
        config.acquire_canvas = [pool] { return pool->acquire(); };
#else
        throw Error("mixer_compositor: VMM output requires a build with HAVE_CUDA_VMM_IPC=1");
#endif
    }
    std::shared_ptr<avp::mixer::YuvaPool> flat_pool;
    auto flat_pool_exhausted = std::make_shared<std::atomic<uint64_t>>(0);
    if (flatten) {
        // A graphics scene is a few rectangles far apart: each is a launch of its own.
        config.max_viewports = 8;
        const int frames = params.value("pool_frames", 8);
        if (frames < 2) throw Error("mixer_compositor: pool_frames must be at least 2");
        flat_pool = std::make_shared<avp::mixer::YuvaPool>(*config.hw, config.canvas, size_t(frames), "mixer_compositor");
        config.acquire_canvas = [flat_pool, flat_pool_exhausted] {
            av::VideoFrame frame = flat_pool->acquire();
            if (!frame.isValid()) ++*flat_pool_exhausted;
            return frame;
        };
    }
    auto node = std::make_shared<MixerCompositor>(config);
    node->flat_pool_ = flat_pool;
    node->flat_pool_exhausted_ = flat_pool_exhausted;
    if (!flatten && (params.contains("consumers") || params.contains("reuse_unchanged")))
        throw Error("mixer_compositor: consumers and reuse_unchanged belong to flatten");
    node->reuse_unchanged_ = params.value("reuse_unchanged", true);
    for (const std::string &name : jsonToStringList(params.value("consumers", Parameters::array())))
        node->consumers_.push_back(InstanceSharedObjects<avp::mixer::FrameSubscription>::get(nci.instance, name));
    if (params.contains("peer_demand")) {
        if (!aux) throw Error("mixer_compositor: peer_demand needs aux_mode");
        node->peer_demand_ = InstanceSharedObjects<avp::mixer::MonitorPeerDemand>::get(
            nci.instance, params.at("peer_demand").get<std::string>());
    }
    node->connect(nci);
    node->instance_ = &nci.instance;
    node->aux_ = aux;
    node->frame_layers_ = !aux;
    if (!params.contains("fps") || params.contains("clock_input"))
        throw Error("mixer_compositor: fps is required; clock_input needs mixer_keyer");
    node->frame_rate_ = parseRatio(params.at("fps"));
    std::optional<double> latency_ms;
    if (params.contains("latency_ms")) latency_ms = params.at("latency_ms").get<double>();
    node->input_poll_ms_ = params.value("input_poll_ms", 0);
    if (node->input_poll_ms_ < 0) throw Error("mixer_compositor: input_poll_ms must not be negative");
    std::vector<Event *> controls{&node->stop_event_};
    if (node->peer_demand_) {
        controls.push_back(&node->peer_demand_->changed);
        // Keep the edge event indexes used by noteSignalled(). Peer and graph
        // controls also wake an AUX waiting indefinitely for its first input.
        std::vector<Event *> events;
        for (auto &edge : node->source_edges_) events.push_back(&edge->producedEvent());
        events.insert(events.end(), controls.begin(), controls.end());
        node->event_wait_ = std::make_unique<MultiEventWait>(events);
    }
    node->control_wait_ = std::make_unique<MultiEventWait>(controls);
    node->playout_ = std::make_unique<avp::mixer::Playout<av::VideoFrame>>(
        config.inputs, avp::mixer::TickGrid(node->frame_rate_), latency_ms, avp::mixer::TimestampMode::Presentation);
    if (params.contains("same_tick_input"))
        node->playout_->setSameTickInput(params.at("same_tick_input").get<size_t>());
    // Sources restart and change while the show runs: their last frames must not cost a tick.
    using Retirements = InstanceSharedObjects<avp::mixer::Retirement>;
    Retirements::emplace(nci.instance, "frame_retirement", Retirements::PolicyIfExists::Ignore);
    auto retirement = Retirements::get(nci.instance, "frame_retirement");
    node->draw_.setRetirement(retirement);
    node->playout_->setRetirement(
        [](const av::VideoFrame &a, const av::VideoFrame &b) {
            const auto producer = [](const av::VideoFrame &frame) {
                const AVBufferRef *frames = frame.raw()->hw_frames_ctx;
                return frames ? frames->data : nullptr;
            };
            return producer(a) == producer(b);
        },
        [retirement](av::VideoFrame frame) { retirement->retire(std::move(frame)); });
    node->input_generation_.store(1);
    node->timing_ = node->published_timing_ = TickTiming(avp::mixer::TickGrid(node->frame_rate_).time(1));
    logstream << "mixer_compositor: latency_ms=" << static_cast<double>(node->playout_->latencyNs()) / 1e6;
    // A Program preview's last input is the finished program, which arrives one frame after
    // the sources it is made of: match it that many frames back instead of raising the
    // latency of every input.
    if (params.contains("pgm_delay_frames")) {
        try {
            node->playout_->setInputOffset(config.inputs - 1, params.at("pgm_delay_frames").get<int64_t>());
        } catch (const std::invalid_argument &e) {
            throw Error(std::string("mixer_compositor: pgm_delay_frames: ") + e.what());
        }
    }
    if (!aux && params.contains("mixer"))
        node->mixer_ = InstanceSharedObjects<avp::mixer::MixerState>::get(nci.instance, params.at("mixer"));
    // A mixer's scene slot is where a take waits for every input of its scene (no warmup timeout):
    // there a silent input is given up on after the time a staged load waits. Elsewhere only on request.
    if (params.contains("silent_input_ms")) {
        if (!params.at("silent_input_ms").is_number() || params.at("silent_input_ms").get<double>() < 0)
            throw Error("mixer_compositor: silent_input_ms must be a number of milliseconds, 0 for off");
        node->silent_input_ns_ = int64_t(params.at("silent_input_ms").get<double>() * 1e6);
    } else if (!aux && params.contains("mixer")) {
        node->silent_input_ns_ = std::max<int64_t>(250000000, 2 * node->playout_->latencyNs());
    }
    // A mixer's scene slot draws the show: a camera whose input restarts ends its stream and is
    // back seconds later, and the program must not have ended by then. Nor may an AUX bus of the
    // mixer: its encoder finishes on the end of stream and nothing starts it again. Elsewhere (a
    // render of files, the wipe overlay, a monitor drawn on demand) the output ends with its
    // inputs, unless told otherwise.
    if (params.contains("never_ends")) {
        if (!params.at("never_ends").is_boolean()) throw Error("mixer_compositor: never_ends must be true or false");
        node->playout_->setNeverEnds(params.at("never_ends").get<bool>());
    } else if (params.contains("mixer") && !params.contains("peer_demand")) {
        node->playout_->setNeverEnds(true);
    }
    // With host sync on, the program's rate and playout latency are what two hosts must agree on
    // (RealTimeTeam::checkPeer): a different latency shows every frame that much later.
    if (!aux && params.contains("mixer") && avp::clockOriginEnabled()) {
        auto show = InstanceSharedObjects<avp::ShowSync>::get(nci.instance, "show_sync");
        try {
            show->registerRate(AVRational{node->frame_rate_.getNumerator(), node->frame_rate_.getDenominator()},
                               "mixer_compositor " + params.value("name", std::string("program")));
        } catch (const std::exception &e) {
            throw Error(std::string("mixer_compositor: ") + e.what());
        }
        show->registerLatency(node->playout_->latencyNs());
    }
    if (aux) {
        if (params.contains("mixer")) {
            const auto state = InstanceSharedObjects<avp::mixer::MixerState>::get(nci.instance, params.at("mixer"));
            std::lock_guard<std::mutex> lock(state->mutex);
            // Its scenes' preview layers come from whoever built it, who must resend them after a
            // scene changes; the mixer's own Python says it does (mixer_selector "scene_definitions").
            if (!state->scene_definitions_owned) state->scene_definitions_frozen = true;
        }
        if (!params.contains("subscriptions")) throw Error("aux: subscriptions are required");
    }
    if (params.contains("subscriptions")) {
        if (!aux) throw Error("mixer_compositor: subscriptions need aux_mode");
        node->subscribe(nci, node->frame_rate_, false);
    }
    if (aux)
        node->setObject("composition", {{"layers", params.at("layers")}, {"active_inputs", params.value("active_inputs", Parameters(0))}});

    return node;
}

DECLNODE(mixer_compositor, MixerCompositor)
