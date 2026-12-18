#include "node_common.hpp"
#include <algorithm>
#include <array>
#include <deque>
#include "../instance_shared.hpp"
#include "../EventLoop.hpp"
#include "../RealTimeTeam.hpp"
#include "../ClockOrigin.hpp"
#include "../mixer/primitives/SourceDelivery.hpp"

template <typename T> class RealTimeSpeed: public NodeSISO<T, T>, public NonBlockingNode<RealTimeSpeed<T>>, public IInputReset, public IFrameNumber, public IFrameTimestamp, public IInputsObjects, public IReturnsObjects {
protected:
    bool ready_ = false;
    bool capture_identity_ = false;
    avp::mixer::CaptureNumbering capture_numbering_;
    uint64_t capture_number_ = 0;
    av::Rational capture_rate_{0, 1};
    void stampCapture(T& frame) {
        if constexpr (std::is_same_v<T, av::VideoFrame>) {
            if (!capture_identity_ || !frame.isValid() || !frame.pts().isValid() ||
                av_dict_get(frame.raw()->metadata, avp::mixer::captureKey, nullptr, 0)) return;
            if (capture_rate_.getNumerator() <= 0) {
                const auto rate = this->template findNodeUp<IFrameRateSource>();
                if (!rate) return;
                capture_rate_ = rate->frameRate();
            }
            if (capture_rate_.getNumerator() <= 0) return;
            capture_numbering_.stamp(frame.raw(), avp::mixer::captureKey, capture_number_++, capture_rate_.getValue());
        }
    }
    
    bool no_wait_notified_ = false;
    AVTS max_no_wait_period_ = INT64_MAX;
    AVTS last_wait_ = 0;
    AVTS offset_;
    AVTS tick_period_ = 0;
    AVTS now_ts_ = AV_NOPTS_VALUE;
    AVTS negative_time_tolerance_ = -250;
    AVTS negative_time_discard_ = AV_NOPTS_VALUE;
    AVTS discontinuity_threshold_ = 1000;
    AVTS jitter_margin_ = 0;
    AVTS initial_jitter_margin_ = 0;
    AVRational timebase_;
    AVRational tb_to_rescale_ts_;
    // One step of the wallclock in timebase_ units, at least 1. The clock reads whole milliseconds,
    // so a release time inside the millisecond it shows is due: with a finer time base, waiting
    // for the remainder asked the millisecond timer for a time already past, again and again
    // until the clock turned over.
    AVTS clock_step_ = 1;
    uint64_t tick_drifted_for_ = 0;
    bool woken_too_late_ = false;

    std::shared_ptr<RealTimeTeam> team_;
    std::shared_ptr<EdgeBase> input_ts_queue_;
    std::list<std::shared_ptr<EdgeBase>> intermediate_queues_;
    float max_buffered_ = 5.5;
    float min_buffered_ = 0.5;
    // "fixed_max_buffered" / "fixed_min_buffered": a fixed team's backlog bound (boundFixedBacklog).
    float fixed_max_buffered_ = -1;           // below 0: off
    float fixed_min_buffered_ = 0;
    AVTS newest_seen_ = AV_NOPTS_VALUE;       // the input_ts_queue's newest timestamp, last look
    AVTS newest_changed_at_ = AV_NOPTS_VALUE; // when it last changed
    AVTS queue_jump_at_ = AV_NOPTS_VALUE;     // a timestamp jump entered the queue, not yet followed
    AVTS excess_since_ = AV_NOPTS_VALUE;      // held beyond the bound since
    AVTS excess_min_ = 0;                     // the least excess seen since then
    std::atomic<uint64_t> fixed_backlog_trims_{0};
    bool is_master_ = true; // by default everyone is master and can resync
    // TODO: master election in case of failure of master specified by user
    bool set_pts_ = false;
    bool forward_eof_ = false;
    std::atomic_int64_t last_frame_number_ = -1;
    std::atomic_int64_t last_frame_timestamp_ = -1;
    std::atomic_int64_t is_eof_ = false;
    std::atomic_int64_t eof_frame_wallclock_ = -1;
    std::atomic_int64_t eof_frame_timestamp_ = -1;
    std::atomic_int64_t last_frame_wallclock_ = -1;
    std::atomic_int64_t last_frame_synclock_ = -1;
    // Local fallback delay for nodes without a team (shouldn't happen in practice, but for safety)
    std::atomic<AVTS> local_user_delay_{0};
    // When user delay is decreased, we can't "consume faster than realtime". Instead, discard only
    // as much already-buffered timeline as needed to catch up to the new delay.
    AVTS last_user_delay_seen_ = 0;
    AVTS catchup_remaining_ = 0;              // in timebase_ units
    AVTS catchup_prev_pkt_ts_ = AV_NOPTS_VALUE; // last consumed pkt_ts (rescaled), used to estimate how much timeline we skipped
    // With a fixed team offset: frames dropped for arriving after their release time, and the
    // last time one was reported (at most one line a second).
    std::atomic<uint64_t> fixed_late_drops_{0};
    AVTS fixed_last_report_ = AV_NOPTS_VALUE;
    avp::SyncTrace sync_trace_;   // source timestamp -> release, when AVP_SYNC_TRACE=1
    // With a fixed team offset, a source whose timestamps jump (an encoder restart, a playlist's
    // next item) gets its own correction on top of it (RealTimeTeam::SourceShift), keyed by
    // "sync_source" so a camera's video and audio nodes share one. Team units.
    std::string sync_source_;
    AVTS shift_ = 0;
    uint64_t shift_generation_ = 0;
    AVTS fixed_seen_ = AV_NOPTS_VALUE;       // the team's fixed offset the state below belongs to
    AVTS fixed_prev_pkt_ts_ = AV_NOPTS_VALUE;
    // The source's last ordinary steps between two frames; a followed jump continues one step after
    // the previous frame by their low median (nominalStep), so one odd step (a stall, a jump the
    // follower saw as ordinary) does not move the next jump.
    static constexpr int kStepsKept = 15;
    std::array<AVTS, kStepsKept> steps_{};
    int steps_count_ = 0;
    int steps_next_ = 0;
    AVTS step_counted_at_ = AV_NOPTS_VALUE;  // the head frame whose step is in steps_ (looked at once per wait)
    // The head frame whose jump is already handled. Cleared when that frame is consumed, so a later
    // jump to the same timestamp (a sender that restarts at the same base again) is followed too.
    AVTS jump_handled_at_ = AV_NOPTS_VALUE;
    // Pinned here only (pinnedHere): a break seen at the queue's tail, where frames arrive. "from" is
    // the newest frame before it and when it was first seen; "to" the newest after it and when;
    // "ahead" how much further the timestamps moved than the clock (0 for a stall, the jump for a
    // jump). The head uses it when it reaches the frame after "from".
    struct TailBreak {
        AVTS from = AV_NOPTS_VALUE;
        AVTS from_at = 0;
        AVTS to = AV_NOPTS_VALUE;
        AVTS at = 0;
        AVTS ahead = 0;
    };
    std::deque<TailBreak> tail_breaks_;      // oldest first, at most kTailBreaksKept: the head may be a delay behind
    static constexpr size_t kTailBreaksKept = 32;
    AVTS last_tail_look_ = AV_NOPTS_VALUE;   // when watchTail last looked
    // The residual (RealTimeTeam::SourceShift) as measured: the largest in the current 2 s window.
    AVTS residual_window_at_ = AV_NOPTS_VALUE;
    AVTS residual_max_ = AV_NOPTS_VALUE;
    // This node's first frame under a pin set before it existed (a group restart after the input
    // reconnected): it may come on another timeline.
    bool born_into_pin_ = false;
    AVTS pin_at_create_ = AV_NOPTS_VALUE;    // the team's fixed offset when this node was created
    AVTS adopt_pending_since_ = AV_NOPTS_VALUE; // a follower: the master's new correction seen, not yet taken
    std::atomic<uint64_t> placed_at_arrival_{0};
    // After a placement at arrival (master): for 1 s the largest excess seen as frames come, then
    // one correction to the source's residual (its first frame may have come late or early).
    AVTS settle_until_ = AV_NOPTS_VALUE;
    AVTS settle_target_ = 0;
    AVTS settle_max_ = AV_NOPTS_VALUE;
    bool tail_input_wait_ = false;           // the input was empty: the next frame is seen as it comes
    std::atomic<uint64_t> jumps_followed_{0};
    std::atomic<int64_t> source_shift_seen_{0};
    AVTS shift_wait_since_ = AV_NOPTS_VALUE;
    // "tai_delay": the source's timestamps are TAI times. Each frame is released this long after its
    // own: the team's offset is CLOCK_TAI - CLOCK_MONOTONIC (sampled now) minus it. Team units.
    AVTS tai_delay_ = AV_NOPTS_VALUE;
    int64_t tai_minus_monotonic_ns_ = 0;
    AVTS tai_checked_ = AV_NOPTS_VALUE;
    void fixTaiOffset() {
        tai_minus_monotonic_ns_ = avp::clock_origin_detail::taiMinusMonotonicNs();
        team_->setFixedOffset(rescaleTS({tai_minus_monotonic_ns_, {1, 1000000000}}, timebase_).timestamp() - tai_delay_);
    }
    // A step of the system clock moves TAI against the monotonic clock, and the source's writer
    // steps with it: so does the offset, checked every few seconds.
    void followTaiClock(AVTS now_ts) {
        if (tai_checked_ != AV_NOPTS_VALUE && now_ts - tai_checked_ < secondsToTs(5.0f)) return;
        tai_checked_ = now_ts;
        const int64_t moved = avp::clock_origin_detail::taiMinusMonotonicNs() - tai_minus_monotonic_ns_;
        if (moved < 1000000 && moved > -1000000) return;
        logstream << "TAI moved by " << moved / 1000 << " us against the monotonic clock; the release times follow it";
        fixTaiOffset();
    }

    /// Arrival-pinned on this host alone: a fixed offset set from when frames arrived (the Jio
    /// anchor's realtime.team.set_offset), with "fixed_max_buffered". A followed jump keeps the hold
    /// the source had. A team shared with another host (a sync tick) or on TAI time keeps the
    /// whole-second placement both hosts agree on.
    bool pinnedHere() const {
        return fixed_max_buffered_ >= 0 && team_ && team_->syncTick() <= 0 && tai_delay_ == AV_NOPTS_VALUE;
    }
    void addStep(AVTS step) {
        steps_[steps_next_] = step;
        steps_next_ = (steps_next_ + 1) % kStepsKept;
        if (steps_count_ < kStepsKept) ++steps_count_;
    }
    AVTS nominalStep() const {
        if (steps_count_ == 0) return 0;
        std::array<AVTS, kStepsKept> sorted = steps_;
        std::sort(sorted.begin(), sorted.begin() + steps_count_);
        return sorted[(steps_count_ - 1) / 2];
    }
    /// Pinned here, on the master: watch the newest frame that has arrived (in "input_ts_queue",
    /// else in this node's own input). A stall (no new frame for a while) or a jump (the timestamps
    /// moved further than the clock, either way) is kept in tail_breaks_; a jump also holds the
    /// backlog bound until the head has followed it. A newest timestamp a little below the last
    /// (a packet queue's B-frame reorder) is not a break.
    /// The tail is seen only when this node looks: every frame while frames flow, at once when the
    /// input was empty. After a longer look-away (a pin's first wait of the whole delay, a full
    /// sink) the frames that came meanwhile are taken to have come in real time and no break is
    /// judged from it.
    void watchTail(AVTS now_ts) {
        if (!pinnedHere() || !is_master_) return;
        const av::Timestamp last = input_ts_queue_ ? input_ts_queue_->lastTS() : this->edgeSource()->edge()->lastTS();
        if (!last.isValid()) return;
        const AVTS newest = rescaleTS(last, tb_to_rescale_ts_).timestamp();
        const AVTS watch = std::max(secondsToTs(0.1f), 3 * nominalStep());
        const bool watched = tail_input_wait_ ||
                             (last_tail_look_ != AV_NOPTS_VALUE && now_ts - last_tail_look_ <= watch);
        last_tail_look_ = now_ts;
        tail_input_wait_ = false;
        if (newest_seen_ == AV_NOPTS_VALUE) {
            newest_seen_ = newest;
            newest_changed_at_ = now_ts;
            return;
        }
        if (newest == newest_seen_) return;
        if (!watched) {
            newest_changed_at_ = std::min(now_ts, newest_changed_at_ + std::max<AVTS>(0, newest - newest_seen_));
            newest_seen_ = newest;
            return;
        }
        const AVTS arrival_jump = secondsToTs(0.5f);
        const AVTS idle = now_ts - newest_changed_at_;
        const bool stalled = idle > watch;
        if (!stalled && newest < newest_seen_ && newest_seen_ - newest < arrival_jump) return;
        const AVTS ahead = (newest - newest_seen_) - idle;
        if (ahead > arrival_jump || ahead < -arrival_jump || stalled) {
            tail_breaks_.push_back({newest_seen_, newest_changed_at_, newest, now_ts, ahead});
            if (tail_breaks_.size() > kTailBreaksKept) {
                // Full (an input that comes in clumps, an AI lane): a stall goes before a jump.
                auto oldest_stall = std::find_if(tail_breaks_.begin(), tail_breaks_.end(), [arrival_jump](const TailBreak &b) {
                    return b.ahead <= arrival_jump && b.ahead >= -arrival_jump;
                });
                tail_breaks_.erase(oldest_stall != tail_breaks_.end() ? oldest_stall : tail_breaks_.begin());
            }
        }
        if (ahead > arrival_jump || ahead < -arrival_jump) queue_jump_at_ = now_ts;
        newest_seen_ = newest;
        newest_changed_at_ = now_ts;
        // Seen as it came: its release before the delay less its arrival. Not across a break.
        if (!stalled && ahead <= arrival_jump && ahead >= -arrival_jump) {
            const AVTS residual = (newest - (team_->fixedOffset() + shift_)) - now_ts;
            if (settle_until_ != AV_NOPTS_VALUE) {
                if (settle_max_ == AV_NOPTS_VALUE || residual > settle_max_) settle_max_ = residual;
                if (now_ts >= settle_until_) settleAfterPlacement();
                return;   // not published until settled
            }
            if (residual_max_ == AV_NOPTS_VALUE || residual > residual_max_) residual_max_ = residual;
            if (residual_window_at_ == AV_NOPTS_VALUE) residual_window_at_ = now_ts;
            if (now_ts - residual_window_at_ >= secondsToTs(2.0f)) {
                team_->setSourceResidual(sync_source_, residual_max_);
                residual_window_at_ = now_ts;
                residual_max_ = AV_NOPTS_VALUE;
            }
        }
    }

    /// The second of frames after a placement at arrival is held as the source's frames were
    /// before (its residual): a first frame that came late (a decoder's start) or early is not
    /// what the camera keeps. One correction, published for the audio.
    void settleAfterPlacement() {
        const AVTS off = settle_max_ - settle_target_;
        settle_until_ = AV_NOPTS_VALUE;
        settle_max_ = AV_NOPTS_VALUE;
        residual_max_ = AV_NOPTS_VALUE;
        residual_window_at_ = AV_NOPTS_VALUE;
        if (off <= std::max<AVTS>(nominalStep(), secondsToTs(0.02f)) && off >= -std::max<AVTS>(nominalStep(), secondsToTs(0.02f))) return;
        shift_ += off;
        shift_generation_ = team_->publishSourceShift(sync_source_, shift_, true);
        logstream << "fixed offset: " << sync_source_ << " settled after it came back: held " << printDuration(off)
                  << (off > 0 ? " longer" : " shorter") << " than before, correction " << printDuration(shift_);
    }

    /// The first frame of a node created under a pin set before it (pinned here): the input came
    /// back after a group restart. On the source's timeline as it was (a network break) it is due
    /// within the delay and nothing changes. On another timeline (the sender restarted) it is
    /// placed where it arrived, held as the source's frames were held before (the residual its
    /// last master published), and the source's audio is moved with it. Returns true while a
    /// follower waits for that placement.
    bool placeBornFrame(AVTS pkt_ts, AVTS now_ts, bool ticks) {
        const AVTS fixed = team_->fixedOffset();
        const AVTS delay = getUserDelay();
        const AVTS due = pkt_ts - (fixed + shift_) + delay - now_ts;
        if (due >= negative_time_tolerance_ && due <= delay + secondsToTs(1.0f)) {
            born_into_pin_ = false;
            return false;
        }
        if (!is_master_) {
            const auto published = team_->sourceShift(sync_source_);
            if (published.manual && published.generation != shift_generation_) {
                shift_ = published.shift;
                shift_generation_ = published.generation;
                born_into_pin_ = false;
                shift_wait_since_ = AV_NOPTS_VALUE;
                return false;
            }
            if (shift_wait_since_ == AV_NOPTS_VALUE) shift_wait_since_ = now_ts;
            if (now_ts - shift_wait_since_ < secondsToTs(1.0f)) {
                if (!ticks || tick_period_ == 0) this->scheduleProcess(av::Timestamp(now_ts + secondsToTs(0.01f), timebase_));
                return true;
            }
            logstream << "fixed offset: no placement from the master of " << sync_source_ << " within 1 s, placing alone";
        }
        const AVTS residual = team_->sourceShift(sync_source_).residual;
        shift_ = pkt_ts - fixed - (now_ts + (residual == AV_NOPTS_VALUE ? 0 : residual));
        born_into_pin_ = false;
        shift_wait_since_ = AV_NOPTS_VALUE;
        ++placed_at_arrival_;
        if (is_master_) {
            shift_generation_ = team_->publishSourceShift(sync_source_, shift_, true);
            settle_until_ = now_ts + secondsToTs(1.0f);
            settle_target_ = residual == AV_NOPTS_VALUE ? 0 : residual;
            settle_max_ = AV_NOPTS_VALUE;
        }
        logstream << "fixed offset: " << sync_source_ << " came back on another timeline (due in " << printDuration(due)
                  << "), placed where it arrived, correction " << printDuration(shift_) << ", residual "
                  << printDuration(residual == AV_NOPTS_VALUE ? 0 : residual);
        return false;
    }

    /// Follow a jump in this source's timestamps under a fixed team offset. Returns true while a
    /// follower (an audio node) waits for its master's correction for the same jump.
    bool followSourceJump(AVTS pkt_ts, AVTS now_ts, bool ticks) {
        const AVTS fixed = team_->fixedOffset();
        if (fixed != fixed_seen_) {   // synced anew: corrections start over
            const bool born = fixed_seen_ == AV_NOPTS_VALUE && fixed == pin_at_create_;
            fixed_seen_ = fixed;
            shift_ = 0;
            shift_generation_ = 0;
            fixed_prev_pkt_ts_ = AV_NOPTS_VALUE;
            jump_handled_at_ = AV_NOPTS_VALUE;
            steps_count_ = 0;
            steps_next_ = 0;
            tail_breaks_.clear();
            adopt_pending_since_ = AV_NOPTS_VALUE;
            settle_until_ = AV_NOPTS_VALUE;
            settle_max_ = AV_NOPTS_VALUE;
            // Created under this pin: the source's correction so far still holds for its timeline.
            born_into_pin_ = born && pinnedHere();
            if (born_into_pin_) {
                const auto published = team_->sourceShift(sync_source_);
                shift_ = published.shift;
                shift_generation_ = published.generation;
            }
        }
        const auto published = team_->sourceShift(sync_source_);
        // A correction set by command (a host that started after the jump) applies at once.
        if (published.manual && published.generation != shift_generation_) {
            shift_ = published.shift;
            shift_generation_ = published.generation;
        }
        if (fixed_prev_pkt_ts_ == AV_NOPTS_VALUE) return born_into_pin_ ? placeBornFrame(pkt_ts, now_ts, ticks) : false;
        // Handled already (the frame waited for its release, or for room downstream): nothing
        // about it may count again, its step least of all.
        if (jump_handled_at_ == pkt_ts) return false;
        const AVTS step = pkt_ts - fixed_prev_pkt_ts_;
        const AVTS nominal = nominalStep();
        const bool pinned = pinnedHere();
        // The tail saw this frame come after a stall or a jump (pinned here, master only): the
        // previous frame is the newest the tail saw before the break, or came a few frames after it
        // between two looks. The closest such break is this frame's.
        auto tail_it = tail_breaks_.end();
        if (pinned && is_master_) {
            for (auto it = tail_breaks_.begin(); it != tail_breaks_.end(); ++it) {
                if (fixed_prev_pkt_ts_ >= it->from && fixed_prev_pkt_ts_ - it->from <= 4 * std::max<AVTS>(nominal, 1) &&
                    (tail_it == tail_breaks_.end() || it->from >= tail_it->from)) tail_it = it;
            }
        }
        const bool tail_break = tail_it != tail_breaks_.end();
        const TailBreak brk = tail_break ? *tail_it : TailBreak();
        // From the source's own timestamps, never from lateness: a network stall on one host must
        // not move that host alone. A step back is always a jump. A step forward is one only when
        // the frame lies far in the future under the current correction: after lost packets or a
        // stall the next frame is due now or overdue (the timeline did not move; late frames are
        // dropped as before), after a jump ahead it is due about the jump later.
        // Pinned here, a follower takes its master's correction for a jump at its own frame where
        // the timestamps leave their ordinary step (either way), or after 1 s: a jump ahead shorter
        // than the threshold is no jump to it alone.
        if (pinned && !is_master_ && !published.manual && published.generation != shift_generation_) {
            const bool irregular = step <= 0 || (nominal > 0 && 2 * step > 3 * nominal);
            if (adopt_pending_since_ == AV_NOPTS_VALUE) adopt_pending_since_ = now_ts;
            if (irregular || now_ts - adopt_pending_since_ >= secondsToTs(1.0f)) {
                shift_ = published.shift;
                shift_generation_ = published.generation;
                jump_handled_at_ = pkt_ts;
                adopt_pending_since_ = AV_NOPTS_VALUE;
                shift_wait_since_ = AV_NOPTS_VALUE;
                ++jumps_followed_;
                logstream << "fixed offset: timestamps of " << sync_source_ << " stepped " << printDuration(step)
                          << ", took the source's correction " << printDuration(shift_);
                return false;
            }
        }
        // With the delay left out, a frame timed honestly is due between -delay and 0 here.
        const AVTS due_in = (pkt_ts - (fixed + shift_)) - now_ts;
        // Pinned here the tail tells a jump ahead from a stall: the timestamps moved further than
        // the clock did. The head alone cannot (both come after a long step).
        const bool jumped = step < 0 || (step > discontinuity_threshold_ && due_in > discontinuity_threshold_) ||
                            (tail_break && brk.ahead > secondsToTs(0.5f) && step - nominal > secondsToTs(0.25f));
        if (!jumped) {
            if (step > 0 && step_counted_at_ != pkt_ts) {
                addStep(step);
                step_counted_at_ = pkt_ts;
            }
            shift_wait_since_ = AV_NOPTS_VALUE;
            return false;
        }
        if (!is_master_) {
            if (published.generation != shift_generation_) {   // the master's correction for this jump
                shift_ = published.shift;
                shift_generation_ = published.generation;
                jump_handled_at_ = pkt_ts;
                shift_wait_since_ = AV_NOPTS_VALUE;
                logstream << "fixed offset: timestamps jumped by " << printDuration(step) << ", took the source's correction "
                          << printDuration(shift_);
                return false;
            }
            if (shift_wait_since_ == AV_NOPTS_VALUE) shift_wait_since_ = now_ts;
            if (now_ts - shift_wait_since_ < secondsToTs(1.0f)) {
                if (!ticks || tick_period_ == 0) this->scheduleProcess(av::Timestamp(now_ts + secondsToTs(0.01f), timebase_));
                return true;
            }
            logstream << "fixed offset: no correction from the source's master within 1 s, following the jump alone";
        }
        // Continue one ordinary step after the previous frame: exact when no time passed (a wrap,
        // a loop).
        AVTS shift = shift_ + step - nominal;
        AVTS came_late = 0;
        AVTS made_due = 0;
        if (pinned) {
            // Pinned here: keep the hold the source had. Frames that came later than one step after
            // the last one (a restart takes seconds) move later by just that, measured where they
            // arrived (the first new frame taken to arrive in real time up to the newest), so the
            // camera stays with the others. Frames that came sooner keep the continuation; the
            // backlog bound trims a burst. Then the head is never placed overdue.
            if (tail_break) {
                // Both ends taken to arrive in real time from where the tail saw them.
                const AVTS prev_at = std::min(brk.at, brk.from_at + (fixed_prev_pkt_ts_ - brk.from));
                const AVTS arrived = std::min(brk.at, std::max(prev_at, brk.at - (brk.to - pkt_ts)));
                const AVTS late = arrived - prev_at - nominal;
                if (late > std::max(secondsToTs(0.1f), 3 * nominal)) {
                    came_late = late;
                    shift -= late;
                }
            }
            const AVTS due = pkt_ts - (fixed + shift) + getUserDelay() - now_ts;
            if (due < negative_time_tolerance_) {
                made_due = -due;
                shift += due;
            }
        } else {
            // Shared with another host: frames that arrive later than that are moved later by
            // whole seconds of show frames; that part depends on when they arrived here, so two
            // hosts agree unless their arrivals straddle a second.
            const AVTS margin = secondsToTs(0.1f);
            const AVTS release = pkt_ts - (fixed + shift);
            if (release < now_ts + margin) {
                const AVTS tick = team_->syncTick() > 0 ? team_->syncTick() : 1;
                const AVTS quantum = std::max<AVTS>(1, (secondsToTs(1.0f) + tick / 2) / tick) * tick;
                const AVTS behind = now_ts + margin - release;
                shift -= (behind + quantum - 1) / quantum * quantum;
            }
        }
        shift_ = shift;
        jump_handled_at_ = pkt_ts;
        shift_wait_since_ = AV_NOPTS_VALUE;
        if (tail_break) tail_breaks_.erase(tail_breaks_.begin(), tail_it + 1);   // it and the breaks the head has passed
        ++jumps_followed_;
        if (is_master_) shift_generation_ = team_->publishSourceShift(sync_source_, shift);
        logstream << "fixed offset: timestamps of " << sync_source_ << " jumped by " << printDuration(step)
                  << ", correction " << printDuration(shift) << " (step " << printDuration(nominal)
                  << (came_late ? ", came late by " + printDuration(came_late) : std::string())
                  << (made_due ? ", made due now, " + printDuration(made_due) + " later" : std::string())
                  << ", " << jumps_followed_.load() << " followed; realtime.team.source_shift gives it to the other host)";
        return false;
    }

    /// "fixed_max_buffered" (seconds), the max_buffered of a fixed team offset: the newest frame
    /// that has arrived (in "input_ts_queue", else in this node's own input) is held at most the
    /// team's delay plus fixed_max_buffered. Held longer for a second on end (a timestamp jump
    /// placed late, a sender's burst after it reconnects), the source's timeline moves earlier
    /// until it is held the delay plus "fixed_min_buffered" (default 0): the newest frames keep the
    /// delay, and the frames that are overdue then are dropped as late ones are. The correction is
    /// the source's (RealTimeTeam::SourceShift, applied at once), so its audio moves with its
    /// pictures; set it on the source's master. The newest frame is taken to arrive now: the excess
    /// is never overstated, and a source that stalls shows none.
    /// Not for a team shared with another host: that host does not see the arrivals here.
    void boundFixedBacklog(AVTS pkt_ts, AVTS now_ts) {
        if (fixed_max_buffered_ < 0 || !is_master_) return;
        const av::Timestamp last = input_ts_queue_ ? input_ts_queue_->lastTS() : this->edgeSource()->edge()->lastTS();
        if (!last.isValid()) return;
        const AVTS newest = rescaleTS(last, tb_to_rescale_ts_).timestamp();
        // A jump in the queue ahead of the head: until the head reaches it (followSourceJump), the
        // newest frame is on a timeline the offset does not describe yet. Pinned here, watchTail
        // has looked already.
        if (!pinnedHere() && newest != newest_seen_) {
            if (newest_seen_ != AV_NOPTS_VALUE) {
                const AVTS ahead = (newest - newest_seen_) - (now_ts - newest_changed_at_);
                if (ahead > discontinuity_threshold_ || ahead < -discontinuity_threshold_) queue_jump_at_ = now_ts;
            }
            newest_seen_ = newest;
            newest_changed_at_ = now_ts;
        }
        if (jump_handled_at_ == pkt_ts) queue_jump_at_ = AV_NOPTS_VALUE;
        if (settle_until_ != AV_NOPTS_VALUE) {   // settling after a placement at arrival: that corrects it
            excess_since_ = AV_NOPTS_VALUE;
            return;
        }
        if (queue_jump_at_ != AV_NOPTS_VALUE) {
            if (now_ts - queue_jump_at_ < getUserDelay() + secondsToTs(5.0f)) {
                excess_since_ = AV_NOPTS_VALUE;
                return;
            }
            queue_jump_at_ = AV_NOPTS_VALUE;   // not a jump the head ever reached: a burst
        }
        const AVTS excess = (newest - (team_->fixedOffset() + shift_)) - now_ts;   // held beyond the delay
        if (excess <= secondsToTs(fixed_max_buffered_) || excess > secondsToTs(60.0f) || newest < pkt_ts) {
            excess_since_ = AV_NOPTS_VALUE;
            return;
        }
        if (excess_since_ == AV_NOPTS_VALUE) {
            excess_since_ = now_ts;
            excess_min_ = excess;
            return;
        }
        excess_min_ = std::min(excess_min_, excess);
        if (now_ts - excess_since_ < secondsToTs(1.0f)) return;
        const AVTS trim = excess_min_ - secondsToTs(fixed_min_buffered_);
        excess_since_ = AV_NOPTS_VALUE;
        if (trim <= 0) return;
        shift_ += trim;
        shift_generation_ = team_->publishSourceShift(sync_source_, shift_, true);
        ++fixed_backlog_trims_;
        logstream << "fixed offset: the newest frame of " << sync_source_ << " was held " << printDuration(excess_min_)
                  << " beyond the delay, over fixed_max_buffered; timeline moved earlier by " << printDuration(trim)
                  << " (" << fixed_backlog_trims_.load() << " so far)";
    }

    AVTS secondsToTs(float seconds) const {
        return AVTS(seconds * (float)timebase_.den / (float)timebase_.num + 0.5f);
    }
    float tsToSeconds(AVTS ts) const {
        return (float)ts * (float)timebase_.num / (float)timebase_.den;
    }
    std::string printDuration(AVTS duration) {
        if (duration==AV_NOPTS_VALUE) {
            return "NOTS";
        }
        return std::to_string(duration) +
            ((timebase_.num==1 && timebase_.den==1000) ? "ms" : ("*"+std::to_string(timebase_.num)+"/"+std::to_string(timebase_.den)));
    }
    bool anythingBuffered() {
        bool anything_buffered = input_ts_queue_->occupied() > 0;
        for (auto q: intermediate_queues_) {
            if (anything_buffered) break;
            anything_buffered |= (q->occupied() > 0);
        }
        return anything_buffered;
    }
    void maybeStopFlushing() {
        if (!team_) return;
        if (team_->isFlushing()) {
            logstream << "done flushing";
            if (is_master_) {
                team_->reset();
            }
            team_->stopFlushing();
        }
    }
    AVTS getUserDelay() {
        // Get total user delay: team delay (shared, in timebase units) + local delay (per-source, in timebase units)
        AVTS team_delay = team_ ? team_->getUserDelayTS() : 0;
        AVTS local_delay = local_user_delay_.load(std::memory_order_relaxed);
        return team_delay + local_delay;
    }
public:
    using NodeSISO<T, T>::NodeSISO;
    virtual void processNonBlocking(EventLoop& evl, bool ticks) {
        AVTS now_ts_wclk = wallclock.pts();
        AVTS now_ts_wclk_scaled = rescaleTS({now_ts_wclk, wallclock.timeBase()}, timebase_).timestamp();
        if (now_ts_ == AV_NOPTS_VALUE) {
            now_ts_ = now_ts_wclk_scaled;
        } else if (tick_period_ && ticks) {
            now_ts_ += tick_period_;
            AVTS drift = now_ts_ - now_ts_wclk_scaled;
            if (abs(drift) >= tick_period_) {
                tick_drifted_for_++;
                if (tick_drifted_for_ >= 240) {
                    logstream << "tick clock drifted from wallclock by " << printDuration(drift) << ", resyncing tick clock";
                    now_ts_ = now_ts_wclk_scaled;
                    tick_drifted_for_ = 0;
                    woken_too_late_ = true;
                }
            } else {
                tick_drifted_for_ = 0;
            }
        } else {
            now_ts_ = now_ts_wclk_scaled;
        }
        
        bool process_next;
        int iter = 0;

        do {
            iter++;
            AVTS iter_begin = wallclock.pts();
            if (!ticks) now_ts_ = rescaleTS({iter_begin, wallclock.timeBase()}, timebase_).timestamp();

            process_next = false;
            bool emit = true;
            bool consume = true;
            bool marker = false; // an end-of-stream marker on its way to the sink (forward_eof)
            T* dataptr = this->source_->peek(0);
            if (dataptr==nullptr) {
                woken_too_late_ = false;
                tail_input_wait_ = true;
                if (!ticks) {
                    // retry when we have packet in source queue
                    this->processWhenSignalled(this->edgeSource()->edge()->producedEvent());
                }
                if (input_ts_queue_ != nullptr && !anythingBuffered()) {
                    maybeStopFlushing();
                }
                return;
            }
            AVTS peeked = wallclock.pts();

            T &data = *dataptr;
            stampCapture(data);

            AVTS now_ts = now_ts_;
            AVTS new_pts = now_ts;
            // A fixed team offset is never re-derived from what arrived when.
            const bool fixed = team_ && team_->hasFixedOffset();
            av::Timestamp pkt_ts_with_tb = TSGetter<T>::getWithTB(data);
            AVTS pkt_ts = rescaleTS(pkt_ts_with_tb, tb_to_rescale_ts_).timestamp();
            if ( (pkt_ts != AV_NOPTS_VALUE) && (pkt_ts != (AV_NOPTS_VALUE+1)) ) { // FIXME: why +1 ???
                if (input_ts_queue_ != nullptr) {
                    av::Timestamp input_ts = input_ts_queue_->lastTS();

                    if (input_ts.isValid() && team_ && !fixed) {
                        float buffered = anythingBuffered() ? addTS(input_ts, negateTS(pkt_ts_with_tb)).seconds() : 0;
                        float user_delay_sec = tsToSeconds(getUserDelay());
                        float sec_min = min_buffered_ + user_delay_sec;
                        float sec_max = max_buffered_ + user_delay_sec;
                        if ((buffered > sec_max) || (team_->isFlushing() && (buffered > sec_min))) {
                            if (!team_->isFlushing()) {
                                logstream << "too many seconds buffered: " << buffered << " > " << sec_max << ", flushing";
                                team_->startFlushing();
                            }
                            ready_ = false;
                            if (team_) team_->setFirst(true);
                            this->source_->pop();
                            this->yieldAndProcess();
                            return;
                        } else {
                            maybeStopFlushing();
                        }
                    }
                }
                bool waiting_for_shift = false;
                if (fixed) {
                    if (tai_delay_ != AV_NOPTS_VALUE) followTaiClock(now_ts);
                    watchTail(now_ts);
                    waiting_for_shift = followSourceJump(pkt_ts, now_ts, ticks);
                    if (!waiting_for_shift) boundFixedBacklog(pkt_ts, now_ts);
                    offset_ = team_->fixedOffset() + shift_;
                    source_shift_seen_.store(shift_, std::memory_order_relaxed);
                    ready_ = true;
                    team_->watchClock();
                } else if (emit && team_) {
                    if (ready_) {
                        offset_ = team_->getOffset(offset_);
                    } else {
                        offset_ = team_->getOffset();
                    }
                    ready_ = offset_ != AV_NOPTS_VALUE; // if offset was initialized by a member of our team, trust it
                }
                if (waiting_for_shift) {
                    emit = false;
                    consume = false;
                } else if (ready_) {
                    AVTS user_delay = getUserDelay();

                    // If user_delay decreased since last time, enter bounded "catch-up" mode.
                    // We will discard enough frames to remove only the delta delay from already buffered timeline.
                    if (user_delay < last_user_delay_seen_) {
                        catchup_remaining_ += (last_user_delay_seen_ - user_delay);
                        catchup_prev_pkt_ts_ = AV_NOPTS_VALUE;
                    }
                    last_user_delay_seen_ = user_delay;

                    // Add user delay to shift output timeline (positive = more latency)
                    AVTS diff = (pkt_ts - offset_) - now_ts + user_delay;

                    // Catch-up: when delay is reduced, previously buffered frames are now "late".
                    // Don't resync/flush everything; just discard enough timeline to match the new delay.
                    if (catchup_remaining_ > 0 && diff < 0) {
                        emit = false;
                        // keep consume=true so we pop the frame and advance
                        if (!ticks) {
                            this->yieldAndProcess();
                        } else {
                            process_next = true;
                        }
                    } else
                    if (fixed && (diff < negative_time_tolerance_)) {
                        // Too late for its release time: gone, like a frame the network lost. The
                        // offset stays, so the source is back in step with the next frame in time.
                        ++fixed_late_drops_;
                        if (fixed_last_report_ == AV_NOPTS_VALUE || now_ts - fixed_last_report_ >= secondsToTs(1.0f)) {
                            logstream << "fixed offset: frame of " << sync_source_ << " late by " << printDuration(-diff) << ", dropped ("
                                      << fixed_late_drops_.load() << " so far)";
                            fixed_last_report_ = now_ts;
                        }
                        emit = false;
                        if (!ticks) {
                            this->yieldAndProcess();
                        } else {
                            process_next = true;
                        }
                    } else if ((!woken_too_late_) && (diff < negative_time_tolerance_)) {
                        logstream << "negative time to wait " << printDuration(diff) << ", resyncing.";
                        ready_ = false;
                    } else if ((!woken_too_late_) && (diff < negative_time_discard_)) {
                        logstream << "negative time to wait " << printDuration(diff) << ", discarding frame.";
                        emit = false;
                        if (!ticks) {
                            // process next packet
                            this->yieldAndProcess();
                        }
                    } else if (fixed || diff < discontinuity_threshold_) {
                        // With a fixed offset a frame far ahead of its release time simply waits.
                        if (fixed || now_ts - last_wait_ < max_no_wait_period_) {
                            if (no_wait_notified_) {
                                logstream << "input no longer queued, returning to realtime mode.";
                                no_wait_notified_ = false;
                            }
                            if (diff >= clock_step_) {
                                emit = false;
                                consume = false;
                                woken_too_late_ = false;
                                // retry after waiting – schedule even if called from a tick when no internal tick clock is used.
                                // Pinned here, look again at least every 0.1 s: a correction for the head
                                // (its master's, a trim) and the tail are seen while it waits.
                                if (!ticks || (tick_period_ == 0)) {
                                    const AVTS wait = (fixed && pinnedHere()) ? std::min(diff, secondsToTs(0.1f)) : diff;
                                    this->scheduleProcess(av::Timestamp(now_ts + wait, timebase_));
                                }
                            } else {
                                new_pts += diff;
                            }
                        } else {
                            if (!no_wait_notified_) {
                                logstream << "input queued constantly for " << printDuration(now_ts-last_wait_) << ", bypassing.";
                                no_wait_notified_ = true;
                            }
                            ready_ = false;
                            if (team_) team_->setFirst(true);
                        }
                    } else {
                        // diff >= discontinuity_threshold_
                        logstream << "discontinuity detected, " << printDuration(diff) << ", resyncing.";
                        if (team_ && is_master_) {
                            team_->reset();
                        }
                        ready_ = false;
                        if (team_) team_->setFirst(true);
                    }
                }
                if ((!ready_) && consume && !fixed) {
                    // offset_ must be set only when consuming, because it marks sync point
                    offset_ = (pkt_ts - now_ts) - ((team_ && team_->isFirst()) ? initial_jitter_margin_ : jitter_margin_);
                    if (team_) team_->setFirst(false);
                    if (team_) {
                        offset_ = team_->updateOffset(offset_);
                    }
                    ready_ = true;
                }
            } else { // NO PTS
                if (isEofMarker(data)) {
                    eof_frame_wallclock_.store(last_frame_wallclock_.load());
                    eof_frame_timestamp_.store(last_frame_timestamp_.load());
                    is_eof_ = true;
                    logstream << "EOF detected (wallclock: " << eof_frame_wallclock_.load() << ", timestamp: " << eof_frame_timestamp_.load() << ")";
                    // Forwarded like a frame, with the same retry on a full sink, so it
                    // stays in order behind the last frame.
                    marker = forward_eof_;
                }
                emit = marker;
                if (!emit && !ticks) {
                    // process next packet
                    this->yieldAndProcess();
                }
            }

            AVTS before_emit = wallclock.pts();

            if (emit) {
                av::Timestamp orig_pts = data.pts();
                const bool stamp = set_pts_ && !marker; // a marker is recognised by having no PTS
                if (stamp) {
                    data.setTimeBase(av::Rational());
                    data.setPts({new_pts, timebase_});
                }
                if (!this->edgeSink()->tryPutForRetry(data)) {
                    if (stamp) {
                        // putting failed, restore original PTS because we will process this frame next time
                        data.setTimeBase(av::Rational());
                        data.setPts(orig_pts);
                    }
                    if (!ticks) {
                        // retry when we have space in sink
                        this->processWhenSignalled(this->edgeSink()->edge()->consumedEvent());
                    }
                    consume = false;
                } else {
                    if (!marker) {
                        setLastFrame(dataptr);
                        if (avp::SyncTrace::enabled() && stamp && pkt_ts != AV_NOPTS_VALUE)
                            sync_trace_.add(pkt_ts, avp::clock_origin_detail::readNs(CLOCK_MONOTONIC), {new_pts});
                    }
                    if (!ticks && iter >= 8) {
                        // Bound catch-up work so other sources on the loop get a turn.
                        this->yieldAndProcess();
                    } else {
                        // Inspect the next frame now: normally it needs a timer or an
                        // input wait, not another callback on this same event loop.
                        process_next = true;
                    }
                }
            }

            AVTS emitted = wallclock.pts();

            if (consume) {
                // If we are catching up after delay decrease, track how much timeline we have discarded so far.
                // Use pkt_ts delta between consumed frames to estimate skipped duration (works for audio+video).
                if (catchup_remaining_ > 0 && pkt_ts != AV_NOPTS_VALUE && pkt_ts != (AV_NOPTS_VALUE + 1)) {
                    if (catchup_prev_pkt_ts_ != AV_NOPTS_VALUE && pkt_ts > catchup_prev_pkt_ts_) {
                        AVTS advanced = pkt_ts - catchup_prev_pkt_ts_;
                        if (advanced > 0) {
                            catchup_remaining_ -= std::min(catchup_remaining_, advanced);
                        }
                    }
                    catchup_prev_pkt_ts_ = pkt_ts;
                    if (catchup_remaining_ <= 0) {
                        catchup_remaining_ = 0;
                        catchup_prev_pkt_ts_ = AV_NOPTS_VALUE;
                    }
                }
                if (team_ && team_->hasFixedOffset() && pkt_ts != AV_NOPTS_VALUE && pkt_ts != (AV_NOPTS_VALUE + 1)) {
                    fixed_prev_pkt_ts_ = pkt_ts;
                    jump_handled_at_ = AV_NOPTS_VALUE;   // the marker is the head's alone
                }
                this->source_->pop();

                // check whether there is next packet in the input queue 
                T* ptr = this->source_->peek(0);
                if (ptr==nullptr || last_wait_==0) {
                    // we'll probably wait for packet in next process() iteration
                    last_wait_ = wallclock.pts();
                }
            }

            AVTS iter_end = wallclock.pts();
            AVTS wclk_diff = iter_end - iter_begin;
            if (wclk_diff>3) {
                logstream << "rt iter peek: " << (peeked-iter_begin) << ", calc: " << (before_emit-peeked) << ", emit: " << (emitted-before_emit) << ", consume: " << (iter_end-emitted);
            }

        } while (process_next);

        if (iter < 2) {
            woken_too_late_ = false;
        }

        AVTS exit_wclk = wallclock.pts();
        AVTS wclk_diff = exit_wclk - now_ts_wclk;
        if (wclk_diff>4) logstream << "RealTimeSpeed::processNonBlocking took " << wclk_diff << "ms, did " << iter << " iterations";
    }
    void setLastFrame(av::VideoFrame* frm) {
        auto frame_no = av_dict_get(frm->raw()->metadata, "frame_no", nullptr, 0);
        if (frame_no) {
            last_frame_number_ = std::atoll(frame_no->value);
        }
        auto frame_ts = av_dict_get(frm->raw()->metadata, "frame_ts", nullptr, 0);
        if (frame_ts) {
            last_frame_timestamp_ = std::atoll(frame_ts->value);
            if (is_eof_ && (eof_frame_wallclock_ != last_frame_wallclock_)) {
                eof_frame_wallclock_ = -1;
                eof_frame_timestamp_ = -1;
                is_eof_ = false;
                logstream << "no EOF anymore";
            }
        }
        auto frame_wc = av_dict_get(frm->raw()->metadata, "wallclock", nullptr, 0);
        if (frame_wc) {
            last_frame_wallclock_ = std::atoll(frame_wc->value);
        }
    }
    void setLastFrame(av::AudioSamples* frm) {
        // read only frame_ts
        auto frame_ts = av_dict_get(frm->raw()->metadata, "frame_ts", nullptr, 0);
        if (frame_ts) {
            last_frame_timestamp_ = std::atoll(frame_ts->value);
        }
    }
    void setLastFrame(EglImageFrame* frm) {
        if (frm->hasMetadata("frame_no")) {
            last_frame_number_ = std::atoll(frm->getMetadata("frame_no").c_str());
        }
        if (frm->hasMetadata("frame_ts")) {
            last_frame_timestamp_ = std::atoll(frm->getMetadata("frame_ts").c_str());
            if (is_eof_ && (eof_frame_wallclock_ != last_frame_wallclock_)) {
                eof_frame_wallclock_ = -1;
                eof_frame_timestamp_ = -1;
                is_eof_ = false;
                logstream << "no EOF anymore";
            }
        }
        if (frm->hasMetadata("wallclock")) {
            last_frame_wallclock_ = std::atoll(frm->getMetadata("wallclock").c_str());
        }
    }
    template<typename T2> void setLastFrame(T2) {
    }
    virtual int64_t getCurrentFrameNumber() override {
        return last_frame_number_;
    }
    virtual int64_t getCurrentFrameTimestamp() override {
        return last_frame_timestamp_;
    }
    virtual int64_t getCurrentFrameWallclock() override {
        return last_frame_wallclock_;
    }
    bool isEof() override {
        return is_eof_;
    }
    Parameters getObject(const std::string name) override {
        if (name == "info") {
            Parameters res;
            AVTS team_delay = team_ ? team_->getUserDelayTS() : 0;
            AVTS local_delay = local_user_delay_.load(std::memory_order_relaxed);
            AVTS total_delay = team_delay + local_delay;
            float total_delay_sec = tsToSeconds(total_delay);
            float team_delay_sec = tsToSeconds(team_delay);
            float local_delay_sec = tsToSeconds(local_delay);
            res["user_delay_sec"] = total_delay_sec;
            res["user_delay_ts"] = total_delay;
            res["team_delay_sec"] = team_delay_sec;
            res["local_delay_sec"] = local_delay_sec;
            res["timebase"] = std::to_string(timebase_.num) + "/" + std::to_string(timebase_.den);
            res["ready"] = ready_;
            res["offset_ts"] = offset_;
            res["offset_fixed"] = team_ && team_->hasFixedOffset();
            res["late_drops"] = fixed_late_drops_.load();
            res["backlog_trims"] = fixed_backlog_trims_.load();
            res["jumps_followed"] = jumps_followed_.load();
            res["placed_at_arrival"] = placed_at_arrival_.load();
            res["source_shift_ts"] = source_shift_seen_.load(std::memory_order_relaxed);
            res["clock_drift_ns"] = team_ ? team_->clockDriftNs() : 0;
            return res;
        } else if (name == "sync_trace") {
            // [source timestamp, released at (monotonic ns), stamped timestamp], oldest first; the
            // timestamps in "timebase" units. Empty unless AVP_SYNC_TRACE=1.
            Parameters res;
            res["timebase"] = std::to_string(timebase_.num) + "/" + std::to_string(timebase_.den);
            res["offset_ts"] = offset_;
            Parameters rows = Parameters::array();
            for (const auto &entry : sync_trace_.snapshot())
                rows.push_back({entry.key, entry.at_ns, entry.detail.empty() ? int64_t(0) : entry.detail[0]});
            res["released"] = rows;
            return res;
        } else if (name == "delay") {
            Parameters res;
            AVTS team_delay = team_ ? team_->getUserDelayTS() : 0;
            AVTS local_delay = local_user_delay_.load(std::memory_order_relaxed);
            AVTS total_delay = team_delay + local_delay;
            float total_delay_sec = tsToSeconds(total_delay);
            float team_delay_sec = tsToSeconds(team_delay);
            float local_delay_sec = tsToSeconds(local_delay);
            res["sec"] = total_delay_sec;
            res["ms"] = total_delay_sec * 1000.0f;
            res["ts"] = total_delay;
            res["team_sec"] = team_delay_sec;
            res["team_ms"] = team_delay_sec * 1000.0f;
            res["local_sec"] = local_delay_sec;
            res["local_ms"] = local_delay_sec * 1000.0f;
            return res;
        } else if (name == "team_delay") {
            if (!team_) {
                throw Error("Node does not belong to a team");
            }
            Parameters res;
            float team_delay_sec = team_->getUserDelay();
            res["sec"] = team_delay_sec;
            res["ms"] = team_delay_sec * 1000.0f;
            return res;
        }
        throw Error("Unknown object to get");
    }
    void setObject(const std::string name, const Parameters& p) override {
        // Accept either:
        // - number: seconds (e.g. 0.250)
        // - object: {"ms":250} or {"sec":0.25} or {"seconds":0.25}
        float sec = 0.0f;

        if (p.is_number()) {
            sec = p.get<float>();
        } else if (p.is_object()) {
            if (p.contains("ms")) {
                sec = p["ms"].get<float>() / 1000.0f;
            } else if (p.contains("sec")) {
                sec = p["sec"].get<float>();
            } else if (p.contains("seconds")) {
                sec = p["seconds"].get<float>();
            } else {
                throw Error("delay object must contain ms/sec/seconds");
            }
        } else {
            throw Error("delay must be a number (seconds) or an object");
        }

        AVTS d = secondsToTs(sec);

        if (name == "delay") {
            // Set local delay (per-source), even when team exists
            // This allows per-source compensation on top of shared team delay
            local_user_delay_.store(d, std::memory_order_relaxed);
        } else {
            throw Error("Unknown object to set");
        }
    }
    virtual void resetInput() override {
        last_wait_ = 0;
        if (team_) {
            team_->reset();
        }
    }
    static std::shared_ptr<RealTimeSpeed> create(NodeCreationInfo &nci) {
        EdgeManager &edges = nci.edges;
        const Parameters &params = nci.params;
        std::shared_ptr<RealTimeSpeed> r = NodeSISO<T, T>::template createCommon<RealTimeSpeed>(edges, params);
        r->capture_identity_ = params.value("capture_identity", false);
        AVRational timebase = wallclock.timeBase();
        if (params.count("time_base")) {
            // The unit of the node's clock and of the timestamps set_pts stamps. Nothing ticks at it:
            // without a tick source the node still wakes for a frame and for its release time.
            if (params.count("tick_period")) throw Error("realtime: give time_base or tick_period, not both");
            timebase = parseRatio(params["time_base"]);
            if (timebase.num <= 0 || timebase.den <= 0) throw Error("realtime: time_base must be a positive ratio of seconds");
            logstream << "timebase " << timebase.num << "/" << timebase.den;
        } else if (params.count("tick_period")) {
            int tb_den_mult = 4;
            timebase = parseRatio(params["tick_period"]);
            r->tick_period_ = tb_den_mult;
            while ((tb_den_mult%2)==0 && (timebase.num%2)==0) {
                tb_den_mult /= 2;
                timebase.num /= 2;
            }
            timebase.den *= tb_den_mult;
            logstream << "tick period " << r->tick_period_ << ", timebase " << timebase.num << "/" << timebase.den;
        }
        r->timebase_ = timebase;
        r->tb_to_rescale_ts_ = timebase;
        r->clock_step_ = std::max<AVTS>(1, rescaleTS({1, wallclock.timeBase()}, timebase).timestamp());
        auto secondsToTs = [timebase](float seconds) -> AVTS {
            return seconds*(float)timebase.den / (float)timebase.num + 0.5;
        };
        if (params.count("leak_after")) {
            r->max_no_wait_period_ = secondsToTs(params["leak_after"]);
        }
        if (params.count("speed")) {
            float speed = params["speed"];
            r->tb_to_rescale_ts_ = { timebase.num, int(float(timebase.den)/speed + 0.5f) };
        }
        if (params.count("negative_time_tolerance")) {
            r->negative_time_tolerance_ = -secondsToTs(params["negative_time_tolerance"]);
        }
        if (params.count("negative_time_discard")) {
            r->negative_time_discard_ = -secondsToTs(params["negative_time_discard"]);
        }
        if (r->negative_time_discard_ == AV_NOPTS_VALUE) {
            r->negative_time_discard_ = r->negative_time_tolerance_;
        }
        if (params.count("discontinuity_threshold")) {
            r->discontinuity_threshold_ = secondsToTs(params["discontinuity_threshold"]);
        }
        if (params.count("jitter_margin")) {
            r->jitter_margin_ = secondsToTs(params["jitter_margin"]);
        }
        if (params.count("initial_jitter_margin")) {
            r->initial_jitter_margin_ = secondsToTs(params["initial_jitter_margin"]);
        } else {
            r->initial_jitter_margin_ = r->jitter_margin_;
        }
        if ((r->jitter_margin_ >= r->discontinuity_threshold_) || (r->initial_jitter_margin_ >= r->discontinuity_threshold_)) {
            logstream << "WARNING: (initial_)jitter_margin >= discontinuity_threshold, it don't work correctly!";
        }
        if (params.count("team")) {
            r->team_ = InstanceSharedObjects<RealTimeTeam>::get(nci.instance, params["team"]);
            if (r->team_->hasFixedOffset()) r->pin_at_create_ = r->team_->fixedOffset();
            r->team_->checkTimeBase(timebase);
            r->team_->addSeekTarget(r);
            // "sync": {"fps": "30000/1001", "offset": <shared offset>}: the same as realtime.team.sync
            // with that offset, for a graph built from a script. The offset is in 1/120000 s and fps is
            // the program's exact rate. Every member may carry it; it must agree.
            // Any other keys are the leader's terms (latency_us, delay), checked as the command does.
            if (params.count("sync")) {
                const auto &sync = params["sync"];
                const AVRational fps = avp::parseShowRate(sync.at("fps").get<std::string>());
                auto show = InstanceSharedObjects<avp::ShowSync>::get(nci.instance, "show_sync");
                std::map<std::string, std::string> peer;
                for (const auto &[key, value] : sync.items())
                    if (key != "fps" && key != "offset")
                        peer[key] = value.is_string() ? value.template get<std::string>() : value.dump();
                if (!peer.empty()) {
                    peer["fps"] = std::to_string(fps.num) + "/" + std::to_string(fps.den);
                    r->team_->checkPeer(peer, *show, fps, true);
                }
                r->team_->syncHosts(fps, std::optional<AVTS>(sync.at("offset").get<AVTS>()), show);
            }
        }
        // "tai_delay" (seconds): the source stamps its frames with their TAI times, as an MXL flow's
        // grain indices are, and each is released that long after its own time, never after its
        // arrival: a frame late for it goes at once (or is dropped past negative_time_tolerance)
        // and the next one is on time again. It fixes the team's offset, so the team is this
        // node's alone, and a "sync" does not go with it.
        if (params.count("tai_delay")) {
            if (!r->team_ || params.count("sync")) throw Error("realtime: tai_delay needs a team of its own and no sync");
            r->tai_delay_ = secondsToTs(params["tai_delay"]);
            r->fixTaiOffset();
        }
        if (params.count("master")) {
            r->is_master_ = params["master"];
        }
        // "sync_source": the source this node paces, shared by its video and audio nodes so a
        // timestamp jump moves both by one correction (followSourceJump). Default: the node.
        r->sync_source_ = params.value("sync_source", params.value("name", std::string("realtime")));
        if (params.count("input_ts_queue")) {
            r->input_ts_queue_ = edges.findAny(params["input_ts_queue"]);
            if (r->input_ts_queue_ == nullptr) {
                throw Error("input_ts_queue doesn't exist");
            }
        }
        if (params.count("intermediate_queues")) {
            for (const std::string &qname: jsonToStringList(params["intermediate_queues"])) {
                std::shared_ptr<EdgeBase> q = edges.findAny(qname);
                if (q==nullptr) {
                    throw Error("queue " + qname + " from intermediate_queues doesn't exist");
                }
                r->intermediate_queues_.push_back(q);
            }
        }
        if (params.count("max_buffered")) {
            r->max_buffered_ = params["max_buffered"];
        }
        if (params.count("fixed_max_buffered")) {
            r->fixed_max_buffered_ = params["fixed_max_buffered"];
        }
        if (params.count("fixed_min_buffered")) {
            r->fixed_min_buffered_ = params["fixed_min_buffered"];
        }
        if (params.count("min_buffered")) {
            r->min_buffered_ = params["min_buffered"];
        }
        if (params.count("set_pts")) {
            r->set_pts_ = params["set_pts"];
        }
        if (params.count("forward_eof")) {
            r->forward_eof_ = params["forward_eof"];
        }
        return r;
    }
};

DECLNODE_ATD(realtime, RealTimeSpeed);
