#pragma once

#include "primitives/TickGrid.hpp"
#include "primitives/Cadence.hpp"
#include <algorithm>
#include <cmath>
#include <deque>
#include <functional>
#include <limits>
#include <optional>
#include <stdexcept>
#include <string>
#include <utility>
#include <vector>

namespace avp::mixer {

enum class TimestampMode { Cadence, Presentation };

// Frame is a reference-owning value (e.g. VideoFrame or EglImageFrame).
// Rendering adapters retain the decision until their output is accepted. Its frame pointers
// borrow the queue/held values, which cannot be replaced until commit().
template<class Frame> class Playout {
public:
    struct Stats {
        uint64_t repeats = 0;
        uint64_t discarded = 0;
        uint64_t overflow = 0;
        uint64_t discontinuities = 0;
        uint64_t phase_corrections = 0;
    };
    struct Decision {
        int64_t index;
        std::vector<const Frame*> frames;
    };

private:
    static constexpr size_t kQueueCapacity = 8;
    struct Entry { int64_t index; Frame frame; };
    struct Input {
        std::deque<Entry> queue;
        std::optional<Frame> held;
        std::optional<int64_t> held_index;
        std::optional<int64_t> next_index;
        std::optional<Cadence> cadence;
        std::optional<int64_t> valid_from_ns;
        bool ended = false;
        // Its source left the show (releaseInput) and has shown nothing since: no tick waits for
        // it and it does not keep the playout from finishing, until a tick shows its picture.
        bool released = false;
        // The source gives nothing and the playout has no picture of it: a warm reset found its
        // held picture stale, or its node heard nothing from it for as long as it would wait
        // (markSilent). No tick and no layout switch waits for it, as for a released one, until a
        // tick shows its picture. Unlike a released one it still counts for finished(): its
        // stream has not ended, so going silent can never end the playout.
        bool silent = false;
        bool active = true;
        bool prewarm = false;
        int64_t offset_ticks = 0;   // configuration: survives resetInput
        Stats stats;
    };
    TickGrid rate_;
    TimestampMode timestamp_mode_;
    int64_t latency_ns_;
    std::vector<Input> inputs_;
    std::optional<int64_t> index_;
    std::optional<Decision> pending_;
    std::optional<int64_t> waiting_deadline_;
    std::optional<size_t> same_tick_input_;
    std::optional<size_t> held_back_by_;   // see heldBackBy()
    std::vector<size_t> consume_;
    bool started_ = false;
    uint64_t missed_deadlines_ = 0;
    bool never_ends_ = false;   // see setNeverEnds()
    // The ticks before the first commit after a reset were held for warm-up or not
    // clocked at all (a node idles an inactive playout); they are not missed deadlines.
    bool reset_since_commit_ = false;
    std::function<bool(const Frame &, const Frame &)> same_source_;   // see setRetirement()
    std::function<void(Frame)> retire_;

    // `frame` is about to be dropped and `next`, if any, takes its place.
    void release(Frame &frame, const Frame *next) {
        if (retire_ && !(next && same_source_(frame, *next))) retire_(std::move(frame));
    }
    void releaseQueue(Input &state, const Frame *next) {
        for (auto &entry : state.queue) release(entry.frame, next);
        state.queue.clear();
    }

public:
    Playout(size_t inputs, TickGrid rate, std::optional<double> latency_ms = {},
            TimestampMode timestamp_mode = TimestampMode::Cadence)
        : rate_(rate), timestamp_mode_(timestamp_mode), latency_ns_(rate.time(2)),
          inputs_(inputs), consume_(inputs) {
        if (!inputs) throw std::invalid_argument("mixer needs inputs");
        if (latency_ms) {
            if (!std::isfinite(*latency_ms) || *latency_ms < 0 ||
                *latency_ms >= static_cast<double>(std::numeric_limits<int64_t>::max()) / 1000000)
                throw std::invalid_argument("mixer latency_ms must be finite and nonnegative");
            latency_ns_ = static_cast<int64_t>(*latency_ms * 1000000);
        }
        // Reserve two queue entries for phase alignment and an arriving frame;
        // larger delays would silently evict frames before their deadlines.
        if (latency_ns_ > rate_.time(kQueueCapacity - 2))
            throw std::invalid_argument("mixer latency_ms exceeds the six-frame buffer budget");
    }

    /// A source's last frame can own its decoder, whose teardown takes hundreds of milliseconds:
    /// a frame not followed by one of its own source goes to `retire`, away from the thread
    /// that ticks. Frames of a running source are dropped in place, so their surfaces go back
    /// to the decoder at once. `same_source` tells whether two frames share their producer.
    void setRetirement(std::function<bool(const Frame &, const Frame &)> same_source,
                       std::function<void(Frame)> retire) {
        same_source_ = std::move(same_source);
        retire_ = std::move(retire);
    }

    // Presentation mode: treat this input's frames as `ticks` output ticks later than
    // stamped, e.g. a source that is itself rendered one tick behind its timestamps,
    // without raising the latency of every other input. The slot index moves, not the
    // nanosecond timestamp, so rates whose tick is not a whole number of ns stay exact.
    void setInputOffset(size_t input, int64_t ticks) {
        if (timestamp_mode_ != TimestampMode::Presentation)
            throw std::invalid_argument("mixer input offset requires presentation timestamps");
        if (ticks < 0 || ticks > int64_t(kQueueCapacity) ||
            latency_ns_ + rate_.time(ticks) > rate_.time(kQueueCapacity - 2))
            throw std::invalid_argument("mixer latency plus input offset exceeds the six-frame buffer budget");
        inputs_.at(input).offset_ticks = ticks;
    }

    // A renderer upstream may be working to exactly this compositor's
    // deadline. Give it a bounded chance to deliver the matching picture.
    void setSameTickInput(size_t input) {
        if (timestamp_mode_ != TimestampMode::Presentation || input >= inputs_.size())
            throw std::invalid_argument("same_tick_input requires a presentation input");
        same_tick_input_ = input;
    }

    void push(size_t input, Frame frame, int64_t timestamp_ns) {
        if (pending_) throw std::logic_error("commit mixer decision before pushing");
        auto &state = inputs_.at(input);
        if (!state.active && !state.prewarm) return;
        if (state.valid_from_ns && timestamp_ns + rate_.time(state.offset_ticks) < *state.valid_from_ns) {
            ++state.stats.discarded;
            return;
        }
        state.ended = false;
        int64_t slot;
        if (timestamp_mode_ == TimestampMode::Presentation) {
            slot = rate_.nearestIndex(timestamp_ns) + state.offset_ticks;
            if (state.next_index && slot < *state.next_index - 1) {
                state.stats.discarded += state.queue.size();
                releaseQueue(state, &frame);
                ++state.stats.discontinuities;
            }
            state.next_index = slot + 1;
        } else {
            if (!state.cadence) state.cadence.emplace(rate_, latency_ns_);
            const auto position = state.cadence->observe(timestamp_ns);
            slot = position.index;
            if (position.discontinuity) {
                state.stats.discarded += state.queue.size();
                releaseQueue(state, &frame);
                ++state.stats.discontinuities;
            } else if (position.phase_shift) {
                for (auto &entry : state.queue) entry.index += position.phase_shift;
                ++state.stats.phase_corrections;
            }
        }
        // Missing paints can leave the inferred cadence behind the output.
        // Recover only a fresh frame assigned to an already committed slot;
        // ordinary jitter inside the buffer and stale catch-up bursts retain
        // their original timing. Queued older frames must not be relabelled.
        if (state.cadence && started_ && slot < *index_ &&
            timestamp_ns >= rate_.time(*index_)) {
            state.cadence->advance(*index_ - slot);
            slot = *index_;
            ++state.stats.phase_corrections;
        }
        while (state.queue.size() >= kQueueCapacity) {
            release(state.queue.front().frame, &state.queue[1].frame);
            state.queue.pop_front();
            ++state.stats.overflow;
            ++state.stats.discarded;
        }
        state.queue.push_back({slot, std::move(frame)});
        if (!index_ || (!started_ && slot < *index_)) index_ = slot;
    }

    const Decision *prepare(int64_t now_ns, bool require_all = false) {
        if (pending_) return &*pending_;
        if (!index_ || now_ns < rate_.time(*index_) + latency_ns_) return nullptr;
        auto scheduled = std::max(*index_, rate_.atOrBefore(now_ns - latency_ns_));
        waiting_deadline_.reset();
        if (require_all) {
            for (size_t i = 0; i < inputs_.size(); ++i) {
                const auto &input = inputs_[i];
                // A source joining a running output (released) must not move the tick to its
                // first frame: it shows nothing until that frame's tick comes on its own.
                // Nor one that went silent: a tick must not wait for a source that may never come.
                if (!input.active || input.held || input.ended || input.released || input.silent) continue;
                if (input.queue.empty()) {
                    held_back_by_ = i;
                    return nullptr;
                }
                if (input.queue.front().index > scheduled) {
                    scheduled = input.queue.front().index;
                    held_back_by_ = i;
                }
            }
            waiting_deadline_ = rate_.time(scheduled) + latency_ns_;
            if (now_ns < *waiting_deadline_) return nullptr;
        }
        if (same_tick_input_) {
            const auto &base = inputs_[*same_tick_input_];
            if (base.active && !base.ended && !base.released && !base.silent && base.held_index &&
                *base.held_index < scheduled && (base.queue.empty() || base.queue.back().index < scheduled)) {
                // A fixed limit relative to this tick, never extended by wakeups.
                const auto until = rate_.time(scheduled) + latency_ns_ +
                                   std::min<int64_t>(5000000, rate_.time(1) / 4);
                if (now_ns < until) {
                    waiting_deadline_ = until;
                    return nullptr;
                }
            }
        }
        pending_ = Decision{scheduled, {}};
        pending_->frames.reserve(inputs_.size());
        for (size_t i = 0; i < inputs_.size(); ++i) {
            auto &input = inputs_[i];
            size_t count = 0;
            for (const auto &entry : input.queue) {
                if (entry.index > scheduled) break;
                ++count;
            }
            consume_[i] = count;
            pending_->frames.push_back(count ? &input.queue[count-1].frame
                                             : input.held ? &*input.held : nullptr);
        }
        return &*pending_;
    }

    /// Drops the frames no tick can show any more. A tick shows the newest frame stamped at or
    /// before it, and the earliest tick still to be drawn is the one due at `now_ns`: a frame
    /// whose successor is at or before that tick has been superseded for good. Without this a
    /// playout that cannot tick (an input without a picture yet, as at the start of a show) holds
    /// kQueueCapacity frames of every other input, each of them a device buffer its source's
    /// pool then keeps for the life of the show. A cadence can still move queued frames one tick
    /// later, so there one more is kept. Nothing is dropped while a decision awaits its commit.
    void discardSuperseded(int64_t now_ns) {
        if (pending_) return;
        const int64_t due = rate_.atOrBefore(now_ns - latency_ns_);
        for (auto &state : inputs_) {
            const int64_t last_shown = state.cadence ? due - 1 : due;
            while (state.queue.size() >= 2 && state.queue[1].index <= last_shown) {
                release(state.queue.front().frame, &state.queue[1].frame);
                state.queue.pop_front();
                ++state.stats.discarded;
            }
        }
    }

    void commit() {
        if (!pending_) throw std::logic_error("no mixer decision to commit");
        for (size_t i = 0; i < inputs_.size(); ++i) {
            auto &input = inputs_[i];
            if (consume_[i]) {
                input.stats.discarded += consume_[i] - 1;
                Frame &next = input.queue[consume_[i] - 1].frame;
                if (input.held) release(*input.held, &next);
                for (size_t skipped = 0; skipped + 1 < consume_[i]; ++skipped)
                    release(input.queue[skipped].frame, &next);
                input.held = std::move(next);
                input.held_index = input.queue[consume_[i] - 1].index;
                input.released = false;   // its picture is on air: an input like any other again
                input.silent = false;
                for (size_t count = consume_[i]; count; --count) input.queue.pop_front();
            } else if (input.held) {
                ++input.stats.repeats;
            }
        }
        missed_deadlines_ += skippedByPending();
        held_back_by_.reset();
        reset_since_commit_ = false;
        index_ = pending_->index + 1;
        pending_.reset();
        waiting_deadline_.reset();
        started_ = true;
    }

    // Readiness for an atomic layout switch, without advancing the output clock.
    bool readyAtNextTick(size_t input, int64_t now_ns) const {
        if (!index_) return false;
        const auto scheduled = std::max(*index_, rate_.atOrBefore(now_ns - latency_ns_));
        const auto &state = inputs_.at(input);
        // A released or silent source without a picture is not waited for by a tick (prepare()),
        // so a layout switch does not wait for it either: its layer shows nothing until it is back.
        if ((state.released || state.silent) && state.queue.empty() && !state.held) return true;
        return (state.held_index && *state.held_index <= scheduled) ||
               (!state.queue.empty() && state.queue.front().index <= scheduled);
    }
    /// The input has a picture a tick could show: one held, or one queued.
    bool hasPicture(size_t input) const {
        const auto &state = inputs_.at(input);
        return state.held || !state.queue.empty();
    }
    bool released(size_t input) const { return inputs_.at(input).released; }
    bool silent(size_t input) const { return inputs_.at(input).silent; }
    /// The source has given nothing for as long as its node waits for one: no tick and no layout
    /// switch waits for it from here on (see Input::silent). Only an input without a picture can
    /// be silent; one with a picture is never waited for anyway, it repeats.
    void markSilent(size_t input) {
        auto &state = inputs_.at(input);
        if (!state.held && state.queue.empty()) state.silent = true;
    }

    const Stats &stats(size_t input) const { return inputs_.at(input).stats; }
    void resetInput(size_t input, std::optional<int64_t> valid_from_ns = {}, bool preserve_warm = false) {
        if (pending_) throw std::logic_error("commit mixer decision before resetting");
        auto &state = inputs_.at(input);
        reset_since_commit_ = true;
        if (preserve_warm && state.prewarm && valid_from_ns) {
            // Scene geometry may change while source identity stays fixed.
            // A held picture older than the queue budget is from a source that
            // stopped while the slot was idle; without one, retain only frames in
            // the current playout window. A source running late keeps its held
            // picture, so require_all does not hold the new scene back for it, and
            // every frame after it, even before the window, so it keeps its cadence
            // instead of repeating until it reaches the window. Frames arrive in
            // order: anything stamped after the held tick is newer.
            auto from = *valid_from_ns;
            const bool stopped = state.held_index && rate_.time(*state.held_index + int64_t(kQueueCapacity)) < from;
            if (stopped) {
                if (state.held) release(*state.held, nullptr);
                state.held.reset();
                state.held_index.reset();
            }
            if (state.held_index) from = std::min(from, rate_.time(*state.held_index) + 1);
            while (!state.queue.empty() && rate_.time(state.queue.front().index) < from) {
                release(state.queue.front().frame, nullptr);
                state.queue.pop_front();
                ++state.stats.discarded;
            }
            // The source that stopped is not waited for: without this the new scene would hold its
            // first tick until that source's next frame, which a dead one never gives and a
            // restarting one gives once per restart (and that one frame is the next stale picture).
            if (stopped && state.queue.empty()) state.silent = true;
            state.valid_from_ns = from;
            waiting_deadline_.reset();
            return;
        }
        state.stats.discarded += state.queue.size();
        releaseQueue(state, nullptr);
        if (state.held) release(*state.held, nullptr);
        state.held.reset();
        state.held_index.reset();
        state.next_index.reset();
        state.cadence.reset();
        state.valid_from_ns = valid_from_ns;
        state.ended = false;
        state.silent = false;   // read anew: its node says when it has been silent for too long again
        waiting_deadline_.reset();
    }
    void setActive(size_t input, bool active) {
        auto &state = inputs_.at(input);
        if (state.active == active) return;
        if (!state.prewarm) resetInput(input);
        state.active = active;
    }
    void setPrewarm(size_t input, bool prewarm) {
        auto &state = inputs_.at(input);
        if (state.prewarm == prewarm) return;
        state.prewarm = prewarm;
        if (!prewarm && !state.active) resetInput(input);
    }
    /// The source's stream ended: no tick waits for its next frame, and once every active input
    /// has ended the playout is finished(), unless it never ends.
    void endInput(size_t input) { inputs_.at(input).ended = true; }
    /// The output of a show: it goes on when its inputs end. A camera whose input restarts ends
    /// its stream and is back seconds later; an output that took that for its own end would have
    /// stopped for good by then. Every tick is still drawn, from the pictures held, an ended
    /// input is not waited for, and its next frame shows at its own tick (push()).
    void setNeverEnds(bool never_ends) { never_ends_ = never_ends; }
    /// The source left the show, for now or for good: its frames go (as resetInput), no tick
    /// waits for it, and it never finishes the playout, since a show goes on without it. When
    /// it comes back, its frames show from their own ticks on; see prepare().
    void releaseInput(size_t input) {
        resetInput(input);
        inputs_.at(input).released = true;
    }
    bool finished() const { return !never_ends_ && everyInputEnded(); }
    /// The stream of every input drawn has ended and its frames are used up (an input released
    /// from the show does not count): from here on every tick repeats the pictures held.
    bool everyInputEnded() const {
        bool any_active = false;
        for (const auto &input : inputs_) {
            if (!input.active || (input.released && input.queue.empty())) continue;
            any_active = true;
            if (!input.ended || !input.queue.empty()) return false;
        }
        return any_active && !pending_;
    }
    size_t queued(size_t input) const { return inputs_.at(input).queue.size(); }
    uint64_t missedDeadlines() const { return missed_deadlines_; }
    /// Starts the counters again: what was missed, repeated, discarded or overflowed so far
    /// belongs to a start-up the caller has declared over. Queued frames and the tick grid stay.
    void resetCounters() {
        missed_deadlines_ = 0;
        for (auto &input : inputs_) input.stats = Stats{};
    }
    /// Ticks the pending decision skips: output frames never composed because prepare() was
    /// reached more than one tick after their deadline. commit() adds them to missedDeadlines().
    int64_t skippedByPending() const {
        return pending_ && started_ && !reset_since_commit_ ? pending_->index - *index_ : 0;
    }
    /// The input a decision that waits for every active input last waited for since the
    /// previous commit: the one without a picture, or the one whose first picture is latest.
    std::optional<size_t> heldBackBy() const { return held_back_by_; }
    int64_t latencyNs() const { return latency_ns_; }
    std::optional<int64_t> nextDeadline() const {
        if (waiting_deadline_) return waiting_deadline_;
        return index_ ? std::optional<int64_t>(rate_.time(*index_) + latency_ns_) : std::nullopt;
    }
};

} // namespace avp::mixer
