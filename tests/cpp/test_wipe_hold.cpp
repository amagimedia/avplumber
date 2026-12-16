// A held wipe (mixer.wipe "hold"): the schedule armWipe gives the clip player and the take alike
// (heldWipeRequests, each change sent to both as src/mixer/orchestrator/wipe.cpp does), read tick by
// tick as the player picks its frame (clip_cache replay: frameAt of rampAt) and as selectWipe ends the
// take (rampAt >= 1). 0, 7 and 18 held ticks on a 50 fps programme (and 29.97): the frame and the
// take's progress agree on every tick, the held frame stays exactly N extra ticks, every other frame
// shows once in order, and the take ends exactly N ticks after the unheld one, with the whole exit
// on air. A take that replaces a held one never sees its release.
#include "mixer/primitives/ClipScrub.hpp"
#include "mixer/primitives/TakeClock.hpp"
#include "mixer/transition_control.hpp"
#include <cassert>
#include <cstdio>
#include <optional>
#include <vector>

void print_stack_trace() {}

using namespace avp::mixer;

namespace {

struct Rate { int num, den; };

std::vector<int64_t> clipOffsets(const Rate& rate, int frames) {
    std::vector<int64_t> offsets;
    for (int k = 0; k < frames; ++k) offsets.push_back(av_rescale(k, int64_t(1000000000) * rate.den, rate.num));
    return offsets;
}

// The two schedules as the orchestrator keeps them: the take's (MixerState::scheduleTake) and the
// clip player's (clip_cache arm with "path", then each "scrub" change).
struct Take {
    RampHistory take, player;
    void arm(int64_t now_ms) {
        FadeRequest held{now_ms, 1.0, true};
        held.time_floor_ms = held.time_ceiling_ms = now_ms;
        take = RampHistory(rampTimesNs(held));    // scheduleTake(held, true)
        player = RampHistory(rampTimesNs(held));  // armWipeChain: scrub with "path"
    }
    void run(int64_t first_ns, double duration_sec, std::optional<WipeHold> hold) {
        FadeRequest run{first_ns / 1000000, duration_sec, true};
        run.time_floor_ms = run.start_ms;
        for (const FadeRequest& change : heldWipeRequests(run, hold)) {
            take.change(rampTimesNs(change));     // scheduleTake(change, false)
            player.change(rampTimesNs(change));   // applyTakeSchedule: scrub without "path"
        }
    }
};

void heldTicks(const Rate& rate, int clip_frames, int hold_frame, int held_ticks, std::optional<Rate> clip_rate = {}) {
    const TickGrid grid{av::Rational(rate.num, rate.den)};
    const auto offsets = clipOffsets(clip_rate.value_or(rate), clip_frames);
    const int64_t length = clipLengthNs(offsets, grid.time(1));
    const double duration_sec = double(length) / 1e9;
    const int64_t first_tick = 90000;   // 30 min into the show
    const int64_t first_ns = grid.time(first_tick);
    const WipeHold hold{double(hold_frame) / clip_frames, double(held_ticks) * rate.den / rate.num};

    Take t;
    t.arm(grid.time(first_tick - 1) / 1000000);
    t.run(first_ns, duration_sec, held_ticks ? std::optional<WipeHold>(hold) : std::nullopt);
    Take unheld;
    unheld.arm(grid.time(first_tick - 1) / 1000000);
    unheld.run(first_ns, duration_sec, std::nullopt);
    if (held_ticks == 0) {   // sec 0 is no hold: the same single change
        Take zero;
        zero.arm(grid.time(first_tick - 1) / 1000000);
        zero.run(first_ns, duration_sec, WipeHold{hold.at, 0});
        for (int i = -2; i < clip_frames + 4; ++i)
            assert(rampAt(zero.take, grid.time(first_tick + i)) == rampAt(unheld.take, grid.time(first_tick + i)));
    }

    std::vector<size_t> shown, unheld_shown;
    int end_tick = -1, unheld_end = -1;
    const double switch_points[] = {0.2, hold.at, 0.8};
    int flips[3] = {0, 0, 0};
    bool past[3] = {false, false, false};
    double previous = 0;
    const int clip_ticks = int(grid.nearestIndex(length));
    for (int i = -3; i <= clip_ticks + held_ticks + 3; ++i) {
        const int64_t pts = grid.time(first_tick + i);
        const double p = rampAt(t.take, pts);
        const double q = rampAt(t.player, pts);
        // The picture and the take read one schedule for every tick.
        assert(p == q);
        const size_t frame = frameAt(offsets, length, q, grid);
        assert(frame == frameAt(offsets, length, p, grid));
        assert(p >= previous);   // never back
        previous = p;
        if (i < 0) assert(p == 0);
        if (i >= 0 && end_tick < 0) shown.push_back(frame);
        if (p >= 1.0 && end_tick < 0) end_tick = i;   // selectWipe's ran_out
        const double u = rampAt(unheld.take, pts);
        if (i >= 0 && unheld_end < 0) unheld_shown.push_back(frameAt(offsets, length, u, grid));
        if (u >= 1.0 && unheld_end < 0) unheld_end = i;
        for (int s = 0; s < 3; ++s) {
            const bool now = p >= switch_points[s];
            if (now != past[s]) ++flips[s];
            past[s] = now;
        }
    }
    // The exit is whole: the take ends where the unheld one does, the hold later, never earlier. At
    // 29.97 a schedule's whole milliseconds (FadeRequest) can end it one tick later still, the clip's
    // last frame shown once more, as they can end an unheld take a tick after its last frame.
    assert(end_tick >= 0 && unheld_end >= 0);
    const int late = end_tick - (unheld_end + held_ticks);
    if (late < 0 || late > (rate.den == 1 ? 0 : 1)) {
        std::fprintf(stderr, "%d/%d fps, %d held: end tick %d, unheld %d\n", rate.num, rate.den, held_ticks,
                     end_tick, unheld_end);
        assert(false);
    }
    // Frame by tick: the unheld take's frames with the held frame shown N more ticks, nothing else
    // repeated or skipped. On the 50 fps grid the unheld take shows 0..last once each, the last again
    // on the tick that ends the take.
    std::vector<size_t> expected;
    for (size_t f : unheld_shown) {
        expected.push_back(f);
        if (f == size_t(hold_frame) && (expected.size() < 2 || expected[expected.size() - 2] != f))
            for (int n = 0; n < held_ticks; ++n) expected.push_back(f);
    }
    if (rate.den == 1 && !clip_rate) {
        std::vector<size_t> plain;
        for (int k = 0; k < clip_frames; ++k) plain.push_back(size_t(k));
        plain.push_back(size_t(clip_frames - 1));
        assert(unheld_shown == plain && unheld_end == clip_frames);
    }
    for (int n = 0; n < late; ++n) expected.push_back(size_t(clip_frames - 1));
    if (shown != expected) {
        std::fprintf(stderr, "%d/%d fps, %d held at %d:", rate.num, rate.den, held_ticks, hold_frame);
        for (size_t f : shown) std::fprintf(stderr, " %zu", f);
        std::fprintf(stderr, "\n");
        assert(false);
    }
    // The plateau is exactly the hold's value on N+1 ticks (N with the tick reaching it).
    int plateau = 0;
    for (int i = 0; i <= clip_ticks + held_ticks; ++i)
        if (frameAt(offsets, length, rampAt(t.take, grid.time(first_tick + i)), grid) == size_t(hold_frame)) ++plateau;
    int unheld_plateau = 0;
    for (size_t f : unheld_shown) unheld_plateau += f == size_t(hold_frame);
    assert(plateau == held_ticks + unheld_plateau);
    if (rate.den == 1) assert(plateau == held_ticks + (clip_rate ? rate.num / clip_rate->num : 1));
    // One switch of the background per take, wherever the switch point is (even on the plateau).
    for (int s = 0; s < 3; ++s) assert(flips[s] == 1);
}

void interruptedHold(const Rate& rate) {
    const TickGrid grid{av::Rational(rate.num, rate.den)};
    const auto offsets = clipOffsets(rate, 60);
    const int64_t length = clipLengthNs(offsets, grid.time(1));
    const double duration_sec = double(length) / 1e9;
    const int64_t first = 50000;
    Take t;
    t.arm(grid.time(first - 1) / 1000000);
    t.run(grid.time(first), duration_sec, WipeHold{30.0 / 60, 18.0 * rate.den / rate.num});
    // Replaced on its plateau (tick 35) by another wipe, unheld, then by one held elsewhere: each
    // follows only its own schedule, on the player and the take, past the first one's release.
    for (const auto& next : {std::optional<WipeHold>(), std::optional<WipeHold>(WipeHold{10.0 / 60, 0.1})}) {
        const int64_t second = first + 36;
        Take fresh;
        fresh.arm(grid.time(second - 1) / 1000000);
        fresh.run(grid.time(second), duration_sec, next);
        t.arm(grid.time(second - 1) / 1000000);
        t.run(grid.time(second), duration_sec, next);
        for (int i = 0; i < 120; ++i) {
            const int64_t pts = grid.time(first + i);
            assert(rampAt(t.take, pts) == rampAt(fresh.take, pts));
            assert(rampAt(t.player, pts) == rampAt(fresh.player, pts));
            assert(frameAt(offsets, length, rampAt(t.player, pts), grid) ==
                   frameAt(offsets, length, rampAt(t.take, pts), grid));
        }
        // The first take's release (tick 30 + 18 + 1) does not move the new take off its own run.
        assert(rampAt(t.take, grid.time(first + 49)) == rampAt(fresh.take, grid.time(first + 49)));
    }
}

}  // namespace

int main() {
    for (const Rate rate : {Rate{50, 1}, Rate{30000, 1001}}) {
        for (int held : {0, 7, 18}) {
            heldTicks(rate, 60, 21, held);   // GEN-like: 1.2 s at 50 fps, held a third in
            heldTicks(rate, 60, 1, held);
            heldTicks(rate, 60, 58, held);
            heldTicks(rate, 37, 18, held);
        }
        interruptedHold(rate);
    }
    // The show's wipes: 25 fps clips on the 50 fps canvas, each frame on two ticks, the held one N more.
    for (int held : {0, 7, 18}) {
        heldTicks(Rate{50, 1}, 30, 10, held, Rate{25, 1});
        heldTicks(Rate{50, 1}, 30, 1, held, Rate{25, 1});
        heldTicks(Rate{50, 1}, 30, 28, held, Rate{25, 1});
    }
    // No hold, or sec 0: one change, the run itself.
    FadeRequest run{1000, 1.2, true};
    run.time_floor_ms = 1000;
    assert(heldWipeRequests(run, std::nullopt).size() == 1);
    assert(heldWipeRequests(run, WipeHold{0.5, 0}).size() == 1);
    const auto held = heldWipeRequests(run, WipeHold{0.5, 0.14});
    assert(held.size() == 2 && *held[0].time_ceiling_ms == 1600 && *held[1].time_floor_ms == 1740 &&
           held[1].start_ms == 1140 && !held[1].time_ceiling_ms && held[1].duration_sec == 1.2);
    std::puts("test_wipe_hold: ok");
    return 0;
}
