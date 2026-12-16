#include "mixer/Playout.hpp"
#include <algorithm>
#include <iostream>
#include <memory>
#include <limits>
#include <stdexcept>
#include <vector>

#define CHECK(expr) do { if (!(expr)) throw std::runtime_error(#expr); } while (false)

struct SourcedFrame { int source; int id; };

// A playout that records what it hands over instead of dropping.
static std::shared_ptr<std::vector<int>> retiringTo(avp::mixer::Playout<SourcedFrame> &mix) {
    auto retired = std::make_shared<std::vector<int>>();
    mix.setRetirement([](const SourcedFrame &a, const SourcedFrame &b) { return a.source == b.source; },
                      [retired](SourcedFrame frame) { retired->push_back(frame.id); });
    return retired;
}

void the_last_frame_of_a_source_is_retired_when_another_source_replaces_it() {
    avp::mixer::Playout<SourcedFrame> mix(1, avp::mixer::TickGrid(av::Rational(60, 1)));
    auto retired = retiringTo(mix);
    mix.push(0, {1, 10}, 0);
    CHECK(mix.prepare(34000000));
    mix.commit();
    mix.push(0, {1, 11}, 17000000);
    CHECK(mix.prepare(51000000));
    mix.commit();
    CHECK(retired->empty());                  // the same source: the usual replacement in place
    mix.push(0, {2, 20}, 34000000);
    CHECK(mix.prepare(68000000));
    mix.commit();
    CHECK(*retired == std::vector<int>{11});  // another decoder took over: its last frame leaves here
}

void frames_a_tick_skips_are_retired_when_another_source_follows_them() {
    avp::mixer::Playout<SourcedFrame> mix(1, avp::mixer::TickGrid(av::Rational(60, 1)));
    auto retired = retiringTo(mix);
    mix.push(0, {1, 10}, 0);
    CHECK(mix.prepare(34000000));
    mix.commit();
    mix.push(0, {1, 11}, 17000000);
    mix.push(0, {2, 20}, 34000000);
    CHECK(mix.prepare(68000000));              // the tick shows the newest: 11 is never drawn
    mix.commit();
    CHECK((*retired == std::vector<int>{10, 11}));
}

void reset_retires_what_it_drops() {
    avp::mixer::Playout<SourcedFrame> mix(1, avp::mixer::TickGrid(av::Rational(60, 1)));
    auto retired = retiringTo(mix);
    mix.push(0, {1, 10}, 0);
    CHECK(mix.prepare(34000000));
    mix.commit();
    mix.push(0, {1, 11}, 17000000);
    mix.resetInput(0);                         // a removed source has no successor to compare with
    CHECK((*retired == std::vector<int>{11, 10}));
}

void a_discontinuity_retires_the_queue_only_when_the_source_changed() {
    const auto queued = [](int next_source) {
        avp::mixer::Playout<SourcedFrame> mix(1, avp::mixer::TickGrid(av::Rational(60, 1)), {},
                                              avp::mixer::TimestampMode::Presentation);
        auto retired = retiringTo(mix);
        mix.push(0, {1, 10}, 1000000000);
        mix.push(0, {1, 11}, 1017000000);
        mix.push(0, {next_source, 20}, 0);     // far behind: the clock jumped back
        return *retired;
    };
    CHECK(queued(1).empty());                  // a looping file keeps its decoder
    CHECK((queued(2) == std::vector<int>{10, 11}));
}

void a_full_queue_retires_a_frame_only_when_its_successor_is_another_source() {
    avp::mixer::Playout<SourcedFrame> mix(1, avp::mixer::TickGrid(av::Rational(60, 1)));
    auto retired = retiringTo(mix);
    int64_t ts = 0;
    for (int id = 0; id < 8; ++id, ts += 16666667) mix.push(0, {1, id}, ts);
    mix.push(0, {1, 8}, ts);                   // evicts 0, whose successor is the same source
    CHECK(retired->empty());
}

// The mixer's mode: a frame's slot is its timestamp's tick. Ticks are prepared one latency
// (two ticks) after their time, with a millisecond to spare.
static avp::mixer::Playout<int> liveShow(size_t inputs) {
    return avp::mixer::Playout<int>(inputs, avp::mixer::TickGrid(av::Rational(60, 1)), {},
                                    avp::mixer::TimestampMode::Presentation);
}
static const avp::mixer::TickGrid kGrid60(av::Rational(60, 1));
static int64_t due(int64_t tick) { return kGrid60.time(tick + 2) + 1000000; }

void a_released_input_neither_finishes_the_playout_nor_holds_a_tick() {
    auto mix = liveShow(2);
    mix.push(0, 100, kGrid60.time(0));
    mix.push(1, 200, kGrid60.time(0));
    CHECK(mix.prepare(due(0), true));
    mix.commit();
    mix.releaseInput(1);                       // the source left the show
    mix.push(0, 101, kGrid60.time(1));
    auto tick = mix.prepare(due(1), true);     // every active input must be ready: this one is not waited for
    CHECK(tick && tick->index == 1 && *tick->frames[0] == 101 && tick->frames[1] == nullptr);
    mix.commit();
    CHECK(!mix.finished());                    // the show goes on without it
    mix.endInput(0);
    CHECK(mix.finished());                     // the streams that ended finish it; the released one does not count
}

void a_source_joining_a_running_output_does_not_delay_the_tick() {
    auto mix = liveShow(2);
    mix.push(0, 100, kGrid60.time(0));
    mix.push(1, 200, kGrid60.time(0));
    CHECK(mix.prepare(due(0), true));
    mix.commit();
    mix.releaseInput(1);
    mix.push(0, 101, kGrid60.time(1));
    mix.push(1, 250, kGrid60.time(4));         // back, its first frame stamped three ticks ahead
    for (int64_t t = 1; t <= 3; ++t) {
        if (t > 1) mix.push(0, 100 + int(t), kGrid60.time(t));
        auto tick = mix.prepare(due(t), true);
        CHECK(tick && tick->index == t);        // on time, not moved to the joining source's first frame
        CHECK(*tick->frames[0] == 100 + int(t) && tick->frames[1] == nullptr);   // it shows nothing yet
        mix.commit();
    }
    mix.push(0, 104, kGrid60.time(4));
    auto tick = mix.prepare(due(4), true);
    CHECK(tick && tick->index == 4 && *tick->frames[1] == 250);   // its frame shows at its own tick
    mix.commit();
    CHECK(mix.missedDeadlines() == 0 && mix.stats(1).discarded == 0);
    mix.endInput(0);
    CHECK(!mix.finished());                    // an input like any other again: it must end too
    mix.endInput(1);
    CHECK(mix.finished());
}

void a_cold_reset_input_still_holds_the_tick_for_its_first_frame() {
    // A scene load at the start of a show waits for every input, as before.
    auto mix = liveShow(2);
    mix.push(0, 100, kGrid60.time(0));
    mix.push(1, 200, kGrid60.time(0));
    CHECK(mix.prepare(due(0), true));
    mix.commit();
    mix.resetInput(1);
    mix.push(0, 101, kGrid60.time(1));
    mix.push(1, 250, kGrid60.time(4));
    CHECK(!mix.prepare(due(1), true));         // held until the reset input's first frame is due
    CHECK(mix.heldBackBy() && *mix.heldBackBy() == 1);
    auto tick = mix.prepare(due(4), true);
    CHECK(tick && tick->index == 4 && *tick->frames[1] == 250);
}

void a_released_source_without_a_picture_holds_no_layout_switch() {
    // A source that left the show (an NDI graphic absent at its start) in a scene being loaded
    // into a drawing slot: no tick waits for it, so the staged layout does not either.
    auto mix = liveShow(2);
    mix.push(0, 100, kGrid60.time(0));
    mix.push(1, 200, kGrid60.time(0));
    CHECK(mix.prepare(due(0), true));
    mix.commit();
    mix.resetInput(1);                         // a cold load: nothing to show from it yet
    mix.push(0, 101, kGrid60.time(1));
    CHECK(!mix.readyAtNextTick(1, due(1)));    // a source not given up on is still waited for
    mix.releaseInput(1);
    CHECK(mix.readyAtNextTick(1, due(1)));
}

// The one-frame-per-connection source of the Jio show (an NDI sender whose receiver times out and
// restarts every two seconds), in an idle slot that keeps both inputs warm: for `ticks` ticks from
// `from` on input 0 runs and input 1 gives a frame every `gap` ticks (0: none). Returns the next tick.
static int64_t idleSlotWithARestartingSource(avp::mixer::Playout<int> &mix, int64_t from, int64_t ticks, int64_t gap) {
    for (size_t input : {0, 1}) mix.setActive(input, false);
    for (int64_t t = from; t < from + ticks; ++t) {
        mix.push(0, int(1000 + t), kGrid60.time(t));
        if (gap && (t - from) % gap == 0) mix.push(1, int(2000 + t), kGrid60.time(t));
        CHECK(mix.prepare(due(t), true));
        mix.commit();
    }
    return from + ticks;
}
// The compositor's warm scene load (warm_reset): valid from one period before the playout window.
static void warmLoad(avp::mixer::Playout<int> &mix, int64_t tick) {
    for (size_t input : {0, 1}) {
        mix.setActive(input, true);
        mix.resetInput(input, due(tick) - mix.latencyNs() - kGrid60.time(1), true);
    }
}

void a_source_that_stopped_while_its_slot_was_idle_does_not_hold_a_warm_scene_load() {
    // The cut that waited 0.8 to 1.6 s, and then failed for good, on the Jio show: the idle slot
    // holds the picture the source gave at its last restart. A warm load drops that picture as
    // stale, and the first tick of the new scene must not wait for the source's next one.
    auto mix = liveShow(2);
    for (size_t input : {0, 1}) mix.setPrewarm(input, true);
    int64_t t = idleSlotWithARestartingSource(mix, 0, 100, 120);   // one frame at tick 0, then silence
    warmLoad(mix, t);
    mix.push(0, int(1000 + t), kGrid60.time(t));
    auto tick = mix.prepare(due(t), true);
    CHECK(tick && tick->index == t);           // the cut flips at its own deadline
    CHECK(*tick->frames[0] == 1000 + t && tick->frames[1] == nullptr);   // without the stale picture
    mix.commit();
    // The restart's one frame shows at its own tick and moves no deadline...
    ++t;
    mix.push(0, int(1000 + t), kGrid60.time(t));
    mix.push(1, int(2000 + t), kGrid60.time(t));
    tick = mix.prepare(due(t), true);
    CHECK(tick && tick->index == t && *tick->frames[1] == 2000 + t);
    mix.commit();
    // ...and is the next stale picture: after it the source must not hold the next cut either.
    t = idleSlotWithARestartingSource(mix, t + 1, 100, 0);         // nothing more from it
    warmLoad(mix, t);
    mix.push(0, int(1000 + t), kGrid60.time(t));
    tick = mix.prepare(due(t), true);
    CHECK(tick && tick->index == t && tick->frames[1] == nullptr);
    mix.commit();
    CHECK(mix.missedDeadlines() == 0);
}

void a_warm_scene_load_keeps_the_picture_of_a_source_that_still_runs() {
    // The other side of the rule above: a picture within the queue budget is kept and repeated,
    // and its source is an input like any other, not a silent one.
    auto mix = liveShow(2);
    for (size_t input : {0, 1}) mix.setPrewarm(input, true);
    int64_t t = idleSlotWithARestartingSource(mix, 0, 100, 4);     // a frame every fourth tick, the last at 96
    warmLoad(mix, t);
    CHECK(!mix.silent(1));
    mix.push(0, int(1000 + t), kGrid60.time(t));
    auto tick = mix.prepare(due(t), true);
    CHECK(tick && tick->index == t && *tick->frames[1] == 2096);
}

void a_silent_input_holds_neither_a_tick_nor_a_layout_switch_until_its_picture_shows() {
    // A source that gives nothing after a cold load (a graphic that never connected): its node
    // gives up on it, the scene draws without it, and its first frame shows from its own tick on.
    auto mix = liveShow(2);
    mix.push(0, 100, kGrid60.time(0));
    mix.push(1, 200, kGrid60.time(0));
    CHECK(mix.prepare(due(0), true));
    mix.commit();
    mix.resetInput(1);                         // a cold load: nothing to show from it yet
    mix.push(0, 101, kGrid60.time(1));
    CHECK(!mix.hasPicture(1) && !mix.silent(1));
    CHECK(!mix.prepare(due(1), true));         // waited for, as before
    CHECK(!mix.readyAtNextTick(1, due(1)));
    mix.markSilent(1);
    CHECK(mix.silent(1) && mix.readyAtNextTick(1, due(1)));
    auto tick = mix.prepare(due(1), true);
    CHECK(tick && tick->index == 1 && *tick->frames[0] == 101 && tick->frames[1] == nullptr);
    mix.commit();
    mix.push(0, 102, kGrid60.time(2));
    mix.push(1, 253, kGrid60.time(3));         // back, a tick ahead: it must not move tick 2
    tick = mix.prepare(due(2), true);
    CHECK(tick && tick->index == 2 && tick->frames[1] == nullptr);
    mix.commit();
    CHECK(mix.silent(1));                      // until its picture shows
    mix.push(0, 103, kGrid60.time(3));
    tick = mix.prepare(due(3), true);
    CHECK(tick && tick->index == 3 && *tick->frames[1] == 253);
    mix.commit();
    CHECK(!mix.silent(1) && mix.missedDeadlines() == 0);
}

void a_silent_input_never_finishes_the_playout() {
    // A scene of a camera and a dead graphic: when the camera's stream ends (its group restarts),
    // the playout must not finish, or its compositor sends EOF and never draws again. Giving up
    // on the graphic must not change that; only an input released from the show does not count.
    auto mix = liveShow(2);
    mix.push(0, 100, kGrid60.time(0));
    CHECK(!mix.prepare(due(0), true));
    mix.markSilent(1);
    CHECK(mix.prepare(due(0), true));
    mix.commit();
    mix.endInput(0);
    CHECK(!mix.finished());
    mix.releaseInput(1);                       // the difference
    CHECK(mix.finished());
}

// The playout of a mixer's scene slot (mixer_compositor `never_ends`): the output of a show.
static avp::mixer::Playout<int> showOutput(size_t inputs) {
    auto mix = liveShow(inputs);
    mix.setNeverEnds(true);
    return mix;
}
// Ticks [from, to) with nothing new from any input: each is drawn at its own deadline and shows
// `picture` on input 0 (nullptr: nothing).
static void ticksOnHeldPictures(avp::mixer::Playout<int> &mix, int64_t from, int64_t to, const int *picture) {
    for (int64_t t = from; t < to; ++t) {
        auto tick = mix.prepare(due(t), true);
        CHECK(tick && tick->index == t);
        CHECK(picture ? tick->frames[0] && *tick->frames[0] == *picture : tick->frames[0] == nullptr);
        mix.commit();
        CHECK(!mix.finished());
    }
}

void a_show_goes_on_with_the_last_picture_when_its_only_camera_ends_and_shows_it_again() {
    // Program on a scene of one camera, whose input group restarts (the Jio show, 2026-12-09):
    // its stream ends, it is away for one second, then five, and its frames return. A playout
    // that finished there made its compositor send the end of stream: the nodes after it stopped
    // and Program stood still for good. The show's ticks go on at their deadlines instead.
    auto mix = showOutput(1);
    int64_t t = 0;
    int id = 100;
    for (const int64_t away : {60, 300, 60}) {             // ticks at 60 fps: restarted three times
        for (int n = 0; n < 5; ++n, ++t, ++id) {
            mix.push(0, id, kGrid60.time(t));
            auto tick = mix.prepare(due(t), true);
            CHECK(tick && tick->index == t && *tick->frames[0] == id);   // the camera's picture is back
            mix.commit();
            CHECK(!mix.everyInputEnded());
        }
        // The end arrives behind two frames still queued: they show at their own ticks first.
        mix.push(0, id, kGrid60.time(t));
        mix.push(0, id + 1, kGrid60.time(t + 1));
        mix.endInput(0);
        CHECK(!mix.everyInputEnded());
        for (int n = 0; n < 2; ++n, ++t, ++id) {
            auto tick = mix.prepare(due(t), true);
            CHECK(tick && tick->index == t && *tick->frames[0] == id);
            mix.commit();
        }
        CHECK(mix.everyInputEnded());                        // where a file render's output ends
        CHECK(!mix.finished());                              // a show's does not
        const int last = id - 1;
        ticksOnHeldPictures(mix, t, t + away, &last);
        t += away;
    }
    CHECK(mix.missedDeadlines() == 0);
    CHECK(mix.stats(0).repeats == 60 + 300 + 60 && mix.stats(0).discarded == 0);
}

void a_render_still_ends_with_its_inputs() {
    // What must not change: without never_ends the playout finishes once every input has ended
    // and its frames are used up, so a render of files ends and its encoder flushes.
    auto mix = liveShow(2);
    mix.push(0, 100, kGrid60.time(0));
    mix.push(1, 200, kGrid60.time(0));
    mix.push(1, 201, kGrid60.time(1));
    mix.endInput(0);
    mix.endInput(1);
    CHECK(mix.prepare(due(0), true));
    mix.commit();
    CHECK(!mix.finished());                    // a frame is still queued
    CHECK(mix.prepare(due(1), true));
    mix.commit();
    CHECK(mix.finished() && mix.everyInputEnded());
    mix.setNeverEnds(true);                    // the same state in a show
    CHECK(!mix.finished() && mix.everyInputEnded());
}

void a_show_goes_on_when_its_camera_ends_beside_a_released_or_a_silent_source() {
    // The scenes of the Jio show: a camera and an NDI graphic that is absent (released at the
    // start of the show) or dead (given up on as silent). The camera's end must not end Program.
    for (const bool released : {true, false}) {
        auto mix = showOutput(2);
        mix.push(0, 100, kGrid60.time(0));
        if (released) mix.releaseInput(1);
        else mix.markSilent(1);
        CHECK(mix.prepare(due(0), true));
        mix.commit();
        mix.endInput(0);
        CHECK(mix.everyInputEnded() == released);   // a released input does not count, a silent one has not ended
        CHECK(!mix.finished());
        const int last = 100;
        ticksOnHeldPictures(mix, 1, 301, &last);
        // The graphic comes back first, then the camera: each shows from its own tick on.
        mix.push(1, 200, kGrid60.time(301));
        auto tick = mix.prepare(due(301), true);
        CHECK(tick && tick->index == 301 && *tick->frames[0] == 100 && *tick->frames[1] == 200);
        mix.commit();
        mix.push(0, 101, kGrid60.time(302));
        tick = mix.prepare(due(302), true);
        CHECK(tick && tick->index == 302 && *tick->frames[0] == 101 && *tick->frames[1] == 200);
        mix.commit();
        CHECK(!mix.everyInputEnded() && mix.missedDeadlines() == 0);
    }
}

void a_camera_coming_back_ahead_of_the_clock_moves_no_tick() {
    // Its first frame after the restart is stamped two ticks ahead: the ticks before it are drawn
    // on time from the old picture, not held for the new one.
    auto mix = showOutput(1);
    mix.push(0, 100, kGrid60.time(0));
    CHECK(mix.prepare(due(0), true));
    mix.commit();
    mix.endInput(0);
    const int last = 100;
    ticksOnHeldPictures(mix, 1, 61, &last);
    mix.push(0, 101, kGrid60.time(63));
    ticksOnHeldPictures(mix, 61, 63, &last);
    auto tick = mix.prepare(due(63), true);
    CHECK(tick && tick->index == 63 && *tick->frames[0] == 101);
    mix.commit();
    CHECK(mix.missedDeadlines() == 0);
}

void a_cut_to_the_scene_of_a_camera_that_is_away_goes_on_and_shows_it_when_it_is_back() {
    // The camera of the scene in the idle, prewarmed slot restarts and is away for five seconds;
    // the cut comes in between. The warm load drops its stale picture, so the scene draws nothing
    // from it; the slot must tick all the same (it finished at once before), and show the camera
    // from its first frame on. Input 1 is a second source of the scene that keeps running.
    for (const bool alone : {true, false}) {
        auto mix = showOutput(2);
        for (size_t input : {0, 1}) mix.setPrewarm(input, true);
        for (size_t input : {0, 1}) mix.setActive(input, false);
        int64_t t = 0;
        for (; t < 10; ++t) {
            mix.push(0, int(100 + t), kGrid60.time(t));
            mix.push(1, int(1000 + t), kGrid60.time(t));
            CHECK(mix.prepare(due(t), true));
            mix.commit();
        }
        mix.endInput(0);
        if (alone) mix.endInput(1);            // one group feeds both, as the two items of clean-ml-debug
        for (; t < 100; ++t) {                 // away, the slot idle
            if (!alone) mix.push(1, int(1000 + t), kGrid60.time(t));
            CHECK(mix.prepare(due(t), true));
            mix.commit();
            CHECK(!mix.everyInputEnded());     // nothing is drawn there: not an end
        }
        warmLoad(mix, t);                      // the cut
        CHECK(!mix.finished());
        for (; t < 300; ++t) {
            if (!alone) mix.push(1, int(1000 + t), kGrid60.time(t));
            auto tick = mix.prepare(due(t), true);
            CHECK(tick && tick->index == t && tick->frames[0] == nullptr);   // on time, without the camera
            CHECK(alone ? tick->frames[1] == nullptr : *tick->frames[1] == 1000 + t);
            mix.commit();
            CHECK(!mix.finished());
        }
        mix.push(0, 900, kGrid60.time(t));     // back
        mix.push(1, int(1000 + t), kGrid60.time(t));
        auto tick = mix.prepare(due(t), true);
        CHECK(tick && tick->index == t && *tick->frames[0] == 900 && *tick->frames[1] == 1000 + t);
        mix.commit();
        CHECK(mix.missedDeadlines() == 0);
    }
}

void a_cold_load_of_the_scene_of_a_camera_that_is_away_waits_only_until_it_is_given_up_on() {
    // Without prewarm the load reads the camera anew: its end is forgotten, the first tick waits
    // for it as for any input of a cold load, until its node gives up on it (markSilent). From
    // there the scene ticks without it, also when its next restart ends its stream again.
    auto mix = showOutput(1);
    mix.push(0, 100, kGrid60.time(0));
    CHECK(mix.prepare(due(0), true));
    mix.commit();
    mix.endInput(0);
    mix.resetInput(0, kGrid60.time(10));       // the cold load, the camera away
    CHECK(!mix.prepare(due(10), true));
    mix.markSilent(0);
    ticksOnHeldPictures(mix, 10, 20, nullptr);
    mix.endInput(0);                           // a restart that found no feed ends the stream again
    CHECK(mix.everyInputEnded() && !mix.finished());
    ticksOnHeldPictures(mix, 20, 30, nullptr);
    mix.push(0, 101, kGrid60.time(30));
    auto tick = mix.prepare(due(30), true);
    CHECK(tick && tick->index == 30 && *tick->frames[0] == 101);
    mix.commit();
    CHECK(!mix.silent(0) && !mix.everyInputEnded());
}

void only_an_input_without_a_picture_turns_silent_and_a_reset_reads_it_anew() {
    auto mix = liveShow(2);
    mix.push(0, 100, kGrid60.time(0));
    mix.push(1, 200, kGrid60.time(0));
    mix.markSilent(1);                         // a frame queued: there is something to show
    CHECK(!mix.silent(1));
    CHECK(mix.prepare(due(0), true));
    mix.commit();
    mix.markSilent(1);                         // a picture held: it repeats, nothing waits for it
    CHECK(!mix.silent(1));
    mix.resetInput(1);
    mix.markSilent(1);
    CHECK(mix.silent(1));
    mix.resetInput(1);                         // a cold load reads the input anew: waited for again
    CHECK(!mix.silent(1));
    mix.push(0, 101, kGrid60.time(1));
    CHECK(!mix.prepare(due(1), true));
    CHECK(mix.heldBackBy() && *mix.heldBackBy() == 1);
}

void a_source_without_new_frames_repeats_while_its_neighbour_moves_and_catches_up() {
    // What a decoder out of surfaces looks like to the playout: its frames stop for a while.
    auto mix = liveShow(2);
    for (int64_t t = 0; t <= 1; ++t) {
        mix.push(0, 100 + int(t), kGrid60.time(t));
        mix.push(1, 200 + int(t), kGrid60.time(t));
        CHECK(mix.prepare(due(t), true));
        mix.commit();
    }
    for (int64_t t = 2; t <= 5; ++t) {         // source 1 gives nothing; source 0 goes on
        mix.push(0, 100 + int(t), kGrid60.time(t));
        auto tick = mix.prepare(due(t), true);
        CHECK(tick && tick->index == t && *tick->frames[0] == 100 + int(t) && *tick->frames[1] == 201);
        mix.commit();
    }
    CHECK(mix.stats(1).repeats == 4 && mix.missedDeadlines() == 0);
    for (int64_t t = 2; t <= 6; ++t) mix.push(1, 200 + int(t), kGrid60.time(t));   // it recovers, late frames and all
    mix.push(0, 106, kGrid60.time(6));
    auto tick = mix.prepare(due(6), true);
    CHECK(tick && tick->index == 6 && *tick->frames[0] == 106 && *tick->frames[1] == 206);   // the newest, at once
    mix.commit();
    CHECK(mix.stats(1).discarded == 4 && mix.missedDeadlines() == 0);
    mix.push(0, 107, kGrid60.time(7));
    mix.push(1, 207, kGrid60.time(7));
    tick = mix.prepare(due(7), true);
    CHECK(tick && *tick->frames[0] == 107 && *tick->frames[1] == 207);
    mix.commit();
    CHECK(mix.stats(1).repeats == 4);
}

void a_playout_without_retirement_drops_frames_as_before() {
    avp::mixer::Playout<int> mix(1, avp::mixer::TickGrid(av::Rational(60, 1)));
    mix.push(0, 10, 0);
    CHECK(mix.prepare(34000000));
    mix.commit();
    mix.push(0, 11, 17000000);
    mix.resetInput(0);
    CHECK(mix.stats(0).discarded == 1);
}

void reset_counters_starts_them_again_without_moving_the_schedule() {
    avp::mixer::Playout<int> mix(1, avp::mixer::TickGrid(av::Rational(60, 1)));
    mix.push(0, 100, 0);
    auto first = mix.prepare(34000000);   // on time
    CHECK(first);
    const auto index = first->index;
    mix.commit();
    auto late = mix.prepare(134000000);   // six periods later: the ticks in between were never drawn
    CHECK(late && late->index > index + 1);
    const auto late_index = late->index;
    mix.commit();
    CHECK(mix.missedDeadlines() == static_cast<uint64_t>(late_index - index - 1));
    CHECK(mix.stats(0).repeats == 1);     // no new frame: the held one again
    mix.resetCounters();
    CHECK(mix.missedDeadlines() == 0 && mix.stats(0).repeats == 0 && mix.stats(0).discarded == 0);
    auto next = mix.prepare(151000000);   // the schedule continues where it was
    CHECK(next && next->index == late_index + 1);
    mix.commit();
    CHECK(mix.missedDeadlines() == 0 && mix.stats(0).repeats == 1);
}

void burst_keeps_every_frame() {
    // Two equally paced sources arrive in a burst after a delayed receiver wake.
    // Neither the early source's future frame nor the late source's first frame
    // may be discarded just because both are visible at the first deadline.
    avp::mixer::Playout<int> mix(2, avp::mixer::TickGrid(av::Rational(60, 1)));
    mix.push(0, 100, 0);
    mix.push(1, 200, 4000000);
    mix.push(0, 101, 18000000);
    mix.push(1, 201, 23000000);
    CHECK(!mix.prepare(33000000));
    auto first = mix.prepare(34000000);
    CHECK(first && first->index == 0);
    CHECK(*first->frames[0] == 100 && *first->frames[1] == 200);
    mix.commit();
    mix.push(0, 102, 34000000);
    mix.push(1, 202, 38000000);
    auto second = mix.prepare(51000000);
    CHECK(second && second->index == 1);
    CHECK(*second->frames[0] == 101 && *second->frames[1] == 201);
    mix.commit();
    CHECK(mix.stats(0).repeats == 0 && mix.stats(1).discarded == 0);

}

void sixteen_independent_phases() {
    avp::mixer::Playout<int> mix(16, avp::mixer::TickGrid(av::Rational(60, 1)));
    int next[16] = {};
    int previous[16] = {};
    for (int tick = 0; tick < 3600; ++tick) {
        const int64_t wake = tick * 1000000000LL / 60 + 35333333;
        for (int source = 0; source < 16; ++source) {
            while (true) {
                const int id = next[source];
                const int64_t arrival = id * 1000000000LL / 60 + source * 900000 +
                    ((id * 7 + source * 3) % 13) * 1000000;
                if (arrival > wake) break;
                mix.push(source, id, arrival);
                ++next[source];
            }
        }
        const auto *decision = mix.prepare(wake);
        CHECK(decision);
        for (int source = 0; source < 16; ++source) {
            if (tick > 20) CHECK(*decision->frames[source] == previous[source] + 1);
            if (decision->frames[source]) previous[source] = *decision->frames[source];
        }
        mix.commit();
    }
}

void sparse_missing_paints_do_not_amplify_into_persistent_losses() {
    using namespace avp::mixer;
    const TickGrid rate(av::Rational(60, 1));
    for (size_t count : {1u, 4u, 8u, 16u}) {
        for (double latency_ms : {100.0 / 3, 50.0}) {
            Playout<int> mix(count, rate, latency_ms);
            std::vector<int> next(count), previous(count, -1);
            std::vector<Playout<int>::Stats> baseline(count);
            for (int tick = 0; tick < 3600; ++tick) {
                const auto now = rate.time(tick) + mix.latencyNs() + 100000;
                for (size_t source = 0; source < count; ++source) {
                    while (true) {
                        // Three real missing paints must not cause repeated
                        // selection losses once healthy 60 Hz delivery resumes.
                        if (next[source] == 200 || next[source] == 400 || next[source] == 600)
                            ++next[source];
                        const auto arrival = rate.time(next[source]) + static_cast<int64_t>(source) * 400000 - 3000000 +
                            (next[source] % 7) * 1000000;
                        if (arrival > now) break;
                        mix.push(source, next[source]++, arrival);
                    }
                }
                const auto *decision = mix.prepare(now);
                CHECK(decision);
                for (size_t source = 0; source < count; ++source) {
                    if (tick > 150 && decision->frames[source]) {
                        const int frame = *decision->frames[source];
                        CHECK(frame >= previous[source]);
                        if (previous[source] >= 0 && frame > previous[source] + 1)
                            CHECK(frame == 201 || frame == 401 || frame == 601);
                        previous[source] = frame;
                    }
                }
                mix.commit();
                if (tick == 150)
                    for (size_t source = 0; source < count; ++source)
                        baseline[source] = mix.stats(source);
            }
            for (size_t source = 0; source < count; ++source) {
                CHECK(mix.stats(source).discarded == baseline[source].discarded);
                CHECK(mix.stats(source).repeats - baseline[source].repeats <= 3);
                CHECK(mix.stats(source).discontinuities == baseline[source].discontinuities);
            }
        }
    }
}

void complete_jitter_plateau_is_not_rate_drift() {
    using namespace avp::mixer;
    const TickGrid rate(av::Rational(60, 1));
    Playout<int> mix(1, rate, 50.0);
    int next = 0;
    auto offset = [](int frame) -> int64_t {
        if (frame >= 500 && frame < 516) return 38000000;
        if (frame == 516) return 26000000;
        if (frame == 517) return 14000000;
        return 2000000;
    };
    for (int tick = 0; tick < 1200; ++tick) {
        const auto now = rate.time(tick) + mix.latencyNs() + 1000;
        while (rate.time(next) + offset(next) <= now) {
            mix.push(0, next, rate.time(next) + offset(next));
            ++next;
        }
        const auto *decision = mix.prepare(now);
        CHECK(decision && *decision->frames[0] == tick);
        mix.commit();
    }
    CHECK(mix.stats(0).repeats == 0 && mix.stats(0).discarded == 0);
    CHECK(mix.stats(0).phase_corrections == 0);
}

void stale_burst_is_not_retimestamped_as_fresh() {
    using namespace avp::mixer;
    const TickGrid rate(av::Rational(60, 1));
    Playout<int> mix(2, rate, 50.0);
    int next = 0, healthy = 0, previous = -1;
    for (int tick = 0; tick < 1200; ++tick) {
        const auto now = rate.time(tick) + mix.latencyNs() + 1000;
        while (rate.time(healthy) + 2000000 <= now) {
            mix.push(1, healthy, rate.time(healthy) + 2000000);
            ++healthy;
        }
        while (true) {
            if (next == 100 || next == 200) ++next;
            const auto pts = rate.time(next) + 2000000;
            const auto arrival = next >= 500 && next < 506 ? rate.time(506) + 2000000 : pts;
            if (arrival > now) break;
            mix.push(0, next++, pts);
        }
        const auto *decision = mix.prepare(now);
        CHECK(decision && *decision->frames[1] == tick);
        if (tick > 540) CHECK(*decision->frames[0] == previous + 1);
        previous = *decision->frames[0];
        mix.commit();
    }
    CHECK(mix.stats(0).repeats <= 6 && mix.stats(0).discarded <= 4);
    CHECK(mix.stats(1).repeats == 0 && mix.stats(1).discarded == 0);
}

void rational_source_drift_does_not_amplify() {
    using namespace avp::mixer;
    const TickGrid input(av::Rational(60000, 1001)), output(av::Rational(60, 1));
    Playout<int> mix(1, output, 50.0);
    int next = 0, previous = -1;
    for (int tick = 0; tick < 36000; ++tick) {
        const auto now = output.time(tick) + mix.latencyNs() + 1000;
        while (input.time(next) + 2000000 <= now) {
            mix.push(0, next, input.time(next) + 2000000);
            ++next;
        }
        const auto *decision = mix.prepare(now);
        CHECK(decision);
        const int frame = *decision->frames[0];
        CHECK(previous < 0 || frame == previous || frame == previous + 1);
        previous = frame;
        mix.commit();
    }
    // Ten minutes of 59.94 Hz input naturally needs about 36 held frames at
    // 60 Hz output; clock drift must not discard any supplied source frames.
    CHECK(mix.stats(0).repeats <= 37 && mix.stats(0).discarded == 0);
    CHECK(mix.stats(0).discontinuities == 0);
}

void bounded_queue_counts_overflow() {
    avp::mixer::Playout<int> mix(1, avp::mixer::TickGrid(av::Rational(60, 1)));
    for (int id = 0; id < 100; ++id) mix.push(0, id, id * 1000000000LL / 60);
    CHECK(mix.queued(0) <= 8);
    CHECK(mix.stats(0).overflow == 92);
}

void latency_cannot_exceed_retained_frames() {
    bool rejected = false;
    try { avp::mixer::Playout<int> unsupported(1, avp::mixer::TickGrid(av::Rational(60, 1)), 200.0); }
    catch (const std::invalid_argument &) { rejected = true; }
    CHECK(rejected);
    avp::mixer::Playout<int> mix(1, avp::mixer::TickGrid(av::Rational(60, 1)), 100.0,
                                avp::mixer::TimestampMode::Presentation);
    int next = 0;
    for (int output = 0; output < 120; ++output) {
        const int64_t now = output * 1000000000LL / 60 + 100000000;
        while (next * 1000000000LL / 60 <= now) {
            mix.push(0, next, next * 1000000000LL / 60);
            ++next;
        }
        const auto *decision = mix.prepare(now);
        CHECK(decision && *decision->frames[0] == output);
        mix.commit();
    }
    CHECK(mix.stats(0).overflow == 0 && mix.stats(0).discarded == 0);
}

void missed_deadlines_do_not_catch_up_in_bursts() {
    avp::mixer::Playout<int> mix(1, avp::mixer::TickGrid(av::Rational(60, 1)));
    mix.push(0, 0, 0);
    CHECK(mix.prepare(34000000));
    mix.commit();
    mix.push(0, 1, 16666667);
    mix.push(0, 2, 33333333);
    mix.push(0, 3, 50000000);
    auto decision = mix.prepare(85000000);
    CHECK(decision && decision->index == 3);
    CHECK(*decision->frames[0] == 3);
    mix.commit();
    CHECK(mix.missedDeadlines() == 2);
    CHECK(mix.stats(0).discarded == 2);
    CHECK(!mix.prepare(85000000));
}

void a_pending_tick_says_what_it_skipped_and_which_input_held_it_back() {
    // The compositor logs a skipped tick when it takes up the next one, before commit() counts it.
    using namespace avp::mixer;
    Playout<int> mix(1, TickGrid(av::Rational(60, 1)));
    mix.push(0, 0, 0);
    CHECK(mix.prepare(34000000) && mix.skippedByPending() == 0);
    mix.commit();
    mix.push(0, 1, 16666667);
    mix.push(0, 2, 33333333);
    mix.push(0, 3, 50000000);
    CHECK(mix.skippedByPending() == 0);
    CHECK(mix.prepare(85000000) && mix.skippedByPending() == 2);
    mix.commit();
    CHECK(mix.missedDeadlines() == 2 && mix.skippedByPending() == 0);

    // Waiting for every active input: the one without a picture is named until the commit.
    Playout<int> all(2, TickGrid(av::Rational(60, 1)), {}, TimestampMode::Presentation);
    all.push(0, 10, 0);
    CHECK(!all.heldBackBy());
    CHECK(!all.prepare(34000000, true) && all.heldBackBy() == std::optional<size_t>(1));
    all.push(1, 20, 16666667);
    CHECK(!all.prepare(34000000, true));
    CHECK(all.prepare(51000000, true) && all.heldBackBy() == std::optional<size_t>(1));
    all.commit();
    CHECK(!all.heldBackBy());
}

void idle_and_warm_up_gaps_are_not_missed_deadlines() {
    // A slot compositor stops clocking an idle playout and holds its output while a
    // reloaded scene warms up; neither gap is a deadline the output missed.
    using namespace avp::mixer;
    const TickGrid rate(av::Rational(30, 1));
    Playout<int> mix(1, rate, {}, TimestampMode::Presentation);
    for (int tick = 0; tick < 10; ++tick) {
        mix.push(0, tick, rate.time(tick));
        CHECK(mix.prepare(rate.time(tick) + mix.latencyNs()));
        mix.commit();
    }
    mix.setActive(0, false);   // idle: ticks 10..19 are never prepared
    mix.setActive(0, true);
    mix.push(0, 20, rate.time(20));
    CHECK(!mix.prepare(rate.time(19) + mix.latencyNs(), true));
    CHECK(mix.prepare(rate.time(20) + mix.latencyNs(), true));
    mix.commit();
    CHECK(mix.missedDeadlines() == 0);
    mix.push(0, 22, rate.time(22));   // a tick the running output really skips
    CHECK(mix.prepare(rate.time(22) + mix.latencyNs()));
    mix.commit();
    CHECK(mix.missedDeadlines() == 1);
}

void latency_and_backpressure() {
    avp::mixer::Playout<int> mix(1, avp::mixer::TickGrid(av::Rational(60, 1)), 50.0);
    mix.push(0, 42, 0);
    CHECK(!mix.prepare(49999999));
    const auto first = mix.prepare(50000000);
    CHECK(first && *first->frames[0] == 42);
    CHECK(mix.prepare(200000000) == first);
    CHECK(mix.stats(0).repeats == 0);
    mix.commit();
    CHECK(mix.stats(0).repeats == 0);
    CHECK(mix.latencyNs() == 50000000);
}

void source_clock_gap_recovers_bounded_delay() {
    avp::mixer::Playout<int> mix(1, avp::mixer::TickGrid(av::Rational(60, 1)));
    mix.push(0, 10, 0);
    CHECK(mix.prepare(34000000));
    mix.commit();
    // Producer restarts after half a second. Do not assign the new frame to
    // the old missing slot and keep half a second of latency indefinitely.
    mix.push(0, 11, 500000000);
    auto early = mix.prepare(500000000);
    CHECK(early && *early->frames[0] == 10);
    mix.commit();
    auto decision = mix.prepare(534000000);
    CHECK(decision && *decision->frames[0] == 11);
    mix.commit();
    mix.push(0, 12, 516666667);
    decision = mix.prepare(551000000);
    CHECK(decision && *decision->frames[0] == 12);
    mix.commit();
    CHECK(mix.stats(0).discontinuities == 1);
}

void preserves_presentation_timestamps_for_rate_conversion() {
    avp::mixer::Playout<int> mix(1, avp::mixer::TickGrid(av::Rational(60, 1)), {}, avp::mixer::TimestampMode::Presentation);
    mix.push(0, 10, 0);
    mix.push(0, 11, 33333333);
    CHECK(*mix.prepare(34000000)->frames[0] == 10);
    mix.commit();
    CHECK(*mix.prepare(51000000)->frames[0] == 10);
    mix.commit();
    CHECK(*mix.prepare(68000000)->frames[0] == 11);
    mix.commit();
    CHECK(mix.stats(0).repeats == 1);
    CHECK(mix.stats(0).discarded == 0);
}

void rational_clock_and_reference_lifetime() {
    const avp::mixer::TickGrid ntsc(av::Rational(30000, 1001));
    CHECK(ntsc.time(30000) == 1001000000000LL);
    CHECK(ntsc.time(1800000) == 60060000000000LL);
    CHECK(ntsc.atOrBefore(33366666) == 1);
    CHECK(ntsc.atOrBefore(33366665) == 0);
    CHECK(ntsc.time(-1) == -33366667);
    avp::mixer::Playout<std::shared_ptr<int>> mix(1, avp::mixer::TickGrid(av::Rational(60, 1)));
    auto frame = std::make_shared<int>(42);
    std::weak_ptr<int> owner = frame;
    mix.push(0, frame, 0);
    frame.reset();
    CHECK(!owner.expired());
    CHECK(mix.prepare(34000000));
    mix.commit();
    CHECK(!owner.expired());
    mix.push(0, std::make_shared<int>(43), 16666667);
    CHECK(mix.prepare(51000000));
    CHECK(!owner.expired());
    mix.commit();
    CHECK(owner.expired());
}

void decisions_borrow_frames_until_commit_including_repeats() {
    // A move-only frame makes an accidental ownership copy a compile error. This also
    // exercises a decision retained under backpressure and the held-frame repeat path.
    const avp::mixer::TickGrid rate(av::Rational(30, 1));
    avp::mixer::Playout<std::unique_ptr<int>> mix(2, rate, 0.0,
                                               avp::mixer::TimestampMode::Presentation);
    mix.push(0, std::make_unique<int>(42), 0);
    const auto first = mix.prepare(0);
    CHECK(first && first->frames[0] && !first->frames[1]);
    CHECK(**first->frames[0] == 42);
    const auto pixels = first->frames[0]->get();
    mix.discardSuperseded(rate.time(100));
    CHECK(mix.prepare(rate.time(100)) == first);
    CHECK(first->frames[0]->get() == pixels);
    bool rejected = false;
    try { mix.resetInput(0); }
    catch (const std::logic_error&) { rejected = true; }
    CHECK(rejected && **first->frames[0] == 42);
    mix.commit();
    const auto repeated = mix.prepare(rate.time(1));
    CHECK(repeated && repeated->frames[0]->get() == pixels);
    mix.commit();
    CHECK(mix.stats(0).repeats == 1);
    mix.push(0, std::make_unique<int>(43), rate.time(2));
    mix.push(1, std::make_unique<int>(99), rate.time(2));
    const auto next = mix.prepare(rate.time(2));
    CHECK(next && **next->frames[0] == 43 && **next->frames[1] == 99);
    mix.commit();
    mix.resetInput(0);
    const auto reset = mix.prepare(rate.time(3));
    CHECK(reset && !reset->frames[0] && **reset->frames[1] == 99);
    mix.commit();
}

void invalid_parameters_fail_early() {
    for (double latency : {-1.0, std::numeric_limits<double>::infinity(),
                           std::numeric_limits<double>::quiet_NaN()}) {
        bool rejected = false;
        try { avp::mixer::Playout<int> mix(1, avp::mixer::TickGrid(av::Rational(60, 1)), latency); }
        catch (const std::invalid_argument &) { rejected = true; }
        CHECK(rejected);
    }
    avp::mixer::Playout<int> zero(1, avp::mixer::TickGrid(av::Rational(60, 1)), 0.0);
    zero.push(0, 7, 0);
    CHECK(*zero.prepare(0)->frames[0] == 7);
}

void eof_drains_future_frames_before_finishing() {
    avp::mixer::Playout<int> mix(2, avp::mixer::TickGrid(av::Rational(60, 1)));
    mix.push(0, 10, 0);
    mix.push(0, 11, 16666667);
    mix.push(1, 20, 0);
    mix.endInput(0);
    mix.endInput(1);
    CHECK(!mix.finished());
    CHECK(*mix.prepare(34000000)->frames[0] == 10);
    mix.commit();
    CHECK(!mix.finished());
    auto last = mix.prepare(51000000);
    CHECK(*last->frames[0] == 11 && *last->frames[1] == 20);
    mix.commit();
    CHECK(mix.finished());
}

void inactive_slot_reactivation_does_not_reuse_old_scene() {
    avp::mixer::Playout<int> mix(2, avp::mixer::TickGrid(av::Rational(60, 1)));
    mix.push(0, 10, 0);
    mix.push(1, 20, 0);
    CHECK(mix.prepare(34000000));
    mix.commit();
    mix.setActive(1, false);
    mix.push(0, 11, 16666667);
    auto decision = mix.prepare(51000000);
    CHECK(decision->index == 1 && !decision->frames[1]);
    mix.commit();
    mix.setActive(1, true);
    mix.push(0, 12, 33333333);
    mix.push(1, 99, 33333333);
    decision = mix.prepare(68000000);
    CHECK(decision->index == 2 && *decision->frames[1] == 99);
    mix.commit();
}

void prewarm_waits_for_every_active_slot() {
    avp::mixer::Playout<int> mix(2, avp::mixer::TickGrid(av::Rational(60, 1)), {}, avp::mixer::TimestampMode::Presentation);
    mix.push(0, 10, 0);
    CHECK(!mix.prepare(34000000, true));
    mix.push(1, 20, 16666667);
    CHECK(!mix.prepare(34000000, true));
    CHECK(mix.nextDeadline() == 49999999);
    const auto *decision = mix.prepare(51000000, true);
    CHECK(decision && *decision->frames[0] == 10 && *decision->frames[1] == 20);
    mix.commit();
    CHECK(mix.stats(0).repeats == 0 && mix.stats(1).repeats == 0);
    CHECK(mix.nextDeadline() == 66666666);
}

void irregular_first_paints_do_not_shorten_the_playout_delay() {
    avp::mixer::Playout<int> mix(1, avp::mixer::TickGrid(av::Rational(60, 1)));
    mix.push(0, 0, 0);
    int next = 1;
    for (int tick = 0; tick <= 100; ++tick) {
        const int64_t now = tick * 1000000000LL / 60 + 33333334;
        while ((next + 2) * 1000000000LL / 60 <= now) {
            mix.push(0, next, (next + 2) * 1000000000LL / 60);
            ++next;
        }
        auto decision = mix.prepare(now);
        CHECK(decision);
        // Following the first sporadic paint, frame 98 is presented at tick
        // 100. Frame 100 is already available, but is two output ticks early.
        if (tick == 100) CHECK(*decision->frames[0] == 98);
        mix.commit();
    }
}

void prewarmed_slots_share_frame_ids_and_output_ticks() {
    // Hidden and visible slots start at different times. A late-starting
    // preview must use the same content grid; it must not restart PTS at zero.
    using avp::mixer::TimestampMode;
    avp::mixer::Playout<int> program(2, avp::mixer::TickGrid(av::Rational(60, 1)), {}, TimestampMode::Presentation);
    avp::mixer::Playout<int> preview(2, avp::mixer::TickGrid(av::Rational(60, 1)), {}, TimestampMode::Presentation);
    const avp::mixer::TickGrid rate(av::Rational(60, 1));
    for (int tick = 0; tick < 180; ++tick) {
        // Unequal arrival jitter, while presentation timestamps remain exact.
        for (int source = 0; source < 2; ++source) {
            program.push(source, tick + source * 1000, rate.time(tick));
            if (tick >= 37) preview.push(source, tick + source * 1000, rate.time(tick));
        }
        auto pgm = program.prepare(rate.time(tick) + 33333334, true);
        CHECK(pgm && pgm->index == tick);
        if (tick >= 37) {
            auto pvw = preview.prepare(rate.time(tick) + 33333334, true);
            CHECK(pvw && pvw->index == pgm->index);
            CHECK(pvw->frames.size() == pgm->frames.size());
            for (size_t i = 0; i < pgm->frames.size(); ++i) {
                CHECK(bool(pvw->frames[i]) == bool(pgm->frames[i]));
                CHECK(!pgm->frames[i] || *pvw->frames[i] == *pgm->frames[i]);
            }
            preview.commit();
        }
        program.commit();
    }
    CHECK(program.stats(0).repeats == 0 && preview.stats(1).discarded == 0);
}

void scene_reload_discards_prewarm_frames_before_first_visible_frame() {
    using avp::mixer::TimestampMode;
    avp::mixer::Playout<int> mix(2, avp::mixer::TickGrid(av::Rational(60, 1)), {}, TimestampMode::Presentation);
    mix.push(0, 10, 0);
    mix.push(1, 20, 0);
    CHECK(mix.prepare(34000000, true));
    mix.commit();
    mix.push(1, 21, 16666667); // queued from the previous hidden scene
    mix.push(1, 22, 33333333);
    mix.resetInput(1);
    mix.push(0, 11, 16666667);
    CHECK(!mix.prepare(51000000, true)); // no partial/stale new scene
    mix.push(0, 12, 33333333);
    mix.push(1, 99, 33333333);
    CHECK(!mix.prepare(51000000, true)); // new frame still in the future
    auto decision = mix.prepare(68000000, true);
    CHECK(decision && decision->index == 2);
    CHECK(*decision->frames[0] == 12 && *decision->frames[1] == 99);
    mix.commit();
    CHECK(mix.stats(1).discarded == 2);
    CHECK(mix.stats(1).repeats == 0);
}

void stalled_input_does_not_block_healthy_inputs_or_replay_late_burst() {
    using avp::mixer::TimestampMode;
    avp::mixer::Playout<int> mix(2, avp::mixer::TickGrid(av::Rational(60, 1)), {}, TimestampMode::Presentation);
    const avp::mixer::TickGrid rate(av::Rational(60, 1));
    for (int tick = 0; tick < 15; ++tick) {
        mix.push(0, tick, rate.time(tick));
        if (tick < 5 || tick > 10) mix.push(1, 100 + tick, rate.time(tick));
        if (tick == 10) {
            for (int late = 5; late <= 10; ++late)
                mix.push(1, 100 + late, rate.time(late));
        }
        auto decision = mix.prepare(rate.time(tick) + 33333334, true);
        CHECK(decision && decision->index == tick);
        CHECK(*decision->frames[0] == tick);
        CHECK(*decision->frames[1] == (tick >= 5 && tick < 10 ? 104 : 100 + tick));
        mix.commit();
    }
    CHECK(mix.stats(0).repeats == 0 && mix.stats(0).discarded == 0);
    CHECK(mix.stats(1).repeats == 5 && mix.stats(1).discarded == 5);
    CHECK(mix.missedDeadlines() == 0);
}

void route_reset_rejects_old_frames_still_in_upstream_edges() {
    avp::mixer::Playout<int> mix(1, avp::mixer::TickGrid(av::Rational(60, 1)), {}, avp::mixer::TimestampMode::Presentation);
    mix.push(0, 10, 0);
    CHECK(mix.prepare(34000000, true));
    mix.commit();
    mix.resetInput(0, 33333333);
    mix.push(0, 11, 16666667); // old route, delivered after the reset request
    CHECK(!mix.prepare(68000000, true));
    mix.push(0, 99, 33333333);
    auto decision = mix.prepare(68000000, true);
    CHECK(decision && *decision->frames[0] == 99);
    mix.commit();
    CHECK(mix.stats(0).discarded == 1);
}

void presentation_phase_on_half_tick_keeps_every_frame() {
    avp::mixer::Playout<int> mix(1, avp::mixer::TickGrid(av::Rational(60, 1)), {}, avp::mixer::TimestampMode::Presentation);
    const avp::mixer::TickGrid rate(av::Rational(60, 1));
    // A valid 60 Hz source starts at 25 ms, exactly halfway between output
    // ticks. Converting 1/60 to integer ns alternates rounding errors every
    // three frames; those sub-ns errors must not become repeats/skips.
    int next = 0;
    for (int tick = 0; tick < 300; ++tick) {
        if (tick == 100) {
            mix.resetInput(0);
            next = tick;
        }
        while (next <= tick + 1) {
            mix.push(0, next, 25000000 + rate.time(next));
            ++next;
        }
        auto frame = mix.prepare(rate.time(tick + 2) + 33333334, true);
        CHECK(frame && frame->index == tick + 2);
        CHECK(*frame->frames[0] == tick);
        mix.commit();
    }
    CHECK(mix.stats(0).repeats == 0 && mix.stats(0).discarded == 1); // reset's one future frame
}

void resumed_source_is_live_after_an_eof_marker() {
    avp::mixer::Playout<int> mix(2, avp::mixer::TickGrid(av::Rational(60, 1)));
    mix.push(0, 10, 0);
    mix.push(1, 20, 0);
    mix.endInput(0);
    CHECK(mix.prepare(34000000));
    mix.commit();
    mix.push(0, 11, 16666667);
    mix.push(1, 21, 16666667);
    mix.endInput(1);
    CHECK(mix.prepare(51000000));
    mix.commit();
    CHECK(!mix.finished());
}

void inactive_prewarm_retains_live_frames_without_rendering() {
    using namespace avp::mixer;
    const TickGrid rate(av::Rational(30, 1));
    Playout<int> mix(2, rate, {}, TimestampMode::Presentation);
    mix.setPrewarm(0, true);
    mix.setPrewarm(1, true);
    mix.setActive(0, false);
    mix.setActive(1, false);
    for (int tick = 0; tick < 30; ++tick) {
        mix.push(0, tick, rate.time(tick));
        // Missing inactive input 1 must not hold up the warm clock.
        const auto now = rate.time(tick) + mix.latencyNs();
        auto frame = mix.prepare(now, true);
        CHECK(frame && *frame->frames[0] == tick);
        mix.commit();
    }
    // Reuse fresh input state for new scene geometry at the next output tick.
    mix.setActive(0, true);
    mix.resetInput(0, rate.time(28), true);
    auto frame = mix.prepare(rate.time(30) + mix.latencyNs(), true);
    CHECK(frame && *frame->frames[0] == 29);
    mix.commit();
    CHECK(mix.queued(0) <= 8);
    // A stalled source's old held picture is NOT shown by a warm cut as if it were current, and
    // the cut does not wait for the source either: the scene draws without it, and its next
    // frame shows at that frame's own tick.
    mix.setActive(0, false);
    mix.resetInput(0, rate.time(100), true);
    mix.setActive(0, true);
    frame = mix.prepare(rate.time(102), true);
    CHECK(frame && frame->index == 100 && frame->frames[0] == nullptr);
    mix.commit();
    mix.push(0, 101, rate.time(101));
    frame = mix.prepare(rate.time(103) + 1, true);
    CHECK(frame && frame->index == 101 && *frame->frames[0] == 101);
    mix.commit();
    mix.setActive(0, false);
    mix.setPrewarm(0, false);
    mix.setActive(0, true);
    CHECK(!mix.prepare(rate.time(110), true));
}

void warm_reset_keeps_a_late_source_on_cadence() {
    // A saturated source runs four ticks behind its timestamps. A warm scene
    // load flips at the next deadline without waiting for the source's first
    // frame inside the new window, and keeps that source's frames after its
    // held picture: it neither repeats nor skips across the reset.
    using namespace avp::mixer;
    const TickGrid rate(av::Rational(30, 1));
    Playout<int> mix(2, rate, {}, TimestampMode::Presentation);
    for (size_t input : {0, 1}) {
        mix.setPrewarm(input, true);
        mix.setActive(input, false);
    }
    for (int tick = 0; tick < 30; ++tick) {
        mix.push(0, tick, rate.time(tick));
        if (tick >= 4) mix.push(1, 100 + tick - 4, rate.time(tick - 4));
        CHECK(mix.prepare(rate.time(tick) + mix.latencyNs(), true));
        mix.commit();
    }
    const auto late = mix.stats(1);
    // The compositor's warm_reset: valid from one period before the playout window.
    const auto now = rate.time(30) + mix.latencyNs();
    for (size_t input : {0, 1}) {
        mix.setActive(input, true);
        mix.resetInput(input, now - mix.latencyNs() - rate.time(1), true);
    }
    for (int tick = 30; tick < 32; ++tick) {
        mix.push(0, tick, rate.time(tick));
        mix.push(1, 100 + tick - 4, rate.time(tick - 4));   // behind the new window, after the held picture
        const auto *frame = mix.prepare(rate.time(tick) + mix.latencyNs(), true);
        CHECK(frame && frame->index == tick);
        CHECK(*frame->frames[0] == tick && *frame->frames[1] == 100 + tick - 4);
        mix.commit();
    }
    CHECK(mix.stats(1).repeats == late.repeats && mix.stats(1).discarded == late.discarded);
    CHECK(mix.missedDeadlines() == 0);
}

void staged_input_readiness_preserves_old_output() {
    using namespace avp::mixer;
    TickGrid rate(av::Rational(25, 1));
    Playout<int> mix(3, rate, 120, TimestampMode::Presentation);
    mix.setActive(1, false);
    mix.setActive(2, false);
    CHECK(!mix.readyAtNextTick(1, 0));
    for (int tick = 0; tick < 12; ++tick) {
        const auto now = rate.time(tick) + mix.latencyNs();
        mix.push(0, tick, rate.time(tick));
        if (tick == 2) {
            mix.setPrewarm(1, true);
            // This source's first frame belongs to a later output tick.
            mix.push(1, 105, rate.time(5));
        }
        CHECK(mix.readyAtNextTick(0, now));
        if (tick >= 2 && tick < 5) CHECK(!mix.readyAtNextTick(1, now));
        if (tick == 5) {
            CHECK(mix.readyAtNextTick(1, now));
            mix.setActive(1, true);
            mix.setPrewarm(1, false);
        }
        if (tick == 6) {
            mix.setPrewarm(2, true); // a missing source must not stop the old layout
            CHECK(!mix.readyAtNextTick(2, now));
        }
        if (tick == 8) {
            // Supersede preparation: discard its future frame, keep active input 1.
            mix.push(2, 220, rate.time(20));
            CHECK(!mix.readyAtNextTick(2, now));
            mix.setPrewarm(2, false);
            CHECK(mix.queued(2) == 0 && !mix.readyAtNextTick(2, now));
        }
        const auto *frame = mix.prepare(now, false);
        CHECK(frame && frame->index == tick && *frame->frames[0] == tick);
        if (tick >= 5) CHECK(frame->frames[1] && *frame->frames[1] == 105);
        mix.commit();
    }
    CHECK(mix.missedDeadlines() == 0);
    mix.setActive(1, false);
    CHECK(!mix.readyAtNextTick(1, rate.time(20)));
}

void input_offset_selects_a_late_source_one_tick_later() {
    using namespace avp::mixer;
    const TickGrid rate(av::Rational(25, 1));
    const auto run = [&](std::optional<int64_t> offset, bool check_shift) {
        Playout<int> mix(2, rate, 80, TimestampMode::Presentation);
        if (offset) mix.setInputOffset(1, *offset);
        std::vector<std::pair<int, int>> chosen;
        int next[2] = {};
        for (int tick = 0; tick < 50; ++tick) {
            const auto now = rate.time(tick) + mix.latencyNs() + 100000;
            for (int input = 0; input < 2; ++input) {
                while (true) {
                    const int id = next[input];
                    // Input 1 is rendered downstream of the same clock: it reaches the
                    // playout 5 ms either side of its unshifted deadline.
                    const auto arrival = input == 0 ? rate.time(id) + 1000000
                        : rate.time(id) + mix.latencyNs() + (id % 2 ? 5000000 : -5000000);
                    if (arrival > now) break;
                    mix.push(input, 100 * input + id, rate.time(id));
                    ++next[input];
                }
            }
            const auto *decision = mix.prepare(now);
            CHECK(decision && decision->index == tick && *decision->frames[0] == tick);
            chosen.emplace_back(*decision->frames[0], decision->frames[1] ? *decision->frames[1] : -1);
            if (check_shift) CHECK(tick ? *decision->frames[1] == 100 + tick - 1 : !decision->frames[1]);
            mix.commit();
        }
        if (check_shift) CHECK(mix.stats(1).repeats == 0 && mix.stats(1).discarded == 0);
        else CHECK(mix.stats(1).repeats > 0 && mix.stats(1).discarded > 0);   // the jitter the offset absorbs
        CHECK(mix.stats(0).repeats == 0 && mix.missedDeadlines() == 0);
        return chosen;
    };
    run(1, true);
    // A zero offset selects exactly what an unconfigured input does.
    CHECK(run(0, false) == run(std::nullopt, false));

    Playout<int> cadence(1, rate, 80);
    bool threw = false;
    try { cadence.setInputOffset(0, 1); } catch (const std::invalid_argument &) { threw = true; }
    CHECK(threw);
    Playout<int> budget(1, rate, 120, TimestampMode::Presentation);
    budget.setInputOffset(0, 3);   // 3 + 3 ticks fill the six-frame budget
    for (int64_t ticks : {-1, 4}) {
        threw = false;
        try { budget.setInputOffset(0, ticks); } catch (const std::invalid_argument &) { threw = true; }
        CHECK(threw);
    }
}

void prewarm_activation_keeps_the_reset_threshold() {
    // The resident wipe compositor is parked between clips (inactive, no prewarm)
    // and armed as prewarm -> reset(now) -> active, each possibly applied in its
    // own loop iteration. Whatever the previous clip left in its edges is stamped
    // before the arm and must stay rejected through the activation; the program
    // frame in flight at the arm is rejected the same way, never a stale picture.
    using namespace avp::mixer;
    const TickGrid rate(av::Rational(60, 1));
    Playout<int> mix(2, rate, {}, TimestampMode::Presentation);
    mix.push(0, 1, rate.time(10));
    mix.push(1, 2, rate.time(10));
    CHECK(mix.prepare(rate.time(10) + mix.latencyNs(), true));
    mix.commit();
    mix.setActive(0, false);   // park: an inactive input without prewarm is reset
    mix.setActive(1, false);
    mix.setPrewarm(0, true);   // arm at tick 20, prewarm first
    mix.setPrewarm(1, true);
    mix.push(1, 3, rate.time(11));   // the previous clip's frame, still in the edge
    mix.resetInput(0, rate.time(20));
    mix.resetInput(1, rate.time(20));
    mix.setActive(0, true);          // must not drop the threshold
    mix.setActive(1, true);
    mix.push(1, 4, rate.time(12));   // stale, delivered after the activation
    mix.push(0, 5, rate.time(19));   // the program frame in flight at the arm
    CHECK(!mix.prepare(rate.time(21) + mix.latencyNs(), true));   // nothing fresh yet: no stale composite
    mix.push(0, 6, rate.time(20));
    mix.push(1, 7, rate.time(21));
    auto decision = mix.prepare(rate.time(21) + mix.latencyNs(), true);
    CHECK(decision && decision->index == 21 && *decision->frames[0] == 6 && *decision->frames[1] == 7);
    mix.commit();
    CHECK(mix.stats(0).discarded == 1 && mix.stats(1).discarded == 2);
    CHECK(mix.missedDeadlines() == 0);   // the parked ticks were not deadlines
    // Park again: clearing prewarm on an inactive input resets it, and a parked
    // input takes nothing, so the edges hold whatever arrives until the next arm.
    mix.setActive(0, false);
    mix.setActive(1, false);
    mix.setPrewarm(0, false);
    mix.setPrewarm(1, false);
    mix.push(1, 8, rate.time(22));
    CHECK(mix.queued(0) == 0 && mix.queued(1) == 0);
}

void a_playout_that_cannot_tick_keeps_only_what_a_tick_can_still_show() {
    // The start of a show: one input has no picture yet, so no tick is drawn, while the others
    // deliver a frame every tick. Each frame kept is a device buffer; once its successor is at
    // or before the tick that is due, no tick will ever show it.
    const avp::mixer::TickGrid rate(av::Rational(30, 1));
    avp::mixer::Playout<int> mix(2, rate, {}, avp::mixer::TimestampMode::Presentation);
    size_t most = 0;
    for (int frame = 0; frame < 90; ++frame) {
        const int64_t now = rate.time(frame) + 1000000;   // each frame arrives 1 ms after its stamp
        mix.push(0, frame, rate.time(frame));
        mix.discardSuperseded(now);
        CHECK(!mix.prepare(now, true));
        most = std::max(most, mix.queued(0));
    }
    // The frames of the ticks not yet due (two of latency), the one on the due tick, the arriving one.
    CHECK(most <= 4);
    // The late input's first picture: the tick drawn shows input 0's frame of that same tick.
    mix.push(1, 1000, rate.time(89));
    const int64_t deadline = rate.time(89) + mix.latencyNs();
    const auto first = mix.prepare(deadline, true);
    CHECK(first && first->index == 89 && *first->frames[0] == 89 && *first->frames[1] == 1000);
}

void discarding_superseded_frames_never_changes_what_is_drawn() {
    // Two playouts fed the same frames, one of them discarding what no tick can show any more:
    // every decision must be the same picture for every input. Inputs: on the tick grid, at
    // twice the rate, half a tick off phase with jitter, delayed by an offset, and one that
    // stalls for long stretches; the caller itself wakes late now and then.
    const avp::mixer::TickGrid rate(av::Rational(30, 1));
    const int inputs = 5;
    avp::mixer::Playout<int> plain(inputs, rate, 70.0, avp::mixer::TimestampMode::Presentation);
    avp::mixer::Playout<int> lean(inputs, rate, 70.0, avp::mixer::TimestampMode::Presentation);
    plain.setInputOffset(3, 1);
    lean.setInputOffset(3, 1);
    uint64_t seed = 12345;
    const auto random = [&](uint64_t bound) {
        seed = seed * 6364136223846793005ULL + 1442695040888963407ULL;
        return (seed >> 33) % bound;
    };
    const int64_t tick = rate.time(1);
    int64_t next_stamp[inputs] = {0, 0, tick / 2, 0, 0};
    const int64_t period[inputs] = {tick, tick / 2, tick, tick, tick};
    int id = 0, decisions = 0;
    size_t most_plain = 0, most_lean = 0;
    for (int64_t now = 0; now < rate.time(4000); now += tick / 4) {
        for (int i = 0; i < inputs; ++i) {
            const bool stalled = i == 4 && (now / rate.time(300)) % 2 == 1;   // ten seconds on, ten off
            while (next_stamp[i] + int64_t(random(3000000)) <= now) {
                if (!stalled) {
                    plain.push(i, id, next_stamp[i]);
                    lean.push(i, id, next_stamp[i]);
                }
                ++id;
                next_stamp[i] += period[i];
            }
        }
        if (random(40) == 0) now += tick * int64_t(random(6));   // the caller wakes late
        lean.discardSuperseded(now);
        const bool all = (now / rate.time(700)) % 2 == 0;        // with and without waiting for every input
        const auto a = plain.prepare(now, all);
        const auto b = lean.prepare(now, all);
        CHECK(bool(a) == bool(b));
        if (a) {
            CHECK(a->index == b->index);
            for (int i = 0; i < inputs; ++i) {
                CHECK(bool(a->frames[i]) == bool(b->frames[i]));
                CHECK(!a->frames[i] || *a->frames[i] == *b->frames[i]);
            }
            plain.commit();
            lean.commit();
            ++decisions;
        }
        for (int i = 0; i < inputs; ++i) {
            most_plain = std::max(most_plain, plain.queued(i));
            most_lean = std::max(most_lean, lean.queued(i));
        }
    }
    CHECK(decisions > 3000);
    CHECK(plain.missedDeadlines() == lean.missedDeadlines());
    for (int i = 0; i < inputs; ++i) CHECK(plain.stats(i).repeats == lean.stats(i).repeats);
    CHECK(most_plain == 8 && most_lean < 8);
}

// The clip arrives a tick early. Program is drawn by another compositor
// with the same deadline, so it only arrives just after that deadline.
static void wipe_waits_for_program_of_its_own_tick() {
    using namespace avp::mixer;
    const TickGrid grid({50, 1});
    for (bool paired : {false, true}) {
        Playout<int> overlay(2, grid, 40., TimestampMode::Presentation);
        if (paired) overlay.setSameTickInput(0);
        for (int n = 0; n < 60; ++n) {
            const auto deadline = grid.time(n) + overlay.latencyNs();
            overlay.push(1, n, grid.time(n));
            auto *d = overlay.prepare(deadline, true);
            if (!n || paired) {
                CHECK(!d);
                if (n) CHECK(overlay.nextDeadline() == deadline + 5000000);
                overlay.push(0, n, grid.time(n));
                d = overlay.prepare(deadline + 900000, true);
            }
            CHECK(d && d->index == n && *d->frames[1] == n);
            CHECK(*d->frames[0] == (paired || !n ? n : n - 1));
            overlay.commit();
            if (n && !paired) overlay.push(0, n, grid.time(n));
        }
        CHECK(overlay.stats(0).repeats == (paired ? 0u : 1u));
        CHECK(overlay.missedDeadlines() == 0);
    }
}

static void missing_program_has_a_bounded_wait() {
    using namespace avp::mixer;
    const TickGrid grid({50, 1});
    Playout<int> overlay(2, grid, 40., TimestampMode::Presentation);
    overlay.setSameTickInput(0);
    overlay.push(0, 0, grid.time(0));
    overlay.push(1, 0, grid.time(0));
    CHECK(overlay.prepare(40000000, true));
    overlay.commit();
    overlay.push(1, 1, grid.time(1));
    CHECK(!overlay.prepare(60000000, true));
    CHECK(!overlay.prepare(64999999, true));
    const auto *held = overlay.prepare(65000000, true);
    CHECK(held && *held->frames[0] == 0 && *held->frames[1] == 1);
    overlay.commit();
    overlay.push(0, 2, grid.time(2));
    overlay.push(1, 2, grid.time(2));
    const auto *fresh = overlay.prepare(80000000, true);
    CHECK(fresh && *fresh->frames[0] == 2 && *fresh->frames[1] == 2);
    overlay.commit();
    CHECK(overlay.stats(0).repeats == 1 && overlay.missedDeadlines() == 0);
}

int main(int argc, char **argv) {
    const std::pair<const char *, void (*)()> cases[] = {
        {"wipe_waits_for_program_of_its_own_tick", wipe_waits_for_program_of_its_own_tick},
        {"missing_program_has_a_bounded_wait", missing_program_has_a_bounded_wait},
        {"decisions_borrow_frames_until_commit_including_repeats", decisions_borrow_frames_until_commit_including_repeats},
        {"prewarm_activation_keeps_the_reset_threshold", prewarm_activation_keeps_the_reset_threshold},
        {"input_offset_selects_a_late_source_one_tick_later", input_offset_selects_a_late_source_one_tick_later},
        {"staged_input_readiness_preserves_old_output", staged_input_readiness_preserves_old_output},
        {"inactive_prewarm_retains_live_frames_without_rendering", inactive_prewarm_retains_live_frames_without_rendering},
        {"warm_reset_keeps_a_late_source_on_cadence", warm_reset_keeps_a_late_source_on_cadence},
        {"complete_jitter_plateau_is_not_rate_drift", complete_jitter_plateau_is_not_rate_drift},
        {"stale_burst_is_not_retimestamped_as_fresh", stale_burst_is_not_retimestamped_as_fresh},
        {"rational_source_drift_does_not_amplify", rational_source_drift_does_not_amplify},
        {"sparse_missing_paints_do_not_amplify_into_persistent_losses", sparse_missing_paints_do_not_amplify_into_persistent_losses},
        {"latency_cannot_exceed_retained_frames", latency_cannot_exceed_retained_frames},
        {"resumed_source_is_live_after_an_eof_marker", resumed_source_is_live_after_an_eof_marker},
        {"presentation_phase_on_half_tick_keeps_every_frame", presentation_phase_on_half_tick_keeps_every_frame},
        {"route_reset_rejects_old_frames_still_in_upstream_edges", route_reset_rejects_old_frames_still_in_upstream_edges},
        {"prewarmed_slots_share_frame_ids_and_output_ticks", prewarmed_slots_share_frame_ids_and_output_ticks},
        {"scene_reload_discards_prewarm_frames_before_first_visible_frame", scene_reload_discards_prewarm_frames_before_first_visible_frame},
        {"stalled_input_does_not_block_healthy_inputs_or_replay_late_burst", stalled_input_does_not_block_healthy_inputs_or_replay_late_burst},
        {"irregular_first_paints_do_not_shorten_the_playout_delay", irregular_first_paints_do_not_shorten_the_playout_delay},
        {"reset_counters_starts_them_again_without_moving_the_schedule", reset_counters_starts_them_again_without_moving_the_schedule},
        {"prewarm_waits_for_every_active_slot", prewarm_waits_for_every_active_slot},
        {"inactive_slot_reactivation_does_not_reuse_old_scene", inactive_slot_reactivation_does_not_reuse_old_scene},
        {"eof_drains_future_frames_before_finishing", eof_drains_future_frames_before_finishing},
        {"rational_clock_and_reference_lifetime", rational_clock_and_reference_lifetime},
        {"invalid_parameters_fail_early", invalid_parameters_fail_early},
        {"preserves_presentation_timestamps_for_rate_conversion", preserves_presentation_timestamps_for_rate_conversion},
        {"source_clock_gap_recovers_bounded_delay", source_clock_gap_recovers_bounded_delay},
        {"the_last_frame_of_a_source_is_retired_when_another_source_replaces_it", the_last_frame_of_a_source_is_retired_when_another_source_replaces_it},
        {"frames_a_tick_skips_are_retired_when_another_source_follows_them", frames_a_tick_skips_are_retired_when_another_source_follows_them},
        {"reset_retires_what_it_drops", reset_retires_what_it_drops},
        {"a_discontinuity_retires_the_queue_only_when_the_source_changed", a_discontinuity_retires_the_queue_only_when_the_source_changed},
        {"a_full_queue_retires_a_frame_only_when_its_successor_is_another_source", a_full_queue_retires_a_frame_only_when_its_successor_is_another_source},
        {"a_playout_without_retirement_drops_frames_as_before", a_playout_without_retirement_drops_frames_as_before},
        {"a_released_input_neither_finishes_the_playout_nor_holds_a_tick", a_released_input_neither_finishes_the_playout_nor_holds_a_tick},
        {"a_source_joining_a_running_output_does_not_delay_the_tick", a_source_joining_a_running_output_does_not_delay_the_tick},
        {"a_cold_reset_input_still_holds_the_tick_for_its_first_frame", a_cold_reset_input_still_holds_the_tick_for_its_first_frame},
        {"a_released_source_without_a_picture_holds_no_layout_switch", a_released_source_without_a_picture_holds_no_layout_switch},
        {"a_source_that_stopped_while_its_slot_was_idle_does_not_hold_a_warm_scene_load", a_source_that_stopped_while_its_slot_was_idle_does_not_hold_a_warm_scene_load},
        {"a_warm_scene_load_keeps_the_picture_of_a_source_that_still_runs", a_warm_scene_load_keeps_the_picture_of_a_source_that_still_runs},
        {"a_silent_input_holds_neither_a_tick_nor_a_layout_switch_until_its_picture_shows", a_silent_input_holds_neither_a_tick_nor_a_layout_switch_until_its_picture_shows},
        {"a_silent_input_never_finishes_the_playout", a_silent_input_never_finishes_the_playout},
        {"only_an_input_without_a_picture_turns_silent_and_a_reset_reads_it_anew", only_an_input_without_a_picture_turns_silent_and_a_reset_reads_it_anew},
        {"a_show_goes_on_with_the_last_picture_when_its_only_camera_ends_and_shows_it_again", a_show_goes_on_with_the_last_picture_when_its_only_camera_ends_and_shows_it_again},
        {"a_render_still_ends_with_its_inputs", a_render_still_ends_with_its_inputs},
        {"a_show_goes_on_when_its_camera_ends_beside_a_released_or_a_silent_source", a_show_goes_on_when_its_camera_ends_beside_a_released_or_a_silent_source},
        {"a_camera_coming_back_ahead_of_the_clock_moves_no_tick", a_camera_coming_back_ahead_of_the_clock_moves_no_tick},
        {"a_cut_to_the_scene_of_a_camera_that_is_away_goes_on_and_shows_it_when_it_is_back", a_cut_to_the_scene_of_a_camera_that_is_away_goes_on_and_shows_it_when_it_is_back},
        {"a_cold_load_of_the_scene_of_a_camera_that_is_away_waits_only_until_it_is_given_up_on", a_cold_load_of_the_scene_of_a_camera_that_is_away_waits_only_until_it_is_given_up_on},
        {"a_source_without_new_frames_repeats_while_its_neighbour_moves_and_catches_up", a_source_without_new_frames_repeats_while_its_neighbour_moves_and_catches_up},
        {"latency_and_backpressure", latency_and_backpressure},
        {"burst_keeps_every_frame", burst_keeps_every_frame},
        {"sixteen_independent_phases", sixteen_independent_phases},
        {"bounded_queue_counts_overflow", bounded_queue_counts_overflow},
        {"missed_deadlines_do_not_catch_up_in_bursts", missed_deadlines_do_not_catch_up_in_bursts},
        {"a_pending_tick_says_what_it_skipped_and_which_input_held_it_back", a_pending_tick_says_what_it_skipped_and_which_input_held_it_back},
        {"idle_and_warm_up_gaps_are_not_missed_deadlines", idle_and_warm_up_gaps_are_not_missed_deadlines},
        {"a_playout_that_cannot_tick_keeps_only_what_a_tick_can_still_show", a_playout_that_cannot_tick_keeps_only_what_a_tick_can_still_show},
        {"discarding_superseded_frames_never_changes_what_is_drawn", discarding_superseded_frames_never_changes_what_is_drawn},
    };
    try {
        for (const auto &test : cases) {
            if (argc > 1 && std::string(argv[1]) != test.first) continue;
            test.second();
            std::cout << "OK: " << test.first << "\n";
            if (argc > 1) return 0;
        }
        return argc > 1 ? 2 : 0;
    } catch (const std::exception &error) {
        std::cerr << error.what() << "\n";
        return 1;
    }
}
