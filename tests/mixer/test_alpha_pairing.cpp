// Key and fill pairing (src/mixer/primitives/alpha_pairing.hpp): which fill frame leaves with
// which key frame, by timestamp for files and by "the newest key so far" for live feeds.
//
//   g++ -std=c++17 -Isrc tests/mixer/test_alpha_pairing.cpp -o /tmp/test_alpha_pairing   (tests/mixer/test_items.py runs it)
#include "mixer/primitives/alpha_pairing.hpp"
#include <cassert>
#include <vector>

using namespace avp::mixer;

// Frames are their own numbers here; a tick is 40 units (25 fps in milliseconds), half of it the tolerance.
constexpr int64_t kTick = 40;
using Pairing = AlphaPairing<int>;
using Pairs = std::vector<std::pair<int, int>>;

static Pairs drain(Pairing &pairing) {
    Pairs out;
    int fill, key;
    while (pairing.pop(fill, key)) out.emplace_back(fill, key);
    return out;
}
static Pairs same(int first, int last) {
    Pairs out;
    for (int i = first; i <= last; ++i) out.emplace_back(i, i);
    return out;
}

static void pts_pairs_equal_timestamps_in_any_arrival_order() {
    Pairing p(AlphaPairingMode::Pts, kTick / 2, 2);
    for (int i = 0; i < 4; ++i) {
        p.push(false, i * kTick, i);
        p.push(true, i * kTick, i);
    }
    assert(drain(p) == same(0, 3));
    // The key's frames come first, then two fills at once, then the fill runs ahead.
    p.push(true, 4 * kTick, 4);
    p.push(true, 5 * kTick, 5);
    assert(drain(p).empty());
    p.push(false, 4 * kTick, 4);
    p.push(false, 5 * kTick, 5);
    p.push(false, 6 * kTick, 6);
    assert(drain(p) == same(4, 5));
    p.push(true, 6 * kTick, 6);
    assert(drain(p) == same(6, 6));
    assert(p.stats().paired == 7 && !p.stats().dropped_fill && !p.stats().dropped_key && p.stats().skew_max == 0);
}

static void pts_tolerates_rounding_but_never_a_neighbour() {
    Pairing p(AlphaPairingMode::Pts, kTick / 2, 2);
    for (int i = 0; i < 3; ++i) {
        p.push(false, i * kTick + 3, i);   // stamped 3 units apart: still the same instant
        p.push(true, i * kTick, i);
    }
    assert(drain(p) == same(0, 2) && p.stats().skew_max == 3);
    // A key one whole frame late is not that fill's key: the fill frame goes unpaired.
    p.push(false, 3 * kTick, 3);
    p.push(true, 4 * kTick, 4);
    p.push(false, 4 * kTick, 4);
    assert(drain(p) == same(4, 4));
    assert(p.stats().dropped_fill == 1 && p.stats().dropped_key == 0);
}

static void pts_holds_a_side_for_max_skew_frames_only() {
    Pairing p(AlphaPairingMode::Pts, kTick / 2, 2);
    // The key is two frames behind: both fill frames wait and are paired when it comes.
    p.push(false, 0, 0);
    p.push(false, kTick, 1);
    assert(drain(p).empty());
    p.push(true, 0, 0);
    p.push(true, kTick, 1);
    assert(drain(p) == same(0, 1) && p.stats().dropped_fill == 0);
    // The key is missing for three frames: the fill does not pile up behind it.
    for (int i = 2; i < 5; ++i) {
        p.push(false, i * kTick, i);
        assert(drain(p).empty());
    }
    assert(p.waitingFill() == 2 && p.stats().dropped_fill == 1);
    // It comes back at frame 5: the frames it missed go, the pair resumes exactly.
    for (int i = 5; i < 8; ++i) {
        p.push(true, i * kTick, i);
        p.push(false, i * kTick, i);
    }
    assert(drain(p) == same(5, 7));
    assert(p.stats().dropped_fill == 3 && p.stats().dropped_key == 0 && p.stats().waiting_key > 0);
}

static void pts_survives_loop_wraps_and_seeks() {
    Pairing p(AlphaPairingMode::Pts, kTick / 2, 2);
    // Continuous loop: timestamps keep rising across the wrap, the pictures repeat.
    for (int i = 0; i < 10; ++i) {
        p.push(false, i * kTick, i % 5);
        p.push(true, i * kTick, i % 5);
    }
    for (const auto &pair : drain(p)) assert(pair.first == pair.second);
    assert(p.stats().paired == 10 && p.stats().resets == 0);
    // A seek back: both sides restart their timestamps; what waited from before is not paired
    // with the new timeline.
    p.push(false, 10 * kTick, 100);          // an old fill frame still waiting for its key
    p.push(true, 2 * kTick, 2);              // the key has sought
    p.push(true, 3 * kTick, 3);
    assert(drain(p).empty());
    p.push(false, 3 * kTick, 3);             // then the fill, one frame later: key 2 has no partner
    p.push(true, 4 * kTick, 4);
    p.push(false, 4 * kTick, 4);
    assert(drain(p) == same(3, 4));
    assert(p.stats().resets == 1 && p.stats().paired == 12 && p.stats().dropped_key == 1);
}

static void latest_takes_the_newest_key_not_after_the_fill() {
    Pairing p(AlphaPairingMode::Latest, kTick / 2, 2);
    // Jitter: the key's clock is 7 units off, and its frames come in bursts.
    p.push(true, 7, 0);
    p.push(false, 0, 0);
    assert(drain(p) == same(0, 0));
    p.push(false, kTick, 1);                 // no newer key yet: the held one again
    assert(drain(p) == (Pairs{{1, 0}}));
    p.push(true, kTick + 7, 1);
    p.push(true, 2 * kTick + 7, 2);
    p.push(true, 3 * kTick + 7, 3);
    p.push(false, 2 * kTick, 2);
    assert(drain(p) == (Pairs{{2, 2}}));     // key 1 was superseded unseen
    p.push(false, 3 * kTick, 3);
    assert(drain(p) == same(3, 3));
    assert(p.stats().dropped_key == 1 && p.stats().dropped_fill == 0);
    // A fill with no key at all waits a few frames, then goes.
    Pairing q(AlphaPairingMode::Latest, kTick / 2, 2);
    for (int i = 0; i < 4; ++i) q.push(false, i * kTick, i);
    assert(drain(q).empty() && q.stats().dropped_fill == 2);
    q.push(true, 3 * kTick, 3);
    assert(drain(q) == (Pairs{{3, 3}}) && q.stats().dropped_fill == 3);
    // Keys without fill do not pile up.
    for (int i = 4; i < 20; ++i) q.push(true, i * kTick, i);
    assert(drain(q).empty() && q.waitingKey() <= 3);
}

static void finish_lets_go_of_what_waits() {
    Pairing p(AlphaPairingMode::Pts, kTick / 2, 2);
    p.push(false, 0, 0);
    p.push(false, kTick, 1);
    p.finish();
    assert(drain(p).empty() && p.stats().dropped_fill == 2 && p.waitingFill() == 0);
}

int main() {
    pts_pairs_equal_timestamps_in_any_arrival_order();
    pts_tolerates_rounding_but_never_a_neighbour();
    pts_holds_a_side_for_max_skew_frames_only();
    pts_survives_loop_wraps_and_seeks();
    latest_takes_the_newest_key_not_after_the_fill();
    finish_lets_go_of_what_waits();
    return 0;
}
