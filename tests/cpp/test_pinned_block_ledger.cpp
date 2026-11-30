// PinnedBlockLedger with made-up blocks and a made-up clock: no GPU.
#include "pinned_block_ledger.hpp"

#include <cassert>
#include <utility>
#include <vector>

using avp::PinnedBlockLedger;
using Chore = PinnedBlockLedger::Chore;
using namespace std::chrono_literals;

namespace {

PinnedBlockLedger::Clock::time_point now{};
std::vector<std::vector<uint8_t>> memory;   // the "driver's" blocks

// What the keeper does: every chore until there is none. Returns the blocks made.
int keep(PinnedBlockLedger &ledger, int *trimmed = nullptr, std::vector<std::string> *over_budget = nullptr) {
    int grown = 0;
    for (;;) {
        Chore chore = ledger.next(now);
        if (over_budget) over_budget->insert(over_budget->end(), chore.over_budget.begin(), chore.over_budget.end());
        if (chore.kind == Chore::None) return grown;
        if (chore.kind == Chore::Grow) {
            memory.emplace_back(chore.bytes);
            ledger.grown(memory.back().data(), chore.bytes, now);
            ++grown;
        } else {
            assert(chore.block && !ledger.holds(chore.block));
            if (trimmed) ++*trimmed;
        }
    }
}

}   // namespace

int main() {
    memory.reserve(1000);
    const size_t kBlock = 1000, kOther = 3000;
    PinnedBlockLedger ledger(0, 30s);
    int decoder = 0, restarted = 0, uploader = 0, other = 0;

    // A decoder opens wanting 3 blocks ahead: the keeper makes them before any frame asks.
    ledger.want(&decoder, kBlock, 3, "clip");
    assert(keep(ledger) == 3 && ledger.bytes() == 3 * kBlock && ledger.spareBytes() == 3 * kBlock);
    uint8_t *taken[5];
    for (int i = 0; i < 3; ++i) assert((taken[i] = ledger.take(&decoder, kBlock)) && ledger.holds(taken[i]));
    // Wanting more: none ready (the frame is copied), then one more made, however many takes failed.
    assert(!ledger.take(&decoder, kBlock) && !ledger.take(&decoder, kBlock) && keep(ledger) == 1);
    assert((taken[3] = ledger.take(&decoder, kBlock)));
    assert(!ledger.take(&decoder, kBlock) && keep(ledger) == 1 && (taken[4] = ledger.take(&decoder, kBlock)));

    // Closed: its blocks come back spare; a restarted decoder of that layout takes them, none made.
    ledger.forget(&decoder);
    for (uint8_t *block: taken) ledger.give(&decoder, block, now);
    assert(ledger.spareBytes() == 5 * kBlock);
    ledger.want(&restarted, kBlock, 3, "clip");
    int trimmed = 0;
    assert(keep(ledger, &trimmed) == 0 && trimmed == 0);
    for (int i = 0; i < 5; ++i) assert((taken[i] = ledger.take(&restarted, kBlock)));
    assert(ledger.bytes() == 5 * kBlock && ledger.spareBytes() == 0);

    // Given back beyond what anyone wants: kept for the linger, then freed one chore at a time.
    ledger.forget(&restarted);
    for (uint8_t *block: taken) ledger.give(&restarted, block, now);
    assert(ledger.next(now).kind == Chore::None && ledger.next(now).wake == now + 30s);
    now += 30s;
    assert(ledger.next(now).kind == Chore::Trim && ledger.bytes() == 4 * kBlock);
    assert(keep(ledger, &trimmed) == 0 && trimmed == 4 && ledger.bytes() == 0);

    // Reopened while the old pool's frames are out: blocks of its own; the old ones, back at last,
    // are freed after the linger.
    int old = 0, reopened = 0;
    ledger.want(&old, kBlock, 2, "clip");
    assert(keep(ledger) == 2);
    uint8_t *out[2] = {ledger.take(&old, kBlock), ledger.take(&old, kBlock)};
    ledger.forget(&old);
    ledger.want(&reopened, kBlock, 2, "clip");
    assert(keep(ledger) == 2 && ledger.bytes() == 4 * kBlock);
    uint8_t *in[2] = {ledger.take(&reopened, kBlock), ledger.take(&reopened, kBlock)};
    assert(in[0] && in[1]);
    for (uint8_t *block: out) ledger.give(&old, block, now);
    trimmed = 0;
    assert(keep(ledger, &trimmed) == 0 && trimmed == 0 && ledger.spareBytes() == 2 * kBlock);
    now += 30s;
    assert(keep(ledger, &trimmed) == 0 && trimmed == 2 && ledger.bytes() == 2 * kBlock);
    ledger.forget(&reopened);
    for (uint8_t *block: in) ledger.give(&reopened, block, now);
    now += 30s;
    assert(keep(ledger) == 0 && ledger.bytes() == 0);

    // A budget: nothing made past it, unwanted spare blocks freed at once for room, a short owner named once.
    ledger.setBudget(4 * kBlock);
    ledger.want(&uploader, kBlock, 2, "uploader");
    assert(keep(ledger) == 2);
    ledger.forget(&uploader);   // both spare, unwanted, within the linger
    std::vector<std::string> named;
    trimmed = 0;
    ledger.want(&other, kOther, 2, "big clip");
    assert(keep(ledger, &trimmed, &named) == 1 && trimmed == 2);   // 2 spare freed, one 3000 fits 4000
    assert(named.empty() && ledger.bytes() == kOther);
    uint8_t *first = ledger.take(&other, kOther);
    assert(first && !ledger.take(&other, kOther));
    assert(keep(ledger, nullptr, &named) == 0 && named == std::vector<std::string>{"big clip"});
    named.clear();
    assert(keep(ledger, nullptr, &named) == 0 && named.empty());   // named once only
    // Given what it wants (a bigger budget), then short again: named again, once.
    ledger.setBudget(2 * kOther);
    assert(keep(ledger, nullptr, &named) == 1 && named.empty());
    assert(ledger.take(&other, kOther) && !ledger.take(&other, kOther));   // now it wants a third
    assert(keep(ledger, nullptr, &named) == 0 && named == std::vector<std::string>{"big clip"});
    // Nobody is named while a block of the size lies spare; once taken, the owner still short is.
    int second = 0;
    ledger.give(&other, first, now);
    ledger.want(&second, kOther, 2, "second clip");
    named.clear();
    assert(keep(ledger, nullptr, &named) == 0 && named.empty());
    assert(ledger.take(&second, kOther));
    assert(keep(ledger, nullptr, &named) == 0 && named == std::vector<std::string>{"second clip"});

    // The driver refused a block: not asked again before the retry.
    ledger.setBudget(0);
    ledger.refused(now + 1s);
    Chore chore = ledger.next(now);
    assert(chore.kind == Chore::None && chore.wake == now + 1s);
    now += 1s;
    assert(ledger.next(now).kind == Chore::Grow);

    // Asked budgets: the first replaces the default, later ones only raise it, 0 (no limit) above all.
    PinnedBlockLedger asked(10000, 30s);
    for (auto [ask, budget] : {std::pair<size_t, size_t>{2000, 2000}, {1000, 2000}, {3000, 3000}, {0, 0}, {5000, 0}}) {
        asked.askBudget(ask);
        assert(asked.budget() == budget);
    }
    return 0;
}
