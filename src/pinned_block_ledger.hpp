#pragma once
// What becomes of one device's page-locked blocks, as bookkeeping alone: no driver call, no
// thread, no lock and no clock of its own, so it is tested without a GPU. avp::PinnedFrameMemory
// runs it: every driver call it asks for is made on that object's keeper thread, one at a time.
//
// Why: cuMemHostAlloc and cuMemFreeHost hold the CUDA context's lock for milliseconds (16 MiB:
// 7.8-9.1 ms to allocate, 2.3 ms to free, 37.7 ms to free behind a running kernel; RTX 5080,
// driver 620.70), and every kernel launch of the process waits for it, the compositor's too.
// A block given back is therefore kept, under its size, for the next owner of that size (a
// decoder reopened by a restart takes its blocks back with no driver call); the keeper grows the
// blocks owners want ahead of their frames, and gives spare ones back to the driver only after
// they have lain unwanted for a while, one at a time.
#include <algorithm>
#include <chrono>
#include <cstddef>
#include <cstdint>
#include <deque>
#include <string>
#include <unordered_map>
#include <vector>

namespace avp {

class PinnedBlockLedger {
public:
    using Clock = std::chrono::steady_clock;
    /// What the keeper is to do next: make a block of `bytes`, give `block` back to the driver
    /// (already out of the ledger), or nothing before `wake` (or before an owner asks).
    struct Chore {
        enum Kind { None, Grow, Trim } kind = None;
        size_t bytes = 0;
        uint8_t *block = nullptr;
        Clock::time_point wake = Clock::time_point::max();
        std::vector<std::string> over_budget;   // owners left without blocks by the budget, each once an episode
    };

private:
    struct Owner {
        size_t bytes = 0;     // of each of its blocks
        int count = 0;        // asked for ahead
        int held = 0;         // taken and not given back
        int peak = 0;         // the most it wanted at once: held + 1 when none was ready
        bool logged = false;  // named over the budget since its size last had the blocks wanted
        std::string name;
        int wanted() const { return std::max(count, peak); }
    };
    struct Spare {
        uint8_t *block;
        Clock::time_point since;
    };
    std::unordered_map<const void *, Owner> owners_;
    std::unordered_map<const uint8_t *, size_t> blocks_;           // every block, held or spare, and its size
    std::unordered_map<size_t, std::deque<Spare>> spare_;          // by size, oldest first
    std::unordered_map<size_t, int> owned_;                         // blocks of each size, held or spare
    // Blocks still held by owners forgotten since, by owner and by size: no owner can take them
    // until they come back. A decoder's pool returns none before its last frame is released
    // (FFmpeg frees an uninitialised AVBufferPool's buffers all at once then), so a restarted
    // decoder of the same layout gets blocks of its own meanwhile, not the ones still out.
    std::unordered_map<const void *, int> gone_;
    std::unordered_map<size_t, int> stray_;
    size_t bytes_ = 0, budget_;
    bool budget_asked_ = false;   // an owner asked for a budget: the default no longer stands
    Clock::duration linger_;
    Clock::time_point grow_after_{};   // the driver refused a block: not asked again before

    int target(size_t bytes) const {
        int sum = 0;
        for (const auto &[key, owner]: owners_)
            if (owner.bytes == bytes) sum += owner.wanted();
        return sum;
    }
    static int count(const std::unordered_map<size_t, int> &counts, size_t bytes) {
        const auto it = counts.find(bytes);
        return it == counts.end() ? 0 : it->second;
    }
    int surplus(size_t bytes) const { return count(owned_, bytes) - count(stray_, bytes) - target(bytes); }
    uint8_t *popSpare(size_t bytes) {
        auto it = spare_.find(bytes);
        if (it == spare_.end() || it->second.empty()) return nullptr;
        uint8_t *block = it->second.front().block;
        it->second.pop_front();
        return block;
    }
    // Out of the ledger: the keeper frees it.
    Chore trim(size_t bytes) {
        Chore chore;
        chore.kind = Chore::Trim;
        chore.bytes = bytes;
        chore.block = popSpare(bytes);
        blocks_.erase(chore.block);
        --owned_[bytes];
        bytes_ -= bytes;
        return chore;
    }

public:
    PinnedBlockLedger(size_t budget, Clock::duration linger): budget_(budget), linger_(linger) {}

    void setBudget(size_t bytes) { budget_ = bytes; }
    /// The budget an owner asks for: the device has one, whoever opens first. The first asked
    /// replaces the default; later ones only raise it, 0 (no limit) above all.
    void askBudget(size_t bytes) {
        if (!budget_asked_ || !bytes || (budget_ && bytes > budget_)) budget_ = bytes;
        budget_asked_ = true;
    }
    size_t budget() const { return budget_; }
    /// Page-locked bytes now, held or spare.
    size_t bytes() const { return bytes_; }
    size_t spareBytes() const {
        size_t sum = 0;
        for (const auto &[bytes, list]: spare_) sum += bytes * list.size();
        return sum;
    }
    bool holds(const uint8_t *block) const { return blocks_.count(block); }

    /// `owner` (a decoder's pool of one layout, an uploader) will want `count` blocks of `bytes`,
    /// in place of what it wanted before. `name` is what the log calls it.
    void want(const void *owner, size_t bytes, int count, std::string name) {
        Owner &o = owners_[owner];
        if (o.bytes != bytes) o.peak = 0;
        o.bytes = bytes;
        o.count = count;
        o.name = std::move(name);
    }
    /// `owner` wants nothing more; blocks it still holds come back through give().
    void forget(const void *owner) {
        const auto it = owners_.find(owner);
        if (it == owners_.end()) return;
        if (it->second.held > 0) {
            gone_[owner] += it->second.held;
            stray_[it->second.bytes] += it->second.held;
        }
        owners_.erase(it);
    }

    /// A spare block of `bytes` for `owner`, null when none is ready: the keeper then makes one
    /// more for it (want() first).
    uint8_t *take(const void *owner, size_t bytes) {
        auto it = owners_.find(owner);
        uint8_t *block = popSpare(bytes);
        if (it == owners_.end()) return block;
        if (block)
            ++it->second.held;
        else
            it->second.peak = std::max(it->second.peak, it->second.held + 1);
        return block;
    }
    /// A block back from `owner` (or from one forgotten since), spare from `now` on.
    void give(const void *owner, uint8_t *block, Clock::time_point now) {
        const auto size = blocks_.find(block);
        if (size == blocks_.end()) return;
        if (auto it = owners_.find(owner); it != owners_.end()) {
            if (it->second.held > 0) --it->second.held;
        } else if (auto gone = gone_.find(owner); gone != gone_.end()) {
            --stray_[size->second];
            if (--gone->second == 0) gone_.erase(gone);
        }
        spare_[size->second].push_back({block, now});
    }

    /// The keeper's next chore at `now`.
    Chore next(Clock::time_point now) {
        Chore idle;
        // Owners first: a size with fewer blocks than its owners want grows by one.
        for (auto &[key, owner]: owners_) {
            if (surplus(owner.bytes) >= 0) {
                owner.logged = false;
                continue;
            }
            if (now < grow_after_) {
                idle.wake = grow_after_;
                break;
            }
            if (!budget_ || bytes_ + owner.bytes <= budget_) {
                Chore grow;
                grow.kind = Chore::Grow;
                grow.bytes = owner.bytes;
                return grow;
            }
            // Over the budget: a spare block nobody wants makes room, at once.
            for (const auto &[bytes, list]: spare_)
                if (!list.empty() && surplus(bytes) > 0) return trim(bytes);
            // Named once an episode, and not while a spare block of its size is there to take.
            const auto spare = spare_.find(owner.bytes);
            if (spare != spare_.end() && !spare->second.empty()) continue;
            for (auto &[other_key, other]: owners_)
                if (other.bytes == owner.bytes && other.held < other.wanted() && !other.logged) {
                    other.logged = true;
                    idle.over_budget.push_back(other.name);
                }
        }
        // Spare blocks nobody wants, once they have lain long enough, the longest lain first.
        const std::deque<Spare> *oldest = nullptr;
        size_t oldest_bytes = 0;
        for (const auto &[bytes, list]: spare_)
            if (!list.empty() && surplus(bytes) > 0 && (!oldest || list.front().since < oldest->front().since)) {
                oldest = &list;
                oldest_bytes = bytes;
            }
        if (oldest) {
            if (now - oldest->front().since >= linger_) {
                Chore chore = trim(oldest_bytes);
                chore.over_budget = std::move(idle.over_budget);
                return chore;
            }
            idle.wake = std::min(idle.wake, oldest->front().since + linger_);
        }
        return idle;
    }
    /// The keeper made `block` of `bytes`: spare, for whoever wants one.
    void grown(uint8_t *block, size_t bytes, Clock::time_point now) {
        blocks_[block] = bytes;
        ++owned_[bytes];
        bytes_ += bytes;
        spare_[bytes].push_back({block, now});
    }
    /// The driver refused a block: no more are asked for before `retry`.
    void refused(Clock::time_point retry) { grow_after_ = retry; }

    /// Every spare block, out of the ledger: what is freed when the device goes.
    std::vector<uint8_t *> drain() {
        std::vector<uint8_t *> all;
        for (auto &[bytes, list]: spare_)
            for (const Spare &spare: list) {
                all.push_back(spare.block);
                blocks_.erase(spare.block);
                --owned_[bytes];
                bytes_ -= bytes;
            }
        spare_.clear();
        return all;
    }
};

}   // namespace avp
