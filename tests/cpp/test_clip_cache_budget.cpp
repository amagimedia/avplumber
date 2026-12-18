// ClipCache's budget, without a GPU (raw frames, counted by the bytes their caller names): a fixed
// budget evicts (fallback raw) or refuses (fallback none) and status reports it as budget "fixed" with
// budget_bytes; no fixed budget (clip_cache budget_mb 0) never refuses and status reports budget
// "library" with budget_bytes null, never a number such as 2^64-1 that a meter would divide by.
#include "nodes/clip_cache/ClipCache.hpp"

#include <cassert>
#include <cstdio>
#include <string>

using avp::clipcache::ClipCache;
using avp::clipcache::Fallback;

namespace {

constexpr size_t kMiB = size_t(1) << 20;

/// Loads *key* as *frames* raw frames of *frame_bytes* each; false when the cache refused one.
bool load(ClipCache& cache, const std::string& key, int frames, size_t frame_bytes) {
    cache.begin(key);
    const av::VideoFrame frame;
    for (int i = 0; i < frames; ++i)
        if (!cache.append(key, frame, frame_bytes, nullptr)) return false;
    cache.finish(key);
    return true;
}

void defaultBudgetIsFixed() {
    ClipCache cache;
    const Parameters status = cache.status();
    assert(status["budget"] == "fixed");
    assert(status["budget_bytes"].get<size_t>() == size_t(1024) * kMiB);
    assert(status["headroom_bytes"].get<size_t>() == 0);
}

void fixedBudgetEvictsUnderRaw() {
    ClipCache cache;
    cache.setBudget(100 * kMiB);
    cache.setHeadroom(512 * kMiB);
    assert(load(cache, "a", 6, 10 * kMiB));
    assert(load(cache, "b", 6, 10 * kMiB));   // 120 MiB: "a" goes to make room
    assert(!cache.cached("a") && cache.cached("b"));
    const Parameters status = cache.status();
    assert(status["budget"] == "fixed");
    assert(status["budget_bytes"].get<size_t>() == 100 * kMiB);
    assert(status["headroom_bytes"].get<size_t>() == 512 * kMiB);
    assert(status["bytes"].get<size_t>() == 60 * kMiB);
}

void fixedBudgetRefusesUnderNone() {
    ClipCache cache;
    cache.setFallback(Fallback::None);
    cache.setBudget(100 * kMiB);
    assert(load(cache, "a", 6, 10 * kMiB));
    assert(!load(cache, "b", 6, 10 * kMiB));   // never evicts "a"; "b" is dropped at its fifth frame
    assert(cache.cached("a") && !cache.cached("b"));
    assert(cache.status()["bytes"].get<size_t>() == 60 * kMiB);
}

void noFixedBudgetIsReportedAsLibrary() {
    ClipCache cache;
    cache.setFallback(Fallback::None);
    cache.setBudget(std::nullopt);
    cache.setHeadroom(1024 * kMiB);
    // Far more than the 1 GiB default: nothing is evicted or refused by the cache itself.
    assert(load(cache, "a", 100, 16 * kMiB));
    assert(load(cache, "b", 100, 16 * kMiB));
    assert(cache.cached("a") && cache.cached("b"));
    const Parameters status = cache.status();
    assert(status["budget"] == "library");
    assert(status.contains("budget_bytes") && status["budget_bytes"].is_null());
    assert(status["headroom_bytes"].get<size_t>() == 1024 * kMiB);
    assert(status["bytes"].get<size_t>() == 3200 * kMiB);
    assert(!status.contains("available_bytes"));
    // Every other field is still there.
    for (const char* field : {"clips", "failed_clips", "bytes", "payload_bytes", "raw_bytes", "raw_frames",
                              "requested_format", "fallback", "cache_format", "decode_errors", "rejections"})
        assert(status.contains(field));
    // A fixed budget set again is reported as one.
    cache.setBudget(4096 * kMiB);
    assert(cache.status()["budget"] == "fixed" && cache.status()["budget_bytes"].get<size_t>() == 4096 * kMiB);
}

}  // namespace

int main() {
    defaultBudgetIsFixed();
    fixedBudgetEvictsUnderRaw();
    fixedBudgetRefusesUnderNone();
    noFixedBudgetIsReportedAsLibrary();
    std::puts("clip cache budget: ok");
}
