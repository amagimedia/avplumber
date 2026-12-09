#include "mixer/primitives/MonotonicClock.hpp"
#include <cassert>
#include <climits>
#include <cstdint>
#include <ctime>

using avp::mixer::monotonicNs;
using avp::mixer::waitMilliseconds;
using namespace std::chrono_literals;

static int64_t clockMonotonicNs() {
    struct timespec ts;
    clock_gettime(CLOCK_MONOTONIC, &ts);
    return int64_t(ts.tv_sec) * 1000000000 + ts.tv_nsec;
}

static int64_t nanoseconds(std::chrono::nanoseconds d) {
    return d.count();
}

int main() {
    // The scale is CLOCK_MONOTONIC itself (the wallclock's and the show clock's), whatever
    // steady_clock is on this platform.
    const int64_t before = clockMonotonicNs();
    const int64_t now = monotonicNs();
    const int64_t after = clockMonotonicNs();
    assert(before <= now && now <= after);
    assert(monotonicNs() >= now);

    // A steady_clock instant lands on that scale at its offset from steady_clock::now(). The
    // two clock reads inside are not simultaneous, so allow scheduling noise.
    const int64_t tolerance = nanoseconds(20ms);
    auto near = [&](int64_t a, int64_t b) { return a - b < tolerance && b - a < tolerance; };
    const auto steady = std::chrono::steady_clock::now();
    assert(near(monotonicNs(steady), monotonicNs()));
    assert(near(monotonicNs(steady + 100ms), monotonicNs() + nanoseconds(100ms)));
    assert(near(monotonicNs(steady - 250ms), monotonicNs() - nanoseconds(250ms)));
    // The offset itself is exact: two instants keep their distance.
    assert(monotonicNs(steady + 1s) - monotonicNs(steady) > nanoseconds(1s) - tolerance
           && monotonicNs(steady + 1s) - monotonicNs(steady) < nanoseconds(1s) + tolerance);

    // waitMilliseconds: poll every 10 ms without a deadline, 1 ms when it has passed, else the
    // time left rounded up to a whole millisecond, capped at INT_MAX.
    assert(waitMilliseconds(std::nullopt, 123) == 10);
    assert(waitMilliseconds(100, 100) == 1);
    assert(waitMilliseconds(99, 100) == 1);
    assert(waitMilliseconds(6'000'000, 1'000'000) == 5);
    assert(waitMilliseconds(5'000'001, 1'000'000) == 5);
    assert(waitMilliseconds(1'000'001, 0) == 2);
    assert(waitMilliseconds(1, 0) == 1);
    assert(waitMilliseconds(INT64_MAX, 0) == INT_MAX);
    return 0;
}
