#pragma once

#include <algorithm>
#include <chrono>
#include <ctime>
#include <limits>
#include <optional>
#include <cstdint>

namespace avp::mixer {

/// The process's monotonic clock in ns: CLOCK_MONOTONIC, the scale the wallclock and the show
/// clock (ClockOrigin.hpp) use. Darwin's steady_clock is CLOCK_MONOTONIC_RAW there; it drifts
/// from the NTP-disciplined clock, and media timestamps stamped on the wallclock would fall
/// outside every block deadline of a source-paced mixer by that drift.
inline int64_t monotonicNs() {
    struct timespec ts;
    clock_gettime(CLOCK_MONOTONIC, &ts);
    return int64_t(ts.tv_sec) * 1000000000 + int64_t(ts.tv_nsec);
}

/// A steady_clock instant on the monotonic ns scale monotonicNs() reads.
inline int64_t monotonicNs(std::chrono::steady_clock::time_point at) {
    const int64_t steady_now = std::chrono::duration_cast<std::chrono::nanoseconds>(
        std::chrono::steady_clock::now().time_since_epoch()).count();
    return monotonicNs() + (std::chrono::duration_cast<std::chrono::nanoseconds>(
        at.time_since_epoch()).count() - steady_now);
}

inline int waitMilliseconds(std::optional<int64_t> deadline, int64_t now) {
    if (!deadline) return 10;
    if (*deadline <= now) return 1;
    const int64_t remaining = *deadline - now;
    return static_cast<int>(std::min<int64_t>(
        remaining / 1000000 + (remaining % 1000000 != 0), std::numeric_limits<int>::max()));
}

} // namespace avp::mixer
