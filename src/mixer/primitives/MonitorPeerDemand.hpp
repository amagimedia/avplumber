#pragma once
#include "../../Event.hpp"
#include "../../instance_shared.hpp"
#include <atomic>
#include <cstdint>

namespace avp::mixer {

// A local monitor socket has one peer and one dedicated producer. A new
// connection must never display an atlas left in a queue by the old peer.
class MonitorPeerDemand : public InstanceShared<MonitorPeerDemand> {
    std::atomic<int64_t> next_{1};
    std::atomic<int64_t> current_{0};
public:
    static constexpr const char *frame_key = "avp.monitor.peer_session";
    Event changed;

    int64_t connect() {
        const auto session = next_.fetch_add(1, std::memory_order_relaxed);
        current_.store(session, std::memory_order_release);
        changed.signal();
        return session;
    }
    void disconnect(int64_t session) {
        if (session && current_.compare_exchange_strong(session, 0, std::memory_order_acq_rel))
            changed.signal();
    }
    int64_t current() const { return current_.load(std::memory_order_acquire); }
};

}
