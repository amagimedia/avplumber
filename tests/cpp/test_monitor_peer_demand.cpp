#include "mixer/primitives/MonitorPeerDemand.hpp"
#include <cassert>
#include <future>
#include <thread>

void print_stack_trace() {}

int main() {
    avp::mixer::MonitorPeerDemand demand;
    assert(demand.current() == 0);

    // No upstream frame is available to wake the parked compositor.
    std::promise<int64_t> observed;
    auto first = observed.get_future();
    std::thread compositor([&] {
        assert(demand.changed.wait(2000) > 0);
        observed.set_value(demand.current());
    });
    const auto first_session = demand.connect();
    assert(first_session != 0 && first.get() == first_session);
    compositor.join();

    const auto replacement = demand.connect();
    assert(replacement != first_session && demand.changed.wait(0) > 0);
    demand.disconnect(first_session);
    assert(demand.current() == replacement && demand.changed.wait(0) == 0);
    demand.disconnect(replacement);
    assert(demand.current() == 0 && demand.changed.wait(0) > 0);
    demand.disconnect(replacement);
    assert(demand.changed.wait(0) == 0);
}
