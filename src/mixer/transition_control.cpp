#include "transition_control.hpp"
#include "backends/cuda/transition_control.hpp"

namespace avp::mixer {

TransitionControl transitionControl(const std::string& backend) {
    // The commands carry their target, but the metal transition node reads only command/argument
    // and ignores it, so the CUDA fade/dip schedule is reusable as is.
    if (backend == "cuda" || backend == "metal") return cuda::fadeCommand;
    throw Error("mixer: unsupported backend: " + backend);
}

} // namespace avp::mixer
