#pragma once

#include "cuda_rect_draw.hpp"

namespace avp::mixer {

inline bool clearKeyerBlackFrame(CUcontext context, CUdeviceptr target, size_t pitch) {
    // The FTB tile is private until this function returns. A context-wide fence would
    // invalidate TensorRT captures in other node groups sharing the CUDA context.
    if (AVP_CHECK_CU(cuCtxPushCurrent(context))) return false;
    CUstream stream = nullptr;
    constexpr unsigned int nonblocking = 1; // CU_STREAM_NON_BLOCKING
    bool ok = !AVP_CHECK_CU(cuStreamCreate(&stream, nonblocking));
    if (ok) {
        // BGRA bytes 0, 0, 0, 255: opaque black.
        ok = !AVP_CHECK_CU(cuMemsetD2D32Async(target, pitch, 0xFF000000u, 16, 16, stream));
        if (ok) ok = !AVP_CHECK_CU(cuStreamSynchronize(stream));
        if (AVP_CHECK_CU(cuStreamDestroy(stream))) ok = false;
    }
    CUcontext popped = nullptr;
    if (AVP_CHECK_CU(cuCtxPopCurrent(&popped))) ok = false;
    return ok;
}

} // namespace avp::mixer
