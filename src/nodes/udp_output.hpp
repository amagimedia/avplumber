#pragma once

extern "C" {
#include <libavformat/avio.h>
#include <libavutil/error.h>
}

namespace avp {
// Called only for a paced UDP write which failed with ENOMEM.
// AVIO caches the error and skips subsequent writes, even after the
// sender drains. Drop the failed datagram and allow the next write.
inline void resumeUdpAfterOverflow(AVIOContext *io) {
    if (io && io->error == AVERROR(ENOMEM)) io->error = 0;
}
} // namespace avp
