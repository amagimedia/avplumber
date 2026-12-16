// A failed datagram leaves AVIO in an error state. Exercise the real
// avio_write/flush path with a sender that fills exactly once.
#include <cassert>
#include "nodes/udp_output.hpp"
extern "C" {
#include <libavutil/mem.h>
}

int main() {
    int writes = 0;
    auto writePacket = [](void *p, const uint8_t *, int n) {
        return ++*static_cast<int *>(p) == 1 ? AVERROR(ENOMEM) : n;
    };
    auto *io = avio_alloc_context(static_cast<unsigned char *>(av_malloc(1316)), 1316, 1,
                                  &writes, nullptr, writePacket, nullptr);
    assert(io);
    const unsigned char datagram[188] = {};
    auto send = [&] {
        avio_write(io, datagram, sizeof(datagram));
        avio_flush(io);
    };
    send();
    assert(writes == 1 && io->error == AVERROR(ENOMEM));
    send();
    assert(writes == 1);  // the callback never saw the retry
    avp::resumeUdpAfterOverflow(io);
    send();
    assert(writes == 2 && !io->error);
    io->error = AVERROR(EPIPE);
    avp::resumeUdpAfterOverflow(io);
    assert(io->error == AVERROR(EPIPE));
    avp::resumeUdpAfterOverflow(nullptr);
    av_freep(&io->buffer);
    avio_context_free(&io);
}
