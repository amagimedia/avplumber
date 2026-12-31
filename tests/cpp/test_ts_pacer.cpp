#include "TsPacer.hpp"
#include <cassert>
#include <cstdio>
#include <vector>

using avp::TsPacer;

static const int64_t kMuxrate = 10400000;

static std::vector<uint8_t> nullPacket() {
    std::vector<uint8_t> p(TsPacer::kPacket, 0xff);
    p[0] = 0x47; p[1] = 0x1f; p[2] = 0xff; p[3] = 0x10;
    return p;
}

// A payload packet on `pid`; with `pcr` >= 0 it carries that PCR in an adaptation field.
static std::vector<uint8_t> mediaPacket(int pid, int64_t pcr = -1) {
    std::vector<uint8_t> p(TsPacer::kPacket, 0xaa);
    p[0] = 0x47; p[1] = uint8_t(pid >> 8); p[2] = uint8_t(pid);
    p[3] = 0x10;
    if (pcr >= 0) {
        p[3] = 0x30; p[4] = 7; p[5] = 0x10;
        TsPacer::writePcr(p.data(), pcr);
    }
    return p;
}

// The PCR the muxer stamps on packet number `index` of a CBR stream starting at `first`.
static int64_t muxPcr(int64_t first, uint64_t index) {
    return (first + int64_t((unsigned __int128)index * 1504 * TsPacer::kPcrHz / kMuxrate)) % TsPacer::kPcrWrap;
}

static void push(TsPacer &pacer, const std::vector<uint8_t> &p) { pacer.push(p.data(), p.size()); }

int main() {
    // PCR fields survive a write and a read, extension and reserved bits included.
    {
        auto p = mediaPacket(256, 0);
        for (int64_t pcr : {int64_t(0), int64_t(299), int64_t(300), TsPacer::kPcrWrap - 1, int64_t(123456789012)}) {
            TsPacer::writePcr(p.data(), pcr);
            assert(TsPacer::hasPcr(p.data()));
            assert(TsPacer::readPcr(p.data()) == pcr);
            assert((p[10] & 0x7e) == 0x7e);
        }
    }

    // Limits: 40 ms of margin, about a second at most.
    {
        const auto limits = TsPacer::limitsFor(kMuxrate, 0.04);
        assert(limits.margin == 277);
        assert(limits.hard == 6915);
    }

    // An empty queue still yields a full datagram of nulls; they are not counted as underrun before
    // the first packet came.
    {
        TsPacer pacer(kMuxrate);
        uint8_t out[TsPacer::kDatagram];
        pacer.pop(out);
        for (int i = 0; i < 7; ++i) assert(TsPacer::isNull(out + i * TsPacer::kPacket));
        assert(pacer.stats().underrun_packets == 0);
        assert(pacer.stats().out_packets == 7);
    }

    // Any chunking in, whole packets out in order; garbage before a sync byte is skipped and counted.
    {
        TsPacer pacer(kMuxrate);
        std::vector<uint8_t> stream = {0x00, 0x01};
        for (int i = 0; i < 7; ++i) {
            auto p = mediaPacket(256 + i);
            stream.insert(stream.end(), p.begin(), p.end());
        }
        for (size_t at = 0; at < stream.size(); at += 100) pacer.push(stream.data() + at, std::min<size_t>(100, stream.size() - at));
        assert(pacer.stats().in_packets == 7);
        assert(pacer.stats().resyncs == 1);   // one loss of sync, however long
        uint8_t out[TsPacer::kDatagram];
        pacer.pop(out);
        for (int i = 0; i < 7; ++i) assert(out[i * TsPacer::kPacket + 2] == uint8_t(256 + i));
    }

    // A steady stream passes with every PCR unchanged.
    {
        TsPacer pacer(kMuxrate);
        const int64_t first = TsPacer::kPcrWrap - 1000000;   // wraps during the run
        uint8_t out[TsPacer::kDatagram];
        uint64_t index = 0, checked = 0;
        for (int datagram = 0; datagram < 2000; ++datagram) {
            for (int i = 0; i < 7; ++i, ++index) push(pacer, mediaPacket(256, index % 13 == 0 ? muxPcr(first, index) : -1));
            pacer.pop(out);
            for (int i = 0; i < 7; ++i) {
                const uint8_t *p = out + i * TsPacer::kPacket;
                if (!TsPacer::hasPcr(p)) continue;
                const uint64_t n = uint64_t(datagram) * 7 + i;
                assert(TsPacer::readPcr(p) == muxPcr(first, n));
                ++checked;
            }
        }
        assert(checked > 1000);
        assert(pacer.stats().pcr_slip_ms == 0);
        assert(pacer.stats().underrun_packets == 0);
    }

    // After an underrun the PCRs follow the wire, not the muxer: the packet leaves 7 packets late and
    // its PCR says so, so PCR accuracy holds and the slip is reported.
    {
        TsPacer pacer(kMuxrate);
        uint8_t out[TsPacer::kDatagram];
        for (uint64_t i = 0; i < 7; ++i) push(pacer, mediaPacket(256, i == 0 ? muxPcr(5000, 0) : -1));
        pacer.pop(out);
        pacer.pop(out);   // underrun: 7 nulls
        assert(pacer.stats().underrun_packets == 7);
        for (uint64_t i = 7; i < 14; ++i) push(pacer, mediaPacket(256, i == 7 ? muxPcr(5000, 7) : -1));
        pacer.pop(out);
        assert(TsPacer::hasPcr(out));
        assert(TsPacer::readPcr(out) == muxPcr(5000, 14));
        const double slip = pacer.stats().pcr_slip_ms;
        assert(slip > 1.0 && slip < 1.03);   // 7 packets at 10.4 Mb/s
    }

    // A long underrun still carries the clock: a PCR-only packet of the PCR PID at least every 20 ms,
    // exact for its position, with the PID's continuity counter left as it was.
    {
        TsPacer pacer(kMuxrate);
        uint8_t out[TsPacer::kDatagram];
        for (uint64_t i = 0; i < 7; ++i) {
            auto p = mediaPacket(256, i == 0 ? muxPcr(5000, 0) : -1);
            p[3] = uint8_t((p[3] & 0xf0) | (i & 0x0f));
            push(pacer, p);
        }
        pacer.pop(out);
        uint64_t index = 7, last_pcr = 0, fills = 0;
        for (int datagram = 0; datagram < 100; ++datagram) {   // about 100 ms with nothing queued
            pacer.pop(out);
            for (int i = 0; i < 7; ++i, ++index) {
                const uint8_t *p = out + i * TsPacer::kPacket;
                if (TsPacer::isNull(p)) continue;
                assert(TsPacer::hasPcr(p));
                assert((((p[1] & 0x1f) << 8) | p[2]) == 256);
                assert((p[3] & 0x30) == 0x20);        // adaptation field only
                assert((p[3] & 0x0f) == 6);           // the counter of the PID's last packet
                assert(TsPacer::readPcr(p) == muxPcr(5000, index));
                const double gap = double(index - last_pcr) * 1504 / kMuxrate;
                assert(gap >= 0.02 && gap < 0.0202);
                last_pcr = index;
                ++fills;
            }
        }
        assert(fills == 5);
        assert(pacer.stats().pcr_fill_packets == 5);
    }

    // Overflow drops the oldest and counts media apart from nulls.
    {
        TsPacer pacer(kMuxrate);
        const size_t hard = pacer.limits().hard;
        for (size_t i = 0; i < hard; ++i) push(pacer, i % 2 ? nullPacket() : mediaPacket(256));
        assert(pacer.stats().media_dropped == 0);
        push(pacer, mediaPacket(256));
        push(pacer, mediaPacket(256));
        assert(pacer.stats().media_dropped == 1);
        assert(pacer.stats().null_dropped == 1);
        assert(pacer.stats().queued_packets == hard);
    }

    // Standing delay above the margin is shed only after it has lasted the whole horizon, half the
    // excess a second, and only nulls go.
    {
        TsPacer pacer(kMuxrate);
        const size_t margin = pacer.limits().margin;
        uint8_t out[TsPacer::kDatagram];
        // 400 packets above the margin stay queued; then a steady stream, one packet in seven a null.
        for (size_t i = 0; i < margin + 400; ++i) push(pacer, mediaPacket(256));
        uint64_t media_in = margin + 400, media_out = 0;
        for (int second = 0; second < 12; ++second) {
            for (int datagram = 0; datagram < 100; ++datagram) {
                for (int i = 0; i < 7; ++i) {
                    if (i == 6) push(pacer, nullPacket());
                    else { push(pacer, mediaPacket(256)); ++media_in; }
                }
                pacer.pop(out);
                for (int i = 0; i < 7; ++i) if (!TsPacer::isNull(out + i * TsPacer::kPacket)) ++media_out;
            }
            pacer.tick();
            const auto s = pacer.stats();
            if (second < 4) assert(s.shed_packets == 0);
        }
        const auto s = pacer.stats();
        assert(s.shed_packets > 300);
        assert(s.media_dropped == 0);
        assert(s.queued_packets < margin + 60);
        assert(s.queued_packets >= margin);
        // Every media packet is either out or still queued.
        assert(media_in - media_out <= s.queued_packets);
    }

    // A dump (more than half the cap queued) is drained at once, without waiting for the horizon.
    {
        TsPacer::DelayController controller(277, 6915);
        controller.observe(5000);
        int64_t floor;
        assert(controller.tick(floor) == 5000 - 277);
        assert(floor == 5000);
        assert(controller.tick(floor) == 0);
        assert(floor == -1);
    }

    std::puts("ok");
    return 0;
}
