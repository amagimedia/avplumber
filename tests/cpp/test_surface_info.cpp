// The portable half of the surface hand-off: the SurfaceInfo header, its legacy TexInfo
// detection, and a socket round-trip. No platform-specific APIs, so this runs on macOS and Linux.
#include "ipc/SurfaceInfo.hpp"
#include "ipc/SurfaceSocket.hpp"

#include <cassert>
#include <cstring>
#include <sys/socket.h>
#include <unistd.h>

using namespace avp::ipc;

int main() {
    static_assert(sizeof(SurfaceInfo) == 80);
    static_assert(SURFACE_INFO_MAGIC == 0x53505641u);

    SurfaceInfo info{};
    info.magic = SURFACE_INFO_MAGIC;
    info.version = SURFACE_INFO_VERSION;
    info.handle_kind = static_cast<uint16_t>(SurfaceHandleKind::IOSurfacePort);
    info.width = 1920;
    info.height = 1080;
    info.stride = 1920 * 4;
    info.fourcc = TEXINFO_PIX_FMT_BGRA;
    info.planes = 1;
    info.timestamp_ns = 123456789;
    info.token = 7;

    uint8_t bytes[sizeof(SurfaceInfo)];
    std::memcpy(bytes, &info, sizeof(info));
    assert(isSurfaceInfo(bytes, sizeof(bytes)));
    assert(!isSurfaceInfo(bytes, 3));   // too short to carry the magic
    assert(!isLegacyTexInfo(bytes, sizeof(bytes)));

    SurfaceInfo decoded{};
    std::memcpy(&decoded, bytes, sizeof(decoded));
    assert(decoded.magic == SURFACE_INFO_MAGIC);
    assert(decoded.handle_kind == static_cast<uint16_t>(SurfaceHandleKind::IOSurfacePort));
    assert(decoded.width == 1920 && decoded.height == 1080);
    assert(decoded.stride == 1920 * 4 && decoded.fourcc == TEXINFO_PIX_FMT_BGRA);
    assert(decoded.token == 7 && decoded.timestamp_ns == 123456789);

    // A legacy dma-browser message is a bare 48-byte TexInfo and must not be mistaken for the
    // new header, even though both start with a u32.
    TexInfo ti{};
    ti.width = 1280;
    ti.height = 720;
    ti.stride = 5120;
    ti.pixel_format = TEXINFO_PIX_FMT_BGRA;
    ti.modifier = 0x100000000000001;
    ti.offset = 16;
    ti.timestamp = 42;
    ti.frame_count = 9;
    uint8_t legacy[sizeof(TexInfo)];
    std::memcpy(legacy, &ti, sizeof(ti));
    assert(!isSurfaceInfo(legacy, sizeof(legacy)));
    assert(isLegacyTexInfo(legacy, sizeof(legacy)));
    assert(!isLegacyTexInfo(legacy, 20));

    const SurfaceInfo converted = surfaceInfoFromTexInfo(ti);
    assert(converted.magic == SURFACE_INFO_MAGIC);
    assert(converted.version == SURFACE_INFO_VERSION);
    assert(converted.handle_kind == static_cast<uint16_t>(SurfaceHandleKind::Dmabuf));
    assert(converted.width == 1280 && converted.height == 720 && converted.stride == 5120);
    assert(converted.fourcc == TEXINFO_PIX_FMT_BGRA);
    assert(converted.modifier == ti.modifier && converted.offset[0] == ti.offset);
    assert(converted.timestamp_ns == ti.timestamp && converted.token == ti.frame_count);

    // One message on a datagram socket: the header survives the trip unchanged. (macOS has no
    // AF_UNIX SOCK_SEQPACKET; the macOS transport uses SOCK_STREAM with fixed-size reads.)
    int pair[2];
    assert(socketpair(AF_UNIX, SOCK_DGRAM, 0, pair) == 0);
    assert(write(pair[0], &info, sizeof(info)) == static_cast<ssize_t>(sizeof(info)));
    uint8_t received[sizeof(SurfaceInfo)];
    assert(read(pair[1], received, sizeof(received)) == static_cast<ssize_t>(sizeof(received)));
    assert(isSurfaceInfo(received, sizeof(received)));
    SurfaceInfo roundtrip{};
    std::memcpy(&roundtrip, received, sizeof(roundtrip));
    assert(roundtrip.token == info.token && roundtrip.width == info.width);

    assert(write(pair[0], &ti, sizeof(ti)) == static_cast<ssize_t>(sizeof(ti)));
    uint8_t legacy_received[sizeof(TexInfo)];
    assert(read(pair[1], legacy_received, sizeof(legacy_received)) ==
           static_cast<ssize_t>(sizeof(legacy_received)));
    assert(isLegacyTexInfo(legacy_received, sizeof(legacy_received)));

    // ACKs are 16-byte records on a stream; AckReader reassembles a record split across writes.
    int stream[2];
    assert(socketpair(AF_UNIX, SOCK_STREAM, 0, stream) == 0);
    uint8_t ack[DMABUF_RELEASE_ACK_BYTES];
    dmabufEncodeReleaseAck(ack, 11);
    assert(write(stream[0], ack, 7) == 7);
    avp::ipc::AckReader reader;
    uint64_t ack_token = 0;
    DmabufAckKind ack_kind = DmabufAckKind::Drained;
    bool invalid = false;
    assert(!reader.read(stream[1], ack_token, ack_kind, invalid));
    assert(!invalid);
    assert(write(stream[0], ack + 7, sizeof(ack) - 7) == static_cast<ssize_t>(sizeof(ack) - 7));
    assert(reader.read(stream[1], ack_token, ack_kind, invalid));
    assert(!invalid && ack_token == 11 && ack_kind == DmabufAckKind::Frame);
    assert(!reader.read(stream[1], ack_token, ack_kind, invalid));
    assert(!invalid);
    close(stream[0]);
    close(stream[1]);

    close(pair[0]);
    close(pair[1]);
}
