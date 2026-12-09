#pragma once
// One frame's metadata for a cross-process surface hand-off. The handle itself travels beside the
// header: a DMA-BUF fd in SCM_RIGHTS on Linux, or an IOSurface Mach right in a Mach message on
// macOS (see MachPortChannel.hpp). The 16-byte release acknowledgement is unchanged and lives in
// deps/dma-browser/addons/fdpass/dmabuf_ack.h.
//
// Legacy senders (dma-browser) still send a bare 48-byte TexInfo. A receiver tells the two apart
// by the first four bytes: SurfaceInfo starts with the 'AVPS' magic, while TexInfo starts with a
// width, which is never that value in practice. This is the portable half of the protocol; it has
// no platform dependencies so it can be tested on any host.
//
//   0  u32 magic          'AVPS' (0x53505641 little-endian)
//   4  u16 version        1
//   6  u16 handle_kind    0 dmabuf, 1 iosurface (global ID), 2 iosurface_port, 3 cuda_ipc
//   8  u32 width
//   12 u32 height
//   16 u32 stride         bytes per row
//   20 u32 fourcc         'BGRA' or 'RGBA' (same values as TexInfo)
//   24 u32 planes
//   28 u32 handle_id      IOSurfaceID for kind=iosurface; unused for kind=iosurface_port
//   32 u64 modifier       DRM format modifier (kind=dmabuf)
//   40 u64 offset[3]      plane offsets in bytes
//   64 u64 timestamp_ns   CLOCK_MONOTONIC nanoseconds of the paint
//   72 u64 token          the number a release acknowledgement names
#include <cstddef>
#include <cstdint>
#include <cstring>

#include "../../deps/dma-browser/addons/fdpass/texinfo.h"

namespace avp::ipc {

constexpr uint32_t SURFACE_INFO_MAGIC =
    static_cast<uint32_t>('A') |
    (static_cast<uint32_t>('V') << 8) |
    (static_cast<uint32_t>('P') << 16) |
    (static_cast<uint32_t>('S') << 24);
constexpr uint16_t SURFACE_INFO_VERSION = 1;

enum class SurfaceHandleKind : uint16_t {
    Dmabuf = 0,
    IOSurface = 1,
    IOSurfacePort = 2,
    CudaIpc = 3,
};

#pragma pack(push, 1)

struct SurfaceInfo {
    uint32_t magic;
    uint16_t version;
    uint16_t handle_kind;
    uint32_t width;
    uint32_t height;
    uint32_t stride;
    uint32_t fourcc;
    uint32_t planes;
    uint32_t handle_id;
    uint64_t modifier;
    uint64_t offset[3];
    uint64_t timestamp_ns;
    uint64_t token;
};

#pragma pack(pop)

static_assert(sizeof(SurfaceInfo) == 80, "SurfaceInfo is a fixed wire header");

inline uint32_t surfaceLoadLe32(const uint8_t *data) {
    return static_cast<uint32_t>(data[0]) |
           (static_cast<uint32_t>(data[1]) << 8) |
           (static_cast<uint32_t>(data[2]) << 16) |
           (static_cast<uint32_t>(data[3]) << 24);
}

// True when the message starts with the SurfaceInfo magic. Reads only four bytes, so it is safe on
// a truncated message; the caller still validates the full size before using the struct.
inline bool isSurfaceInfo(const uint8_t *data, size_t size) {
    return size >= 4 && surfaceLoadLe32(data) == SURFACE_INFO_MAGIC;
}

inline SurfaceInfo surfaceInfoFromTexInfo(const TexInfo &ti) {
    SurfaceInfo info{};
    info.magic = SURFACE_INFO_MAGIC;
    info.version = SURFACE_INFO_VERSION;
    info.handle_kind = static_cast<uint16_t>(SurfaceHandleKind::Dmabuf);
    info.width = ti.width;
    info.height = ti.height;
    info.stride = ti.stride;
    info.fourcc = ti.pixel_format;
    info.planes = 1;
    info.modifier = ti.modifier;
    info.offset[0] = ti.offset;
    info.timestamp_ns = ti.timestamp;
    info.token = ti.frame_count;
    return info;
}

// True when the message is a legacy 48-byte TexInfo rather than a SurfaceInfo.
inline bool isLegacyTexInfo(const uint8_t *data, size_t size) {
    return size >= sizeof(TexInfo) && !isSurfaceInfo(data, size);
}

}  // namespace avp::ipc
