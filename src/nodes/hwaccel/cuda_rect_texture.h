#pragma once
// Descriptor carried in AVFrame.opaque_ref by zero-copy DMA-BUF imports: the frame's pixels
// live in a CUDA array (the mapped EGL image, tiled GPU layout) reachable only through a
// texture object. data[0] holds textureDataTag(handle) so the frame passes generic validity
// checks; it is NOT a device pointer, and lies far above any GPU virtual address, so a read
// through it faults at a recognisable address instead of near 0. The compositor is the only
// consumer that reads such frames; everything else in the graph just passes references through.
#include <cstddef>
#include <cstdint>

extern "C" {
#include <libavutil/buffer.h>
#include <libavutil/frame.h>
}

namespace avp::mixer {

struct TextureFrameDesc {
    uint32_t magic = kMagic;
    uint32_t reserved = 0;
    unsigned long long tex = 0;   // CUtexObject: uchar4 texels, point sampling, unnormalized coordinates
    int width = 0;
    int height = 0;
    static constexpr uint32_t kMagic = 0x58545641u;   // "AVTX"
};
static_assert(sizeof(TextureFrameDesc) == 24, "opaque_ref layout");

/// What an importer may put in opaque_ref instead: the descriptor, unchanged, followed by a second
/// texture object over the same array that filters linearly and reads channels as 0..1
/// (rectFilteredTextureDesc in cuda_rect_sampler.h). The importer makes and destroys it with `tex`:
/// only it knows when the array goes away, and the driver hands freed handles out again, so a
/// consumer that made its own could not tell a stale one. The buffer's size says which one it holds.
struct FilteredTextureFrameDesc {
    TextureFrameDesc desc;
    unsigned long long filtered = 0;   // CUtexObject, 0 when the importer could not make it
    // CUtexObject as `filtered` that also decodes sRGB before it filters (rectLinearLightTextureDesc),
    // for layers averaged in linear light; 0 when the importer could not make it.
    unsigned long long filtered_linear = 0;
};
static_assert(sizeof(FilteredTextureFrameDesc) == 40 && offsetof(FilteredTextureFrameDesc, filtered) == 24 &&
              offsetof(FilteredTextureFrameDesc, filtered_linear) == 32, "opaque_ref layout");

/// data[0] of a texture-backed frame: the handle under a tag no GPU virtual address reaches.
constexpr unsigned long long kTextureDataTag = 0xA77E000000000000ull;
inline unsigned long long textureDataTag(unsigned long long tex) { return kTextureDataTag | (tex & 0xFFFFFFFFFFFFull); }
inline bool isTextureDataTag(unsigned long long ptr) { return (ptr & 0xFFFF000000000000ull) == kTextureDataTag; }

/// The descriptor of a texture-backed frame, or nullptr for ordinary device-memory frames.
inline const TextureFrameDesc *textureFrameDesc(const AVFrame *f) {
    if (!f || !f->opaque_ref || f->opaque_ref->size < (int)sizeof(TextureFrameDesc)) return nullptr;
    const auto *d = reinterpret_cast<const TextureFrameDesc *>(f->opaque_ref->data);
    return d->magic == TextureFrameDesc::kMagic ? d : nullptr;
}

/// The linearly filtering texture of a texture-backed frame, 0 when its importer made none:
/// the one that decodes sRGB first for `linear_light`, else the one that filters the stored codes.
/// Each field is read only when the importer's descriptor reaches it: one that writes the shorter
/// form (no filtered_linear) keeps its plain filtering texture.
inline unsigned long long filteredFrameTexture(const AVFrame *f, bool linear_light = false) {
    const size_t end = linear_light ? offsetof(FilteredTextureFrameDesc, filtered_linear) + sizeof(unsigned long long)
                                    : offsetof(FilteredTextureFrameDesc, filtered) + sizeof(unsigned long long);
    if (!textureFrameDesc(f) || f->opaque_ref->size < end) return 0;
    const auto *both = reinterpret_cast<const FilteredTextureFrameDesc *>(f->opaque_ref->data);
    return linear_light ? both->filtered_linear : both->filtered;
}

}
