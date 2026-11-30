#pragma once
// Filtering textures over packed 8-bit RGB(A) frames held in linear device memory
// (rectFilteredPitchDesc), so the compositor's multisample and area filters take their bilinear taps
// from the texture unit for these frames as they do for DMA-BUF imports.
//
// A texture is bound to one device allocation, and frame pools hand the same allocations out again,
// so one texture is kept per buffer. Nobody tells a consumer when a pool frees a buffer, and the
// driver gives a freed address to the next allocation that fits; a frames-context reference would
// not help either, since a frame's memory need not belong to its context's pool (cuda_ipc.cpp). So
// every use asks the driver for the buffer's id, which is unique in the process for each allocation
// and costs well under a microsecond: a kept texture is handed out only while the id is the one it
// was made for, and the frame the draw holds keeps that allocation alive until the draw has read it.
// A texture whose buffer has gone is therefore never sampled; it is destroyed when its address
// comes back under another id or after kIdleDraws without use (the driver accepts destroying a
// texture after its memory was freed). tests/cuda/test_linear_textures.cu checks all of this.
//
// Include after the CUDA driver API declarations, as cuda_rect_sampler.h.
#include "cuda_rect_sampler.h"
#include <cstdint>
#include <map>

namespace avp::cuda {

template<int (*Check)(CUresult, const char *)>
class LinearTextures {
public:
    LinearTextures() = default;
    LinearTextures(const LinearTextures &) = delete;
    LinearTextures &operator=(const LinearTextures &) = delete;
    /// With the textures' CUDA context current.
    ~LinearTextures() {
        for (auto &[data, entry] : entries_) release(entry);
    }

    /// Once per draw, before its get() calls. Every kIdleDraws draws it also destroys the textures
    /// no draw used since the time before.
    void begin() {
        if (++draw_ % kIdleDraws) return;
        for (auto it = entries_.begin(); it != entries_.end();)
            if (draw_ - it->second.last_draw > kIdleDraws) {
                release(it->second);
                it = entries_.erase(it);
            } else ++it;
    }

    /// The texture that filters the `width` x `height` 4-byte pixels at `data` (`pitch` bytes a row),
    /// valid for as long as the caller keeps that frame; 0 when there is none, and the layer draws
    /// its exact taps: a driver without buffer ids, memory it has no id for, or a buffer it cannot
    /// bind (a pointer or pitch not aligned as textures need). With the textures' CUDA context current.
    CUtexObject get(CUdeviceptr data, int width, int height, int pitch) {
        unsigned long long id = 0;
        if (!haveBufferIds() || cuPointerGetAttribute(&id, CU_POINTER_ATTRIBUTE_BUFFER_ID, data) != CUDA_SUCCESS) return 0;
        Entry &entry = entries_[data];
        entry.last_draw = draw_;
        if (entry.id == id && entry.width == width && entry.height == height && entry.pitch == pitch)
            return entry.texture;
        release(entry);
        entry.id = id; entry.width = width; entry.height = height; entry.pitch = pitch;
        CUDA_RESOURCE_DESC resource;
        CUDA_TEXTURE_DESC sampler;
        avp::mixer::rectFilteredPitchDesc(data, width, height, pitch, resource, sampler);
        // A refusal is kept like a texture, so the driver is asked once per buffer and not per draw;
        // only the first one is reported, the rest would say the same of the same pool.
        const CUresult result = cuTexObjectCreate(&entry.texture, &resource, &sampler, nullptr);
        ++made_;
        if (result != CUDA_SUCCESS) {
            entry.texture = 0;
            if (!refused_) Check(result, "cuTexObjectCreate over a packed frame in linear memory (its filters use exact taps)");
            refused_ = true;
        }
        return entry.texture;
    }

    /// Buffers kept, and how often the driver was asked for a texture: what reuse looks like to a test.
    size_t size() const { return entries_.size(); }
    uint64_t made() const { return made_; }
    static constexpr uint64_t kIdleDraws = 900;   // 30 s at 30 fps

private:
    struct Entry {
        unsigned long long id = 0;   // of the allocation `texture` is bound to
        int width = 0, height = 0, pitch = 0;
        CUtexObject texture = 0;
        uint64_t last_draw = 0;
    };
    static void release(Entry &entry) {
        if (entry.texture) Check(cuTexObjectDestroy(entry.texture), "cuTexObjectDestroy");
        entry.texture = 0;
    }
    // The bundled loader's entry point is null on a driver older than CUDA 4.0, which lacks it.
    static bool haveBufferIds() {
        const auto query = cuPointerGetAttribute;
        return query != nullptr;
    }

    uint64_t draw_ = 0, made_ = 0;
    bool refused_ = false;
    std::map<CUdeviceptr, Entry> entries_;
};

} // namespace avp::cuda
