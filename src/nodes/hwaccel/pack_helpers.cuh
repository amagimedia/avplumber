#pragma once
// Device helpers shared by the kernels that unpack host pictures into frames: v210_pack.cu (UYVY
// and packed RGB to nv12 or bgra) and alpha_convert.cu (any alpha layout to the mixer's alpha layer).
#include <stdint.h>
#include <stddef.h>

// v210_pack.cu defines the same macro inside the text its FFmpeg twin pins
// (deps/ffmpeg/9/0017, tests/mixer/test_application.py), so it cannot move here.
#ifndef INLINE
#define INLINE __device__ static inline __attribute__((always_inline))
#endif

// The two picture rows a 4:2:0 chroma row is made of, of its field in an interlaced frame: as in
// v210_pack.cu's unpack(), whose text the FFmpeg patch pins, so the rule is written out here again.
// `second` is `first` where the picture ends; false below the picture.
INLINE bool chromaRows(int chroma, int height, int interlaced, int &first, int &second)
{
    const int fields = interlaced ? 1 : 0;
    first = chroma * 2 - (fields & chroma);
    const int next = first + 1 + fields;
    second = next < height ? next : first;
    return first < height;
}

// 8 samples (bytes, or words of a 16-bit or bgra row) of a plane row from sample x: sample by
// sample where the picture ends.
template <typename T> INLINE void store8(uint8_t *plane, int pitch, int row, int x, int width, const T *samples)
{
    T *dst = reinterpret_cast<T *>(plane + static_cast<size_t>(row) * pitch) + x;
    for (int i = 0; i < 8 && x + i < width; i++)
        dst[i] = samples[i];
}
INLINE void store8(uint8_t *plane, int pitch, int row, int x, int width, uint64_t samples)
{
    if (x + 8 <= width)
        *reinterpret_cast<uint64_t *>(plane + static_cast<size_t>(row) * pitch + x) = samples;
    else
        store8(plane, pitch, row, x, width, reinterpret_cast<const uint8_t *>(&samples));
}

INLINE uint32_t code8(float value) { return static_cast<uint32_t>(min(max(value + 0.5f, 0.0f), 255.0f)); }
