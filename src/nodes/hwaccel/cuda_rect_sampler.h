#pragma once
// How a packed 8-bit RGBA CUDA array is exposed to the compositor's *_TEX layers, and
// a decoder surface's plane array to its YUV layers (cuda_array_textures.hpp).
// The kernel fetches tex2D<uchar4> at integer texel centres, so the texture must
// return elements (CU_TRSF_READ_AS_INTEGER) with point filtering and unnormalized
// coordinates. Without the flag the unit promotes texels to unit-range floats and
// the uchar4 fetch yields the float's bit pattern: 255 reads as 0, 127 as 255.
// The parity test builds its textures through this same function.
// Include after the CUDA driver API declarations (cuda.h, or the dynlink mirror
// the modules use).
#if !defined(__cuda_cuda_h__)
#error "cuda_rect_sampler.h needs the CUDA driver API declarations included first"
#endif

namespace avp::mixer {

inline void rectTextureDesc(CUarray array, CUDA_RESOURCE_DESC &res, CUDA_TEXTURE_DESC &td) {
    res = CUDA_RESOURCE_DESC{};
    res.resType = CU_RESOURCE_TYPE_ARRAY;
    res.res.array.hArray = array;
    td = CUDA_TEXTURE_DESC{};
    td.addressMode[0] = td.addressMode[1] = td.addressMode[2] = CU_TR_ADDRESS_MODE_CLAMP;
    td.filterMode = CU_TR_FILTER_MODE_POINT;
    td.flags = CU_TRSF_READ_AS_INTEGER;
}

// A second view of such an array for the kernel's FilteredTexturePlane: the texture unit blends the
// four texels around a position (unnormalized coordinates, texel centres at +0.5) and returns
// channels as 0..1 floats (the whole range of the stored bytes or 16-bit words). Its blend weights
// have 8 fractional bits, so only the filters that average several taps of an opaque or
// premultiplied packed layer, or of a YUV array plane, read through it.
inline void rectFilteredTextureDesc(CUarray array, CUDA_RESOURCE_DESC &res, CUDA_TEXTURE_DESC &td) {
    rectTextureDesc(array, res, td);
    td.filterMode = CU_TR_FILTER_MODE_LINEAR;
    td.flags = 0;
}

// The same view of 4-byte packed pixels in linear device memory (`pitch` bytes a row), which have
// no array to sample: a pitch-2D texture bound to the buffer. The driver refuses (cuTexObjectCreate
// fails) a pointer or pitch that is not aligned as CU_DEVICE_ATTRIBUTE_TEXTURE_ALIGNMENT and
// CU_DEVICE_ATTRIBUTE_TEXTURE_PITCH_ALIGNMENT ask (512 and 32 bytes on current devices; the frames
// of FFmpeg's CUDA pools are aligned to both). The texture reads the buffer as it is when sampled,
// and is only valid while that allocation lives.
inline void rectFilteredPitchDesc(CUdeviceptr data, int width, int height, int pitch, CUDA_RESOURCE_DESC &res,
                                  CUDA_TEXTURE_DESC &td) {
    rectFilteredTextureDesc(nullptr, res, td);   // for its sampler
    res = CUDA_RESOURCE_DESC{};
    res.resType = CU_RESOURCE_TYPE_PITCH2D;
    res.res.pitch2D.devPtr = data;
    res.res.pitch2D.format = CU_AD_FORMAT_UNSIGNED_INT8;
    res.res.pitch2D.numChannels = 4;
    res.res.pitch2D.width = width;
    res.res.pitch2D.height = height;
    res.res.pitch2D.pitchInBytes = pitch;
}

// The same view for a layer averaged in linear light (table `linear_light`): the texture unit takes
// each texel's colour through the sRGB transfer before it blends them (alpha stays as stored), so
// the kernel gets linear-light taps for the price of the gamma-space ones.
inline void rectLinearLightTextureDesc(CUarray array, CUDA_RESOURCE_DESC &res, CUDA_TEXTURE_DESC &td) {
    rectFilteredTextureDesc(array, res, td);
    td.flags = CU_TRSF_SRGB;
}

}
