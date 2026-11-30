// Any picture with alpha, in the layout its decoder made it, to the mixer's alpha layer in one
// pass: premultiplied bgra (alpha_to_bgra), or the canvas's own Y'CbCr with an alpha plane A and
// a chroma alpha plane Ac (alpha_to_yuva, yuva_frame.hpp). The CPU copies the decoder's planes
// once into page-locked memory and converts nothing; no swscale runs.
//
// One reader takes every layout: the host describes where each component's samples are
// (AvpAlphaReader, from libavutil's pixel format descriptor), so ProRes 4444's yuva444p12le,
// QuickTime Animation's argb, PNG's rgba, NDI's bgra and uyvy422 differ in a table and not in
// code. Its branches are the same for every thread of a launch. A key and fill pair is the same
// reader with alpha taken from a second picture's luma (cuda_alpha_layer).
#include "pack_helpers.cuh"
#include "graphic_color.h"
#include "alpha_convert_table.h"

// The `depth` bits at `shift` of the sample at `at`: a byte, or a word of either byte order.
INLINE float codeAt(const uint8_t *at, int bytes, int big_endian, int shift, int depth)
{
    uint32_t code = at[0];
    // Byte by byte: a packed 16-bit component need not be aligned, and either byte order is one shift.
    if (bytes == 2) code = big_endian ? code << 8 | at[1] : code | static_cast<uint32_t>(at[1]) << 8;
    return static_cast<float>(code >> shift & ((1u << depth) - 1));
}

// Component `c` of pixel (x, y) as its code.
INLINE float sample(const AvpAlphaReader &R, int c, int x, int y)
{
    const int plane = R.c_plane[c];
    return codeAt(reinterpret_cast<const uint8_t *>(R.plane[plane]) + static_cast<size_t>(y) * R.pitch[plane] +
                  static_cast<size_t>(x) * R.c_step[c] + R.c_offset[c], R.bytes, R.big_endian, R.c_shift[c], R.c_depth[c]);
}

// Alpha of pixel (x, y) of a key and fill pair: the key's luma, its headroom clamped away.
INLINE float keyed(const AvpAlphaReader &R, int x, int y)
{
    const float luma = codeAt(reinterpret_cast<const uint8_t *>(R.key_plane) + static_cast<size_t>(y) * R.key_pitch +
                              static_cast<size_t>(x) * R.key_bytes, R.key_bytes, 0, R.key_shift, R.key_depth);
    return min(max((luma - R.key_off) * R.key_gain, 0.0f), 1.0f);
}

// A pixel as it is stored: its three colour components less their zero (black, neutral chroma), and
// alpha at 0..1. A picture of odd size repeats its last column and row for whoever reads past them.
struct Stored { float c[3]; float a; };
INLINE Stored load(const AvpAlphaReader &R, int x, int y)
{
    x = min(x, R.width - 1);
    y = min(y, R.height - 1);
    const int cx = R.rgb ? x : x >> R.log2_cw, cy = R.rgb ? y : y >> R.log2_ch;
    Stored s = {{0.0f, 0.0f, 0.0f}, R.key ? keyed(R, x, y) : R.has_alpha ? sample(R, 3, x, y) * R.alpha_gain : 1.0f};
    // Both kernels store zeros for a transparent pixel whatever its colour, so it is not read: most
    // of a graphic's frame.
    if (s.a <= 0.0f) return s;
    s.c[0] = sample(R, 0, x, y) - R.off[0];
    s.c[1] = sample(R, 1, cx, cy) - R.off[1];
    s.c[2] = sample(R, 2, cx, cy) - R.off[2];
    return s;
}

// R'G'B' at 0..255 of a stored pixel, in the picture's own alpha convention. The matrix is linear
// in the components less their zero, so colour premultiplied in Y'CbCr comes out premultiplied.
INLINE void rgbOf(const AvpAlphaReader &R, const Stored &s, float rgb[3])
{
    const float v0 = s.c[0] * R.gain[0], v1 = s.c[1] * R.gain[1], v2 = s.c[2] * R.gain[2];
    if (R.rgb) {
        rgb[0] = v0, rgb[1] = v1, rgb[2] = v2;
    } else {
        rgb[0] = v0 + R.rv * v2;
        rgb[1] = v0 + R.gu * v1 + R.gv * v2;
        rgb[2] = v0 + R.bu * v1;
    }
}

// Premultiplied bgra, 8 bits, in the graphics' own SDR R'G'B': what the compositor's packed path
// draws. A thread converts 8 pixels of a row. Alpha 0 stores zeros whatever colour lies under it
// (encoders leave anything there), so a filter that reads a transparent neighbour adds nothing.
extern "C" __global__ void alpha_to_bgra(AvpAlphaReader R, AvpAlphaTarget T)
{
    const int x = (blockIdx.x * blockDim.x + threadIdx.x) * 8;
    const int row = blockIdx.y * blockDim.y + threadIdx.y;
    if (x >= R.width || row >= R.height) return;
    uint32_t pixels[8];
    for (int i = 0; i < 8; i++) {
        const Stored s = load(R, x + i, row);
        float rgb[3];
        rgbOf(R, s, rgb);
        const float shape = R.premultiplied ? 1.0f : s.a;
        pixels[i] = s.a <= 0.0f ? 0u
                  : code8(rgb[2] * shape) | code8(rgb[1] * shape) << 8 | code8(rgb[0] * shape) << 16 | code8(s.a * 255.0f) << 24;
    }
    if (x + 8 <= R.width) {   // four 64-bit stores, not eight of a pixel: a third of the launch's time
        uint64_t *dst = reinterpret_cast<uint64_t *>(reinterpret_cast<uint8_t *>(T.plane[0]) + static_cast<size_t>(row) * T.pitch[0] +
                                                     static_cast<size_t>(x) * 4);
        for (int i = 0; i < 4; i++) dst[i] = pixels[2 * i] | static_cast<uint64_t>(pixels[2 * i + 1]) << 32;
        return;
    }
    store8(reinterpret_cast<uint8_t *>(T.plane[0]), T.pitch[0], row, x, R.width, pixels);
}

// A pixel for the alpha layer: canvas Y'CbCr at 8-bit scale, less black and neutral chroma, times
// its alpha (yuva_frame.hpp's form), so alpha 0 is exactly black and neutral.
struct Shaped { float y, cb, cr, a; };
INLINE Shaped shaped(const AvpAlphaReader &R, const AvpAlphaTarget &T, int x, int y)
{
    const Stored s = load(R, x, y);
    Shaped out = {0.0f, 0.0f, 0.0f, s.a};
    if (s.a <= 0.0f) return out;
    if (T.identity) {
        const float gain = T.identity_gain * (R.premultiplied ? 1.0f : s.a);
        out.y = s.c[0] * gain, out.cb = s.c[1] * gain, out.cr = s.c[2] * gain;
        return out;
    }
    // The canvas's transfer is not linear, so graphics are converted straight and shaped after.
    float rgb[3];
    rgbOf(R, s, rgb);
    const float straight = R.premultiplied ? 1.0f / s.a : 1.0f;
    for (int c = 0; c < 3; c++) rgb[c] = min(max(rgb[c] * straight, 0.0f), 255.0f);
    convert_graphic_rgb(rgb, T.transfer, T.white, T.peak);
    float cb, cr;
    graphic_chroma(rgb[0], rgb[1], rgb[2], T.transfer, cb, cr);
    out.y = s.a * (graphic_luma(rgb, T.transfer) - 16.0f);
    out.cb = s.a * (cb - 128.0f);
    out.cr = s.a * (cr - 128.0f);
    return out;
}

// A value as the code a target sample stores, rounded once.
INLINE uint32_t codeOf(const AvpAlphaTarget &T, float value)
{
    return static_cast<uint32_t>(min(max(value + 0.5f, 0.0f), static_cast<float>((1 << T.depth) - 1))) << T.shift;
}

// 8 codes of a row of a target plane from sample `index`, as bytes or words: whole 64-bit stores
// where the row has room for them (`width` samples), sample by sample where it ends.
INLINE void put8(const AvpAlphaTarget &T, int plane, int row, int index, int width, const uint32_t *codes)
{
    uint8_t *at = reinterpret_cast<uint8_t *>(T.plane[plane]) + static_cast<size_t>(row) * T.pitch[plane];
    if (T.bytes == 1) {
        uint64_t word = 0;
        for (int i = 0; i < 8; i++) word |= static_cast<uint64_t>(codes[i]) << 8 * i;
        store8(at, 0, 0, index, width, word);
    } else if (index + 8 <= width) {
        // Two 64-bit stores, not eight of a word: a third of a 10-bit layer's conversion.
        uint64_t low = 0, high = 0;
        for (int i = 0; i < 4; i++) {
            low |= static_cast<uint64_t>(codes[i]) << 16 * i;
            high |= static_cast<uint64_t>(codes[4 + i]) << 16 * i;
        }
        uint64_t *dst = reinterpret_cast<uint64_t *>(at + static_cast<size_t>(index) * 2);
        dst[0] = low, dst[1] = high;
    } else {
        uint16_t words[8];
        for (int i = 0; i < 8; i++) words[i] = static_cast<uint16_t>(codes[i]);
        store8(at, 0, 0, index, width, words);
    }
}

// The alpha layer in the canvas's storage (nv12, nv16, p010le, p210le). A thread owns 8 luma
// columns of a chroma row and of the picture rows it is made of (2 for 4:2:0, of one field in an
// interlaced frame), so it writes Y, A, CbCr and Ac without reading a pixel twice. A chroma pair
// is the mean of its pixels' shaped chroma, and Ac the mean of their alpha: the coverage the pair
// was shaped with, which is the block the compositor's packed path averages too.
//
// Two forms of the row loop, one per entry, each the faster for its targets (the same codes):
// kBuffered shapes a row's 8 pixels first and skips the arithmetic of 8 transparent ones together
// (alpha_to_yuva, SDR targets); the fused form shapes and rounds each pixel in turn (alpha_to_yuva_hdr,
// PQ and HLG targets). ptxas compiles the whole kernel differently around the buffered pixels: an
// SDR conversion is a fifth faster with them, a PQ or HLG one 9 to 14 % slower on a frame covered
// everywhere, its transfer arithmetic then held across the buffer (RTX 5080, 1080p,
// doc/mixer.md). The fused form keeps HDR targets' worst case, a full-frame
// clip, at its cost before the buffer, and gives up the buffer's gain on mostly transparent PQ
// graphics (66 against 83 us). A test of the transfer inside one kernel costs both, so the host
// picks the entry (alphaYuvaHdr).
template <bool kBuffered>
INLINE void yuvaLayer(const AvpAlphaReader &R, const AvpAlphaTarget &T)
{
    const int x = (blockIdx.x * blockDim.x + threadIdx.x) * 8;
    const int chroma = blockIdx.y * blockDim.y + threadIdx.y;
    int first = chroma, second = chroma;
    if (x >= R.width || (T.log2_ch ? !chromaRows(chroma, R.height, T.interlaced, first, second) : chroma >= R.height)) return;
    const int rows = 1 << T.log2_ch;
    const float scale = static_cast<float>(1 << (T.depth - 8)), opaque = static_cast<float>((1 << T.depth) - 1);
    float cb[4] = {}, cr[4] = {}, ac[4] = {};
    const uint32_t black = codeOf(T, 16.0f * scale), neutral = codeOf(T, 128.0f * scale);
    float total = 0.0f;
    for (int r = 0; r < rows; r++) {
        const int row = r ? second : first;
        uint32_t luma[8], alpha[8];
        const auto put = [&](int i, const Shaped &s) {
            cb[i / 2] += s.cb, cr[i / 2] += s.cr, ac[i / 2] += s.a;
            luma[i] = codeOf(T, (16.0f + s.y) * scale);
            alpha[i] = codeOf(T, s.a * opaque);
        };
        if (kBuffered) {
            Shaped pixels[8];
            float shown = 0.0f;
            for (int i = 0; i < 8; i++) {
                pixels[i] = shaped(R, T, x + i, row);
                shown += pixels[i].a;
            }
            total += shown;
            // Eight transparent pixels are black with no coverage and add nothing to their pairs:
            // the codes put() would round to, without its arithmetic. Most of a graphic's frame is
            // that: a quarter less for its conversion. Decided for the eight together: a test per
            // pixel costs an opaque frame more than it had cost before.
            if (shown <= 0.0f)
                for (int i = 0; i < 8; i++) luma[i] = black, alpha[i] = 0;
            else
                for (int i = 0; i < 8; i++) put(i, pixels[i]);
        } else {
            for (int i = 0; i < 8; i++) {
                const Shaped s = shaped(R, T, x + i, row);
                total += s.a;
                put(i, s);
            }
        }
        if (r && second == first) break;   // a last odd row counts twice and is written once
        put8(T, 0, row, x, R.width, luma);
        put8(T, 2, row, x, R.width, alpha);
    }
    if (chroma << T.log2_ch >= R.height) return;   // a last bottom-field row can lie below the last chroma row
    const float mean = 0.5f / rows;
    uint32_t pairs[8], coverage[8] = {};
    for (int pair = 0; pair < 4; pair++) {
        if (total <= 0.0f) { pairs[pair * 2] = pairs[pair * 2 + 1] = neutral; continue; }   // as above: no colour, no coverage
        pairs[pair * 2] = codeOf(T, (128.0f + cb[pair] * mean) * scale);
        pairs[pair * 2 + 1] = codeOf(T, (128.0f + cr[pair] * mean) * scale);
        coverage[pair] = codeOf(T, ac[pair] * mean * opaque);
    }
    put8(T, 1, chroma, x, (R.width + 1) & ~1, pairs);
    // Ac has half a row's samples: the thread's four, the other four of the 8 left to its neighbour.
    uint8_t *at = reinterpret_cast<uint8_t *>(T.plane[3]) + static_cast<size_t>(chroma) * T.pitch[3] + static_cast<size_t>(x / 2) * T.bytes;
    if (x + 8 <= R.width) {   // all four, in one store
        if (T.bytes == 1) *reinterpret_cast<uint32_t *>(at) = coverage[0] | coverage[1] << 8 | coverage[2] << 16 | coverage[3] << 24;
        else *reinterpret_cast<uint64_t *>(at) = coverage[0] | static_cast<uint64_t>(coverage[1]) << 16 |
                                                static_cast<uint64_t>(coverage[2]) << 32 | static_cast<uint64_t>(coverage[3]) << 48;
        return;
    }
    for (int pair = 0; pair < 4 && x + pair * 2 < R.width; pair++) {
        if (T.bytes == 1) at[pair] = static_cast<uint8_t>(coverage[pair]);
        else reinterpret_cast<uint16_t *>(at)[pair] = static_cast<uint16_t>(coverage[pair]);
    }
}

extern "C" __global__ void alpha_to_yuva(AvpAlphaReader R, AvpAlphaTarget T) { yuvaLayer<true>(R, T); }
extern "C" __global__ void alpha_to_yuva_hdr(AvpAlphaReader R, AvpAlphaTarget T) { yuvaLayer<false>(R, T); }

#ifdef AVP_ALPHA_HOST
// For the kernel tests and benches, which build this file into their binary: the entry the
// converter (AlphaConverter.hpp) launches for `T`, or the other one (`other`).
static void alphaToYuva(dim3 grid, dim3 block, const AvpAlphaReader &R, const AvpAlphaTarget &T, bool other = false)
{
    if (avp::mixer::alphaYuvaHdr(T) != other) alpha_to_yuva_hdr<<<grid, block>>>(R, T);
    else alpha_to_yuva<<<grid, block>>>(R, T);
}
#endif
