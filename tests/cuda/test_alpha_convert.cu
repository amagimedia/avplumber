// NVIDIA test of the alpha conversion kernels (src/nodes/hwaccel/alpha_convert.cu) against a
// double-precision CPU reference written from the alpha layer's definition (yuva_frame.hpp), with
// libavutil's own component reader (av_read_image_line2) as the judge of where a format's samples
// are. Every reader family x {bgra, nv12, nv16, p010le, p210le} x {straight, premultiplied} x
// {SDR, PQ}; odd sizes, big-endian formats, interlaced 4:2:0 chroma. Key and fill pairs: a fill
// in a GPU decoder's layouts with alpha from a second picture's luma, of limited or full range,
// the fill unshaped or shaped.
//
//   nvcc -std=c++17 -O2 -arch=sm_89 -I<ffmpeg prefix>/include tests/cuda/test_alpha_convert.cu \
//        -L<ffmpeg prefix>/lib -lavutil -o test_alpha_convert && ./test_alpha_convert
//
// Checked per case: alpha_to_yuva's two entries store the same bytes; colour within one code of the reference (the largest distance from the
// unrounded reference is printed); alpha exact where the depths are equal, the codes 0, 1, 127,
// 128, 254 and 255 among them; alpha 0 gives exactly black and neutral chroma, magenta under it or
// not; Ac is the box mean of alpha; nothing is written outside the picture.
#define AVP_ALPHA_HOST 1
#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <memory>
#include <random>
#include <stdexcept>
#include <string>
#include <vector>
#include "../../src/nodes/hwaccel/alpha_convert.cu"
#include "../../src/nodes/hwaccel/raw_frame_index.hpp"

extern "C" {
#include <libavutil/common.h>
#include <libavutil/imgutils.h>
}

using namespace avp::mixer;

// The compositor's defaults (graphic_color.h keeps them from a kernel build): SDR graphics white
// on an HDR canvas and the HDR peak, in nits.
constexpr float kWhite = 203.f, kPeak = 1000.f;

static void check(cudaError_t result) {
    if (result != cudaSuccess) throw std::runtime_error(cudaGetErrorString(result));
}

struct DeviceBytes {
    uint8_t *data = nullptr;
    size_t size;
    explicit DeviceBytes(size_t bytes): size(bytes) { check(cudaMalloc(&data, bytes)); }
    ~DeviceBytes() { cudaFree(data); }
    DeviceBytes(const DeviceBytes &) = delete;
    DeviceBytes &operator=(const DeviceBytes &) = delete;
};

// A picture of `format` in the layout host_to_cuda stages (RawPictureLayout), its components
// written through libavutil: legal-range colour noise; a band of the alpha codes that must survive
// exactly; a block of alpha 0 over saturated colour (the "trap"); alpha noise elsewhere.
struct Picture {
    AVPixelFormat format;
    const AVPixFmtDescriptor *desc;
    int width, height;
    RawPictureLayout layout;
    std::vector<uint8_t> bytes;
    uint8_t *data[4];
    int linesize[4];

    Picture(AVPixelFormat f, int w, int h, bool premultiplied, std::mt19937 &rng)
        : format(f), desc(av_pix_fmt_desc_get(f)), width(w), height(h), layout(f, w, h), bytes(size_t(layout.frame_size)) {
        for (int p = 0; p < 4; ++p) {
            data[p] = bytes.data() + layout.plane_offset[p];
            linesize[p] = layout.row_bytes[p];
        }
        const bool rgb = desc->flags & AV_PIX_FMT_FLAG_RGB, alpha = desc->flags & AV_PIX_FMT_FLAG_ALPHA;
        for (int c = 0; c < desc->nb_components; ++c) {
            const int depth = desc->comp[c].depth, max = (1 << depth) - 1, unit = 1 << (depth - 8);
            const bool is_alpha = alpha && c == desc->nb_components - 1, chroma = !rgb && (c == 1 || c == 2);
            const int cw = chroma ? AV_CEIL_RSHIFT(w, desc->log2_chroma_w) : w, ch = chroma ? AV_CEIL_RSHIFT(h, desc->log2_chroma_h) : h;
            const int exact[6] = {0, 1, max / 2, max / 2 + 1, max - 1, max};
            std::vector<uint16_t> row(cw);
            for (int y = 0; y < ch; ++y) {
                for (int x = 0; x < cw; ++x) {
                    const bool trap = x >= w / 2 && x < w / 2 + 12 && y >= h / 3;
                    if (is_alpha) row[x] = trap ? 0 : y < 6 ? exact[(x + y) % 6] : rng() % 4 == 0 ? max : rng() % (max + 1);
                    else if (rgb) row[x] = trap ? (c == 1 ? 0 : max) : rng() % (max + 1);
                    else row[x] = (c ? 16 : 16) * unit + rng() % (((c ? 224 : 219) * unit) + 1);
                }
                av_write_image_line2(row.data(), data, linesize, desc, 0, y, c, cw, 2);
            }
        }
        if (!premultiplied || !alpha) return;
        // A premultiplied picture's colour is its straight colour times alpha, in its own codes
        // less their zero: what an encoder of shaped video stores.
        const int ac = desc->nb_components - 1;
        for (int c = 0; c < ac; ++c) {
            const int depth = desc->comp[c].depth, unit = 1 << (depth - 8), amax = (1 << desc->comp[ac].depth) - 1;
            const bool chroma = !rgb && (c == 1 || c == 2);
            const int sw = chroma ? desc->log2_chroma_w : 0, sh = chroma ? desc->log2_chroma_h : 0;
            const int cw = AV_CEIL_RSHIFT(w, sw), ch = AV_CEIL_RSHIFT(h, sh), zero = rgb ? 0 : (c ? 128 : 16) * unit;
            std::vector<uint16_t> row(cw), a(w);
            for (int y = 0; y < ch; ++y) {
                av_read_image_line2(row.data(), const_cast<const uint8_t **>(data), linesize, desc, 0, y, c, cw, 0, 2);
                av_read_image_line2(a.data(), const_cast<const uint8_t **>(data), linesize, desc, 0, y << sh, ac, w, 0, 2);
                for (int x = 0; x < cw; ++x)
                    row[x] = uint16_t(std::lround(zero + (double(row[x]) - zero) * a[std::min(x << sw, w - 1)] / amax));
                av_write_image_line2(row.data(), data, linesize, desc, 0, y, c, cw, 2);
            }
        }
    }
    int code(int c, int x, int y) const {
        uint16_t v;
        av_read_image_line2(&v, const_cast<const uint8_t **>(data), linesize, desc, x, y, c, 1, 0, 2);
        return v;
    }
};

// The key of a key and fill pair: a picture whose luma is the fill's alpha, and how it is read.
struct Key {
    const Picture *picture = nullptr;
    bool full = false;   // luma 0 is clear and the largest code opaque; else 16 and 235 (at 8 bits)
    double alpha(int x, int y) const {
        const int depth = picture->desc->comp[0].depth;
        const double unit = double(1 << (depth - 8)), code = picture->code(0, x, y);
        return full ? code / double((1 << depth) - 1) : std::clamp((code - 16 * unit) / (219 * unit), 0.0, 1.0);
    }
};

// Writes a key's luma: a band of the codes that matter (the ends of both ranges and their
// neighbours), a block that is clear under saturated fill, the whole code range elsewhere, the
// headroom below 16 and above 235 included.
static void writeKeyLuma(Picture &key, std::mt19937 &rng) {
    const int depth = key.desc->comp[0].depth, max = (1 << depth) - 1, unit = 1 << (depth - 8);
    const int codes[8] = {0, 16 * unit, 16 * unit + 1, 125 * unit, 235 * unit - 1, 235 * unit, max, 8 * unit};
    std::vector<uint16_t> row(key.width);
    for (int y = 0; y < key.height; ++y) {
        for (int x = 0; x < key.width; ++x) {
            const bool trap = x >= key.width / 2 && x < key.width / 2 + 12 && y >= key.height / 3;
            row[x] = trap ? (rng() % 2 ? 16 * unit : rng() % (16 * unit + 1)) : y < 6 ? codes[(x + y) % 8]
                   : rng() % 4 == 0 ? 235 * unit : rng() % (max + 1);
        }
        av_write_image_line2(row.data(), key.data, key.linesize, key.desc, 0, y, 0, key.width, 2);
    }
}

// Makes `fill` a shaped fill: its colour, less black and neutral chroma, times the key's alpha (a
// chroma sample by the alpha of its block's first pixel).
static void shapeFill(Picture &fill, const Key &key) {
    const AVPixFmtDescriptor *d = fill.desc;
    for (int c = 0; c < 3; ++c) {
        const int unit = 1 << (d->comp[c].depth - 8), zero = (c ? 128 : 16) * unit;
        const int sw = c ? d->log2_chroma_w : 0, sh = c ? d->log2_chroma_h : 0;
        const int cw = AV_CEIL_RSHIFT(fill.width, sw), ch = AV_CEIL_RSHIFT(fill.height, sh);
        std::vector<uint16_t> row(cw);
        for (int y = 0; y < ch; ++y) {
            av_read_image_line2(row.data(), const_cast<const uint8_t **>(fill.data), fill.linesize, d, 0, y, c, cw, 0, 2);
            for (int x = 0; x < cw; ++x)
                row[x] = uint16_t(std::lround(zero + (double(row[x]) - zero) * key.alpha(std::min(x << sw, fill.width - 1), std::min(y << sh, fill.height - 1))));
            av_write_image_line2(row.data(), fill.data, fill.linesize, d, 0, y, c, cw, 2);
        }
    }
}

struct Colour { AVColorSpace space; AVColorRange range; };
struct Canvas { AVPixelFormat storage; int transfer; };   // bgra, or a canvas format and its transfer

// ---- The reference, in double: the definitions, not the kernel's arithmetic ----
static double pqCode(double nits) {
    const double p = std::pow(std::max(nits, 0.0) / 10000.0, 0.1593017578125);
    return std::pow((0.8359375 + 18.8515625 * p) / (1.0 + 18.6875 * p), 78.84375);
}
struct Ref { double c[3]; double a; };   // bgra: premultiplied R'G'B' 0..255; yuva: shaped Y, Cb, Cr less black/neutral, 8-bit scale

static Ref reference(const Picture &p, const Colour &colour, const Canvas &canvas, bool premultiplied, bool identity, int x, int y,
                     const Key &key = {}) {
    x = std::min(x, p.width - 1), y = std::min(y, p.height - 1);
    const AVPixFmtDescriptor &d = *p.desc;
    const bool rgb = d.flags & AV_PIX_FMT_FLAG_RGB, alpha = d.flags & AV_PIX_FMT_FLAG_ALPHA;
    const int depth = d.comp[0].depth;
    const double unit = double(1 << (depth - 8)), max = double((1 << depth) - 1);
    const int cx = rgb ? x : x >> d.log2_chroma_w, cy = rgb ? y : y >> d.log2_chroma_h;
    const double v[3] = {double(p.code(0, x, y)), double(p.code(1, cx, cy)), double(p.code(2, cx, cy))};
    Ref out{};
    out.a = key.picture ? key.alpha(x, y)
          : alpha ? p.code(d.nb_components - 1, x, y) / double((1 << d.comp[d.nb_components - 1].depth) - 1) : 1.0;
    if (out.a <= 0) return out;
    premultiplied = premultiplied && (alpha || key.picture);
    if (canvas.storage != AV_PIX_FMT_BGRA && identity) {
        const double zero[3] = {16 * unit, 128 * unit, 128 * unit};
        for (int c = 0; c < 3; ++c) out.c[c] = (v[c] - zero[c]) / unit * (premultiplied ? 1.0 : out.a);
        return out;
    }
    double c[3];   // R'G'B' at 0..255, in the picture's alpha convention
    if (rgb) {
        for (int i = 0; i < 3; ++i) c[i] = v[i] * 255.0 / max;
    } else {
        const AVLumaCoefficients *k = av_csp_luma_coeffs_from_avcsp(
            colour.space != AVCOL_SPC_UNSPECIFIED ? colour.space : p.height >= 720 ? AVCOL_SPC_BT709 : AVCOL_SPC_SMPTE170M);
        const double kr = av_q2d(k->cr), kb = av_q2d(k->cb), kg = 1 - kr - kb;
        const bool full = colour.range == AVCOL_RANGE_JPEG;
        const double yn = full ? v[0] / max : (v[0] - 16 * unit) / (219 * unit);
        const double cb = (v[1] - 128 * unit) / (full ? max : 224 * unit), cr = (v[2] - 128 * unit) / (full ? max : 224 * unit);
        const double r = yn + 2 * (1 - kr) * cr, b = yn + 2 * (1 - kb) * cb;
        c[0] = 255 * r, c[1] = 255 * (yn - kr * r - kb * b) / kg, c[2] = 255 * b;
    }
    if (canvas.storage == AV_PIX_FMT_BGRA) {
        for (int i = 0; i < 3; ++i) out.c[i] = c[i] * (premultiplied ? 1.0 : out.a);
        return out;
    }
    for (int i = 0; i < 3; ++i) c[i] = std::clamp(premultiplied ? c[i] / out.a : c[i], 0.0, 255.0);
    double luma, cb, cr;
    if (canvas.transfer == 2) {   // SDR canvas: BT.709, limited range
        const double yy = 0.2126 * c[0] + 0.7152 * c[1] + 0.0722 * c[2];
        luma = 16 + 219.0 / 255 * yy;
        cb = 128 + 224.0 / 255 * (c[2] - yy) / 1.8556;
        cr = 128 + 224.0 / 255 * (c[0] - yy) / 1.5748;
    } else {                      // PQ canvas: SDR graphics at `white` nits, BT.2020
        double lin[3], wide[3];
        for (int i = 0; i < 3; ++i) lin[i] = std::pow(c[i] / 255.0, 2.4) * double(kWhite);
        wide[0] = 0.627404 * lin[0] + 0.329283 * lin[1] + 0.043313 * lin[2];
        wide[1] = 0.069097 * lin[0] + 0.919540 * lin[1] + 0.011362 * lin[2];
        wide[2] = 0.016391 * lin[0] + 0.088013 * lin[1] + 0.895595 * lin[2];
        for (int i = 0; i < 3; ++i) wide[i] = 255 * pqCode(wide[i]);
        const double yy = 0.2627 * wide[0] + 0.6780 * wide[1] + 0.0593 * wide[2];
        luma = 16 + 219.0 / 255 * yy;
        cb = 128 + 224.0 / 255 * (wide[2] - yy) / 1.8814;
        cr = 128 + 224.0 / 255 * (wide[0] - yy) / 1.4746;
    }
    out.c[0] = out.a * (luma - 16), out.c[1] = out.a * (cb - 128), out.c[2] = out.a * (cr - 128);
    return out;
}

struct Worst { double colour = 0, alpha = 0, colour_sum = 0; long samples = 0; };

static void fail(const std::string &what, const std::string &where) { throw std::runtime_error(where + ": " + what); }

// One conversion checked whole. Returns the largest distances from the unrounded reference.
// `key_format`: the picture is the fill of a key and fill pair whose key is a picture of that format.
static Worst run(AVPixelFormat format, int width, int height, const Colour &colour, const Canvas &canvas,
                 bool premultiplied, bool interlaced, std::mt19937 &rng, AVPixelFormat key_format = AV_PIX_FMT_NONE,
                 bool key_full = false) {
    const std::string where = std::string(av_get_pix_fmt_name(format)) + " " + std::to_string(width) + "x" + std::to_string(height) +
        " to " + av_get_pix_fmt_name(canvas.storage) + (canvas.transfer == 1 ? " pq" : canvas.transfer == 2 ? " sdr" : " hlg") +
        (premultiplied ? " premultiplied" : " straight") + (interlaced ? " interlaced" : "") +
        (colour.range == AVCOL_RANGE_JPEG ? " full" : "") + (colour.space == AVCOL_SPC_SMPTE170M ? " bt601" : "") +
        (key_format == AV_PIX_FMT_NONE ? "" : std::string(" keyed by ") + av_get_pix_fmt_name(key_format) + (key_full ? " full" : " limited"));
    if (!alphaFamily(format)) fail(alphaFormatProblem(format, "test"), where);
    Picture picture(format, width, height, premultiplied, rng);
    std::unique_ptr<Picture> key_picture;
    std::unique_ptr<DeviceBytes> key_staged;
    Key key;
    if (key_format != AV_PIX_FMT_NONE) {
        if (const std::string problem = alphaKeyProblem(key_format, "test"); !problem.empty()) fail(problem, where);
        key_picture = std::make_unique<Picture>(key_format, width, height, false, rng);
        writeKeyLuma(*key_picture, rng);
        key = {key_picture.get(), key_full};
        if (premultiplied) shapeFill(picture, key);
        key_staged = std::make_unique<DeviceBytes>(key_picture->bytes.size());
        check(cudaMemcpy(key_staged->data, key_picture->bytes.data(), key_picture->bytes.size(), cudaMemcpyHostToDevice));
    }
    DeviceBytes staged(picture.bytes.size());
    check(cudaMemcpy(staged.data, picture.bytes.data(), picture.bytes.size(), cudaMemcpyHostToDevice));
    AvpAlphaReader reader = alphaReader(format, width, height, colour.space, colour.range, premultiplied);
    for (int p = 0; p < 4; ++p) {
        reader.plane[p] = reinterpret_cast<unsigned long long>(staged.data + picture.layout.plane_offset[p]);
        reader.pitch[p] = picture.layout.row_bytes[p];
    }
    if (key.picture) {
        alphaKeyReader(reader, key_format, key_full, premultiplied);
        reader.key_plane = reinterpret_cast<unsigned long long>(key_staged->data + key_picture->layout.plane_offset[0]);
        reader.key_pitch = key_picture->layout.row_bytes[0];
    }
    const bool bgra = canvas.storage == AV_PIX_FMT_BGRA;
    AvpAlphaTarget target = alphaTarget(canvas.storage, canvas.transfer, kWhite, kPeak, interlaced);
    if (!bgra) alphaIdentity(reader, target);
    // Target planes with a padded pitch and a guard row, filled with a byte no conversion writes
    // everywhere, so a write outside the picture shows.
    const int bytes = bgra ? 4 : target.bytes, chroma_rows = bgra ? 0 : (height + (1 << target.log2_ch) - 1) >> target.log2_ch;
    const int chroma_w = (width + 1) / 2;
    const int plane_w[4] = {width, bgra ? 0 : chroma_w * 2, bgra ? 0 : width, bgra ? 0 : chroma_w};
    const int plane_h[4] = {height, chroma_rows, bgra ? 0 : height, chroma_rows};
    std::vector<std::vector<uint8_t>> host(4);
    std::vector<std::unique_ptr<DeviceBytes>> device(4);
    for (int p = 0; p < 4; ++p) {
        if (!plane_w[p]) continue;
        target.pitch[p] = (plane_w[p] * bytes + 63) / 64 * 64 + 64;
        host[p].assign(size_t(target.pitch[p]) * (plane_h[p] + 1), 0xa5);
        device[p] = std::make_unique<DeviceBytes>(host[p].size());
        check(cudaMemcpy(device[p]->data, host[p].data(), host[p].size(), cudaMemcpyHostToDevice));
        target.plane[p] = reinterpret_cast<unsigned long long>(device[p]->data);
    }
    unsigned gx, gy;
    alphaGrid(width, height, bgra ? 0 : target.log2_ch, gx, gy);
    if (bgra) alpha_to_bgra<<<dim3(gx, gy), dim3(kAlphaBlockX, kAlphaBlockY)>>>(reader, target);
    else alphaToYuva(dim3(gx, gy), dim3(kAlphaBlockX, kAlphaBlockY), reader, target);
    check(cudaGetLastError());
    check(cudaDeviceSynchronize());
    for (int p = 0; p < 4; ++p) {
        if (!plane_w[p]) continue;
        check(cudaMemcpy(host[p].data(), device[p]->data, host[p].size(), cudaMemcpyDeviceToHost));
        for (int y = 0; y <= plane_h[p]; ++y)
            for (int x = y < plane_h[p] ? plane_w[p] * bytes : 0; x < target.pitch[p]; ++x)
                if (host[p][size_t(y) * target.pitch[p] + x] != 0xa5) fail("a write outside plane " + std::to_string(p), where);
    }
    if (!bgra) {   // alpha_to_yuva's other entry, into planes filled as before, stores the same bytes everywhere
        for (int p = 0; p < 4; ++p)
            if (plane_w[p]) check(cudaMemset(device[p]->data, 0xa5, host[p].size()));
        alphaToYuva(dim3(gx, gy), dim3(kAlphaBlockX, kAlphaBlockY), reader, target, true);
        check(cudaGetLastError());
        check(cudaDeviceSynchronize());
        std::vector<uint8_t> other;
        for (int p = 0; p < 4; ++p) {
            if (!plane_w[p]) continue;
            other.resize(host[p].size());
            check(cudaMemcpy(other.data(), device[p]->data, other.size(), cudaMemcpyDeviceToHost));
            if (other != host[p]) fail("alpha_to_yuva and alpha_to_yuva_hdr differ in plane " + std::to_string(p), where);
        }
    }
    const AVPixFmtDescriptor &d = *picture.desc;
    const bool has_alpha = d.flags & AV_PIX_FMT_FLAG_ALPHA;
    const int source_alpha_depth = has_alpha ? d.comp[d.nb_components - 1].depth : 0;
    // Alpha is exact where nothing rescales it: no alpha at all, alpha of the target's depth, or a
    // full-range key of the target's depth (a limited-range key is always rescaled).
    const auto exact_alpha = [&](int depth) {
        return key.picture ? key_full && key_picture->desc->comp[0].depth == depth : !has_alpha || source_alpha_depth == depth;
    };
    Worst worst;
    const auto at = [&](int p, int y, int index) {
        const uint8_t *s = &host[p][size_t(y) * target.pitch[p] + size_t(index) * (bgra ? 1 : target.bytes)];
        if (bgra || target.bytes == 1) return int(*s);
        uint16_t word;
        std::memcpy(&word, s, 2);
        if (word & ((1 << target.shift) - 1)) fail("low bits set", where);
        return int(word >> target.shift);
    };
    const auto colour_check = [&](int got, double want, double limit, const char *what, int x, int y) {
        const double clamped = std::clamp(want, 0.0, limit), off = std::fabs(got - clamped);
        worst.colour = std::max(worst.colour, off);
        worst.colour_sum += off;
        ++worst.samples;
        // Within one code of the rounded reference: at most 1.5 from the unrounded one, and float
        // arithmetic is expected to stay near 0.5.
        if (std::fabs(got - std::floor(clamped + 0.5)) > 1)
            fail(std::string(what) + " " + std::to_string(got) + " for " + std::to_string(want) + " at " + std::to_string(x) + "," + std::to_string(y), where);
    };
    const auto alpha_check = [&](int got, double a, int depth, bool exact, const char *what, int x, int y) {
        const double want = a * ((1 << depth) - 1), off = std::fabs(got - want);
        worst.alpha = std::max(worst.alpha, off);
        if (exact ? got != std::lround(want) : off > 0.5 + 1e-3)
            fail(std::string(what) + " " + std::to_string(got) + " for " + std::to_string(want) + " at " + std::to_string(x) + "," + std::to_string(y), where);
    };
    if (bgra) {
        for (int y = 0; y < height; ++y)
            for (int x = 0; x < width; ++x) {
                const Ref r = reference(picture, colour, canvas, premultiplied, false, x, y, key);
                const int got[4] = {at(0, y, x * 4 + 2), at(0, y, x * 4 + 1), at(0, y, x * 4), at(0, y, x * 4 + 3)};
                if (r.a <= 0 && (got[0] | got[1] | got[2] | got[3])) fail("colour under alpha 0", where);
                for (int c = 0; c < 3; ++c) colour_check(got[c], r.c[c], 255, "colour", x, y);
                alpha_check(got[3], r.a, 8, exact_alpha(8), "alpha", x, y);
            }
        return worst;
    }
    const double scale = double(1 << (target.depth - 8)), limit = double((1 << target.depth) - 1);
    const int rows = 1 << target.log2_ch;
    for (int y = 0; y < height; ++y)
        for (int x = 0; x < width; ++x) {
            const Ref r = reference(picture, colour, canvas, premultiplied, target.identity, x, y, key);
            if (r.a <= 0 && at(0, y, x) != int(16 * scale)) fail("luma under alpha 0 is not black", where);
            colour_check(at(0, y, x), (16 + r.c[0]) * scale, limit, "luma", x, y);
            alpha_check(at(2, y, x), r.a, target.depth, exact_alpha(target.depth), "A", x, y);
        }
    for (int cy = 0; cy < chroma_rows; ++cy) {
        // The picture rows of this chroma row: of one field when interlaced (4:2:0 only).
        int first = cy, second = cy;
        if (rows == 2) {
            const int fields = interlaced ? 1 : 0;
            first = cy * 2 - (fields & cy);
            second = first + 1 + fields < height ? first + 1 + fields : first;
            if (first >= height) continue;
        }
        for (int cx = 0; cx < chroma_w; ++cx) {
            double sum[3] = {}, alpha = 0;
            for (int r = 0; r < rows; ++r)
                for (int i = 0; i < 2; ++i) {
                    const Ref ref = reference(picture, colour, canvas, premultiplied, target.identity, cx * 2 + i, r ? second : first, key);
                    sum[1] += ref.c[1], sum[2] += ref.c[2], alpha += ref.a;
                }
            const double n = 2.0 * rows;
            if (alpha <= 0 && (at(1, cy, cx * 2) != int(128 * scale) || at(1, cy, cx * 2 + 1) != int(128 * scale) || at(3, cy, cx)))
                fail("chroma under alpha 0 is not neutral", where);
            colour_check(at(1, cy, cx * 2), (128 + sum[1] / n) * scale, limit, "Cb", cx, cy);
            colour_check(at(1, cy, cx * 2 + 1), (128 + sum[2] / n) * scale, limit, "Cr", cx, cy);
            alpha_check(at(3, cy, cx), alpha / n, target.depth, false, "Ac", cx, cy);
        }
    }
    return worst;
}

int main() try {
    std::mt19937 rng(20261127);
    const AVPixelFormat packed[] = {AV_PIX_FMT_RGBA, AV_PIX_FMT_BGRA, AV_PIX_FMT_ARGB, AV_PIX_FMT_ABGR,
                                    AV_PIX_FMT_RGB0, AV_PIX_FMT_BGR0, AV_PIX_FMT_0RGB, AV_PIX_FMT_0BGR};
    const AVPixelFormat yuv[] = {AV_PIX_FMT_YUVA420P, AV_PIX_FMT_YUVA422P, AV_PIX_FMT_YUVA444P,
                                 AV_PIX_FMT_YUVA420P9LE, AV_PIX_FMT_YUVA420P10LE, AV_PIX_FMT_YUVA422P10BE,
                                 AV_PIX_FMT_YUVA444P10LE, AV_PIX_FMT_YUVA444P10BE, AV_PIX_FMT_YUVA422P12LE,
                                 AV_PIX_FMT_YUVA444P12LE, AV_PIX_FMT_YUVA444P12BE, AV_PIX_FMT_YUVA420P16LE,
                                 AV_PIX_FMT_YUVA444P16LE, AV_PIX_FMT_YUVA444P16BE,
                                 AV_PIX_FMT_YUV420P, AV_PIX_FMT_YUV444P10LE, AV_PIX_FMT_UYVY422, AV_PIX_FMT_YUYV422,
                                 // What a GPU decoder makes: the fill of a key and fill pair.
                                 AV_PIX_FMT_NV12, AV_PIX_FMT_NV16, AV_PIX_FMT_P010LE, AV_PIX_FMT_P210LE};
    // Key and fill pairs: {fill, key, the key's luma is full range}.
    struct Pair { AVPixelFormat fill, key; bool full; };
    const Pair pairs[] = {{AV_PIX_FMT_NV12, AV_PIX_FMT_NV12, false}, {AV_PIX_FMT_NV12, AV_PIX_FMT_NV12, true},
                          {AV_PIX_FMT_P010LE, AV_PIX_FMT_P010LE, false}, {AV_PIX_FMT_P010LE, AV_PIX_FMT_NV12, true},
                          {AV_PIX_FMT_NV12, AV_PIX_FMT_P010LE, false}, {AV_PIX_FMT_NV16, AV_PIX_FMT_GRAY8, false},
                          {AV_PIX_FMT_YUV420P, AV_PIX_FMT_YUV420P, false}};
    const Canvas canvases[] = {{AV_PIX_FMT_BGRA, 2}, {AV_PIX_FMT_NV12, 2}, {AV_PIX_FMT_NV16, 2}, {AV_PIX_FMT_P010LE, 2},
                               {AV_PIX_FMT_P210LE, 2}, {AV_PIX_FMT_P010LE, 1}, {AV_PIX_FMT_P210LE, 1},
                               {AV_PIX_FMT_NV12, 1}, {AV_PIX_FMT_NV16, 1}};
    const int sizes[][2] = {{64, 36}, {51, 37}, {258, 19}};
    const Colour bt709{AVCOL_SPC_BT709, AVCOL_RANGE_MPEG};
    int cases = 0;
    Worst total;
    std::vector<std::pair<std::string, Worst>> per_canvas;   // in the order of `canvases`
    const auto add = [&](AVPixelFormat format, const int *size, const Colour &colour, const Canvas &canvas, bool premultiplied, bool interlaced,
                         AVPixelFormat key = AV_PIX_FMT_NONE, bool key_full = false) {
        const Worst w = run(format, size[0], size[1], colour, canvas, premultiplied, interlaced, rng, key, key_full);
        total.colour = std::max(total.colour, w.colour);
        total.alpha = std::max(total.alpha, w.alpha);
        total.samples += w.samples;
        const std::string name = std::string(av_get_pix_fmt_name(canvas.storage)) + (canvas.transfer == 2 ? " sdr" : canvas.transfer == 1 ? " pq" : " hlg");
        if (per_canvas.empty() || per_canvas.back().first != name) per_canvas.push_back({name, {}});
        Worst &c = per_canvas.back().second;
        c.colour = std::max(c.colour, w.colour), c.alpha = std::max(c.alpha, w.alpha);
        c.colour_sum += w.colour_sum, c.samples += w.samples;
        ++cases;
    };
    for (const Canvas &canvas : canvases)
        for (const int *size : sizes)
            for (const bool premultiplied : {false, true}) {
                for (const AVPixelFormat format : packed) add(format, size, bt709, canvas, premultiplied, false);
                for (const AVPixelFormat format : yuv) {
                    add(format, size, bt709, canvas, premultiplied, false);
                    // Other matrices and ranges go through R'G'B' instead of the code rescale.
                    add(format, size, {AVCOL_SPC_SMPTE170M, AVCOL_RANGE_MPEG}, canvas, premultiplied, false);
                    add(format, size, {AVCOL_SPC_UNSPECIFIED, AVCOL_RANGE_JPEG}, canvas, premultiplied, false);
                }
                for (const Pair &pair : pairs) {
                    add(pair.fill, size, bt709, canvas, premultiplied, false, pair.key, pair.full);
                    // A fill of another matrix goes through R'G'B'.
                    add(pair.fill, size, {AVCOL_SPC_SMPTE170M, AVCOL_RANGE_MPEG}, canvas, premultiplied, false, pair.key, pair.full);
                }
                // Interlaced frames: a 4:2:0 canvas takes each chroma row from one field.
                if (canvas.storage == AV_PIX_FMT_NV12 || canvas.storage == AV_PIX_FMT_P010LE)
                    for (const AVPixelFormat format : {AV_PIX_FMT_ARGB, AV_PIX_FMT_YUVA444P10LE, AV_PIX_FMT_YUVA420P})
                        add(format, size, bt709, canvas, premultiplied, true);
            }
    // Layouts outside the families are refused by name: paletted PNG, and those without a family yet.
    for (const AVPixelFormat format : {AV_PIX_FMT_PAL8, AV_PIX_FMT_RGBA64BE, AV_PIX_FMT_YA8, AV_PIX_FMT_GBRAP,
                                       AV_PIX_FMT_GBRAPF32LE, AV_PIX_FMT_MONOBLACK}) {
        const std::string problem = alphaFormatProblem(format, "alpha input logo");
        if (alphaFamily(format) || problem.find(std::string("pixel format ") + av_get_pix_fmt_name(format) + " has no alpha reader") == std::string::npos)
            throw std::runtime_error(std::string("not refused by name: ") + av_get_pix_fmt_name(format));
    }
    // A key's luma must be a plane of its own: packed pictures and big-endian words are refused by name.
    for (const AVPixelFormat format : {AV_PIX_FMT_BGRA, AV_PIX_FMT_UYVY422, AV_PIX_FMT_YUV420P10BE})
        if (alphaKeyProblem(format, "alpha input logo").find(std::string("pixel format ") + av_get_pix_fmt_name(format) + " cannot be a key") == std::string::npos)
            throw std::runtime_error(std::string("accepted as a key: ") + av_get_pix_fmt_name(format));
    for (const auto &[name, w] : per_canvas)
        std::printf("  %-11s colour worst %.3f, mean %.3f codes from the unrounded reference; alpha worst %.3f\n", name.c_str(), w.colour,
                    w.colour_sum / w.samples, w.alpha);
    std::printf("PASS: %d conversions, %ld colour samples; worst distance from the unrounded reference: colour %.3f, alpha %.3f codes\n",
                cases, total.samples, total.colour, total.alpha);
    return 0;
} catch (const std::exception &e) {
    std::fprintf(stderr, "FAIL: %s\n", e.what());
    return 1;
}
