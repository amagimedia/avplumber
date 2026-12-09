#pragma once
// Static HDR metadata (mastering display + content light level) on a codec context,
// so encoders such as hevc_nvenc emit the HDR10 SEIs. libavcodec 61.2 keeps it as
// decoded frame side data; older libavcodec keeps the same payloads as packet side
// data on coded_side_data. This only serialises the values it is given; the color
// numbers live with the color contracts in the Python layer (pyplumber.mixer.color).
#include <cmath>
#include "util.hpp"
extern "C" {
#include <libavcodec/avcodec.h>
#include <libavutil/mastering_display_metadata.h>
#include <libavutil/mem.h>
}

// hdr_metadata: {"primaries": [[rx,ry],[gx,gy],[bx,by]], "white_point": [wx,wy],
//                "max_luminance": nits, "min_luminance": nits, "max_cll": nits, "max_fall": nits}
inline size_t masteringDisplayBytes() {
#if LIBAVUTIL_VERSION_INT >= AV_VERSION_INT(59, 15, 100)
    size_t size = 0;
    av_free(av_mastering_display_metadata_alloc_size(&size));
    return size;
#else
    // alloc_size is lavu 59.15. Until then the allocator is av_mallocz of the public struct.
    return sizeof(AVMasteringDisplayMetadata);
#endif
}

inline size_t contentLightBytes() {
    size_t size = 0;
    av_free(av_content_light_metadata_alloc(&size));
    return size;
}

// libavcodec 61.2 (FFmpeg 7) stores static frame side data on the context. Older
// libavcodec stores the same structs as packet side data.
inline uint8_t *addHdrSideData(AVCodecContext *ctx, bool mastering, size_t size) {
#if LIBAVCODEC_VERSION_INT >= AV_VERSION_INT(61, 2, 100)
    AVFrameSideData *sd = av_frame_side_data_new(
        &ctx->decoded_side_data, &ctx->nb_decoded_side_data,
        mastering ? AV_FRAME_DATA_MASTERING_DISPLAY_METADATA : AV_FRAME_DATA_CONTENT_LIGHT_LEVEL,
        size, 0);
    return sd ? sd->data : nullptr;
#else
    AVPacketSideData *sd = av_packet_side_data_new(
        &ctx->coded_side_data, &ctx->nb_coded_side_data,
        mastering ? AV_PKT_DATA_MASTERING_DISPLAY_METADATA : AV_PKT_DATA_CONTENT_LIGHT_LEVEL,
        size, 0);
    return sd ? sd->data : nullptr;
#endif
}

inline void attachHdrMetadata(AVCodecContext *ctx, const Parameters &md) {
    // Fixed 1/50000 and 1/10000 grids as the HDR10 SEI requires; av_d2q would pick any denominator.
    auto q = [](double v, int den) { return av_make_q((int)std::lround(v * den), den); };
    for (const char *key : {"primaries", "white_point", "max_luminance", "min_luminance", "max_cll", "max_fall"})
        if (!md.contains(key)) throw Error(std::string("hdr_metadata: missing ") + key);
    const auto &prim = md.at("primaries");
    const auto &white = md.at("white_point");
    if (!prim.is_array() || prim.size() != 3 || !white.is_array() || white.size() != 2)
        throw Error("hdr_metadata: primaries must be three [x, y] pairs and white_point one [x, y] pair");
    auto *mdm = reinterpret_cast<AVMasteringDisplayMetadata *>(addHdrSideData(ctx, true, masteringDisplayBytes()));
    if (!mdm) throw Error("hdr_metadata: cannot allocate mastering display metadata");
    for (int i = 0; i < 3; i++)
        for (int j = 0; j < 2; j++)
            mdm->display_primaries[i][j] = q(prim[i][j].get<double>(), 50000);   // chromaticity in 1/50000
    mdm->white_point[0] = q(white[0].get<double>(), 50000);
    mdm->white_point[1] = q(white[1].get<double>(), 50000);
    mdm->max_luminance = q(md.at("max_luminance").get<double>(), 10000);        // nits in 1/10000
    mdm->min_luminance = q(md.at("min_luminance").get<double>(), 10000);
    mdm->has_primaries = mdm->has_luminance = 1;
    auto *cll = reinterpret_cast<AVContentLightMetadata *>(addHdrSideData(ctx, false, contentLightBytes()));
    if (!cll) throw Error("hdr_metadata: cannot allocate content light level metadata");
    cll->MaxCLL = md.at("max_cll").get<unsigned>();
    cll->MaxFALL = md.at("max_fall").get<unsigned>();
}
