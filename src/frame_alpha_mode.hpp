#pragma once
// AVFrame.alpha_mode and enum AVAlphaMode arrived in libavutil 60.11.100 (FFmpeg's APIchanges,
// 2025-09-02). Older libavutil has no field to store whether a frame's colour is premultiplied.
extern "C" {
#include <libavutil/version.h>
}

#if LIBAVUTIL_VERSION_INT >= AV_VERSION_INT(60, 11, 100)
#define AVP_HAVE_FRAME_ALPHA_MODE 1
#else
#define AVP_HAVE_FRAME_ALPHA_MODE 0
#endif
