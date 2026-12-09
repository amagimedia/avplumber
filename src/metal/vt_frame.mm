#include "vt_frame.hpp"

#include <CoreFoundation/CoreFoundation.h>

extern "C" {
#include <libavutil/buffer.h>
#include <libavutil/hwcontext.h>
}

#include <map>
#include <mutex>
#include <tuple>

namespace avp::metal {
namespace {

void releasePixelBuffer(void *opaque, uint8_t *) {
    if (opaque) CFRelease(static_cast<CFTypeRef>(opaque));
}

// One VideoToolbox device for the process, and a frames context per storage description. The
// frames themselves are the caller's CVPixelBuffers; the context only tells VideoParameters and
// filters what the storage is.
AVBufferRef *deviceRef() {
    static AVBufferRef *device = nullptr;
    static std::once_flag once;
    std::call_once(once, [] {
        if (av_hwdevice_ctx_create(&device, AV_HWDEVICE_TYPE_VIDEOTOOLBOX, nullptr, nullptr, 0) < 0)
            device = nullptr;
    });
    return device;
}

AVBufferRef *framesRef(AVPixelFormat sw_format, int width, int height) {
    AVBufferRef *device = deviceRef();
    if (device == nullptr) return nullptr;
    static std::mutex mutex;
    static std::map<std::tuple<int, int, int>, AVBufferRef *> cache;
    const std::tuple<int, int, int> key{int(sw_format), width, height};
    std::lock_guard<std::mutex> lock(mutex);
    const auto it = cache.find(key);
    if (it != cache.end()) return it->second;
    AVBufferRef *frames = av_hwframe_ctx_alloc(device);
    if (frames == nullptr) return nullptr;
    auto *context = reinterpret_cast<AVHWFramesContext *>(frames->data);
    context->format = AV_PIX_FMT_VIDEOTOOLBOX;
    context->sw_format = sw_format;
    context->width = width;
    context->height = height;
    if (av_hwframe_ctx_init(frames) < 0) {
        av_buffer_unref(&frames);
        return nullptr;
    }
    cache.emplace(key, frames);
    return frames;
}

}  // namespace

OSType cvPixelFormat(AVPixelFormat sw_format) {
    switch (sw_format) {
        case AV_PIX_FMT_BGRA: return kCVPixelFormatType_32BGRA;
        case AV_PIX_FMT_NV12: return kCVPixelFormatType_420YpCbCr8BiPlanarVideoRange;
        case AV_PIX_FMT_P010LE: return kCVPixelFormatType_420YpCbCr10BiPlanarVideoRange;
        default: return 0;
    }
}

av::VideoFrame frameFromPixelBuffer(CVPixelBufferRef buffer, AVPixelFormat sw_format, int width,
                                    int height) {
    if (buffer == nullptr) return {};
    av::VideoFrame frame;
    frame.raw()->format = AV_PIX_FMT_VIDEOTOOLBOX;
    frame.raw()->width = width;
    frame.raw()->height = height;
    CFRetain(buffer);
    frame.raw()->data[3] = reinterpret_cast<uint8_t *>(buffer);
    frame.raw()->buf[0] = av_buffer_create(nullptr, 0, releasePixelBuffer, buffer, 0);
    if (frame.raw()->buf[0] == nullptr) {
        CFRelease(buffer);
        return {};
    }
    if (AVBufferRef *frames = framesRef(sw_format, width, height))
        frame.raw()->hw_frames_ctx = av_buffer_ref(frames);
    frame.setComplete(true);
    return frame;
}

CVPixelBufferRef pixelBufferFromFrame(const av::VideoFrame &frame) {
    if (frame.raw() == nullptr || frame.raw()->format != AV_PIX_FMT_VIDEOTOOLBOX) return nullptr;
    return reinterpret_cast<CVPixelBufferRef>(frame.raw()->data[3]);
}

av::VideoFrame frameFromIOSurface(IOSurfaceRef surface, AVPixelFormat sw_format, int width,
                                  int height) {
    if (surface == nullptr) return {};
    const OSType format = cvPixelFormat(sw_format);
    if (format == 0) return {};
    NSDictionary *attributes = @{
        (id)kCVPixelBufferPixelFormatTypeKey: @(format),
        (id)kCVPixelBufferMetalCompatibilityKey: @YES,
    };
    CVPixelBufferRef buffer = nullptr;
    if (CVPixelBufferCreateWithIOSurface(kCFAllocatorDefault, surface,
                                         (__bridge CFDictionaryRef)attributes,
                                         &buffer) != kCVReturnSuccess ||
        buffer == nullptr)
        return {};
    av::VideoFrame frame = frameFromPixelBuffer(buffer, sw_format, width, height);
    CFRelease(buffer);
    return frame;
}

}  // namespace avp::metal
