#pragma once
// A CVPixelBufferPool of Metal-compatible, IOSurface-backed render targets. The frames it hands
// out are VideoToolbox frames, so the compositor's output and iosurface_sink share the same
// surface without a copy.
#ifdef __APPLE__

#include <CoreVideo/CoreVideo.h>
#include <avcpp/frame.h>

namespace avp::metal {

class MetalFramePool {
public:
    MetalFramePool(int width, int height, AVPixelFormat sw_format);
    ~MetalFramePool();
    MetalFramePool(const MetalFramePool &) = delete;
    MetalFramePool &operator=(const MetalFramePool &) = delete;

    // An empty frame when the pool cannot give another buffer.
    av::VideoFrame acquire();

private:
    CVPixelBufferPoolRef pool_ = nullptr;
    int width_ = 0;
    int height_ = 0;
    AVPixelFormat sw_format_ = AV_PIX_FMT_NONE;
};

}  // namespace avp::metal

#endif
