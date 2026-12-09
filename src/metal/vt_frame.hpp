#pragma once
// VideoToolbox frames: an IOSurface-backed CVPixelBuffer carried on the existing av::VideoFrame,
// so the graph's av::VideoFrame edges and the mixer control plane stay unchanged. The pixel buffer
// sits in data[3], FFmpeg's VideoToolbox convention; the frame's buffer releases it.
#ifdef __APPLE__

#include <CoreVideo/CoreVideo.h>
#include <IOSurface/IOSurface.h>
#include <avcpp/frame.h>

namespace avp::metal {

// Retains `buffer` and wraps it in an AV_PIX_FMT_VIDEOTOOLBOX frame with `sw_format` storage.
av::VideoFrame frameFromPixelBuffer(CVPixelBufferRef buffer, AVPixelFormat sw_format, int width,
                                    int height);

// The frame's CVPixelBuffer, or nullptr when it is not a VideoToolbox frame.
CVPixelBufferRef pixelBufferFromFrame(const av::VideoFrame &frame);

// Retains `surface` (through a CVPixelBuffer) and wraps it in a VideoToolbox frame.
av::VideoFrame frameFromIOSurface(IOSurfaceRef surface, AVPixelFormat sw_format, int width,
                                  int height);

// The CVPixelBuffer format for a storage format, or 0 when it has none.
OSType cvPixelFormat(AVPixelFormat sw_format);

}  // namespace avp::metal

#endif
