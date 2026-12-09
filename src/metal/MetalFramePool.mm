#include "MetalFramePool.hpp"

#include "vt_frame.hpp"

#include <stdexcept>

namespace avp::metal {

MetalFramePool::MetalFramePool(int width, int height, AVPixelFormat sw_format)
    : width_(width), height_(height), sw_format_(sw_format) {
    const OSType format = cvPixelFormat(sw_format);
    if (format == 0) throw std::runtime_error("MetalFramePool: unsupported storage format");
    NSDictionary *attributes = @{
        (id)kCVPixelBufferPixelFormatTypeKey: @(format),
        (id)kCVPixelBufferWidthKey: @(width),
        (id)kCVPixelBufferHeightKey: @(height),
        (id)kCVPixelBufferMetalCompatibilityKey: @YES,
        (id)kCVPixelBufferIOSurfacePropertiesKey: @{},
    };
    if (CVPixelBufferPoolCreate(kCFAllocatorDefault, nullptr,
                                (__bridge CFDictionaryRef)attributes, &pool_) != kCVReturnSuccess)
        throw std::runtime_error("MetalFramePool: cannot create the pixel buffer pool");
}

MetalFramePool::~MetalFramePool() {
    if (pool_ != nullptr) CVPixelBufferPoolRelease(pool_);
}

av::VideoFrame MetalFramePool::acquire() {
    CVPixelBufferRef buffer = nullptr;
    if (CVPixelBufferPoolCreatePixelBuffer(kCFAllocatorDefault, pool_, &buffer) != kCVReturnSuccess ||
        buffer == nullptr)
        return {};
    av::VideoFrame frame = frameFromPixelBuffer(buffer, sw_format_, width_, height_);
    CFRelease(buffer);
    return frame;
}

}  // namespace avp::metal
