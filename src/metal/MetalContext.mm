#include "MetalContext.hpp"

#include <stdexcept>

namespace avp::metal {

MetalContext::MetalContext() {
    device_ = MTLCreateSystemDefaultDevice();
    if (device_ == nil) throw std::runtime_error("MetalContext: no Metal device");
    queue_ = [device_ newCommandQueue];
    if (queue_ == nil) throw std::runtime_error("MetalContext: cannot create a command queue");
    if (CVMetalTextureCacheCreate(kCFAllocatorDefault, nullptr, device_, nullptr, &texture_cache_) !=
        kCVReturnSuccess) {
        texture_cache_ = nullptr;
        throw std::runtime_error("MetalContext: cannot create the texture cache");
    }
}

// Pre-shutdown hooks run before NodeManager::shutdown(), so a compositor thread may still be
// drawing (CVMetalTextureCacheCreateTextureFromImage) when they fire. Releasing the cache there
// crashes the draw: keep the context alive until the destructor, after every node thread joined.
MetalContext::~MetalContext() {
    if (texture_cache_ != nullptr) {
        CVMetalTextureCacheFlush(texture_cache_, 0);
        CFRelease(texture_cache_);
        texture_cache_ = nullptr;
    }
    library_ = nil;
    [queue_ release];
    queue_ = nil;
    [device_ release];
    device_ = nil;
}

void MetalContext::shutdown() {}

}  // namespace avp::metal
