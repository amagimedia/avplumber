#pragma once
// The instance's Metal device, command queue and CVMetalTextureCache. Shared by every Metal node
// through InstanceSharedObjects<MetalContext>::get(instance, "metal").
#ifdef __APPLE__

#import <CoreVideo/CoreVideo.h>
#import <Metal/Metal.h>

#include "../instance_shared.hpp"

namespace avp::metal {

class MetalContext : public InstanceShared<MetalContext>, public IShutdownable {
public:
    MetalContext();
    ~MetalContext() override;
    void shutdown() override;

    id<MTLDevice> device() const { return device_; }
    id<MTLCommandQueue> queue() const { return queue_; }
    CVMetalTextureCacheRef textureCache() const { return texture_cache_; }
    id<MTLLibrary> library() const { return library_; }
    void setLibrary(id<MTLLibrary> library) { library_ = library; }

private:
    id<MTLDevice> device_ = nil;
    id<MTLCommandQueue> queue_ = nil;
    CVMetalTextureCacheRef texture_cache_ = nullptr;
    id<MTLLibrary> library_ = nil;
};

}  // namespace avp::metal

#endif
