// avplumber IOSurface monitor (macOS).
//
// Two modes:
//
//   viewer <publish-file> [seconds]   - the original: poll `<id> <w> <h> <bpr>` and map the global
//                                       IOSurface it names.
//   viewer --socket <socket> [seconds] - the dma-buf-equivalent: connect, send a SurfaceHello with
//                                       a Mach receive port, receive a SurfaceInfo + the IOSurface
//                                       Mach right per frame, and ACK after the GPU presents it.
//
// Either way the IOSurface is bound directly as an MTLTexture
// (`newTextureWithDescriptor:iosurface:plane:`), so a displayed frame costs no copy at all.
// (CALayer's `contents = IOSurfaceRef` no longer composites on current macOS, and MTKView does not
// hand out drawables to a bare executable here, hence the explicit CAMetalLayer.)
//
//   --self-test draws a ramp from a surface the viewer creates itself.
#import <Cocoa/Cocoa.h>
#import <QuartzCore/QuartzCore.h>
#import <Metal/Metal.h>
#import <IOSurface/IOSurface.h>

#include <cstdint>
#include <memory>
#include <vector>

#include "ipc/MachPortChannel.hpp"
#include "ipc/SurfaceInfo.hpp"
#include "ipc/SurfaceSocket.hpp"

static NSString *const kShaderSource =
    @"#include <metal_stdlib>\n"
     "using namespace metal;\n"
     "struct VOut { float4 position [[position]]; float2 uv; };\n"
     "vertex VOut v_main(uint vid [[vertex_id]]) {\n"
     "    float2 p = float2((vid << 1) & 2, vid & 2);\n"
     "    VOut o;\n"
     "    o.position = float4(p * 2.0 - 1.0, 0.0, 1.0);\n"
     "    o.uv = float2(p.x, 1.0 - p.y);\n"
     "    return o;\n"
     "}\n"
     "fragment float4 f_main(VOut in [[stage_in]], texture2d<float> tex [[texture(0)]]) {\n"
     "    constexpr sampler s(filter::linear, address::clamp_to_edge);\n"
     "    return tex.sample(s, in.uv);\n"
     "}\n";

@interface Renderer : NSObject {
    avp::ipc::SurfaceFd _socket;
    std::unique_ptr<avp::ipc::SurfacePortReceiver> _receiver;
    std::vector<uint8_t> _inbuf;
}
@property(nonatomic, weak) CAMetalLayer *layer;
@property(nonatomic, weak) NSWindow *window;
@property(nonatomic, copy) NSString *publishPath;
@property(nonatomic, copy) NSString *socketPath;
@property(nonatomic, strong) id<MTLDevice> device;
@property(nonatomic, strong) id<MTLCommandQueue> queue;
@property(nonatomic, strong) id<MTLRenderPipelineState> pipeline;
@property(nonatomic) IOSurfaceID currentID;
@property(nonatomic, strong) id<MTLTexture> texture;
@property(nonatomic, strong) id<MTLCommandBuffer> lastCommands;
@property(nonatomic) BOOL hasPendingAck;
@property(nonatomic) uint64_t pendingAckToken;
@property(nonatomic) BOOL needsDraw;
@property(nonatomic) NSTimeInterval retryAt;
@property(nonatomic) uint64_t frames;
@property(nonatomic) uint32_t titleWidth;
@property(nonatomic) uint32_t titleHeight;
- (void)attachSurface:(IOSurfaceRef)surface;
- (void)tick;
@end

@implementation Renderer

- (void)attachSurface:(IOSurfaceRef)surface {
    if (surface == NULL) {
        return;
    }
    MTLTextureDescriptor *descriptor = [MTLTextureDescriptor
        texture2DDescriptorWithPixelFormat:MTLPixelFormatBGRA8Unorm
                                     width:IOSurfaceGetWidth(surface)
                                    height:IOSurfaceGetHeight(surface)
                                 mipmapped:NO];
    descriptor.usage = MTLTextureUsageShaderRead;
    id<MTLTexture> texture = [self.device newTextureWithDescriptor:descriptor
                                                         iosurface:surface
                                                             plane:0];
    if (texture == nil) {
        NSLog(@"newTextureWithDescriptor:iosurface: failed for %zux%zu",
              IOSurfaceGetWidth(surface), IOSurfaceGetHeight(surface));
        return;
    }
    self.texture = texture;
    self.currentID = IOSurfaceGetID(surface);
}

// ---- file mode ----
- (void)pollPublishFile {
    NSString *text = [NSString stringWithContentsOfFile:self.publishPath
                                               encoding:NSUTF8StringEncoding
                                                  error:nil];
    unsigned int surfaceID = 0;
    int width = 0, height = 0;
    unsigned long bytesPerRow = 0;
    if (text == nil ||
        sscanf(text.UTF8String, "%u %d %d %lu", &surfaceID, &width, &height, &bytesPerRow) != 4) {
        return;
    }
    if (surfaceID == self.currentID && self.texture != nil) {
        return;
    }
    IOSurfaceRef surface = IOSurfaceLookup(surfaceID);
    if (surface == NULL) {
        return;
    }
    [self attachSurface:surface];
    CFRelease(surface);
    self.frames = 0;
    dispatch_async(dispatch_get_main_queue(), ^{
        self.window.title = [NSString stringWithFormat:@"avplumber — IOSurface %u — %dx%d",
                                                             surfaceID, width, height];
    });
}

// ---- socket mode ----
- (void)connectSocket {
    if (_socket) {
        return;
    }
    const NSTimeInterval now = CACurrentMediaTime();
    if (now < self.retryAt) {
        return;
    }
    avp::ipc::SurfaceFd fd = avp::ipc::connectTo(self.socketPath.UTF8String);
    if (!fd) {
        self.retryAt = now + 0.5;
        return;
    }
    auto receiver = std::make_unique<avp::ipc::SurfacePortReceiver>(
        avp::ipc::surfaceServiceName("viewer"));
    const auto hello = avp::ipc::makeSurfaceHello(receiver->name());
    if (!avp::ipc::writeExact(fd.get(), &hello, sizeof(hello))) {
        self.retryAt = now + 0.5;
        return;
    }
    _socket = std::move(fd);
    _receiver = std::move(receiver);
    _inbuf.clear();
    self.needsDraw = NO;
    self.texture = nil;
    self.window.title = @"avplumber — waiting for local video";
}

- (void)disconnectSocket {
    _socket.reset();
    _receiver.reset();
    _inbuf.clear();
    self.texture = nil;
    self.needsDraw = NO;
    self.retryAt = CACurrentMediaTime() + 0.5;
}

- (void)pollSocket {
    [self connectSocket];
    if (!_socket) {
        return;
    }
    // One frame in flight: do not take another until the previous one is acknowledged.
    if (self.hasPendingAck) {
        return;
    }
    uint8_t buffer[64 * 1024];
    while (true) {
        const ssize_t n = recv(_socket.get(), buffer, sizeof(buffer), MSG_DONTWAIT);
        if (n > 0) {
            _inbuf.insert(_inbuf.end(), buffer, buffer + n);
            continue;
        }
        if (n == 0) {
            [self disconnectSocket];
            return;
        }
        if (errno == EAGAIN || errno == EWOULDBLOCK) break;
        if (errno == EINTR) continue;
        [self disconnectSocket];
        return;
    }
    if (_inbuf.size() < sizeof(avp::ipc::SurfaceInfo)) {
        return;
    }
    avp::ipc::SurfaceInfo info{};
    std::memcpy(&info, _inbuf.data(), sizeof(info));
    if (!avp::ipc::isSurfaceInfo(_inbuf.data(), _inbuf.size())) {
        [self disconnectSocket];
        return;
    }
    uint64_t token = 0;
    // A zero mach_msg timeout means "wait forever", so poll with 1 ms instead.
    IOSurfaceRef surface = _receiver->receive(token, 1);
    if (surface == nullptr) {
        return;   // the Mach right has not arrived yet: retry next tick
    }
    _inbuf.erase(_inbuf.begin(), _inbuf.begin() + sizeof(info));
    if (token != info.token) {
        CFRelease(surface);
        [self disconnectSocket];
        return;
    }
    [self attachSurface:surface];
    CFRelease(surface);
    if (self.titleWidth != info.width || self.titleHeight != info.height) {
        self.titleWidth = info.width;
        self.titleHeight = info.height;
        self.window.title = [NSString stringWithFormat:@"avplumber — IOSurface %ux%u — local video",
                                                             info.width, info.height];
    }
    self.pendingAckToken = info.token;
    self.hasPendingAck = YES;
    self.needsDraw = YES;
}

- (void)tick {
    @autoreleasepool {
        CAMetalLayer *layer = self.layer;
        if (layer == nil) {
            return;
        }
        const BOOL socketMode = self.socketPath.length > 0;
        if (socketMode) {
            [self pollSocket];
        } else if (self.publishPath.length > 0) {
            [self pollPublishFile];
        }
        // A previous frame's GPU work finished: release its surface back to the producer. This must
        // run before the socket-mode early return, or a still frame would never be acknowledged.
        if (self.hasPendingAck && self.lastCommands != nil &&
            (self.lastCommands.status == MTLCommandBufferStatusCompleted ||
             self.lastCommands.status == MTLCommandBufferStatusError)) {
            if (_socket) {
                avp::ipc::writeAck(_socket.get(), self.pendingAckToken);
            }
            self.hasPendingAck = NO;
            self.lastCommands = nil;
        }
        if (socketMode && !self.needsDraw) {
            return;
        }
        CGSize wanted = CGSizeMake(layer.bounds.size.width * layer.contentsScale,
                                   layer.bounds.size.height * layer.contentsScale);
        if (!CGSizeEqualToSize(layer.drawableSize, wanted)) {
            layer.drawableSize = wanted;
        }
        id<CAMetalDrawable> drawable = [layer nextDrawable];
        if (drawable == nil) {
            return;
        }
        MTLRenderPassDescriptor *pass = [MTLRenderPassDescriptor renderPassDescriptor];
        pass.colorAttachments[0].texture = drawable.texture;
        pass.colorAttachments[0].loadAction = MTLLoadActionClear;
        pass.colorAttachments[0].clearColor = MTLClearColorMake(0, 0, 0, 1);
        pass.colorAttachments[0].storeAction = MTLStoreActionStore;
        id<MTLCommandBuffer> commands = [self.queue commandBuffer];
        id<MTLRenderCommandEncoder> encoder = [commands renderCommandEncoderWithDescriptor:pass];
        if (self.texture != nil) {
            [encoder setRenderPipelineState:self.pipeline];
            [encoder setFragmentTexture:self.texture atIndex:0];
            [encoder drawPrimitives:MTLPrimitiveTypeTriangle vertexStart:0 vertexCount:3];
            self.frames++;
        }
        [encoder endEncoding];
        [commands presentDrawable:drawable];
        if (socketMode) {
            self.lastCommands = commands;
            self.texture = nil;   // the command buffer retains it until the GPU is done
            self.needsDraw = NO;
        }
        [commands commit];
    }
}

@end

static BOOL buildRenderer(Renderer *renderer, CAMetalLayer *layer) {
    renderer.layer = layer;
    renderer.device = MTLCreateSystemDefaultDevice();
    renderer.queue = [renderer.device newCommandQueue];
    NSError *error = nil;
    id<MTLLibrary> library = [renderer.device newLibraryWithSource:kShaderSource
                                                           options:nil
                                                             error:&error];
    if (library == nil) {
        NSLog(@"metal library failed: %@", error);
        return NO;
    }
    MTLRenderPipelineDescriptor *descriptor = [MTLRenderPipelineDescriptor new];
    descriptor.vertexFunction = [library newFunctionWithName:@"v_main"];
    descriptor.fragmentFunction = [library newFunctionWithName:@"f_main"];
    descriptor.colorAttachments[0].pixelFormat = layer.pixelFormat;
    renderer.pipeline = [renderer.device newRenderPipelineStateWithDescriptor:descriptor
                                                                        error:&error];
    if (renderer.pipeline == nil) {
        NSLog(@"metal pipeline failed: %@", error);
        return NO;
    }
    return YES;
}

int main(int argc, const char *argv[]) {
    @autoreleasepool {
        NSString *publishPath = @"/tmp/avplumber-iosurface.id";
        NSString *socketPath = nil;
        BOOL selfTest = NO;
        double seconds = 0;
        std::vector<NSString *> positional;
        for (int i = 1; i < argc; ++i) {
            NSString *arg = [NSString stringWithUTF8String:argv[i]];
            if ([arg isEqualToString:@"--socket"] && i + 1 < argc) {
                socketPath = [NSString stringWithUTF8String:argv[++i]];
            } else if ([arg isEqualToString:@"--self-test"]) {
                selfTest = YES;
            } else if ([arg hasPrefix:@"-"]) {
                // ignore unknown flags
            } else {
                positional.push_back(arg);
            }
        }
        if (socketPath != nil) {
            if (!positional.empty()) seconds = atof(positional[0].UTF8String);
        } else if (!positional.empty()) {
            publishPath = positional[0];
            if (positional.size() > 1) seconds = atof(positional[1].UTF8String);
        }

        [NSApplication sharedApplication];
        [NSApp setActivationPolicy:NSApplicationActivationPolicyRegular];

        NSRect frame = NSMakeRect(0, 0, 1280, 720);
        NSWindow *window = [[NSWindow alloc] initWithContentRect:frame
                                                       styleMask:(NSWindowStyleMaskTitled |
                                                                  NSWindowStyleMaskClosable |
                                                                  NSWindowStyleMaskMiniaturizable |
                                                                  NSWindowStyleMaskResizable)
                                                         backing:NSBackingStoreBuffered
                                                           defer:NO];
        window.title = socketPath != nil ? @"avplumber — waiting for local video"
                                         : @"avplumber — waiting for IOSurface";
        window.backgroundColor = [NSColor blackColor];

        NSView *view = [[NSView alloc] initWithFrame:frame];
        view.wantsLayer = YES;
        view.layer.backgroundColor = CGColorGetConstantColor(kCGColorBlack);
        CAMetalLayer *metalLayer = [CAMetalLayer layer];
        metalLayer.pixelFormat = MTLPixelFormatBGRA8Unorm;
        metalLayer.framebufferOnly = YES;
        metalLayer.frame = view.bounds;
        metalLayer.autoresizingMask = kCALayerWidthSizable | kCALayerHeightSizable;
        metalLayer.contentsScale = window.backingScaleFactor;
        [view.layer addSublayer:metalLayer];

        Renderer *renderer = [[Renderer alloc] init];
        renderer.window = window;
        renderer.socketPath = socketPath;
        renderer.publishPath = socketPath != nil ? @"" : publishPath;
        if (!buildRenderer(renderer, metalLayer)) {
            return 1;
        }
        metalLayer.device = renderer.device;

        window.contentView = view;
        [window center];
        [window makeKeyAndOrderFront:nil];
        [NSApp activateIgnoringOtherApps:YES];

        if (selfTest) {
            int w = 1280, h = 720;
            CFMutableDictionaryRef props = CFDictionaryCreateMutable(NULL, 0,
                &kCFTypeDictionaryKeyCallBacks, &kCFTypeDictionaryValueCallBacks);
            CFNumberRef nw = CFNumberCreate(NULL, kCFNumberIntType, &w);
            CFNumberRef nh = CFNumberCreate(NULL, kCFNumberIntType, &h);
            int bpe = 4; CFNumberRef nb = CFNumberCreate(NULL, kCFNumberIntType, &bpe);
            CFDictionarySetValue(props, kIOSurfaceWidth, nw);
            CFDictionarySetValue(props, kIOSurfaceHeight, nh);
            CFDictionarySetValue(props, kIOSurfaceBytesPerElement, nb);
            CFDictionarySetValue(props, kIOSurfacePixelFormat, CFSTR("BGRA"));
            IOSurfaceRef surface = IOSurfaceCreate(props);
            CFRelease(props); CFRelease(nw); CFRelease(nh); CFRelease(nb);
            if (surface != NULL) {
                IOSurfaceLock(surface, 0, NULL);
                unsigned char *base = static_cast<unsigned char *>(IOSurfaceGetBaseAddress(surface));
                size_t bpr = IOSurfaceGetBytesPerRow(surface);
                for (int y = 0; y < h; y++)
                    for (int x = 0; x < w; x++) {
                        unsigned char *p = base + y * bpr + x * 4;
                        p[0] = (unsigned char)(x * 255 / w);
                        p[1] = (unsigned char)(y * 255 / h);
                        p[2] = 30;
                        p[3] = 255;
                    }
                IOSurfaceUnlock(surface, 0, NULL);
                [renderer attachSurface:surface];
                CFRelease(surface);
                window.title = @"avplumber — IOSurface self-test";
            }
            renderer.needsDraw = YES;
        }

        NSTimer *timer = [NSTimer timerWithTimeInterval:1.0 / 60.0
                                                 target:renderer
                                               selector:@selector(tick)
                                               userInfo:nil
                                                repeats:YES];
        [[NSRunLoop currentRunLoop] addTimer:timer forMode:NSRunLoopCommonModes];

        if (seconds > 0) {
            dispatch_after(dispatch_time(DISPATCH_TIME_NOW, (int64_t)(seconds * NSEC_PER_SEC)),
                           dispatch_get_main_queue(), ^{
                [NSApp terminate:nil];
            });
        }
        [NSApp run];
    }
    return 0;
}
