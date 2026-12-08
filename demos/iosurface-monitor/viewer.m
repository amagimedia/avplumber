// avplumber IOSurface monitor (macOS).
//
// Maps the surface published by avplumber's iosurface_sink node and shows it with Metal: the
// IOSurface is bound directly as an MTLTexture (`newTextureWithDescriptor:iosurface:plane:`), so a
// displayed frame costs no copy at all — the macOS counterpart of the Linux dma-buf import.
// (CALayer's `contents = IOSurfaceRef` no longer composites on current macOS, and MTKView does not
// hand out drawables to a bare executable here, hence the explicit CAMetalLayer.)
//
//   viewer [publish-file] [seconds]
//
// The publish file is `<iosurface-id> <width> <height> <bytes-per-row>`, rewritten by the sink when
// the surface changes. `--self-test` draws a ramp from a surface the viewer creates itself.
#import <Cocoa/Cocoa.h>
#import <QuartzCore/QuartzCore.h>
#import <Metal/Metal.h>
#import <IOSurface/IOSurface.h>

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

@interface Renderer : NSObject
@property(nonatomic, weak) CAMetalLayer *layer;
@property(nonatomic, weak) NSWindow *window;
@property(nonatomic, copy) NSString *publishPath;
@property(nonatomic, strong) id<MTLDevice> device;
@property(nonatomic, strong) id<MTLCommandQueue> queue;
@property(nonatomic, strong) id<MTLRenderPipelineState> pipeline;
@property(nonatomic) IOSurfaceID currentID;
@property(nonatomic, strong) id<MTLTexture> texture;
@property(nonatomic) uint64_t frames;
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

// Reads the publish file and attaches the surface it names when that changed.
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

- (void)tick {
    @autoreleasepool {
        CAMetalLayer *layer = self.layer;
        if (layer == nil) {
            return;
        }
        if (self.publishPath.length > 0) {
            [self pollPublishFile];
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
        NSString *publishPath = argc > 1 ? [NSString stringWithUTF8String:argv[1]]
                                         : @"/tmp/avplumber-iosurface.id";
        BOOL selfTest = [publishPath isEqualToString:@"--self-test"];
        double seconds = argc > 2 ? atof(argv[2]) : 0;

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
        window.title = @"avplumber — waiting for IOSurface";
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
        renderer.publishPath = selfTest ? @"" : publishPath;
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
                unsigned char *base = IOSurfaceGetBaseAddress(surface);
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
