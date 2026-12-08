#include "node_common.hpp"
#include <fstream>

// macOS's copy-free frame hand-off, the counterpart of the Linux dma-buf path (`ipc_cuda_source`):
// each frame is copied once into a global IOSurface, which another process maps with
// IOSurfaceLookup() and shows through CoreAnimation (`demos/iosurface-monitor`) or imports into
// Metal. Only the publish file is shared, so the sink works with any viewer.
//
// Frames must be bgra: put `filter_video` with `"graph": "format=bgra"` in front of it.

#ifdef __APPLE__
#include <IOSurface/IOSurface.h>

class IOSurfaceSink: public NodeSingleInput<av::VideoFrame>, public ReportsFinishByFlag {
protected:
    std::string path_;
    IOSurfaceRef surface_ = nullptr;
    uint32_t surface_id_ = 0;
    int width_ = 0;
    int height_ = 0;
    size_t bytes_per_row_ = 0;
    uint64_t frames_ = 0;
    uint64_t published_at_ = 0;
    void releaseSurface() {
        if (surface_ != nullptr) {
            CFRelease(surface_);
            surface_ = nullptr;
        }
    }
    static void setNumber(CFMutableDictionaryRef dict, CFStringRef key, int value) {
        CFNumberRef number = CFNumberCreate(kCFAllocatorDefault, kCFNumberIntType, &value);
        CFDictionarySetValue(dict, key, number);
        CFRelease(number);
    }
    // Atomic replace, so a viewer never reads a half-written file.
    void publish() {
        const std::string temporary = path_ + ".tmp";
        {
            std::ofstream file(temporary, std::ios::trunc);
            file << surface_id_ << ' ' << width_ << ' ' << height_ << ' ' << bytes_per_row_ << '\n';
        }
        std::rename(temporary.c_str(), path_.c_str());
    }
    void ensureSurface(const av::VideoFrame &frame) {
        if (surface_ != nullptr && width_ == frame.width() && height_ == frame.height()) {
            return;
        }
        releaseSurface();
        width_ = frame.width();
        height_ = frame.height();
        const int bytes_per_element = 4;
        CFMutableDictionaryRef properties = CFDictionaryCreateMutable(
            kCFAllocatorDefault, 0, &kCFTypeDictionaryKeyCallBacks, &kCFTypeDictionaryValueCallBacks);
        setNumber(properties, kIOSurfaceWidth, width_);
        setNumber(properties, kIOSurfaceHeight, height_);
        setNumber(properties, kIOSurfaceBytesPerElement, bytes_per_element);
        CFDictionarySetValue(properties, kIOSurfacePixelFormat, CFSTR("BGRA"));
        // Global: the ID is the only thing the viewer needs, exactly like a dma-buf fd. Deprecated
        // by Apple for being session-visible; fine for a local monitor and no Mach IPC is needed.
        CFDictionarySetValue(properties, kIOSurfaceIsGlobal, kCFBooleanTrue);
        surface_ = IOSurfaceCreate(properties);
        CFRelease(properties);
        if (surface_ == nullptr) {
            throw Error("iosurface_sink: IOSurfaceCreate failed for " + std::to_string(width_) + "x" +
                        std::to_string(height_));
        }
        bytes_per_row_ = IOSurfaceGetBytesPerRow(surface_);
        surface_id_ = IOSurfaceGetID(surface_);
        published_at_ = 0;
        logstream << "iosurface_sink: " << width_ << "x" << height_ << " bgra, id " << surface_id_
                  << " published in " << path_;
    }
public:
    IOSurfaceSink(std::unique_ptr<Source<av::VideoFrame>> &&source, std::string path):
        NodeSingleInput<av::VideoFrame>(std::move(source)), path_(std::move(path)) {
        this->auto_eof_ = false;
    }
    virtual ~IOSurfaceSink() {
        releaseSurface();
    }
    virtual void process() override {
        av::VideoFrame frame = this->source_->get();
        if (!frame.isComplete()) {
            return;   // flush marker
        }
        if (frame.pixelFormat().get() != AV_PIX_FMT_BGRA) {
            throw Error(std::string("iosurface_sink needs bgra frames, got ") +
                        frame.pixelFormat().name() +
                        " (put filter_video with graph \"format=bgra\" in front of it)");
        }
        ensureSurface(frame);
        const uint8_t *source = frame.raw()->data[0];
        const int source_stride = frame.raw()->linesize[0];
        if (IOSurfaceLock(surface_, 0, nullptr) != kIOReturnSuccess) {
            throw Error("iosurface_sink: IOSurfaceLock failed");
        }
        uint8_t *destination = static_cast<uint8_t*>(IOSurfaceGetBaseAddress(surface_));
        const size_t row_bytes = size_t(width_) * 4;
        for (int y = 0; y < height_; ++y) {
            std::memcpy(destination + y * bytes_per_row_, source + y * source_stride, row_bytes);
        }
        IOSurfaceUnlock(surface_, 0, nullptr);
        ++frames_;
        // The viewer polls the file: republishing every frame would be a syscall per frame, and the
        // surface ID changes only when the format does.
        if (published_at_ != surface_id_) {
            publish();
            published_at_ = surface_id_;
        }
    }
    static std::shared_ptr<IOSurfaceSink> create(NodeCreationInfo &nci) {
        EdgeManager &edges = nci.edges;
        const Parameters &params = nci.params;
        std::shared_ptr<Edge<av::VideoFrame>> edge = edges.find<av::VideoFrame>(params["src"]);
        return std::make_shared<IOSurfaceSink>(edge->makeSource(), std::string(params["path"]));
    }
};
#else
class IOSurfaceSink: public Node {
public:
    static std::shared_ptr<IOSurfaceSink> create(NodeCreationInfo &) {
        throw Error("iosurface_sink is macOS-only; on Linux use the dma-buf/ipc nodes");
    }
};
#endif

DECLNODE(iosurface_sink, IOSurfaceSink);
