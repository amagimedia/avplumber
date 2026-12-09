#include "node_common.hpp"

// macOS's counterpart of ipc_dmabuf_source: a producer (the Electron addon, or a test helper)
// connects to a Unix socket and hands over one IOSurface Mach right per frame. The surface is
// locked read-only and wrapped directly in a CPU-visible BGRA VideoFrame, so the graph reads the
// producer's pixels with no copy. The frame's free callback unlocks the surface, releases it and
// sends the 16-byte release acknowledgement.
//
// The producer must have finished its GPU work before handing the surface over; holding it until
// the ACK keeps it from being reused while the graph still reads it.

#ifdef __APPLE__
#include <CoreFoundation/CoreFoundation.h>
#include <CoreVideo/CoreVideo.h>
#include <IOSurface/IOSurface.h>

#include <atomic>
#include <chrono>
#include <cstring>
#include <memory>
#include <vector>

#include "../ipc/MachPortChannel.hpp"
#include "../ipc/SurfaceAckChannel.hpp"
#include "../ipc/SurfaceInfo.hpp"
#include "../ipc/SurfaceSocket.hpp"
#include "../metal/vt_frame.hpp"

class IOSurfaceSource: public NodeSingleOutput<av::VideoFrame>,
                       public IStoppable,
                       public ReportsFinishByFlag,
                       public IVideoFormatSource,
                       public IFrameRateSource,
                       public ITimeBaseSource,
                       public IReturnsObjects {
    static constexpr uint32_t MAX_DIMENSION = 16384;

    std::unique_ptr<avp::ipc::SurfaceListener> listener_;
    std::shared_ptr<avp::ipc::SurfaceAckChannel> connection_;
    std::unique_ptr<avp::ipc::SurfacePortReceiver> receiver_;
    std::vector<uint8_t> inbuf_;
    size_t hold_frames_ = 0;
    int width_ = 0;
    int height_ = 0;
    av::Rational frame_rate_{0, 1};
    std::atomic<uint64_t> received_{0};
    // Zero-copy: hand on the producer's IOSurface as a VideoToolbox frame (a CVPixelBuffer over
    // that surface), the carrier the Metal compositor reads. Without it the surface is locked and
    // read as CPU BGRA.
    bool zero_copy_ = false;

    struct FrameOwner {
        IOSurfaceRef surface = nullptr;   // CPU mode: locked, released on unlock
        CVPixelBufferRef buffer = nullptr;   // zero-copy: the frame's pixel buffer
        std::shared_ptr<avp::ipc::SurfaceAckChannel> channel;
        uint64_t token = 0;
    };
    static void releaseFrameOwner(FrameOwner *owner) {
        if (!owner) return;
        if (owner->buffer) {
            CFRelease(owner->buffer);
        } else if (owner->surface) {
            IOSurfaceUnlock(owner->surface, kIOSurfaceLockReadOnly, nullptr);
            CFRelease(owner->surface);
        }
        if (owner->channel) owner->channel->release(owner->token);
        delete owner;
    }

    void disconnect() {
        if (connection_) connection_->retire();
        connection_.reset();
        receiver_.reset();
        inbuf_.clear();
    }
    void tryAccept() {
        avp::ipc::SurfaceFd peer = listener_->acceptPeer();
        if (!peer) return;
        auto receiver = std::make_unique<avp::ipc::SurfacePortReceiver>(
            avp::ipc::surfaceServiceName("source"));
        const auto hello = avp::ipc::makeSurfaceHello(receiver->name());
        if (!avp::ipc::writeExact(peer.get(), &hello, sizeof(hello))) return;
        connection_ = std::make_shared<avp::ipc::SurfaceAckChannel>(std::move(peer), hold_frames_);
        receiver_ = std::move(receiver);
        inbuf_.clear();
    }
    void drainSocket() {
        uint8_t buffer[64 * 1024];
        while (true) {
            const ssize_t n = recv(connection_->fd(), buffer, sizeof(buffer), MSG_DONTWAIT);
            if (n > 0) {
                inbuf_.insert(inbuf_.end(), buffer, buffer + n);
                continue;
            }
            if (n == 0) {
                disconnect();
                return;
            }
            if (errno == EAGAIN || errno == EWOULDBLOCK) return;
            if (errno == EINTR) continue;
            disconnect();
            return;
        }
    }
    void finishFrame(av::VideoFrame &frame, const avp::ipc::SurfaceInfo &info) {
        frame.setTimeBase({1, 1000000});
        frame.raw()->pts = info.timestamp_ns / 1000;
        width_ = info.width;
        height_ = info.height;
        ++received_;
        connection_->frameArrived();
        frame.setComplete(true);
        this->sink_->put(frame);
    }
    void produceZeroCopy(const avp::ipc::SurfaceInfo &info, IOSurfaceRef surface) {
        av::VideoFrame frame = avp::metal::frameFromIOSurface(surface, AV_PIX_FMT_BGRA, info.width, info.height);
        CVPixelBufferRef buffer = avp::metal::pixelBufferFromFrame(frame);
        if (buffer == nullptr) {
            CFRelease(surface);
            connection_->reject(info.token);
            return;
        }
        // Hold the pixel buffer until the graph lets the frame go; its release sends the ACK.
        CFRetain(buffer);
        av_buffer_unref(&frame.raw()->buf[0]);   // the helper's own reference and callback
        auto *owner = new FrameOwner{nullptr, buffer, connection_, info.token};
        AVBufferRef *buf = av_buffer_create(nullptr, 0,
            [](void *opaque, uint8_t *) {
                releaseFrameOwner(static_cast<FrameOwner *>(opaque));
            }, owner, 0);
        if (!buf) {
            releaseFrameOwner(owner);
            CFRelease(surface);
            return;
        }
        frame.raw()->buf[0] = buf;
        frame.raw()->data[3] = reinterpret_cast<uint8_t *>(buffer);
        CFRelease(surface);   // the pixel buffer keeps the surface alive
        finishFrame(frame, info);
    }
    void produce(const avp::ipc::SurfaceInfo &info, IOSurfaceRef surface) {
        const bool invalid = info.width == 0 || info.height == 0 ||
                             info.width > MAX_DIMENSION || info.height > MAX_DIMENSION ||
                             info.fourcc != TEXINFO_PIX_FMT_BGRA ||
                             info.stride < info.width * 4;
        if (invalid) {
            CFRelease(surface);
            connection_->reject(info.token);
            return;
        }
        if (zero_copy_) {
            produceZeroCopy(info, surface);
            return;
        }
        if (IOSurfaceLock(surface, kIOSurfaceLockReadOnly, nullptr) != kIOReturnSuccess) {
            CFRelease(surface);
            connection_->reject(info.token);
            return;
        }
        auto *owner = new FrameOwner{surface, nullptr, connection_, info.token};
        const size_t size = size_t(info.stride) * info.height;
        uint8_t *base = static_cast<uint8_t *>(IOSurfaceGetBaseAddress(surface));
        AVBufferRef *buf = av_buffer_create(base, size,
            [](void *opaque, uint8_t *) {
                releaseFrameOwner(static_cast<FrameOwner *>(opaque));
            }, owner, 0);
        if (!buf) {
            releaseFrameOwner(owner);
            return;
        }
        av::VideoFrame frame;
        frame.raw()->format = AV_PIX_FMT_BGRA;
        frame.raw()->width = info.width;
        frame.raw()->height = info.height;
        frame.raw()->buf[0] = buf;
        frame.raw()->data[0] = base;
        frame.raw()->linesize[0] = int(info.stride);
        finishFrame(frame, info);
    }

public:
    IOSurfaceSource(std::unique_ptr<SinkType> &&sink,
                    std::unique_ptr<avp::ipc::SurfaceListener> listener)
        : NodeSingleOutput(std::move(sink)), listener_(std::move(listener)) {}

    virtual int width() override { return width_; }
    virtual int height() override { return height_; }
    virtual av::PixelFormat pixelFormat() override {
        return av::PixelFormat(zero_copy_ ? AV_PIX_FMT_VIDEOTOOLBOX : AV_PIX_FMT_BGRA);
    }
    virtual av::PixelFormat realPixelFormat() override { return av::PixelFormat(AV_PIX_FMT_BGRA); }
    virtual av::Rational frameRate() override { return frame_rate_; }
    virtual av::Rational timeBase() override { return {1, 1000000}; }
    Parameters getObject(const std::string key) override {
        if (key != "frame_stats") throw Error("iosurface_source: unknown object " + key);
        const auto stats = connection_ ? connection_->stats()
                                       : avp::ipc::SurfaceAckChannel::Stats{0, 0, 0, 0};
        return {{"received", received_.load()},
                {"released", stats.released},
                {"ack_sent", stats.sent},
                {"returns_queued", stats.queued},
                {"outstanding", stats.outstanding}};
    }
    virtual void stop() override {
        finished_ = true;
        disconnect();
    }
    virtual void process() override {
        if (!connection_) tryAccept();
        if (!connection_) {
            wallclock.sleepms(5);
            return;
        }
        connection_->flush();
        drainSocket();
        if (!connection_) return;
        if (inbuf_.size() < sizeof(avp::ipc::SurfaceInfo)) return;
        avp::ipc::SurfaceInfo info{};
        std::memcpy(&info, inbuf_.data(), sizeof(info));
        if (!avp::ipc::isSurfaceInfo(inbuf_.data(), inbuf_.size())) {
            disconnect();
            return;
        }
        uint64_t token = 0;
        // A zero mach_msg timeout means "wait forever", so poll with 1 ms instead.
        IOSurfaceRef surface = receiver_->receive(token, 1);
        if (surface == nullptr) return;   // the Mach right has not arrived yet: retry next pass
        inbuf_.erase(inbuf_.begin(), inbuf_.begin() + sizeof(info));
        if (token != info.token) {
            CFRelease(surface);
            disconnect();
            return;
        }
        produce(info, surface);
    }
    static std::shared_ptr<IOSurfaceSource> create(NodeCreationInfo &nci) {
        EdgeManager &edges = nci.edges;
        const Parameters &params = nci.params;
        const int mode = params.value("socket_mode", 0600);
        if (mode < 0 || mode > 0777) throw Error("iosurface_source: invalid socket_mode");
        auto listener = std::make_unique<avp::ipc::SurfaceListener>(
            params.at("socket").get<std::string>(), mode_t(mode));
        std::shared_ptr<Edge<av::VideoFrame>> edge = edges.find<av::VideoFrame>(params["dst"]);
        auto source = std::make_shared<IOSurfaceSource>(
            make_unique<EdgeSink<av::VideoFrame>>(edge), std::move(listener));
        source->zero_copy_ = params.value("zero_copy", false);
        if (params.count("fps")) source->frame_rate_ = parseRatio(params["fps"]);
        const int64_t hold = params.value("hold_frames", int64_t(0));
        if (hold < 0 || hold > 63) throw Error("iosurface_source: hold_frames must be 0 to 63 frames");
        source->hold_frames_ = static_cast<size_t>(hold);
        return source;
    }
};
#else
class IOSurfaceSource: public Node {
public:
    static std::shared_ptr<IOSurfaceSource> create(NodeCreationInfo &) {
        throw Error("iosurface_source is macOS-only; on Linux use the dma-buf/ipc nodes");
    }
};
#endif

DECLNODE(iosurface_source, IOSurfaceSource);
