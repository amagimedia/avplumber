#include "node_common.hpp"
#include <chrono>
#include <deque>
#include <fstream>
#include <unordered_map>

// macOS's counterpart of the Linux dma-buf monitor sink. Two modes:
//
//   path   - the original: each frame is copied once into a single global IOSurface whose ID is
//            published to a text file, and a viewer maps it with IOSurfaceLookup(). No ACK.
//   socket - the dma-buf-equivalent: one local viewer connects to a Unix socket, receives a
//            SurfaceInfo header and an IOSurface Mach right per frame, and ACKs after presenting.
//            A pool of `pool_size` surfaces is held until each ACK, so a stalled viewer blocks
//            reuse instead of seeing a torn frame. Optional `subscription` and `peer_demand` behave
//            exactly as in ipc_dmabuf_sink.
//
// Frames must be bgra: put `filter_video` with `"graph": "format=bgra"` in front of it.

#ifdef __APPLE__
#include <CoreFoundation/CoreFoundation.h>
#include <IOSurface/IOSurface.h>

#include "../ipc/MachPortChannel.hpp"
#include "../ipc/SurfaceInfo.hpp"
#include "../ipc/SurfaceSocket.hpp"
#include "../metal/vt_frame.hpp"
#include "../mixer/primitives/MonitorPeerDemand.hpp"
#include "../mixer/primitives/frame_subscription.hpp"

class IOSurfaceSink: public NodeSingleInput<av::VideoFrame>, public ReportsFinishByFlag {
protected:
    // File mode.
    std::string path_;
    IOSurfaceRef surface_ = nullptr;
    uint32_t surface_id_ = 0;
    int width_ = 0;
    int height_ = 0;
    size_t bytes_per_row_ = 0;
    uint64_t frames_ = 0;
    uint64_t published_at_ = 0;

    // Socket mode.
    std::unique_ptr<avp::ipc::SurfaceListener> listener_;
    avp::ipc::SurfaceFd peer_;
    avp::ipc::SurfacePortSender sender_;
    unsigned slots_ = 0;
    std::vector<IOSurfaceRef> pool_;
    std::deque<IOSurfaceRef> free_;
    std::unordered_map<uint64_t, IOSurfaceRef> held_;
    // VideoToolbox input: the CVPixelBuffer is retained until its ACK, which keeps its pool from
    // recycling the surface while the viewer reads it.
    std::unordered_map<uint64_t, CVPixelBufferRef> held_vt_;
    avp::ipc::AckReader ack_reader_;
    uint64_t sequence_ = 0;
    std::shared_ptr<avp::mixer::FrameSubscription> subscription_;
    std::shared_ptr<avp::mixer::MonitorPeerDemand> peer_demand_;
    int64_t peer_session_ = 0;
    std::string session_text_;
    std::chrono::steady_clock::time_point retry_{};

    static void setNumber(CFMutableDictionaryRef dict, CFStringRef key, int value) {
        CFNumberRef number = CFNumberCreate(kCFAllocatorDefault, kCFNumberIntType, &value);
        CFDictionarySetValue(dict, key, number);
        CFRelease(number);
    }
    // kIOSurfacePixelFormat is a CFNumber fourcc; a CFString is ignored and reads back as 0,
    // which Chromium rejects when the surface is imported as a shared texture.
    static void setFourcc(CFMutableDictionaryRef dict, CFStringRef key, uint32_t value) {
        CFNumberRef number = CFNumberCreate(kCFAllocatorDefault, kCFNumberSInt32Type, &value);
        CFDictionarySetValue(dict, key, number);
        CFRelease(number);
    }
    static IOSurfaceRef createSurface(int width, int height) {
        CFMutableDictionaryRef properties = CFDictionaryCreateMutable(
            kCFAllocatorDefault, 0, &kCFTypeDictionaryKeyCallBacks, &kCFTypeDictionaryValueCallBacks);
        setNumber(properties, kIOSurfaceWidth, width);
        setNumber(properties, kIOSurfaceHeight, height);
        setNumber(properties, kIOSurfaceBytesPerElement, 4);
        setFourcc(properties, kIOSurfacePixelFormat, 'BGRA');
        IOSurfaceRef surface = IOSurfaceCreate(properties);
        CFRelease(properties);
        return surface;
    }

    // ---- file mode ----
    void releaseSurface() {
        if (surface_ != nullptr) {
            CFRelease(surface_);
            surface_ = nullptr;
        }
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
        if (surface_ != nullptr && width_ == frame.width() && height_ == frame.height()) return;
        releaseSurface();
        width_ = frame.width();
        height_ = frame.height();
        CFMutableDictionaryRef properties = CFDictionaryCreateMutable(
            kCFAllocatorDefault, 0, &kCFTypeDictionaryKeyCallBacks, &kCFTypeDictionaryValueCallBacks);
        setNumber(properties, kIOSurfaceWidth, width_);
        setNumber(properties, kIOSurfaceHeight, height_);
        setNumber(properties, kIOSurfaceBytesPerElement, 4);
        setFourcc(properties, kIOSurfacePixelFormat, 'BGRA');
        // Global: the ID is the only thing the viewer needs, exactly like a dma-buf fd. Deprecated
        // by Apple for being session-visible; fine for a local monitor and no Mach IPC is needed.
        CFDictionarySetValue(properties, kIOSurfaceIsGlobal, kCFBooleanTrue);
        surface_ = IOSurfaceCreate(properties);
        CFRelease(properties);
        if (surface_ == nullptr)
            throw Error("iosurface_sink: IOSurfaceCreate failed for " + std::to_string(width_) + "x" +
                        std::to_string(height_));
        bytes_per_row_ = IOSurfaceGetBytesPerRow(surface_);
        surface_id_ = IOSurfaceGetID(surface_);
        published_at_ = 0;
        logstream << "iosurface_sink: " << width_ << "x" << height_ << " bgra, id " << surface_id_
                  << " published in " << path_;
    }
    void processFile() {
        av::VideoFrame frame = this->source_->get();
        if (!frame.isComplete()) return;   // flush marker
        if (frame.pixelFormat().get() != AV_PIX_FMT_BGRA) {
            throw Error(std::string("iosurface_sink needs bgra frames, got ") +
                        frame.pixelFormat().name() +
                        " (put filter_video with graph \"format=bgra\" in front of it)");
        }
        ensureSurface(frame);
        const uint8_t *source = frame.raw()->data[0];
        const int source_stride = frame.raw()->linesize[0];
        if (IOSurfaceLock(surface_, 0, nullptr) != kIOReturnSuccess)
            throw Error("iosurface_sink: IOSurfaceLock failed");
        uint8_t *destination = static_cast<uint8_t*>(IOSurfaceGetBaseAddress(surface_));
        const size_t row_bytes = size_t(width_) * 4;
        for (int y = 0; y < height_; ++y)
            std::memcpy(destination + y * bytes_per_row_, source + y * source_stride, row_bytes);
        IOSurfaceUnlock(surface_, 0, nullptr);
        ++frames_;
        // The viewer polls the file: republishing every frame would be a syscall per frame, and the
        // surface ID changes only when the format does.
        if (published_at_ != surface_id_) {
            publish();
            published_at_ = surface_id_;
        }
    }

    // ---- socket mode ----
    void releasePool() {
        for (IOSurfaceRef surface : pool_) CFRelease(surface);
        pool_.clear();
        free_.clear();
        held_.clear();
    }
    void disconnect() {
        if (peer_demand_) peer_demand_->disconnect(std::exchange(peer_session_, 0));
        if (subscription_) subscription_->enable(false);
        peer_.reset();
        sender_.reset();
        releasePool();
        for (auto &entry : held_vt_) CFRelease(entry.second);
        held_vt_.clear();
        ack_reader_.clear();
    }
    bool ensurePool(const av::VideoFrame &frame) {
        if (!pool_.empty()) {
            if (width_ != frame.width() || height_ != frame.height()) {
                // The viewer's textures are the old size: drop it and let it reconnect.
                disconnect();
                return false;
            }
            return true;
        }
        width_ = frame.width();
        height_ = frame.height();
        for (unsigned i = 0; i < slots_; ++i) {
            IOSurfaceRef surface = createSurface(width_, height_);
            if (surface == nullptr) {
                releasePool();
                throw Error("iosurface_sink: IOSurfaceCreate failed for " + std::to_string(width_) +
                            "x" + std::to_string(height_));
            }
            pool_.push_back(surface);
            free_.push_back(surface);
        }
        return true;
    }
    void readReleases() {
        for (unsigned i = 0; i < slots_; ++i) {
            uint64_t token;
            DmabufAckKind kind;
            bool invalid = false;
            if (!ack_reader_.read(peer_.get(), token, kind, invalid)) {
                if (invalid) disconnect();
                return;
            }
            if (kind != DmabufAckKind::Frame) {
                disconnect();
                return;
            }
            const auto vt = held_vt_.find(token);
            if (vt != held_vt_.end()) {
                CFRelease(vt->second);
                held_vt_.erase(vt);
                continue;
            }
            const auto it = held_.find(token);
            if (it == held_.end()) {
                disconnect();
                return;
            }
            free_.push_back(it->second);
            held_.erase(it);
        }
    }
    bool publishSocket(const av::VideoFrame &frame) {
        if (free_.empty()) return false;   // pool full: drop, never overwrite an un-ACKed surface
        IOSurfaceRef surface = free_.front();
        free_.pop_front();
        const uint8_t *source = frame.raw()->data[0];
        const int source_stride = frame.raw()->linesize[0];
        if (IOSurfaceLock(surface, 0, nullptr) != kIOReturnSuccess) {
            free_.push_front(surface);
            return false;
        }
        uint8_t *destination = static_cast<uint8_t*>(IOSurfaceGetBaseAddress(surface));
        const size_t destination_stride = IOSurfaceGetBytesPerRow(surface);
        const size_t row_bytes = size_t(width_) * 4;
        for (int y = 0; y < height_; ++y)
            std::memcpy(destination + y * destination_stride, source + y * source_stride, row_bytes);
        IOSurfaceUnlock(surface, 0, nullptr);

        const uint64_t token = ++sequence_;
        const auto now = std::chrono::steady_clock::now().time_since_epoch();
        avp::ipc::SurfaceInfo info{};
        info.magic = avp::ipc::SURFACE_INFO_MAGIC;
        info.version = avp::ipc::SURFACE_INFO_VERSION;
        info.handle_kind = static_cast<uint16_t>(avp::ipc::SurfaceHandleKind::IOSurfacePort);
        info.width = uint32_t(width_);
        info.height = uint32_t(height_);
        info.stride = uint32_t(destination_stride);
        info.fourcc = TEXINFO_PIX_FMT_BGRA;
        info.planes = 1;
        info.timestamp_ns = uint64_t(std::chrono::duration_cast<std::chrono::nanoseconds>(now).count());
        info.token = token;
        if (!avp::ipc::writeExact(peer_.get(), &info, sizeof(info)) || !sender_.send(surface, token)) {
            free_.push_front(surface);
            disconnect();
            return false;
        }
        held_.emplace(token, surface);
        return true;
    }
    // Zero-copy: the input already owns an IOSurface-backed CVPixelBuffer. Send its Mach right and
    // hold the pixel buffer until the ACK, so its pool cannot recycle the surface while the viewer
    // reads it.
    bool publishVt(const av::VideoFrame &frame) {
        CVPixelBufferRef buffer = avp::metal::pixelBufferFromFrame(frame);
        if (buffer == nullptr) return false;
        IOSurfaceRef surface = CVPixelBufferGetIOSurface(buffer);
        if (surface == nullptr) return false;
        const uint64_t token = ++sequence_;
        const auto now = std::chrono::steady_clock::now().time_since_epoch();
        avp::ipc::SurfaceInfo info{};
        info.magic = avp::ipc::SURFACE_INFO_MAGIC;
        info.version = avp::ipc::SURFACE_INFO_VERSION;
        info.handle_kind = static_cast<uint16_t>(avp::ipc::SurfaceHandleKind::IOSurfacePort);
        info.width = uint32_t(frame.width());
        info.height = uint32_t(frame.height());
        info.stride = uint32_t(IOSurfaceGetBytesPerRow(surface));
        info.fourcc = TEXINFO_PIX_FMT_BGRA;
        info.planes = 1;
        info.timestamp_ns = uint64_t(std::chrono::duration_cast<std::chrono::nanoseconds>(now).count());
        info.token = token;
        if (!avp::ipc::writeExact(peer_.get(), &info, sizeof(info)) || !sender_.send(surface, token)) {
            disconnect();
            return false;
        }
        CFRetain(buffer);
        held_vt_.emplace(token, buffer);
        return true;
    }
    void tryAccept() {
        avp::ipc::SurfaceFd peer = listener_->acceptPeer();
        if (!peer) return;
        avp::ipc::SurfaceHello hello{};
        if (!avp::ipc::readExact(peer.get(), &hello, sizeof(hello), 1000) ||
            !avp::ipc::isSurfaceHello(reinterpret_cast<const uint8_t *>(&hello), sizeof(hello)) ||
            !sender_.connect(hello.service))
            return;   // drop the connection; a new viewer retries
        peer_ = std::move(peer);
        if (subscription_) subscription_->enable(true);
        if (peer_demand_) {
            peer_session_ = peer_demand_->connect();
            session_text_ = std::to_string(peer_session_);
        }
    }
    void processSocket() {
        if (peer_) readReleases();
        if (!peer_ && std::chrono::steady_clock::now() >= retry_) tryAccept();
        av::VideoFrame frame;
        // A parked atlas supplies no frame to wake this sink. Let the socket wake it immediately on
        // connect, with bounded waits for stop and EOF.
        const bool waiting_for_peer =
            peer_demand_ && !peer_ && std::chrono::steady_clock::now() >= retry_;
        if (!source_->tryGet(frame, waiting_for_peer ? 0 : (peer_ ? 10 : 100))) {
            if (waiting_for_peer) listener_->waitForPeer(100);
            return;
        }
        if (isEofMarker(frame)) {
            finished_ = true;
            return;
        }
        // `!frame` uses avcpp's operator bool, which requires data[0]: a VideoToolbox frame has its
        // pixel buffer in data[3] instead, so test completeness alone.
        if (!peer_ || !frame.isComplete() || held_.size() + held_vt_.size() >= slots_) return;
        if (peer_demand_) {
            const auto *tag = av_dict_get(frame.raw()->metadata, peer_demand_->frame_key, nullptr, 0);
            if (!tag || session_text_ != tag->value) return;
        }
        if (frame.raw()->format == AV_PIX_FMT_VIDEOTOOLBOX) {
            publishVt(frame);
            return;
        }
        if (frame.pixelFormat().get() != AV_PIX_FMT_BGRA) {
            throw Error(std::string("iosurface_sink needs bgra frames, got ") +
                        frame.pixelFormat().name() +
                        " (put filter_video with graph \"format=bgra\" in front of it)");
        }
        if (!ensurePool(frame)) return;
        publishSocket(frame);
    }

public:
    IOSurfaceSink(std::unique_ptr<Source<av::VideoFrame>> &&source, std::string path, unsigned slots,
                  std::unique_ptr<avp::ipc::SurfaceListener> listener)
        : NodeSingleInput<av::VideoFrame>(std::move(source)),
          path_(std::move(path)), listener_(std::move(listener)), slots_(slots) {
        this->auto_eof_ = false;
    }
    virtual ~IOSurfaceSink() {
        releaseSurface();
        releasePool();
        if (subscription_) subscription_->close();
        if (peer_demand_) peer_demand_->disconnect(peer_session_);
    }
    virtual void process() override {
        if (listener_) processSocket();
        else processFile();
    }
    static std::shared_ptr<IOSurfaceSink> create(NodeCreationInfo &nci) {
        EdgeManager &edges = nci.edges;
        const Parameters &params = nci.params;
        std::shared_ptr<Edge<av::VideoFrame>> edge = edges.find<av::VideoFrame>(params["src"]);
        if (params.contains("socket")) {
            const int slots = params.value("pool_size", 4);
            if (slots < 2 || slots > 16) throw Error("iosurface_sink: pool_size must be 2..16");
            const int mode = params.value("socket_mode", 0600);
            if (mode < 0 || mode > 0777) throw Error("iosurface_sink: invalid socket_mode");
            auto listener = std::make_unique<avp::ipc::SurfaceListener>(
                params.at("socket").get<std::string>(), mode_t(mode));
            auto sink = std::make_shared<IOSurfaceSink>(edge->makeSource(), std::string(),
                                                        unsigned(slots), std::move(listener));
            if (params.contains("peer_demand"))
                sink->peer_demand_ = InstanceSharedObjects<avp::mixer::MonitorPeerDemand>::get(
                    nci.instance, params.at("peer_demand").get<std::string>());
            if (params.contains("subscription")) {
                sink->subscription_ = InstanceSharedObjects<avp::mixer::FrameSubscription>::get(
                    nci.instance, params.at("subscription").get<std::string>());
                sink->subscription_->configure({1, 1}, false);
            }
            return sink;
        }
        return std::make_shared<IOSurfaceSink>(edge->makeSource(), std::string(params["path"]), 0,
                                               nullptr);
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
