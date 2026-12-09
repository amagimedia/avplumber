#include "node_common.hpp"

// A VideoToolbox test pattern: fills a pooled, Metal-compatible CVPixelBuffer with a moving
// gradient and hands it on as AV_PIX_FMT_VIDEOTOOLBOX. It proves the zero-copy carrier
// (CVPixelBuffer/IOSurface on av::VideoFrame) through iosurface_sink to the viewer, and gives the
// Metal compositor a source to draw before the mixer backend exists.

#ifdef __APPLE__
#include <algorithm>
#include <chrono>
#include <string>
#include <utility>

#include "../metal/MetalFramePool.hpp"
#include "../metal/vt_frame.hpp"

class MetalTestPattern : public NodeSingleOutput<av::VideoFrame>,
                         public IStoppable,
                         public ReportsFinishByFlag,
                         public IVideoFormatSource,
                         public IFrameRateSource,
                         public ITimeBaseSource {
    std::unique_ptr<avp::metal::MetalFramePool> pool_;
    int width_ = 0;
    int height_ = 0;
    av::Rational frame_rate_{30, 1};
    uint64_t frames_ = 0;
    int phase_ = 0;
    std::string pattern_ = "gradient";
    std::chrono::steady_clock::time_point next_{};

    void fill(const av::VideoFrame &frame) {
        CVPixelBufferRef buffer = avp::metal::pixelBufferFromFrame(frame);
        if (buffer == nullptr) return;
        if (CVPixelBufferLockBaseAddress(buffer, 0) != kCVReturnSuccess) return;
        auto *base = static_cast<uint8_t *>(CVPixelBufferGetBaseAddress(buffer));
        const size_t stride = CVPixelBufferGetBytesPerRow(buffer);
        if (pattern_ == "hdr") {
            // P010: a limited-range luma ramp with neutral chroma; process() tags it HLG/BT.2020.
            auto *luma = static_cast<uint8_t *>(CVPixelBufferGetBaseAddressOfPlane(buffer, 0));
            const size_t luma_stride = CVPixelBufferGetBytesPerRowOfPlane(buffer, 0);
            auto *chroma = static_cast<uint8_t *>(CVPixelBufferGetBaseAddressOfPlane(buffer, 1));
            const size_t chroma_stride = CVPixelBufferGetBytesPerRowOfPlane(buffer, 1);
            for (int y = 0; y < height_; ++y) {
                auto *row = reinterpret_cast<uint16_t *>(luma + y * luma_stride);
                for (int x = 0; x < width_; ++x) {
                    const int code = 64 + (x * (940 - 64)) / std::max(1, width_ - 1);
                    row[x] = static_cast<uint16_t>(code << 6);
                }
            }
            for (int y = 0; y < height_ / 2; ++y) {
                auto *row = reinterpret_cast<uint16_t *>(chroma + y * chroma_stride);
                for (int x = 0; x < width_ / 2; ++x) {
                    row[2 * x] = static_cast<uint16_t>(512 << 6);
                    row[2 * x + 1] = static_cast<uint16_t>(512 << 6);
                }
            }
            CVPixelBufferUnlockBaseAddress(buffer, 0);
            return;
        }
        if (pattern_ == "green") {
            // A green screen with a moving opaque box, for the chroma key.
            const int box_x = int((frames_ * 6) % std::max(1, width_ - 200));
            const int box_y = (height_ - 200) / 2;
            for (int y = 0; y < height_; ++y) {
                uint8_t *row = base + y * stride;
                for (int x = 0; x < width_; ++x) {
                    uint8_t *p = row + x * 4;
                    const bool box = x >= box_x && x < box_x + 200 && y >= box_y && y < box_y + 200;
                    if (box) {
                        p[0] = 255; p[1] = 64; p[2] = 64;   // BGR: a blue box
                    } else {
                        p[0] = 0; p[1] = 255; p[2] = 0;     // BGR: green
                    }
                    p[3] = 255;
                }
            }
            CVPixelBufferUnlockBaseAddress(buffer, 0);
            return;
        }
        const int shift = int(frames_ * 4 + phase_) & 255;
        for (int y = 0; y < height_; ++y) {
            uint8_t *row = base + y * stride;
            for (int x = 0; x < width_; ++x) {
                uint8_t *p = row + x * 4;
                p[0] = static_cast<uint8_t>(x + shift);   // B
                p[1] = static_cast<uint8_t>(y);           // G
                p[2] = static_cast<uint8_t>(x - shift);   // R
                p[3] = 255;                               // A
            }
        }
        CVPixelBufferUnlockBaseAddress(buffer, 0);
    }

public:
    MetalTestPattern(std::unique_ptr<SinkType> &&sink, int width, int height, av::Rational fps,
                     int phase, std::string pattern)
        : NodeSingleOutput(std::move(sink)),
          width_(width),
          height_(height),
          frame_rate_(fps),
          phase_(phase),
          pattern_(std::move(pattern)) {
        pool_ = std::make_unique<avp::metal::MetalFramePool>(
            width_, height_, pattern_ == "hdr" ? AV_PIX_FMT_P010LE : AV_PIX_FMT_BGRA);
        next_ = std::chrono::steady_clock::now();
    }
    virtual int width() override { return width_; }
    virtual int height() override { return height_; }
    virtual av::PixelFormat pixelFormat() override { return av::PixelFormat(AV_PIX_FMT_VIDEOTOOLBOX); }
    virtual av::PixelFormat realPixelFormat() override {
        return av::PixelFormat(pattern_ == "hdr" ? AV_PIX_FMT_P010LE : AV_PIX_FMT_BGRA);
    }
    virtual av::Rational frameRate() override { return frame_rate_; }
    virtual av::Rational timeBase() override {
        return {frame_rate_.getDenominator(), frame_rate_.getNumerator()};
    }
    virtual void stop() override { finished_ = true; }
    virtual void process() override {
        av::VideoFrame frame = pool_->acquire();
        if (!frame.isComplete()) {
            wallclock.sleepms(1);
            return;
        }
        fill(frame);
        if (pattern_ == "hdr") {
            frame.raw()->color_trc = AVCOL_TRC_ARIB_STD_B67;
            frame.raw()->color_primaries = AVCOL_PRI_BT2020;
            frame.raw()->colorspace = AVCOL_SPC_BT2020_NCL;
            frame.raw()->color_range = AVCOL_RANGE_MPEG;
        }
        frame.setTimeBase({frame_rate_.getDenominator(), frame_rate_.getNumerator()});
        frame.raw()->pts = int64_t(frames_);
        ++frames_;
        this->sink_->put(frame);

        next_ += std::chrono::microseconds(1000000 * frame_rate_.getDenominator() /
                                           frame_rate_.getNumerator());
        const auto now = std::chrono::steady_clock::now();
        if (next_ > now) std::this_thread::sleep_until(next_);
        else next_ = now;
    }
    static std::shared_ptr<MetalTestPattern> create(NodeCreationInfo &nci) {
        const Parameters &params = nci.params;
        const int width = params.value("width", 1920);
        const int height = params.value("height", 1080);
        if (width <= 0 || height <= 0) throw Error("metal_test_pattern: width and height must be positive");
        auto fps = params.count("fps") ? parseRatio(params["fps"]) : av::Rational(30, 1);
        std::shared_ptr<Edge<av::VideoFrame>> edge =
            nci.edges.find<av::VideoFrame>(params["dst"]);
        return std::make_shared<MetalTestPattern>(
            make_unique<EdgeSink<av::VideoFrame>>(edge), width, height, fps,
            params.value("phase", 0), params.value("pattern", std::string("gradient")));
    }
};
#else
class MetalTestPattern : public Node {
public:
    static std::shared_ptr<MetalTestPattern> create(NodeCreationInfo &) {
        throw Error("metal_test_pattern is macOS-only");
    }
};
#endif

DECLNODE(metal_test_pattern, MetalTestPattern);
