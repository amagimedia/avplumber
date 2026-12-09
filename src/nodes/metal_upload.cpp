#include "node_common.hpp"

// Uploads a CPU BGRA frame into a pooled VideoToolbox frame, so software-decoded sources (a card,
// a file, an ffmpeg filter chain) can feed the Metal compositor. One copy; the card and file
// sources have no zero-copy Metal path yet.

#ifdef __APPLE__
#include <cstring>

#include "../metal/MetalFramePool.hpp"
#include "../metal/vt_frame.hpp"

class MetalUpload : public NodeSISO<av::VideoFrame, av::VideoFrame>,
                    public ReportsFinishByFlag,
                    public IVideoFormatSource,
                    public IFrameRateSource,
                    public ITimeBaseSource {
    std::unique_ptr<avp::metal::MetalFramePool> pool_;
    int width_ = 0;
    int height_ = 0;
    av::Rational frame_rate_{0, 1};

    void ensurePool(int width, int height) {
        if (pool_ != nullptr && width_ == width && height_ == height) return;
        width_ = width;
        height_ = height;
        pool_ = std::make_unique<avp::metal::MetalFramePool>(width, height, AV_PIX_FMT_BGRA);
    }

public:
    MetalUpload(std::unique_ptr<SourceType> &&source, std::unique_ptr<SinkType> &&sink,
                av::Rational fps)
        : NodeSISO<av::VideoFrame, av::VideoFrame>(std::move(source), std::move(sink)),
          frame_rate_(fps) {}
    virtual int width() override { return width_; }
    virtual int height() override { return height_; }
    virtual av::PixelFormat pixelFormat() override { return av::PixelFormat(AV_PIX_FMT_VIDEOTOOLBOX); }
    virtual av::PixelFormat realPixelFormat() override { return av::PixelFormat(AV_PIX_FMT_BGRA); }
    virtual av::Rational frameRate() override { return frame_rate_; }
    virtual av::Rational timeBase() override {
        return frame_rate_.getNumerator() > 0
                   ? av::Rational(frame_rate_.getDenominator(), frame_rate_.getNumerator())
                   : av::Rational(1, 30);
    }
    virtual void process() override {
        av::VideoFrame input = source_->get();
        if (!input.isComplete()) return;
        if (input.raw()->format != AV_PIX_FMT_BGRA)
            throw Error(std::string("metal_upload needs bgra frames, got ") +
                        input.pixelFormat().name() +
                        " (put filter_video with graph \"format=bgra\" in front of it)");
        ensurePool(input.width(), input.height());
        av::VideoFrame output = pool_->acquire();
        if (!output.isComplete()) {
            wallclock.sleepms(1);
            return;
        }
        CVPixelBufferRef buffer = avp::metal::pixelBufferFromFrame(output);
        if (buffer == nullptr || CVPixelBufferLockBaseAddress(buffer, 0) != kCVReturnSuccess) return;
        auto *destination = static_cast<uint8_t *>(CVPixelBufferGetBaseAddress(buffer));
        const size_t destination_stride = CVPixelBufferGetBytesPerRow(buffer);
        const uint8_t *source = input.raw()->data[0];
        const size_t source_stride = input.raw()->linesize[0];
        const size_t row = size_t(input.width()) * 4;
        for (int y = 0; y < input.height(); ++y)
            std::memcpy(destination + y * destination_stride, source + y * source_stride, row);
        CVPixelBufferUnlockBaseAddress(buffer, 0);
        output.setTimeBase(input.timeBase());
        output.setPts(input.pts());
        output.setComplete(true);
        this->sink_->put(output);
    }
    static std::shared_ptr<MetalUpload> create(NodeCreationInfo &nci) {
        const Parameters &params = nci.params;
        av::Rational fps = params.count("fps") ? parseRatio(params["fps"]) : av::Rational(0, 1);
        return NodeSISO<av::VideoFrame, av::VideoFrame>::createCommon<MetalUpload>(
            nci.edges, params, fps);
    }
};
#else
class MetalUpload : public Node {
public:
    static std::shared_ptr<MetalUpload> create(NodeCreationInfo &) {
        throw Error("metal_upload is macOS-only");
    }
};
#endif

DECLNODE(metal_upload, MetalUpload);
