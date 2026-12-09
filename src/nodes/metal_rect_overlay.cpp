#include "node_common.hpp"

// Source-paced Metal compositor: each output draws the newest frame of every input as the resolved
// layer list (compositor_layers.hpp), onto a pooled BGRA VideoToolbox frame. It is the macOS
// counterpart of cuda_rect_overlay; the clocked mixer_compositor and keyer come later.

#ifdef __APPLE__
#include <mutex>

#include "../metal/MetalFramePool.hpp"
#include "../metal/MetalRectDraw.hpp"
#include "../mixer/primitives/compositor_layers.hpp"
#include "../mixer/primitives/source_mask.hpp"

class MetalRectOverlay : public NodeMultiInput<av::VideoFrame>,
                         public NodeSingleOutput<av::VideoFrame>,
                         public ReportsFinishByFlag,
                         public IVideoFormatSource,
                         public IFrameRateSource,
                         public ITimeBaseSource,
                         public IInputsObjects {
    std::unique_ptr<avp::metal::MetalFramePool> pool_;
    std::unique_ptr<avp::metal::MetalRectDraw> draw_;
    std::mutex layers_mutex_;
    std::vector<avp::mixer::LayerSpec> layers_;
    avp::mixer::SourceMask active_inputs_;
    std::string metadata_key_;
    std::vector<av::VideoFrame> held_;
    std::vector<bool> held_valid_;
    std::vector<bool> input_eof_;
    int width_ = 0;
    int height_ = 0;
    av::Rational frame_rate_{0, 1};
    bool sent_eof_ = false;

    void resizeInputs() {
        held_.resize(source_edges_.size());
        held_valid_.assign(source_edges_.size(), false);
        input_eof_.assign(source_edges_.size(), false);
    }
    bool allEof() const {
        for (const bool eof : input_eof_) if (!eof) return false;
        return !input_eof_.empty();
    }

public:
    MetalRectOverlay(std::unique_ptr<SinkType> &&sink, InstanceData &instance, int width, int height,
                     AVPixelFormat format)
        : NodeMultiInput<av::VideoFrame>(),
          NodeSingleOutput<av::VideoFrame>(std::move(sink)),
          width_(width),
          height_(height) {
        this->auto_eof_ = false;
        avp::metal::Canvas canvas{width, height, format, AVCOL_TRC_UNSPECIFIED, false};
        draw_ = std::make_unique<avp::metal::MetalRectDraw>(instance, canvas);
        pool_ = std::make_unique<avp::metal::MetalFramePool>(width, height, format);
    }
    virtual int width() override { return width_; }
    virtual int height() override { return height_; }
    virtual av::PixelFormat pixelFormat() override { return av::PixelFormat(AV_PIX_FMT_VIDEOTOOLBOX); }
    virtual av::PixelFormat realPixelFormat() override { return av::PixelFormat(AV_PIX_FMT_BGRA); }
    virtual av::Rational frameRate() override {
        if (frame_rate_.getNumerator() > 0) return frame_rate_;
        if (!source_edges_.empty()) {
            auto source = source_edges_.front()->template findNodeUp<IFrameRateSource>();
            if (source) return source->frameRate();
        }
        return {0, 1};
    }
    virtual av::Rational timeBase() override {
        const av::Rational rate = frameRate();
        return rate.getNumerator() > 0 ? av::Rational(rate.getDenominator(), rate.getNumerator())
                                       : av::Rational(1, 30);
    }
    virtual void stop() override {
        NodeMultiInput<av::VideoFrame>::stop();
        finished_ = true;
    }
    // The mixer's scene controls: which inputs draw, and the layer list.
    void setObject(const std::string key, const Parameters &value) override {
        std::lock_guard<std::mutex> lock(layers_mutex_);
        if (key == "active_inputs") {
            active_inputs_ = avp::mixer::parseSourceMask(value);
        } else if (key == "layers") {
            layers_ = avp::mixer::parseLayersArray(value);
        } else if (key == "composition") {
            if (value.contains("layers")) layers_ = avp::mixer::parseLayersArray(value["layers"]);
            if (value.contains("active_inputs"))
                active_inputs_ = avp::mixer::parseSourceMask(value["active_inputs"]);
        } else {
            throw Error("metal_rect_overlay: unknown object " + key);
        }
    }
    virtual void process() override {
        bool any = false;
        for (size_t i = 0; i < source_edges_.size(); ++i) {
            while (true) {
                av::VideoFrame *p = source_edges_[i]->peek();
                if (p == nullptr) break;
                if (isEofMarker(*p)) {
                    source_edges_[i]->pop();
                    input_eof_[i] = true;
                    break;
                }
                if (!p->isComplete()) break;
                av::VideoFrame frame = *p;
                source_edges_[i]->pop();
                held_[i] = std::move(frame);
                held_valid_[i] = true;
                any = true;
            }
        }
        if (!any) {
            if (allEof() && !sent_eof_) {
                sent_eof_ = true;
                av::VideoFrame eof;
                eof.setPts(NOTS);
                this->sink_->put(eof);
                finished_ = true;
                return;
            }
            this->waitForInput();
            return;
        }
        std::vector<avp::mixer::LayerSpec> layers;
        avp::mixer::SourceMask active;
        {
            std::lock_guard<std::mutex> lock(layers_mutex_);
            layers = layers_;
            active = active_inputs_;
        }
        std::vector<const av::VideoFrame *> sources(held_.size(), nullptr);
        const av::VideoFrame *meta = nullptr;
        av::Timestamp pts = NOTS;
        for (size_t i = 0; i < held_.size(); ++i) {
            if (!held_valid_[i] || !active.test(i)) continue;
            sources[i] = &held_[i];
            if (meta == nullptr) meta = &held_[i];
            if (pts.isNoPts() || held_[i].pts() > pts) pts = held_[i].pts();
        }
        if (!metadata_key_.empty() && meta != nullptr && meta->raw() != nullptr) {
            const auto *entry =
                av_dict_get(meta->raw()->metadata, metadata_key_.c_str(), nullptr, 0);
            if (entry != nullptr) avp::mixer::applyLayerMetadata(layers, entry->value);
        }
        const auto ops = avp::mixer::resolveDrawOps(sources, layers, width_, height_,
                                                    AV_PIX_FMT_BGRA);
        av::VideoFrame output = pool_->acquire();
        if (!output.isComplete()) {
            wallclock.sleepms(1);
            return;
        }
        draw_->draw(ops, output, meta);
        output.setTimeBase(meta != nullptr ? meta->timeBase() : av::Rational(1, 30));
        output.setPts(pts);
        this->sink_->put(output);
    }
    static std::shared_ptr<MetalRectOverlay> create(NodeCreationInfo &nci) {
        const Parameters &params = nci.params;
        const int width = params.value("width", 1920);
        const int height = params.value("height", 1080);
        if (width <= 0 || height <= 0)
            throw Error("metal_rect_overlay: width and height must be positive");
        const std::string sw_format = params.value("sw_format", std::string("bgra"));
        const AVPixelFormat format = av_get_pix_fmt(sw_format.c_str());
        if (!avp::metal::MetalRectDraw::canvasSupported(format))
            throw Error("metal_rect_overlay: sw_format must be bgra");
        std::shared_ptr<Edge<av::VideoFrame>> edge =
            nci.edges.find<av::VideoFrame>(params["dst"]);
        auto node = std::make_shared<MetalRectOverlay>(
            make_unique<EdgeSink<av::VideoFrame>>(edge), nci.instance, width, height, format);
        node->createSourcesFromParameters(nci.edges, params);
        node->resizeInputs();
        node->active_inputs_.set();
        if (params.contains("layers")) node->layers_ = avp::mixer::parseLayersParam(params);
        node->metadata_key_ = params.value("metadata_key", std::string());
        if (params.contains("fps")) node->frame_rate_ = parseRatio(params["fps"]);
        return node;
    }
};
#else
class MetalRectOverlay : public Node {
public:
    static std::shared_ptr<MetalRectOverlay> create(NodeCreationInfo &) {
        throw Error("metal_rect_overlay is macOS-only");
    }
};
#endif

DECLNODE(metal_rect_overlay, MetalRectOverlay);
