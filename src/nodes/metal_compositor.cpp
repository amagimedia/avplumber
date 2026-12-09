#include "node_common.hpp"

// The macOS counterpart of mixer_compositor: a clocked scene/AUX compositor. It reuses the
// mixer's Playout/TickGrid (each tick shows the newest frame of every input at or before it) and
// the Metal draw; the CUDA-specific staged compositions, flatten and VMM are not here yet.

#ifdef __APPLE__
#include <mutex>
#include <optional>

#include "../metal/MetalFramePool.hpp"
#include "../metal/MetalRectDraw.hpp"
#include "../mixer/Playout.hpp"
#include "../mixer/primitives/MonotonicClock.hpp"
#include "../mixer/primitives/TickGrid.hpp"
#include "../mixer/primitives/compositor_layers.hpp"
#include "../mixer/primitives/frame_subscription.hpp"
#include "../mixer/primitives/source_mask.hpp"

class MetalCompositor : public NodeMultiInput<av::VideoFrame>,
                        public NodeSingleOutput<av::VideoFrame>,
                        public ReportsFinishByFlag,
                        public IVideoFormatSource,
                        public IFrameRateSource,
                        public ITimeBaseSource,
                        public IInputsObjects,
                        public IReturnsObjects {
    InstanceData &instance_;
    std::unique_ptr<avp::metal::MetalFramePool> pool_;
    std::unique_ptr<avp::metal::MetalRectDraw> draw_;
    std::unique_ptr<avp::mixer::Playout<av::VideoFrame>> playout_;
    // The source fan-outs are one_to_many nodes with subscribed outputs: this node enables its
    // own input's subscription, so they forward while it is active.
    std::vector<std::shared_ptr<avp::mixer::FrameSubscription>> subscriptions_;
    std::mutex layers_mutex_;
    std::vector<avp::mixer::LayerSpec> layers_;
    avp::mixer::SourceMask active_inputs_;
    std::string composition_revision_;   // stamped on frames; a take completes on its first one
    // Control commands arrive on another thread while this one may hold a pending playout
    // decision; the tick applies them, where nothing is pending (as mixer_compositor stages its
    // composition for its render thread).
    std::optional<std::vector<avp::mixer::LayerSpec>> pending_layers_;
    std::optional<avp::mixer::SourceMask> pending_active_;
    std::optional<avp::mixer::SourceMask> pending_prewarm_;
    std::optional<size_t> pending_release_;
    std::string pending_revision_;
    bool pending_revision_set_ = false;
    bool pending_warm_reset_ = false;
    std::string metadata_key_;
    int width_ = 0;
    int height_ = 0;
    av::Rational frame_rate_{0, 1};
    uint64_t output_drops_ = 0;
    uint64_t frame_counter_ = 0;
    bool sent_eof_ = false;

    void setActive(const avp::mixer::SourceMask &mask) {
        {
            std::lock_guard<std::mutex> lock(layers_mutex_);
            active_inputs_ = mask;
        }
        for (size_t i = 0; i < source_edges_.size(); ++i) {
            playout_->setActive(i, mask.test(i));
            if (i < subscriptions_.size() && subscriptions_[i]) subscriptions_[i]->enable(mask.test(i));
        }
    }

    // Called at the top of a tick: no playout decision is pending here, so setActive/resetInput
    // and the new composition can be applied safely. Layers and revision switch together.
    void applyPendingControls() {
        std::optional<std::vector<avp::mixer::LayerSpec>> layers;
        std::optional<avp::mixer::SourceMask> active, prewarm;
        std::optional<size_t> release;
        bool warm_reset = false;
        {
            std::lock_guard<std::mutex> lock(layers_mutex_);
            layers = std::move(pending_layers_);
            pending_layers_.reset();
            active = pending_active_;
            pending_active_.reset();
            prewarm = pending_prewarm_;
            pending_prewarm_.reset();
            release = pending_release_;
            pending_release_.reset();
            warm_reset = std::exchange(pending_warm_reset_, false);
            if (layers) layers_ = std::move(*layers);
            if (std::exchange(pending_revision_set_, false))
                composition_revision_ = std::move(pending_revision_);
        }
        if (active) setActive(*active);
        if (prewarm)
            for (size_t i = 0; i < source_edges_.size(); ++i) playout_->setPrewarm(i, prewarm->test(i));
        if (release) playout_->releaseInput(*release);
        if (warm_reset)
            for (size_t i = 0; i < source_edges_.size(); ++i) playout_->resetInput(i);
    }

public:
    MetalCompositor(std::unique_ptr<SinkType> &&sink, InstanceData &instance, int width, int height,
                    AVPixelFormat format, av::Rational fps)
        : NodeMultiInput<av::VideoFrame>(),
          NodeSingleOutput<av::VideoFrame>(std::move(sink)),
          instance_(instance),
          width_(width),
          height_(height),
          frame_rate_(fps) {
        this->auto_eof_ = false;
        avp::metal::Canvas canvas{width, height, format, AVCOL_TRC_UNSPECIFIED, false};
        draw_ = std::make_unique<avp::metal::MetalRectDraw>(instance, canvas);
        pool_ = std::make_unique<avp::metal::MetalFramePool>(width, height, format);
    }
    virtual int width() override { return width_; }
    virtual int height() override { return height_; }
    virtual av::PixelFormat pixelFormat() override { return av::PixelFormat(AV_PIX_FMT_VIDEOTOOLBOX); }
    virtual av::PixelFormat realPixelFormat() override { return av::PixelFormat(AV_PIX_FMT_BGRA); }
    virtual av::Rational frameRate() override { return frame_rate_; }
    virtual av::Rational timeBase() override { return av_inv_q(frame_rate_.getValue()); }
    virtual void stop() override {
        NodeMultiInput<av::VideoFrame>::stop();
        finished_ = true;
    }
    Parameters getObject(const std::string key) override {
        if (key != "status") throw Error("metal_compositor: unknown object " + key);
        Parameters per_input = Parameters::array();
        for (size_t i = 0; i < source_edges_.size(); ++i) {
            const auto &stats = playout_->stats(i);
            per_input.push_back({{"repeats", stats.repeats},
                                 {"discarded", stats.discarded},
                                 {"overflow", stats.overflow}});
        }
        return {{"output_drops", output_drops_},
                {"composition_revision", composition_revision_},
                {"playout", {{"missed_deadlines", playout_->missedDeadlines()},
                             {"frames", frame_counter_}}},
                {"per_input", per_input}};
    }
    void setObject(const std::string key, const Parameters &value) override {
        if (key == "active_inputs") {
            const auto mask = avp::mixer::parseSourceMask(value);
            std::lock_guard<std::mutex> lock(layers_mutex_);
            pending_active_ = mask;
        } else if (key == "layers") {
            auto layers = avp::mixer::parseLayersArray(value);
            std::lock_guard<std::mutex> lock(layers_mutex_);
            pending_layers_ = std::move(layers);
        } else if (key == "composition") {
            if (value.contains("revision") && !value.at("revision").is_string())
                throw Error("metal_compositor: revision must be a string");
            std::optional<std::vector<avp::mixer::LayerSpec>> layers;
            if (value.contains("layers")) {
                layers = avp::mixer::parseLayersArray(value["layers"]);
                for (size_t i = 0; i < layers->size(); ++i)
                    if ((*layers)[i].sourceIndex(i) >= source_edges_.size())
                        throw Error("metal_compositor: invalid input index");
            }
            std::optional<avp::mixer::SourceMask> mask;
            if (value.contains("active_inputs"))
                mask = avp::mixer::parseSourceMask(value["active_inputs"]);
            std::lock_guard<std::mutex> lock(layers_mutex_);
            if (layers) pending_layers_ = std::move(layers);
            if (value.contains("revision")) {
                pending_revision_ = value.at("revision").get<std::string>();
                pending_revision_set_ = true;
            }
            if (mask) pending_active_ = mask;
        } else if (key == "reset_counters") {
            output_drops_ = 0;
            frame_counter_ = 0;
            playout_->resetCounters();
        } else if (key == "release_input") {
            const auto input = value.get<size_t>();
            if (input >= source_edges_.size()) throw Error("metal_compositor: invalid input index");
            std::lock_guard<std::mutex> lock(layers_mutex_);
            pending_release_ = input;
        } else if (key == "prewarm_inputs") {
            const auto mask = avp::mixer::parseSourceMask(value);
            std::lock_guard<std::mutex> lock(layers_mutex_);
            pending_prewarm_ = mask;
        } else if (key == "warm_reset") {
            std::lock_guard<std::mutex> lock(layers_mutex_);
            pending_warm_reset_ = true;
        } else {
            throw Error("metal_compositor: unknown object " + key);
        }
    }
    virtual void process() override {
        applyPendingControls();
        const int64_t now = avp::mixer::monotonicNs();
        for (size_t i = 0; i < source_edges_.size(); ++i) {
            for (int n = 0; n < 8; ++n) {
                av::VideoFrame *frame = source_edges_[i]->peek();
                if (frame == nullptr) break;
                if (isEofMarker(*frame)) {
                    playout_->endInput(i);
                    source_edges_[i]->pop();
                    break;
                }
                if (frame->isComplete() && frame->pts().isValid()) {
                    const int64_t timestamp = frame->pts().timestamp({1, 1000000000});
                    av::VideoFrame moved = std::move(*frame);
                    playout_->push(i, std::move(moved), timestamp);
                }
                source_edges_[i]->pop();
            }
        }
        if (playout_->finished()) {
            if (!sent_eof_) {
                sent_eof_ = true;
                av::VideoFrame eof;
                eof.setPts(NOTS);
                this->sink_->put(eof);
                finished_ = true;
            }
            return;
        }
        playout_->discardSuperseded(now);
        const auto *decision = playout_->prepare(now, true);
        if (decision == nullptr) {
            this->waitForInput(avp::mixer::waitMilliseconds(playout_->nextDeadline(), now));
            return;
        }
        std::vector<avp::mixer::LayerSpec> layers;
        avp::mixer::SourceMask active;
        std::string revision;
        {
            std::lock_guard<std::mutex> lock(layers_mutex_);
            layers = layers_;
            active = active_inputs_;
            revision = composition_revision_;
        }
        std::vector<const av::VideoFrame *> sources(decision->frames.size(), nullptr);
        const av::VideoFrame *metadata = nullptr;
        for (size_t i = 0; i < decision->frames.size(); ++i) {
            const auto &frame = decision->frames[i];
            if (active.test(i) && frame) {
                sources[i] = &*frame;
                if (metadata == nullptr) metadata = &*frame;
            }
        }
        if (!metadata_key_.empty() && metadata != nullptr && metadata->raw() != nullptr) {
            const auto *entry =
                av_dict_get(metadata->raw()->metadata, metadata_key_.c_str(), nullptr, 0);
            if (entry != nullptr) avp::mixer::applyLayerMetadata(layers, entry->value);
        }
        const auto ops = avp::mixer::resolveDrawOps(sources, layers, width_, height_,
                                                    AV_PIX_FMT_BGRA);
        av::VideoFrame output = pool_->acquire();
        if (output.isComplete()) {
            draw_->draw(ops, output, metadata);
            if (!revision.empty())
                av_dict_set(&output.raw()->metadata, "avp.mixer.scene", revision.c_str(), 0);
            output.setTimeBase(timeBase());
            output.setPts(av::Timestamp(decision->index, av_inv_q(frame_rate_.getValue())));
            this->sink_->put(output);
            ++frame_counter_;
        } else {
            ++output_drops_;
        }
        playout_->commit();
    }
    static std::shared_ptr<MetalCompositor> create(NodeCreationInfo &nci) {
        const Parameters &params = nci.params;
        const int width = params.value("width", 1920);
        const int height = params.value("height", 1080);
        if (width <= 0 || height <= 0)
            throw Error("metal_compositor: width and height must be positive");
        const std::string sw_format = params.value("sw_format", std::string("bgra"));
        const AVPixelFormat format = av_get_pix_fmt(sw_format.c_str());
        if (!avp::metal::MetalRectDraw::canvasSupported(format))
            throw Error("metal_compositor: sw_format must be bgra");
        if (!params.contains("fps")) throw Error("metal_compositor: fps is required");
        const av::Rational fps = parseRatio(params["fps"]);
        const std::optional<double> latency =
            params.contains("latency_ms")
                ? std::optional<double>(params.value("latency_ms", 0.0))
                : std::nullopt;
        std::shared_ptr<Edge<av::VideoFrame>> edge =
            nci.edges.find<av::VideoFrame>(params["dst"]);
        auto node = std::make_shared<MetalCompositor>(make_unique<EdgeSink<av::VideoFrame>>(edge),
                                                      nci.instance, width, height, format, fps);
        node->createSourcesFromParameters(nci.edges, params);
        node->playout_ = std::make_unique<avp::mixer::Playout<av::VideoFrame>>(
            node->source_edges_.size(), avp::mixer::TickGrid(fps), latency,
            avp::mixer::TimestampMode::Presentation);
        node->active_inputs_.set();
        if (params.contains("layers")) node->layers_ = avp::mixer::parseLayersParam(params);
        node->metadata_key_ = params.value("metadata_key", std::string());
        if (params.contains("subscriptions")) {
            const auto names = jsonToStringList(params["subscriptions"]);
            if (names.size() != node->source_edges_.size())
                throw Error("metal_compositor: subscriptions must match inputs");
            for (const auto &name : names) {
                if (name.empty()) {
                    node->subscriptions_.push_back(nullptr);
                    continue;
                }
                auto subscription =
                    InstanceSharedObjects<avp::mixer::FrameSubscription>::get(nci.instance, name);
                subscription->configure(fps, true);
                node->subscriptions_.push_back(subscription);
            }
        }
        if (params.contains("active_inputs"))
            node->active_inputs_ = avp::mixer::parseSourceMask(params["active_inputs"]);
        node->setActive(node->active_inputs_);
        if (params.contains("pgm_delay_frames") && !node->source_edges_.empty())
            node->playout_->setInputOffset(node->source_edges_.size() - 1,
                                           params.value("pgm_delay_frames", 0));
        return node;
    }
};
#else
class MetalCompositor : public Node {
public:
    static std::shared_ptr<MetalCompositor> create(NodeCreationInfo &) {
        throw Error("metal_compositor is macOS-only");
    }
};
#endif

DECLNODE(metal_compositor, MetalCompositor);
