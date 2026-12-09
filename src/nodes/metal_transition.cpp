#include "node_common.hpp"

// A two-input Metal crossfade/dip, the macOS counterpart of the transition_cuda filter. The
// orchestrator sends `filter_command` alpha/mode/color values to `<switcher>_transition`; the alpha
// is an expression in `t` (seconds on the program timeline), evaluated per frame.

#ifdef __APPLE__
#include <algorithm>
#include <cmath>
#include <cstdio>
#include <mutex>
#include <string>

extern "C" {
#include <libavutil/eval.h>
#include <libavutil/rational.h>
}

#include "../metal/MetalFramePool.hpp"
#include "../metal/MetalRectDraw.hpp"

class MetalTransition : public NodeMultiInput<av::VideoFrame>,
                        public NodeSingleOutput<av::VideoFrame>,
                        public ReportsFinishByFlag,
                        public IVideoFormatSource,
                        public IFrameRateSource,
                        public ITimeBaseSource,
                        public IInputsObjects {
    InstanceData &instance_;
    std::unique_ptr<avp::metal::MetalFramePool> pool_;
    std::unique_ptr<avp::metal::MetalRectDraw> draw_;
    std::vector<av::VideoFrame> held_;
    std::vector<bool> valid_;
    std::vector<bool> eof_;
    std::mutex mutex_;
    std::string alpha_expression_ = "0";
    bool dip_ = false;
    float dip_color_[3] = {0.f, 0.f, 0.f};
    int width_ = 0;
    int height_ = 0;
    av::Rational frame_rate_{30, 1};
    bool sent_eof_ = false;

    static float clamp01(double value) { return float(std::clamp(value, 0.0, 1.0)); }
    // "Y:Cb:Cr" 8-bit limited-range codes, as the orchestrator sends a dip colour.
    static void parseDipColor(const std::string &text, float rgb[3]) {
        int y = 0, cb = 128, cr = 128;
        std::sscanf(text.c_str(), "%d:%d:%d", &y, &cb, &cr);
        const double Y = (y - 16) / 219.0, Cb = (cb - 128) / 224.0, Cr = (cr - 128) / 224.0;
        rgb[0] = clamp01(Y + 1.5748 * Cr);
        rgb[1] = clamp01(Y - 0.1873 * Cb - 0.4681 * Cr);
        rgb[2] = clamp01(Y + 1.8556 * Cb);
    }
    static double evalAlpha(const std::string &expression, double t) {
        const char *names[] = {"t", nullptr};
        double values[] = {t};
        double value = 0;
        if (av_expr_parse_and_eval(&value, expression.c_str(), names, values, nullptr, nullptr,
                                   nullptr, nullptr, nullptr, 0, nullptr) < 0)
            return 0;
        return std::clamp(value, 0.0, 1.0);
    }

public:
    MetalTransition(std::unique_ptr<SinkType> &&sink, InstanceData &instance, int width, int height,
                    av::Rational fps)
        : NodeMultiInput<av::VideoFrame>(),
          NodeSingleOutput<av::VideoFrame>(std::move(sink)),
          instance_(instance),
          width_(width),
          height_(height),
          frame_rate_(fps) {
        this->auto_eof_ = false;
        ensureCanvas(width, height);
    }
    void ensureCanvas(int width, int height) {
        if (width <= 0 || height <= 0) return;
        if (draw_ != nullptr && width_ == width && height_ == height) return;
        width_ = width;
        height_ = height;
        avp::metal::Canvas canvas{width, height, AV_PIX_FMT_BGRA, AVCOL_TRC_UNSPECIFIED, false};
        draw_ = std::make_unique<avp::metal::MetalRectDraw>(instance_, canvas);
        pool_ = std::make_unique<avp::metal::MetalFramePool>(width, height, AV_PIX_FMT_BGRA);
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
    void setObject(const std::string key, const Parameters &value) override {
        if (key != "filter_command") throw Error("metal_transition: unknown object " + key);
        const std::string command = value.value("command", std::string());
        const std::string argument = value.value("argument", std::string());
        std::lock_guard<std::mutex> lock(mutex_);
        if (command == "alpha") alpha_expression_ = argument;
        else if (command == "mode") dip_ = argument == "dip";
        else if (command == "color") parseDipColor(argument, dip_color_);
    }
    virtual void process() override {
        bool any = false;
        for (size_t i = 0; i < source_edges_.size() && i < 2; ++i) {
            while (true) {
                av::VideoFrame *frame = source_edges_[i]->peek();
                if (frame == nullptr) break;
                if (isEofMarker(*frame)) {
                    source_edges_[i]->pop();
                    eof_[i] = true;
                    break;
                }
                if (!frame->isComplete()) break;
                av::VideoFrame moved = *frame;
                source_edges_[i]->pop();
                held_[i] = std::move(moved);
                valid_[i] = true;
                any = true;
            }
        }
        if (!any) {
            if (std::all_of(eof_.begin(), eof_.end(), [](bool e) { return e; }) && !sent_eof_) {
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
        if (!valid_[0] && !valid_[1]) {
            this->waitForInput();
            return;
        }
        // Libavfilter's framesync keeps the transition running while one scene slot has not drawn
        // yet (the warm-up, or a slot that is not on air): pass the side that has frames through.
        const av::VideoFrame &a = valid_[0] ? held_[0] : held_[1];
        const av::VideoFrame &b = valid_[1] ? held_[1] : held_[0];
        const av::Rational time_base = a.timeBase().getNumerator() > 0 ? a.timeBase() : b.timeBase();
        const int64_t pts_a = a.pts().timestamp(time_base.getValue());
        const int64_t pts_b = b.pts().timestamp(time_base.getValue());
        const int64_t pts = std::max(pts_a, pts_b);
        const double t = av_q2d(time_base.getValue()) * double(pts);
        std::string expression;
        bool dip = false;
        float color[3] = {0.f, 0.f, 0.f};
        {
            std::lock_guard<std::mutex> lock(mutex_);
            expression = alpha_expression_;
            dip = dip_;
            for (int i = 0; i < 3; ++i) color[i] = dip_color_[i];
        }
        ensureCanvas(a.width(), a.height());
        if (draw_ == nullptr) {
            this->waitForInput();
            return;
        }
        const double alpha = (valid_[0] && valid_[1]) ? evalAlpha(expression, t)
                                                      : (valid_[1] ? 1.0 : 0.0);
        av::VideoFrame output = pool_->acquire();
        if (!output.isComplete()) {
            wallclock.sleepms(1);
            return;
        }
        draw_->mix(a, b, output, float(alpha), color, dip);
        output.setTimeBase(time_base);
        output.setPts(av::Timestamp(pts, time_base.getValue()));
        this->sink_->put(output);
    }
    static std::shared_ptr<MetalTransition> create(NodeCreationInfo &nci) {
        const Parameters &params = nci.params;
        const int width = params.value("width", 0);
        const int height = params.value("height", 0);
        const av::Rational fps = params.count("fps") ? parseRatio(params["fps"]) : av::Rational(30, 1);
        std::shared_ptr<Edge<av::VideoFrame>> edge =
            nci.edges.find<av::VideoFrame>(params["dst"]);
        auto node = std::make_shared<MetalTransition>(make_unique<EdgeSink<av::VideoFrame>>(edge),
                                                      nci.instance, width, height, fps);
        node->createSourcesFromParameters(nci.edges, params);
        node->held_.resize(node->source_edges_.size());
        node->valid_.assign(node->source_edges_.size(), false);
        node->eof_.assign(node->source_edges_.size(), false);
        if (params.contains("alpha"))
            node->alpha_expression_ = params["alpha"].is_number()
                                          ? std::to_string(params["alpha"].get<double>())
                                          : params["alpha"].get<std::string>();
        return node;
    }
};
#else
class MetalTransition : public Node {
public:
    static std::shared_ptr<MetalTransition> create(NodeCreationInfo &) {
        throw Error("metal_transition is macOS-only");
    }
};
#endif

DECLNODE(metal_transition, MetalTransition);
