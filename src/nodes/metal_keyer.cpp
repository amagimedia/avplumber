#include "node_common.hpp"

// The macOS downstream keyer (DSK): keys drawn over the program input (`clock_input`), whose
// frames drive the output. Keys switch with `active_inputs` (a cut), `fade_inputs` or
// `key_changes`; the Next Transition keys (`prepare_inputs`) switch with the background
// transition; `ftb_input` is the fade to black. A port of mixer_keyer without the CUDA
// occupancy/viewport shortcuts: every keyed frame is one full-canvas draw.

#ifdef __APPLE__
#include <CoreVideo/CoreVideo.h>

#include <algorithm>
#include <chrono>
#include <cstdint>
#include <cstring>
#include <deque>
#include <mutex>
#include <optional>

#include "../metal/MetalFramePool.hpp"
#include "../metal/MetalRectDraw.hpp"
#include "../metal/vt_frame.hpp"
#include "../mixer/primitives/MixerState.hpp"
#include "../mixer/primitives/frame_subscription.hpp"
#include "../mixer/primitives/key_fade.hpp"
#include "../mixer/primitives/key_slots.hpp"
#include "../mixer/primitives/source_mask.hpp"
#include "../timeline.hpp"

class MetalKeyer : public NodeMultiInput<av::VideoFrame>,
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
    std::vector<std::shared_ptr<avp::mixer::FrameSubscription>> subscriptions_;
    size_t clock_input_ = 0;
    size_t program_layer_ = 0;
    av::Rational frame_rate_{0, 1};
    int width_ = 0;
    int height_ = 0;
    static constexpr size_t kKeyQueue = 6;
    std::vector<size_t> queue_limit_;
    std::vector<std::deque<av::VideoFrame>> key_queue_;
    std::vector<av::VideoFrame> held_;   // each input's newest frame at or before the current tick
    std::vector<bool> held_valid_;
    std::vector<bool> subscribed_;
    bool subscriptions_known_ = false;
    std::vector<std::string> input_error_;
    std::vector<bool> input_failed_;
    std::chrono::steady_clock::time_point error_logged_{};

    std::mutex masks_mutex_;
    std::mutex layers_mutex_;
    struct KeyChange {
        double duration_s = 0;
        avp::mixer::FadeCurve curve = avp::mixer::FadeCurve::Linear;
    };
    std::vector<KeyChange> key_change_;
    std::vector<avp::mixer::KeyFade> key_fade_;
    std::vector<float> key_opacity_;
    avp::mixer::SourceMask active_inputs_;
    avp::mixer::BasicKeySlots<avp::mixer::LayerSpec> slots_;
    std::vector<int> draw_input_;
    std::vector<bool> demand_input_;
    struct KeyTally {
        bool known = false, available = false, target = false, moving = false;
        double opacity = 0;
        int64_t pts_ns = 0;
        int input = -1;
    };
    std::vector<KeyTally> tally_;
    std::shared_ptr<avp::mixer::MixerState> mixer_;
    avp::mixer::SourceMask prepared_;
    uint64_t take_generation_ = 0;
    avp::mixer::SourceMask taken_, taken_on_;
    std::optional<size_t> ftb_input_, ftb_layer_;
    std::vector<avp::mixer::LayerSpec> default_layers_;
    uint64_t frame_counter_ = 0;
    bool sent_eof_ = false;

    static bool frameUsable(const av::VideoFrame &f) {
        return !f.isNull() && f.isComplete() && hasVideoData(f);
    }

    void wakeInputs() {
        for (auto &edge : source_edges_) edge->producedEvent().signal();
    }

    void stepKeyFades(av::Timestamp pts) {
        if (mixer_) followTake(*mixer_->clock(), pts.timestamp({1, 1000000000}));
        const double t = pts.seconds();
        const double period = av_q2d(av_inv_q(frame_rate_.getValue()));
        for (size_t i = 0; i < key_fade_.size(); ++i) {
            if (i == program_layer_ || taken_.test(int(i))) continue;
            const KeyChange &change = key_change_[i];
            key_fade_[i].retarget(active_inputs_.test(int(i)), change.duration_s, change.curve, t, period);
            key_opacity_[i] = float(key_fade_[i].level(t));
        }
    }

    void followTake(const avp::mixer::TakeClock &clock, int64_t t_ns) {
        using End = avp::mixer::TakeClock::End;
        if (clock.generation != take_generation_) {
            if (taken_.any())
                endTake(clock.previous.generation == take_generation_ && clock.previous.end == End::Completed);
            if (clock.end != End::Cancelled && t_ns < clock.on_air_ns) return;
            take_generation_ = clock.generation;
            if (clock.end == End::Cancelled) return;
            taken_ = prepared_;
            taken_on_ = active_inputs_ & taken_;
            if (taken_.any()) avp::timeline::mark("keys follow take");
        }
        if (taken_.none()) return;
        if (clock.end == End::Cancelled || (clock.end == End::Completed && t_ns >= clock.end_ns)) {
            endTake(clock.end == End::Completed);
            return;
        }
        const double progress = clock.progress(t_ns);
        for (size_t i = 0; i < key_fade_.size(); ++i)
            if (taken_.test(int(i))) key_opacity_[i] = float(taken_on_.test(int(i)) ? 1 - progress : progress);
    }

    void endTake(bool completed) {
        avp::timeline::mark(completed ? "keys landed with take" : "keys back: take cancelled");
        for (size_t i = 0; i < key_fade_.size(); ++i) {
            if (!taken_.test(int(i))) continue;
            const bool on = completed != taken_on_.test(int(i));
            active_inputs_.set(int(i), on);
            key_fade_[i] = avp::mixer::KeyFade(on);
            key_opacity_[i] = on ? 1.f : 0.f;
        }
        taken_.reset();
    }

    void releaseTaken(const avp::mixer::SourceMask &keys) {
        const auto released = taken_ & keys;
        for (size_t i = 0; i < key_fade_.size(); ++i)
            if (released.test(int(i))) key_fade_[i] = avp::mixer::KeyFade(taken_on_.test(int(i)));
        taken_ &= ~released;
    }

    bool isKeyLayer(size_t layer) const {
        return layer < key_fade_.size() && layer != program_layer_ && (!ftb_layer_ || layer != *ftb_layer_);
    }
    bool isKeyInput(size_t input) const {
        return input < source_edges_.size() && input != clock_input_ && (!ftb_input_ || input != *ftb_input_);
    }
    bool isPoolInput(size_t input) const {
        return isKeyInput(input) && input < subscriptions_.size() && subscriptions_[input];
    }
    bool keyVisible(size_t layer) const {
        return active_inputs_.test(int(layer)) || key_fade_[layer].moving() || taken_.test(int(layer)) ||
               key_opacity_[layer] > 0.f;
    }

    std::string drawProblem(const av::VideoFrame &f) const {
        CVPixelBufferRef buffer = avp::metal::pixelBufferFromFrame(f);
        if (buffer == nullptr) return "not a VideoToolbox frame";
        if (CVPixelBufferGetPixelFormatType(buffer) != kCVPixelFormatType_32BGRA)
            return "not a BGRA frame";
        return {};
    }

    void reconcileSubscriptions() {
        std::vector<bool> wanted;
        {
            std::lock_guard<std::mutex> lock(masks_mutex_);
            wanted = slots_.wanted(source_edges_.size());
            std::vector<bool> shown(demand_input_.size(), false);
            for (size_t l = 0; l < slots_.slots.size(); ++l) {
                if (!isKeyLayer(l) || !(keyVisible(l) || prepared_.test(int(l)))) continue;
                for (const auto &input : {slots_.slots[l].input, slots_.slots[l].pending})
                    if (input && *input < shown.size()) shown[*input] = true;
            }
            for (size_t i = 0; i < demand_input_.size(); ++i)
                if (demand_input_[i] && !shown[i]) wanted[i] = false;
        }
        if (subscriptions_known_ && wanted == subscribed_) return;
        for (size_t i = 0; i < source_edges_.size(); ++i) {
            if (!isPoolInput(i)) continue;
            if (subscriptions_known_ && wanted[i] == subscribed_[i]) continue;
            subscriptions_[i]->enable(wanted[i]);
            if (wanted[i]) continue;
            source_edges_[i]->clear();
            key_queue_[i].clear();
            held_[i] = av::VideoFrame();
            held_valid_[i] = false;
            std::lock_guard<std::mutex> lock(masks_mutex_);
            input_error_[i].clear();
            input_failed_[i] = false;
        }
        subscribed_ = std::move(wanted);
        subscriptions_known_ = true;
    }

    void rejectKeyFrame(size_t input, const std::string &why) {
        {
            std::lock_guard<std::mutex> lock(masks_mutex_);
            input_error_[input] = why;
        }
        input_failed_[input] = true;
        const auto now = std::chrono::steady_clock::now();
        if (now - error_logged_ < std::chrono::minutes(1)) return;
        error_logged_ = now;
        logstream << "metal_keyer: input " << input << ": " << why << "; its frames are not drawn";
    }

    // Per tick: each key layer draws the input its slot names this frame, at its description's
    // opacity times its envelope; invisible layers are left out.
    void adjustLayers(std::vector<avp::mixer::LayerSpec> &layers, std::vector<const av::VideoFrame *> &sources) {
        for (size_t l = layers.size(); l-- > 0;) {
            if (l == program_layer_) continue;
            if (l >= draw_input_.size() || draw_input_[l] < 0) {
                layers.erase(layers.begin() + long(l));
                continue;
            }
            layers[l].input = draw_input_[l];
            layers[l].opacity *= key_opacity_[l];
            if (size_t(draw_input_[l]) < sources.size() && held_valid_[draw_input_[l]])
                sources[draw_input_[l]] = &held_[draw_input_[l]];
        }
    }

    void resizeState(size_t inputs, size_t layers) {
        queue_limit_.assign(inputs, kKeyQueue);
        key_queue_.resize(inputs);
        held_.resize(inputs);
        held_valid_.assign(inputs, false);
        subscribed_.assign(inputs, false);
        input_error_.resize(inputs);
        input_failed_.assign(inputs, false);
        key_change_.resize(layers);
        key_fade_.reserve(layers);
        key_opacity_.assign(layers, 1.f);
        slots_ = avp::mixer::BasicKeySlots<avp::mixer::LayerSpec>(layers);
        draw_input_.assign(layers, -1);
        demand_input_.assign(inputs, false);
        tally_.resize(layers);
    }

public:
    MetalKeyer(std::unique_ptr<SinkType> &&sink, InstanceData &instance, int width, int height,
               AVPixelFormat format, av::Rational fps)
        : NodeMultiInput<av::VideoFrame>(),
          NodeSingleOutput<av::VideoFrame>(std::move(sink)),
          instance_(instance),
          frame_rate_(fps),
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
    virtual av::Rational frameRate() override { return frame_rate_; }
    virtual av::Rational timeBase() override { return av_inv_q(frame_rate_.getValue()); }
    virtual void stop() override {
        NodeMultiInput<av::VideoFrame>::stop();
        finished_ = true;
    }

    virtual void process() override {
        const size_t clock = clock_input_;
        av::VideoFrame *program = source_edges_[clock]->peek();
        if (program && frameUsable(*program)) {
            std::lock_guard<std::mutex> lock(masks_mutex_);
            stepKeyFades(program->pts());
        }
        reconcileSubscriptions();
        for (size_t i = 0; i < source_edges_.size(); ++i) {
            if (i == clock) continue;
            while (auto *frame = source_edges_[i]->peek()) {
                if (frameUsable(*frame)) {
                    if (const std::string why = drawProblem(*frame); !why.empty()) {
                        rejectKeyFrame(i, why);
                    } else {
                        if (input_failed_[i]) {
                            std::lock_guard<std::mutex> lock(masks_mutex_);
                            input_error_[i].clear();
                            input_failed_[i] = false;
                        }
                        auto &queue = key_queue_[i];
                        queue.push_back(*frame);
                        if (queue.size() > queue_limit_[i]) {
                            held_[i] = std::move(queue.front());
                            held_valid_[i] = true;
                            queue.pop_front();
                        }
                    }
                }
                source_edges_[i]->pop();
            }
        }
        if (!program) {
            this->waitForInput();
            return;
        }
        av::VideoFrame frame = *program;
        source_edges_[clock]->pop();
        if (isEofMarker(frame)) {
            if (!sent_eof_) {
                sent_eof_ = true;
                this->sink_->put(frame);
                finished_ = true;
            }
            return;
        }
        if (!frameUsable(frame)) return;

        // A key frame belongs to the tick nearest its timestamp.
        const av::Timestamp tick_end = addTS(frame.pts(),
            av::Timestamp(1, av::Rational(frame_rate_.getDenominator(), 2 * frame_rate_.getNumerator())));
        std::vector<const av::VideoFrame *> sources(source_edges_.size(), nullptr);
        sources[clock] = &frame;
        for (size_t i = 0; i < sources.size(); ++i) {
            if (i == clock) continue;
            auto &queue = key_queue_[i];
            while (!queue.empty() && queue.front().pts() < tick_end) {
                held_[i] = std::move(queue.front());
                held_valid_[i] = true;
                queue.pop_front();
            }
        }
        bool keyed = false;
        std::vector<std::pair<size_t, avp::mixer::LayerSpec>> relaid;
        {
            std::lock_guard<std::mutex> lock(masks_mutex_);
            const int64_t now = avp::mixer::monotonicNs();
            for (size_t l = 0; l < draw_input_.size(); ++l) {
                draw_input_[l] = -1;
                if (!isKeyLayer(l) && !(ftb_layer_ && l == *ftb_layer_)) continue;
                const auto &slot = slots_.slots[l];
                if (slot.pending) slots_.resolve(l, held_valid_[*slot.pending], now, keyVisible(l));
                if (auto row = slots_.takeLayer(l)) relaid.emplace_back(l, std::move(*row));
                if (!slot.input || !held_valid_[*slot.input] || !(key_opacity_[l] > 0.f)) continue;
                draw_input_[l] = int(*slot.input);
                keyed = true;
            }
        }
        if (!relaid.empty()) {
            std::lock_guard<std::mutex> lock(layers_mutex_);
            for (auto &[l, row] : relaid)
                if (l < default_layers_.size()) default_layers_[l] = std::move(row);
        }
        if (keyed) {
            std::vector<avp::mixer::LayerSpec> layers;
            {
                std::lock_guard<std::mutex> lock(layers_mutex_);
                layers = default_layers_;
            }
            adjustLayers(layers, sources);
            const auto ops = avp::mixer::resolveDrawOps(sources, layers, width_, height_, AV_PIX_FMT_BGRA);
            av::VideoFrame output = pool_->acquire();
            if (output.isComplete()) {
                draw_->draw(ops, output, &frame);
                if (frame.raw() && frame.raw()->metadata)
                    av_dict_copy(&output.raw()->metadata, frame.raw()->metadata, 0);
                output.setTimeBase(frame.timeBase().getDenominator() ? frame.timeBase() : timeBase());
                output.setPts(frame.pts());
                this->sink_->put(output);
                ++frame_counter_;
            }
        } else {
            // No key drawn: the program frame passes through untouched (zero-copy).
            ++frame_counter_;
            this->sink_->put(frame);
        }
        {
            std::lock_guard<std::mutex> lock(masks_mutex_);
            for (size_t l = 0; l < tally_.size(); ++l) {
                if (l == program_layer_) continue;
                const bool taken = taken_.test(int(l));
                const auto &input = slots_.slots[l].input;
                tally_[l] = {true, input && held_valid_[*input],
                             taken ? !taken_on_.test(int(l)) : key_fade_[l].target(),
                             taken || key_fade_[l].moving(), key_opacity_[l],
                             frame.pts().timestamp({1, 1000000000}), input ? int(*input) : -1};
            }
        }
    }

    Parameters getObject(const std::string key) override {
        if (key != "keys") throw Error("metal_keyer: unknown object: " + key);
        std::lock_guard<std::mutex> lock(masks_mutex_);
        Parameters rows = Parameters::array();
        for (size_t l = 0; l < tally_.size(); ++l) {
            if (l == program_layer_) continue;
            const auto &t = tally_[l];
            const auto &slot = slots_.slots[l];
            const char *phase = !t.known ? "unknown" : t.moving ? (t.target ? "fading-in" : "fading-out")
                : t.opacity > 0 && t.available ? "on" : "off";
            const std::string error = slot.input ? input_error_[*slot.input] : std::string();
            rows.push_back({{"input", l}, {"slot", l}, {"on", active_inputs_.test(int(l))},
                {"on_air", t.known ? Parameters(t.available && t.opacity > 0) : Parameters()},
                {"phase", phase}, {"opacity", t.known ? Parameters(t.opacity) : Parameters()},
                {"available", t.available}, {"pts_ns", t.pts_ns},
                {"pending", !t.known || active_inputs_.test(int(l)) != t.target},
                {"next_take", prepared_.test(int(l))},
                {"source_input", slot.input ? Parameters(*slot.input) : Parameters()},
                {"pending_input", slot.pending ? Parameters(*slot.pending) : Parameters()},
                {"error", error.empty() ? Parameters() : Parameters(error)}});
        }
        return rows;
    }

    void setObject(const std::string key, const Parameters &value) override {
        if (key == "prepare_inputs" || key == "key_changes") {
            const auto affected = avp::mixer::parseSourceMask(value.at("inputs"));
            if ((affected >> key_change_.size()).any() || affected.test(int(program_layer_)) ||
                (ftb_layer_ && key == "prepare_inputs" && affected.test(int(*ftb_layer_))))
                throw Error("metal_keyer: inputs must name keys, not program or the fade to black");
            std::lock_guard<std::mutex> lock(masks_mutex_);
            if (key == "prepare_inputs") {
                prepared_ = affected;
            } else {
                avp::timeline::mark("key change");
                const auto target = avp::mixer::parseSourceMask(value.value("active_inputs", Parameters(0u)));
                const double ms = value.value("duration_ms", 0.0);
                if (!(ms >= 0 && ms <= 10000)) throw Error("metal_keyer: duration_ms must be 0 to 10000");
                const KeyChange change{ms / 1000,
                    avp::mixer::parseFadeCurve(value.value("curve", std::string("linear")))};
                releaseTaken(affected);
                for (size_t i = 0; i < key_change_.size(); ++i) {
                    if (i == program_layer_ || !affected.test(int(i))) continue;
                    const bool on = value.value("toggle", false) ? !active_inputs_.test(int(i))
                                                                 : target.test(int(i));
                    active_inputs_.set(int(i), on);
                    key_change_[i] = change;
                    if (ms == 0) key_fade_[i] = avp::mixer::KeyFade(on);
                }
            }
            wakeInputs();
        } else if (key == "active_inputs" || key == "fade_inputs") {
            const bool fade = key == "fade_inputs";
            avp::timeline::mark(fade ? "key fade" : "key cut");
            const auto new_mask = avp::mixer::parseSourceMask(fade ? value.at("active_inputs") : value);
            KeyChange change;
            if (fade) {
                const double ms = value.value("duration_ms", 0.0);
                if (!(ms >= 0 && ms <= 10000))
                    throw Error("metal_keyer: fade_inputs duration_ms must be 0 to 10000");
                change.duration_s = ms / 1000;
                change.curve = avp::mixer::parseFadeCurve(value.value("curve", std::string("linear")));
            }
            {
                std::lock_guard<std::mutex> lock(masks_mutex_);
                releaseTaken(new_mask ^ active_inputs_);
                for (size_t i = 0; i < key_change_.size(); ++i)
                    if (new_mask.test(int(i)) != active_inputs_.test(int(i))) key_change_[i] = change;
                active_inputs_ = new_mask;
            }
            wakeInputs();
        } else if (key == "key_sources") {
            const Parameters &slot_value = value.at("slot"), &input_value = value.at("input");
            if (!slot_value.is_number_integer() || !isKeyLayer(slot_value.get<size_t>()))
                throw Error("metal_keyer: key_sources slot must name a key layer");
            std::optional<size_t> input;
            if (!input_value.is_null()) {
                if (!input_value.is_number_integer() || input_value.get<int64_t>() < 0 ||
                    !isKeyInput(input_value.get<size_t>()))
                    throw Error("metal_keyer: key_sources input must be a key input or null");
                input = input_value.get<size_t>();
            }
            const std::string swap = value.value("swap", std::string("ready"));
            const double timeout_ms = value.value("timeout_ms", 1000.0);
            if ((swap != "ready" && swap != "cut") || !(timeout_ms >= 0 && timeout_ms <= 5000))
                throw Error("metal_keyer: key_sources swap must be ready or cut and timeout_ms 0 to 5000");
            std::optional<avp::mixer::LayerSpec> layer;
            if (value.contains("layer") && !value.at("layer").is_null()) {
                Parameters rows = Parameters::array();
                rows.push_back(value.at("layer"));
                layer = avp::mixer::parseLayersArray(rows).front();
            }
            {
                std::lock_guard<std::mutex> lock(masks_mutex_);
                const size_t slot = slot_value.get<size_t>();
                slots_.assign(slot, input,
                              swap == "cut" ? avp::mixer::KeySwap::Cut : avp::mixer::KeySwap::WhenReady,
                              avp::mixer::monotonicNs(), int64_t(timeout_ms * 1e6), keyVisible(slot),
                              std::move(layer));
            }
            avp::timeline::mark("key source");
            wakeInputs();
        } else if (key == "layers") {
            if (!value.is_array() || value.size() != key_fade_.size())
                throw Error("metal_keyer: layers must keep one entry per layer (" +
                            std::to_string(key_fade_.size()) + ")");
            auto rows = avp::mixer::parseLayersArray(value);
            std::lock_guard<std::mutex> masks(masks_mutex_);
            std::lock_guard<std::mutex> layers(layers_mutex_);
            for (size_t l = 0; l < rows.size(); ++l)
                if (l != program_layer_ && slots_.deferLayer(l, rows[l])) rows[l] = default_layers_.at(l);
            default_layers_ = std::move(rows);
        } else {
            throw Error("metal_keyer: unknown object " + key);
        }
    }

    static std::shared_ptr<MetalKeyer> create(NodeCreationInfo &nci) {
        const Parameters &params = nci.params;
        if (params.contains("aux_mode") || params.contains("latency_ms") || params.contains("pgm_delay_frames"))
            throw Error("metal_keyer: aux_mode, latency_ms and pgm_delay_frames are not keyer parameters");
        if (!params.contains("clock_input") || !params.contains("fps"))
            throw Error("metal_keyer: clock_input and fps are required");
        const int width = params.value("width", 1920);
        const int height = params.value("height", 1080);
        if (width <= 0 || height <= 0)
            throw Error("metal_keyer: width and height must be positive");
        const std::string sw_format = params.value("sw_format", std::string("bgra"));
        const AVPixelFormat format = av_get_pix_fmt(sw_format.c_str());
        if (!avp::metal::MetalRectDraw::canvasSupported(format))
            throw Error("metal_keyer: sw_format must be bgra");
        const av::Rational fps = parseRatio(params["fps"]);
        auto edge = nci.edges.find<av::VideoFrame>(params["dst"]);
        auto node = std::make_shared<MetalKeyer>(make_unique<EdgeSink<av::VideoFrame>>(edge),
                                                 nci.instance, width, height, format, fps);
        node->createSourcesFromParameters(nci.edges, params);
        const size_t inputs = node->source_edges_.size();
        const auto layers = avp::mixer::parseLayersParam(params);
        node->resizeState(inputs, layers.size());
        node->default_layers_ = layers;
        const int clock = params.at("clock_input").get<int>();
        if (clock < 0 || size_t(clock) >= inputs) throw Error("metal_keyer: clock_input out of range");
        node->clock_input_ = size_t(clock);
        const auto it = std::find_if(layers.begin(), layers.end(), [&](const avp::mixer::LayerSpec &l) {
            return l.sourceIndex(size_t(&l - layers.data())) == size_t(clock); });
        if (it == layers.end()) throw Error("metal_keyer: no layer draws the clock input");
        node->program_layer_ = size_t(it - layers.begin());
        if (params.contains("active_inputs"))
            node->active_inputs_ = avp::mixer::parseSourceMask(params["active_inputs"]);
        if (params.contains("ftb_input")) {
            const int ftb = params.at("ftb_input").get<int>();
            if (ftb < 0 || size_t(ftb) >= inputs || ftb == clock)
                throw Error("metal_keyer: ftb_input names a key input");
            const int layer = params.value("ftb_layer", ftb);
            if (layer < 0 || size_t(layer) >= layers.size() || size_t(layer) == node->program_layer_)
                throw Error("metal_keyer: ftb_layer names a key layer");
            node->ftb_input_ = size_t(ftb);
            node->ftb_layer_ = size_t(layer);
            // Nothing feeds this input: one opaque black frame, held for good.
            auto black_pool = std::make_unique<avp::metal::MetalFramePool>(16, 16, AV_PIX_FMT_BGRA);
            av::VideoFrame black = black_pool->acquire();
            CVPixelBufferRef buffer = avp::metal::pixelBufferFromFrame(black);
            if (buffer == nullptr) throw Error("metal_keyer: cannot make the fade-to-black frame");
            CVPixelBufferLockBaseAddress(buffer, 0);
            auto *base = static_cast<uint8_t *>(CVPixelBufferGetBaseAddress(buffer));
            const size_t stride = CVPixelBufferGetBytesPerRow(buffer);
            for (int y = 0; y < 16; ++y)
                for (int x = 0; x < 16; ++x)
                    *reinterpret_cast<uint32_t *>(base + y * stride + x * 4) = 0xFF000000u;
            CVPixelBufferUnlockBaseAddress(buffer, 0);
            node->held_[size_t(ftb)] = std::move(black);
            node->held_valid_[size_t(ftb)] = true;
            node->slots_.slots[size_t(layer)].input = size_t(ftb);
        }
        for (size_t i = 0; i < layers.size(); ++i)
            node->key_fade_.emplace_back(node->active_inputs_.test((int)i));
        if (params.contains("mixer"))
            node->mixer_ = InstanceSharedObjects<avp::mixer::MixerState>::get(nci.instance, params.at("mixer"));
        if (params.contains("subscriptions")) {
            const auto names = jsonToStringList(params["subscriptions"]);
            if (names.size() != inputs) throw Error("metal_keyer: subscriptions must match inputs");
            for (const auto &name : names) {
                if (name.empty()) {
                    node->subscriptions_.push_back(nullptr);
                    continue;
                }
                auto subscription =
                    InstanceSharedObjects<avp::mixer::FrameSubscription>::get(nci.instance, name);
                subscription->configure(fps, false);
                node->subscriptions_.push_back(subscription);
            }
        } else {
            node->subscriptions_.assign(inputs, nullptr);
        }
        const Parameters key_sources = params.value("key_sources", Parameters());
        if (!key_sources.is_null() && (!key_sources.is_array() || key_sources.size() >= layers.size()))
            throw Error("metal_keyer: key_sources must list an input or null per key layer");
        for (size_t l = 0; l < layers.size(); ++l) {
            if (!node->isKeyLayer(l)) continue;
            std::optional<size_t> input = layers[l].sourceIndex(l);
            if (!key_sources.is_null() && l - 1 < key_sources.size()) {
                const Parameters &named = key_sources[l - 1];
                input = named.is_null() ? std::nullopt : std::optional<size_t>(named.get<size_t>());
            }
            if (input && !node->isKeyInput(*input))
                throw Error("metal_keyer: key layer " + std::to_string(l) + " draws the program or the fade to black");
            node->slots_.slots[l].input = input;
        }
        if (params.contains("key_queue")) {
            const Parameters &q = params.at("key_queue");
            const auto bound = [](const Parameters &v) {
                if (!v.is_number_integer() || v.get<int>() < 1 || v.get<int>() > int(kKeyQueue))
                    throw Error("metal_keyer: key_queue entries must be 1 to " + std::to_string(kKeyQueue));
                return size_t(v.get<int>());
            };
            if (q.is_array()) {
                if (q.size() != inputs) throw Error("metal_keyer: key_queue must have one entry per input");
                for (size_t i = 0; i < q.size(); ++i) node->queue_limit_[i] = bound(q[i]);
            } else {
                node->queue_limit_.assign(inputs, bound(q));
            }
        }
        for (const Parameters &input : params.value("demand_inputs", Parameters::array())) {
            if (!input.is_number_integer() || input.get<int64_t>() < 0 ||
                !node->isPoolInput(input.get<size_t>()))
                throw Error("metal_keyer: demand_inputs names subscribed key inputs");
            node->demand_input_[input.get<size_t>()] = true;
        }
        return node;
    }
};
#else
class MetalKeyer : public Node {
public:
    static std::shared_ptr<MetalKeyer> create(NodeCreationInfo &) {
        throw Error("metal_keyer is macOS-only");
    }
};
#endif

DECLNODE(metal_keyer, MetalKeyer);
