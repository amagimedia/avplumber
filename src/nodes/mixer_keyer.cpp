#include "hwaccel/cuda_rect_compositor.hpp"
#include "hwaccel/cuda_keyer_clear.hpp"
#include "../mixer/primitives/held_picture.hpp"
#include "../mixer/primitives/key_fade.hpp"
#include "../mixer/primitives/key_slots.hpp"
#include "../mixer/primitives/MixerState.hpp"
#include "../ClockOrigin.hpp"

#include <algorithm>
#include <chrono>
#include <cstdint>
#include <deque>
#include <memory>
#include <mutex>
#include <optional>
#include <string>
#include <vector>

/// The mixer's downstream keyer (DSK): keys drawn over the program input (`clock_input`), whose
/// frames drive the output (see process()). Keys switch with `active_inputs` (a cut),
/// `fade_inputs` or `key_changes`; the Next Transition keys (`prepare_inputs`) switch with the
/// background transition, following its clock; `ftb_input` is the fade to black.
///
/// A key is a layer (a slot), and every per-key mask bit, fade and tally is by layer. Its source
/// is one of the inputs, which several keys may share (`key_sources`, KeySlots): the keyer
/// subscribes once per source in its pool and keeps subscribed exactly the inputs some key
/// draws or is switching to. Without `key_sources` layer i draws input i, as before.
class MixerKeyer : public CudaRectCompositor, public IReturnsObjects {
    size_t clock_input_ = 0;
    size_t program_layer_ = 0;        // the layer that draws the clock input
    av::Rational frame_rate_{0, 1};   // the clock input's grid for key timestamps and fades
    // Key frames waiting for the program tick they are stamped for. They arrive
    // about one playout latency ahead of that program frame; the bound stops a key
    // on an unrelated clock from retaining its producer's frames indefinitely.
    // `key_queue` lowers it per input: a flattened scene renders into a small pool,
    // and frames the keyer queues are frames it cannot render into.
    static constexpr size_t kKeyQueue = 6;
    std::vector<size_t> queue_limit_;
    std::vector<std::deque<av::VideoFrame>> key_queue_;
    std::vector<av::VideoFrame> held_;   // each input's newest frame at or before the current tick
    std::vector<bool> held_valid_;
    // Render thread: which inputs are subscribed now (KeySlots::wanted at the last frame).
    std::vector<bool> subscribed_;
    bool subscriptions_known_ = false;
    // Per input, why its last frame could not be drawn ("" when it could): a key never takes the
    // program down. Under masks_mutex_ (the tally reads it). input_failed_: the render thread's
    // own copy of whether it is set, so a drawable frame clears it without taking the lock.
    std::vector<std::string> input_error_;
    std::vector<bool> input_failed_;
    std::chrono::steady_clock::time_point error_logged_{};
    // Key fades. The control thread records, per key, how the latest command that
    // flipped it asked for the change; the render thread reads that as it steps one
    // envelope per key at each program frame. Both under masks_mutex_.
    struct KeyChange {
        double duration_s = 0;   // 0: cut
        avp::mixer::FadeCurve curve = avp::mixer::FadeCurve::Linear;
    };
    std::vector<KeyChange> key_change_;
    std::vector<avp::mixer::KeyFade> key_fade_;
    std::vector<float> key_opacity_;   // render thread: per layer, for this program frame; the program stays 1
    // Keys whose rectangle may be composed alone, over a copy of the program frame, instead of
    // with the whole canvas (`bounded_keys`): per layer, none unless the node names them.
    std::vector<bool> bounded_layer_;
    // Which input each key draws (under masks_mutex_), how long an on-air swap may wait for its
    // new source, the layer row that switches with it, and what this program frame draws per layer
    // (render thread; -1: nothing). Lock order: masks_mutex_, then layers_mutex_.
    avp::mixer::BasicKeySlots<LayerSpec> slots_;
    std::vector<int> draw_input_;
    // Alpha occupancy (AvpRectLayer::occ): reduced per input when the frame a key with a large
    // rectangle draws changes, so a mostly transparent full-canvas graphic costs what it shows.
    bool occupancy_enabled_ = true;
    struct HeldOccupancy {
        avp::mixer::HeldPicture picture;   // the frame `occ` was reduced from, or found not worth reducing
        CudaRectDraw::AlphaOccupancy occ;
        bool resampled = false;            // whether a key drew it resampled then (updateOccupancy)
    };
    std::vector<HeldOccupancy> occupancy_;
    bool occupancy_held_ = false;   // some entry holds a frame
    // Inputs whose producer works only while its frames are taken (`demand_inputs`: flattened
    // scenes). These are subscribed while a key of them shows or is about to, not while one
    // merely names them.
    std::vector<bool> demand_input_;
    struct KeyTally {
        bool known = false, available = false, target = false, moving = false;
        double opacity = 0;
        int64_t pts_ns = 0;
        int input = -1;
    };
    std::vector<KeyTally> tally_; // last emitted program frame, under masks_mutex_
    // Next Transition: the keys a background take carries (prepare_inputs). The orchestrator
    // publishes the take's clock (TakeClock); the render thread reads it, never the mixer's mutex.
    std::shared_ptr<avp::mixer::MixerState> mixer_;
    avp::mixer::SourceMask prepared_;
    // Under masks_mutex_: the take whose keys are switching, those keys (the selection at the
    // take's first frame here) and which of them were on then.
    uint64_t take_generation_ = 0;
    avp::mixer::SourceMask taken_, taken_on_;
    // Fade to black (`ftb_input`): an input nothing feeds, holding one opaque black frame that
    // its layer (`ftb_layer`) stretches over the canvas on top of everything; its key fade is the fade.
    std::optional<size_t> ftb_input_, ftb_layer_;
    avp::SyncTrace sync_trace_;   // per program frame: which frame of each key it drew, when AVP_SYNC_TRACE=1

    // One envelope step per key for the program frame at `pts`, under masks_mutex_. A key whose
    // fade target differs from active_inputs_ starts the change its latest command asked for;
    // the keys a take carries follow that take instead.
    void stepKeyFades(av::Timestamp pts) {
        if (mixer_) followTake(*mixer_->clock(), pts.timestamp({1, 1000000000}));
        const double t = pts.seconds();
        const double period = av_q2d(av_inv_q(frame_rate_.getValue()));
        for (size_t i = 0; i < key_fade_.size(); ++i) {
            if (i == program_layer_ || taken_.test(int(i))) continue;
            const KeyChange &change = key_change_[i];
            key_fade_[i].retarget(active_inputs_.test((int)i), change.duration_s, change.curve, t, period);
            key_opacity_[i] = float(key_fade_[i].level(t));
        }
    }

    // A key the take turns on is at the take's progress, one it turns off at the complement,
    // so they mix, pause, follow the lever and cut with the background. Completed, they keep
    // their new state; cancelled, they return to the state they had.
    void followTake(const avp::mixer::TakeClock &clock, int64_t t_ns) {
        using End = avp::mixer::TakeClock::End;
        if (clock.generation != take_generation_) {
            if (taken_.any())   // the take carrying them ended between two of this keyer's frames
                endTake(clock.previous.generation == take_generation_ && clock.previous.end == End::Completed);
            if (clock.end != End::Cancelled && t_ns < clock.on_air_ns) return;   // not on air here yet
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

    // A command for a key a take carries ends the take for that key: it returns to the state
    // it had, and the command applies from there. Control thread: key_opacity_ is the render
    // thread's, which reads it unlocked; stepKeyFades sets it from key_fade_ on the next frame.
    void releaseTaken(avp::mixer::SourceMask keys) {
        const auto released = taken_ & keys;
        for (size_t i = 0; i < key_fade_.size(); ++i)
            if (released.test(int(i))) key_fade_[i] = avp::mixer::KeyFade(taken_on_.test(int(i)));
        taken_ &= ~released;
    }

    static av::VideoFrame blackFrame(HWAccelDevice &hw) {
        avp::AvBufferRef frames(av_hwframe_ctx_alloc(hw.deviceContext()));
        if (!frames) throw Error("mixer_keyer: av_hwframe_ctx_alloc failed");
        auto *fc = (AVHWFramesContext *)frames->data;
        fc->format = AV_PIX_FMT_CUDA;
        fc->sw_format = AV_PIX_FMT_BGRA;
        fc->width = fc->height = 16;
        if (int err = av_hwframe_ctx_init(frames.get()); err < 0)
            throw Error("mixer_keyer: av_hwframe_ctx_init (fade to black) failed: " + av::error2string(err));
        av::VideoFrame black = avp::mixer::canvasFrame(frames.get(), "mixer_keyer");
        auto *device = (AVHWDeviceContext *)hw.deviceContext()->data;
        CUcontext ctx = ((AVCUDADeviceContext *)device->hwctx)->cuda_ctx;
        // Not cuMemsetD2D32 + cuCtxSynchronize: a context-wide fence invalidates the TensorRT graph
        // captures other node groups run in this context. One private stream, waited for alone.
        if (!cuMemsetD2D32Async) throw Error("mixer_keyer: CUDA driver lacks cuMemsetD2D32Async");
        if (!avp::mixer::clearKeyerBlackFrame(ctx, (CUdeviceptr)(uintptr_t)black.raw()->data[0],
                                              black.raw()->linesize[0]))
            throw Error("mixer_keyer: cannot clear the fade-to-black frame");
        return black;
    }


    bool isKeyLayer(size_t layer) const {
        return layer < key_fade_.size() && layer != program_layer_ && (!ftb_layer_ || layer != *ftb_layer_);
    }
    // An input a key may draw: neither the program nor the fade to black.
    bool isKeyInput(size_t input) const {
        return input < source_edges_.size() && input != clock_input_ && (!ftb_input_ || input != *ftb_input_);
    }
    // A key input fed through a subscription to a shared source, enabled only while a key wants it.
    bool isPoolInput(size_t input) const {
        return isKeyInput(input) && input < subscriptions_.size() && subscriptions_[input];
    }
    // Whether a key shows or is about to: a swap then waits for the new source's frame. Under masks_mutex_.
    bool keyVisible(size_t layer) const {
        return active_inputs_.test(int(layer)) || key_fade_[layer].moving() || taken_.test(int(layer)) || key_opacity_[layer] > 0.f;
    }

    // Why `f` cannot be drawn here, "" when it can (the checks requireDrawable throws on).
    std::string drawProblem(const av::VideoFrame &f) const {
        if (!CudaRectDraw::frameSupported(static_cast<AVPixelFormat>(f.raw()->format)))
            return "not a CUDA device frame or CUarray";
        if (!hwSwFormatMatch(f)) {
            const AVPixelFormat sw = CudaRectDraw::frameSwFormat(f);
            return std::string("format ") + (sw == AV_PIX_FMT_NONE ? "unknown" : av_get_pix_fmt_name(sw)) +
                   " cannot be drawn on this canvas";
        }
        return {};
    }

    // Render thread, once per frame: keeps subscribed exactly the inputs some key draws or waits
    // for, as an AUX bus does with the sources it draws. An input let go drops what it queued and
    // holds, so a pooled producer (a flattened scene) gets its frames back.
    void reconcileSubscriptions() {
        std::vector<bool> wanted;
        {
            std::lock_guard<std::mutex> lock(masks_mutex_);
            wanted = slots_.wanted(source_edges_.size());
            // The Next Transition keys count as about to show: the take must find their frames.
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
            subscriptions_[i]->enable(wanted[i] && !stopping_);
            if (wanted[i]) continue;
            source_edges_[i]->clear();
            key_queue_[i].clear();
            held_[i] = av::VideoFrame();
            held_valid_[i] = false;
            occupancy_[i] = {};
            std::lock_guard<std::mutex> lock(masks_mutex_);
            input_error_[i].clear();
            input_failed_[i] = false;
        }
        subscribed_ = std::move(wanted);
        subscriptions_known_ = true;
    }

    // A frame on a key input that cannot be drawn is dropped and reported on the keys that use
    // it; the program goes on. One log line a minute.
    void rejectKeyFrame(size_t input, const std::string &why) {
        {
            std::lock_guard<std::mutex> lock(masks_mutex_);
            input_error_[input] = why;
        }
        input_failed_[input] = true;
        const auto now = std::chrono::steady_clock::now();
        if (now - error_logged_ < std::chrono::minutes(1)) return;
        error_logged_ = now;
        logstream << "mixer_keyer: input " << input << ": " << why << "; its frames are not drawn";
    }

    // The occupancy of the inputs this frame draws in a rectangle of at least an eighth of the
    // canvas (a small key gains less than the reduction costs), reduced when their frame changed.
    void updateOccupancy(const std::vector<LayerSpec> &layers, const std::vector<const av::VideoFrame *> &sources) {
        if (!occupancy_enabled_) return;
        const auto &cv = draw_.canvas();
        std::vector<bool> large(source_edges_.size(), false), resampled(source_edges_.size(), false);
        for (size_t l = 0; l < layers.size() && l < draw_input_.size(); ++l) {
            if (draw_input_[l] < 0 || l == program_layer_) continue;
            const LayerSpec &L = layers[l];
            const int64_t w = L.dst_w > 0 ? L.dst_w : cv.width, h = L.dst_h > 0 ? L.dst_h : cv.height;
            const size_t input = size_t(draw_input_[l]);
            if (w * h * 8 >= int64_t(cv.width) * cv.height) large[input] = true;
            // Scaled, filtered or transformed: CudaRectDraw::splitAlphaLayers cuts only a 1:1 copy to
            // the rectangles its frame names, so such a key takes the occupancy instead.
            const AVFrame *f = input < sources.size() && sources[input] ? sources[input]->raw() : nullptr;
            LayerSpec sized = L;   // the crop as resolveDrawOps gives it: the frame when none is set
            if (sized.crop_w <= 0 && f) sized.crop_w = f->width;
            if (sized.crop_h <= 0 && f) sized.crop_h = f->height;
            if (avp::mixer::needsTransform(L) || avp::mixer::drawFilter(sized) != avp::mixer::ScaleFilter::Bilinear ||
                (L.dst_w > 0 && (L.dst_w != sized.crop_w || L.dst_h != sized.crop_h)))
                resampled[input] = true;
        }
        std::vector<std::pair<const AVFrame *, CudaRectDraw::AlphaOccupancy>> occupancy;
        occupancy_held_ = false;
        for (size_t i = 0; i < sources.size(); ++i) {
            HeldOccupancy &held = occupancy_[i];
            if (!large[i] || !sources[i] || !sources[i]->raw()) {
                held = {};   // not drawn large on this frame: its frame is not kept for it
                continue;
            }
            const AVFrame *f = sources[i]->raw();
            occupancy_held_ = true;
            // The same picture again (a still, a flattened scene nothing changed in) keeps its map.
            if (!held.picture.shows(f) || held.resampled != resampled[i]) {
                try {
                    // A frame that names where it drew (a flattened scene) is cut to those
                    // rectangles by the draw itself where the key copies it 1:1: reducing it as
                    // well costs more than the tiles inside them it would cull.
                    std::vector<avp::mixer::RectViewport> rects;
                    const AVDictionaryEntry *named = av_dict_get(f->metadata, avp::mixer::kAlphaRectsKey, nullptr, 0);
                    const bool cut = !resampled[i] && named && avp::mixer::parseViewports(named->value, rects) &&
                                     !(rects.size() == 1 && rects[0].w >= f->width && rects[0].h >= f->height);
                    draw_.ensureDevice();
                    held = {avp::mixer::HeldPicture(*sources[i]),
                            cut ? CudaRectDraw::AlphaOccupancy{} : draw_.occupancy(draw_.stream(), i, f), resampled[i]};
                } catch (const std::exception &e) {
                    // Culling only saves work: without it every tile is drawn, as before.
                    logstream << "mixer_keyer: alpha occupancy off: " << e.what();
                    occupancy_enabled_ = false;
                    draw_.setOccupancy({});
                    return;
                }
            }
            if (held.occ.map) occupancy.emplace_back(f, held.occ);
        }
        draw_.setOccupancy(std::move(occupancy));
    }

    // Per tick: each key layer draws the input its slot names this frame, at its description's
    // opacity times its envelope; a key that is not visible, or whose input has nothing to draw,
    // is left out, so a source shared with a visible key is never drawn at weight 0.
    void adjustLayers(std::vector<LayerSpec> &layers, av::Timestamp, const std::vector<const av::VideoFrame *> &) override {
        for (size_t l = layers.size(); l-- > 0;) {
            if (l == program_layer_) continue;
            if (l >= draw_input_.size() || draw_input_[l] < 0) {
                layers.erase(layers.begin() + l);
                continue;
            }
            layers[l].input = draw_input_[l];
            layers[l].opacity *= key_opacity_[l];
        }
    }

public:
    explicit MixerKeyer(const Config &config)
        : CudaRectCompositor("mixer_keyer", config),
          queue_limit_(config.inputs, kKeyQueue),
          key_queue_(config.inputs),
          held_(config.inputs),
          held_valid_(config.inputs),
          subscribed_(config.inputs, false),
          input_error_(config.inputs),
          input_failed_(config.inputs, false),
          key_change_(config.layers.size()),
          key_opacity_(config.layers.size(), 1.f),
          bounded_layer_(config.layers.size(), false),
          slots_(config.layers.size()),
          draw_input_(config.layers.size(), -1),
          occupancy_(config.inputs),
          demand_input_(config.inputs, false),
          tally_(config.layers.size()) {}

    // Each clock-input frame renders at once, at its own PTS, over every key
    // above fade level 0, using its source's newest frame stamped at or before that tick,
    // as the scene playout matches sources (nearest tick). Matching by timestamp
    // rather than arrival keeps steady motion steady: arrival order races the
    // program frame and alternately repeats and skips key frames. Keys are never
    // waited for, so no playout buffer delays the clock input and a late key
    // cannot stall it. With no key visible the frame passes through untouched.
    // With keys visible the whole canvas is composed, unless every visible key is one of
    // `bounded_keys`: then the output is a copy of the program frame on which only the
    // rectangles those keys cover are composed (while they cover less than most of it).
    //
    // Key fades: each key's opacity follows a KeyFade envelope stepped at every
    // program frame's PTS. A fade starts at the first program frame after the
    // command, whether or not the key has a frame to draw yet.
    //
    // Every source a key names stays subscribed, queued and held while the key is off, so a
    // key switched on is drawn from the very next program frame instead of waiting for its
    // source's next frame; only keys above level 0 are drawn. The cost is each such source's
    // frames (held plus queued, as for an on key) and a queue step per frame, but no GPU work.
    // A pool source no key names is not subscribed. A `demand_inputs` source (a flattened scene,
    // which is rendered for whoever takes its frames) is subscribed only while a key of it shows,
    // fades or waits for the next take: switched on, such a key may miss the one program frame its
    // producer needs to start; a scene pinned hot never does.
    void process() override {
        if (parkedAfterEof()) return;   // the program's end is final
        const size_t clock = clock_input_;
        av::VideoFrame *program = source_edges_[clock]->peek();
        // Step the envelopes on the frame about to be drawn (EOF markers have no PTS).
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
                        // A drawable frame again: the error reported the bad one only.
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
            sent_eof_ = true;
            this->sink_->put(frame);
            return;
        }
        if (!frameUsable(frame)) return;
        requireDrawable(frame);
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
        bool keyed = false, bounded = true;   // bounded: every key drawn on this frame allows it
        std::vector<std::pair<size_t, LayerSpec>> relaid;   // rows that switch with their key's input on this frame
        {
            // A swap on air takes over once its source has a frame for this tick (KeySlots).
            std::lock_guard<std::mutex> lock(masks_mutex_);
            const int64_t now = avp::monotonicNowNs();
            for (size_t l = 0; l < draw_input_.size(); ++l) {
                draw_input_[l] = -1;
                if (!isKeyLayer(l) && !(ftb_layer_ && l == *ftb_layer_)) continue;
                const auto &slot = slots_.slots[l];
                if (slot.pending) slots_.resolve(l, held_valid_[*slot.pending], now, keyVisible(l));
                if (auto row = slots_.takeLayer(l)) relaid.emplace_back(l, std::move(*row));
                if (!slot.input || !held_valid_[*slot.input] || !(key_opacity_[l] > 0.f)) continue;
                draw_input_[l] = int(*slot.input);
                sources[*slot.input] = &held_[*slot.input];
                keyed = true;
                bounded = bounded && bounded_layer_[l];
            }
        }
        if (!relaid.empty()) {
            std::lock_guard<std::mutex> lock(layers_mutex_);
            for (auto &[l, row] : relaid) default_layers_.at(l) = std::move(row);
        }
        if (avp::SyncTrace::enabled()) {
            // As mixer_compositor's trace: a key that is drawn gives its frame's timestamp, one held
            // but not drawn -2 - timestamp, one without a frame -1. A key frame made for this
            // program frame carries its timestamp: one that came too late shows as an older one.
            std::vector<int64_t> shown;
            shown.reserve(sources.size());
            for (size_t i = 0; i < sources.size(); ++i) {
                if (i == clock) { shown.push_back(frame.pts().timestamp({1, 1000000000})); continue; }
                if (!held_valid_[i] || !held_[i].pts().isValid()) { shown.push_back(-1); continue; }
                const int64_t ns = held_[i].pts().timestamp({1, 1000000000});
                shown.push_back(sources[i] ? ns : -2 - ns);
            }
            sync_trace_.add(frame.pts().timestamp({1, 1000000000}), avp::monotonicNowNs(), std::move(shown));
        }
        if (keyed) {
            {
                std::lock_guard<std::mutex> lock(layers_mutex_);
                updateOccupancy(default_layers_, sources);
            }
            this->sink_->put(compose(frame.pts(), sources, &frame, nullptr, bounded ? &frame : nullptr));
        } else {
            // No key drawn: no source frame stays held for its occupancy (a pooled producer's buffer).
            if (std::exchange(occupancy_held_, false))
                for (HeldOccupancy &held : occupancy_) held = {};
            ++frame_counter_;
            this->sink_->put(frame);
        }
        {
            std::lock_guard<std::mutex> lock(masks_mutex_);
            for (size_t l = 0; l < tally_.size(); ++l) {
                if (l == program_layer_) continue;
                const bool taken = taken_.test(int(l));
                const auto &input = slots_.slots[l].input;
                tally_[l] = {true, input && held_valid_[*input], taken ? !taken_on_.test(int(l)) : key_fade_[l].target(),
                             taken || key_fade_[l].moving(), key_opacity_[l], frame.pts().timestamp({1, 1000000000}),
                             input ? int(*input) : -1};
            }
        }
    }

    Parameters getObject(const std::string key) override {
        if (key == "sync_trace") {
            // [program timestamp in ns, composed at (monotonic ns), [per input: the timestamp in ns
            // of the frame drawn, -2 - timestamp for a key held but not drawn, -1 for none]],
            // oldest first. Empty unless AVP_SYNC_TRACE=1.
            Parameters rows = Parameters::array();
            for (const auto &entry : sync_trace_.snapshot())
                rows.push_back({entry.key, entry.at_ns, entry.detail});
            return {{"frames", rows}};
        }
        if (key != "keys") throw Error("mixer_keyer: unknown object: " + key);
        // One row per key layer and the fade to black. `input` names the layer (the slot), as it
        // did when layer and input were one; `source_input` is the input it draws.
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

    void setObject(const std::string key, const Parameters& value) override {
        if (key == "prepare_inputs" || key == "key_changes") {
            // prepare_inputs {"inputs": <mask>}: the Next Transition keys. key_changes {"inputs": <mask>,
            // "active_inputs": <mask>, "toggle": bool, "duration_ms": 0..10000, "curve": <name>}: those
            // keys change together on the next program frame; 0 cuts, ending any running fade.
            // The masks name key layers.
            const auto affected = avp::mixer::parseSourceMask(value.at("inputs"));
            if ((affected >> key_change_.size()).any() || affected.test(int(program_layer_)) ||
                (ftb_layer_ && key == "prepare_inputs" && affected.test(int(*ftb_layer_))))
                throw Error("mixer_keyer: inputs must name keys, not program or the fade to black");
            std::lock_guard<std::mutex> lock(masks_mutex_);
            if (key == "prepare_inputs") {
                prepared_ = affected;
            } else {
                avp::timeline::mark("key change");
                const auto target = avp::mixer::parseSourceMask(value.value("active_inputs", Parameters(0u)));
                const double ms = value.value("duration_ms", 0.0);
                if (!(ms >= 0 && ms <= 10000)) throw Error("mixer_keyer: duration_ms must be 0 to 10000");
                const KeyChange change{ms / 1000, avp::mixer::parseFadeCurve(value.value("curve", std::string("linear")))};
                releaseTaken(affected);
                for (size_t i = 0; i < key_change_.size(); ++i) {
                    if (i == program_layer_ || !affected.test(int(i))) continue;
                    const bool on = value.value("toggle", false) ? !active_inputs_.test(int(i)) : target.test(int(i));
                    active_inputs_.set(int(i), on);
                    key_change_[i] = change;
                    if (ms == 0) key_fade_[i] = avp::mixer::KeyFade(on);
                }
            }
            wakeInputs();
        } else if (key == "active_inputs" || key == "fade_inputs") {
            // fade_inputs {"active_inputs": <mask>, "duration_ms": 0..10000, "curve": <name>}: the keys
            // the mask turns on or off fade over duration_ms, 0 cuts. active_inputs <mask> cuts.
            const bool fade = key == "fade_inputs";
            avp::timeline::mark(fade ? "key fade" : "key cut");
            const auto new_mask = avp::mixer::parseSourceMask(fade ? value.at("active_inputs") : value);
            KeyChange change;
            if (fade) {
                const double ms = value.value("duration_ms", 0.0);
                if (!(ms >= 0 && ms <= 10000))
                    throw Error("mixer_keyer: fade_inputs duration_ms must be 0 to 10000");
                change.duration_s = ms / 1000;
                change.curve = avp::mixer::parseFadeCurve(value.value("curve", std::string("linear")));
            }
            {
                std::lock_guard<std::mutex> lock(masks_mutex_);
                releaseTaken(new_mask ^ active_inputs_);
                // Only the keys this command flips take its fade: it never restarts another key's, and
                // a key it leaves as it is keeps its running fade, even when the command is a cut.
                for (size_t i = 0; i < key_change_.size(); ++i)
                    if (new_mask.test((int)i) != active_inputs_.test((int)i)) key_change_[i] = change;
                active_inputs_ = new_mask;
            }
            // Unlike cuda_rect_overlay, nothing is reset here: the render thread holds every key's
            // latest frame, on air or not, and ends at the program's EOF. Resetting that state here
            // raced the render thread and blanked keys that stay on air.
            wakeInputs();
        } else if (key == "key_sources") {
            // {"slot": <key layer>, "input": <pool input> | null, "swap": "ready" | "cut", "timeout_ms": 0..5000,
            // "layer"?: <layer row>}: the key draws another source. "ready" (the default) keeps an on-air
            // key on its old source until the new one has a frame for the tick, at most timeout_ms
            // (default 1000). "layer" is the key's row for the new source, drawn from the frame the
            // new source is (KeySlots::takeLayer); without it the key keeps its row.
            const Parameters &slot_value = value.at("slot"), &input_value = value.at("input");
            if (!slot_value.is_number_integer() || !isKeyLayer(slot_value.get<size_t>()))
                throw Error("mixer_keyer: key_sources slot must name a key layer");
            std::optional<size_t> input;
            if (!input_value.is_null()) {
                if (!input_value.is_number_integer() || input_value.get<int64_t>() < 0 || !isKeyInput(input_value.get<size_t>()))
                    throw Error("mixer_keyer: key_sources input must be a key input (not the program or the fade to black) or null");
                input = input_value.get<size_t>();
            }
            const std::string swap = value.value("swap", std::string("ready"));
            const double timeout_ms = value.value("timeout_ms", 1000.0);
            if ((swap != "ready" && swap != "cut") || !(timeout_ms >= 0 && timeout_ms <= 5000))
                throw Error("mixer_keyer: key_sources swap must be ready or cut and timeout_ms 0 to 5000");
            std::optional<LayerSpec> layer;
            if (value.contains("layer") && !value.at("layer").is_null()) {
                Parameters rows = Parameters::array();
                rows.push_back(value.at("layer"));
                layer = avp::mixer::parseLayersArray(rows).front();
            }
            {
                std::lock_guard<std::mutex> lock(masks_mutex_);
                const size_t slot = slot_value.get<size_t>();
                slots_.assign(slot, input, swap == "cut" ? avp::mixer::KeySwap::Cut : avp::mixer::KeySwap::WhenReady,
                              avp::monotonicNowNs(), int64_t(timeout_ms * 1e6), keyVisible(slot), std::move(layer));
            }
            avp::timeline::mark("key source");
            wakeInputs();
        } else if (key == "layers") {
            // Key geometry: the whole array again, layer for layer (the masks and slots are by layer).
            // The row of a key whose swap still waits describes its new source: it switches with it.
            if (!value.is_array() || value.size() != key_fade_.size())
                throw Error("mixer_keyer: layers must keep one entry per layer (" + std::to_string(key_fade_.size()) + ")");
            auto rows = avp::mixer::parseLayersArray(value);
            std::lock_guard<std::mutex> masks(masks_mutex_);
            std::lock_guard<std::mutex> layers(layers_mutex_);
            for (size_t l = 0; l < rows.size(); ++l)
                if (l != program_layer_ && slots_.deferLayer(l, rows[l])) rows[l] = default_layers_.at(l);
            default_layers_ = std::move(rows);
        } else {
            CudaRectCompositor::setObject(key, value);
        }
    }

    av::Rational frameRate() override { return frame_rate_; }

    static std::shared_ptr<MixerKeyer> create(NodeCreationInfo &nci);
};
std::shared_ptr<MixerKeyer> MixerKeyer::create(NodeCreationInfo &nci) {
    const Parameters &params = nci.params;
    Config config = parseConfig(nci, "mixer_keyer");
    // max_viewports: the rectangles a frame of bounded keys may compose separately before one
    // launch over the canvas is cheaper; each costs a table of max_layers (CudaRectDraw).
    if (params.contains("max_viewports")) {
        const int views = params.at("max_viewports").get<int>();
        if (views < 1 || views > 64) throw Error("mixer_keyer: max_viewports must be 1 to 64");
        config.max_viewports = size_t(views);
    }
    auto node = std::make_shared<MixerKeyer>(config);
    node->connect(nci);
    // fps is the clock input's rate for timestamp matching, not a separate playout.
    if (!params.contains("clock_input") || !params.contains("fps") || params.value("aux_mode", false) ||
        params.contains("latency_ms") || params.contains("pgm_delay_frames"))
        throw Error("mixer_keyer: clock_input and fps are required; aux_mode, latency_ms and pgm_delay_frames are not keyer parameters");
    const int clock = params.at("clock_input").get<int>();
    if (clock < 0 || size_t(clock) >= node->source_edges_.size())
        throw Error("mixer_keyer: clock_input out of range");
    node->clock_input_ = size_t(clock);
    node->frame_rate_ = parseRatio(params.at("fps"));
    const size_t layers = config.layers.size();
    const auto it = std::find_if(config.layers.begin(), config.layers.end(), [&](const LayerSpec &l) {
        return l.sourceIndex(size_t(&l - config.layers.data())) == size_t(clock); });
    if (it == config.layers.end()) throw Error("mixer_keyer: no layer draws the clock input");
    node->program_layer_ = size_t(it - config.layers.begin());
    if (params.contains("ftb_input")) {
        const int ftb = params.at("ftb_input").get<int>();
        if (ftb < 0 || size_t(ftb) >= node->source_edges_.size() || ftb == clock)
            throw Error("mixer_keyer: ftb_input names a key input");
        // ftb_layer: the layer (and mask bit) of the fade to black; without it, the layer of that number.
        const int layer = params.value("ftb_layer", ftb);
        if (layer < 0 || size_t(layer) >= layers || size_t(layer) == node->program_layer_)
            throw Error("mixer_keyer: ftb_layer names a key layer");
        node->ftb_input_ = size_t(ftb);
        node->ftb_layer_ = size_t(layer);
        node->held_[size_t(ftb)] = blackFrame(*config.hw);   // nothing feeds this input: held for good
        node->held_valid_[size_t(ftb)] = true;
        node->slots_.slots[size_t(layer)].input = size_t(ftb);
    }
    // bounded_keys: true for every key, or the layers of the keys that allow it.
    if (params.contains("bounded_keys")) {
        const Parameters &bounded = params.at("bounded_keys");
        if (bounded.is_boolean()) {
            node->bounded_layer_.assign(layers, bounded.get<bool>());
        } else if (bounded.is_array()) {
            for (const auto &layer : bounded) {
                if (!layer.is_number_integer() || layer.get<int>() < 0 || size_t(layer.get<int>()) >= layers ||
                    size_t(layer.get<int>()) == node->program_layer_)
                    throw Error("mixer_keyer: bounded_keys names the layers of keys");
                node->bounded_layer_[size_t(layer.get<int>())] = true;
            }
        } else {
            throw Error("mixer_keyer: bounded_keys must be a boolean or an array of key layers");
        }
    }
    // Keys configured on come up fully on, as before fades existed.
    for (size_t i = 0; i < layers; ++i)
        node->key_fade_.emplace_back(node->active_inputs_.test((int)i));
    if (params.contains("mixer"))
        node->mixer_ = InstanceSharedObjects<avp::mixer::MixerState>::get(nci.instance, params.at("mixer"));
    // The clock input is an ordinary edge: its empty name subscribes nothing.
    // A held copy can arrive before the live paint for the same timestamp. Let
    // the keyer's timestamp queue replace it; first-arrival rate limiting would
    // discard that live paint even when it precedes the program's render deadline.
    if (params.contains("subscriptions"))
        node->subscribe(nci, node->frame_rate_, true, false);
    // key_sources: per key layer from 1 on, the input it draws (null: none). Without it a key
    // layer draws the input its description names.
    const Parameters key_sources = params.value("key_sources", Parameters());
    if (!key_sources.is_null() && (!key_sources.is_array() || key_sources.size() >= layers))
        throw Error("mixer_keyer: key_sources must list an input or null per key layer");
    for (size_t l = 0; l < layers; ++l) {
        if (!node->isKeyLayer(l)) continue;
        std::optional<size_t> input = config.layers[l].sourceIndex(l);
        if (!key_sources.is_null() && l - 1 < key_sources.size()) {
            const Parameters &named = key_sources[l - 1];
            input = named.is_null() ? std::nullopt : std::optional<size_t>(named.get<size_t>());
        }
        if (input && !node->isKeyInput(*input))
            throw Error("mixer_keyer: key layer " + std::to_string(l) + " draws input " + std::to_string(*input) +
                        ", the program or the fade to black");
        node->slots_.slots[l].input = input;
    }
    // key_queue: frames queued per input before the oldest is held (default 6), a number for every
    // input or one per input.
    if (params.contains("key_queue")) {
        const Parameters &q = params.at("key_queue");
        const auto bound = [](const Parameters &v) {
            if (!v.is_number_integer() || v.get<int>() < 1 || v.get<int>() > int(kKeyQueue))
                throw Error("mixer_keyer: key_queue entries must be 1 to " + std::to_string(kKeyQueue));
            return size_t(v.get<int>());
        };
        if (q.is_array()) {
            if (q.size() != node->source_edges_.size()) throw Error("mixer_keyer: key_queue must have one entry per input");
            for (size_t i = 0; i < q.size(); ++i) node->queue_limit_[i] = bound(q[i]);
        } else {
            node->queue_limit_.assign(node->source_edges_.size(), bound(q));
        }
    }
    node->occupancy_enabled_ = params.value("occupancy", true);
    // demand_inputs: the key inputs to take frames from only while a key of them shows.
    for (const Parameters &input : params.value("demand_inputs", Parameters::array())) {
        if (!input.is_number_integer() || input.get<int64_t>() < 0 || !node->isPoolInput(input.get<size_t>()))
            throw Error("mixer_keyer: demand_inputs names subscribed key inputs");
        node->demand_input_[input.get<size_t>()] = true;
    }

    return node;
}

DECLNODE(mixer_keyer, MixerKeyer)
