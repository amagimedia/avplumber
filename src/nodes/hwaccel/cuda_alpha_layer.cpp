#include "../node_common.hpp"
#include "../../mixer/primitives/alpha_pairing.hpp"
#include "AlphaConverter.hpp"

#include <atomic>
#include <chrono>
#include <mutex>

extern "C" {
#include <libavutil/frame.h>
#include <libavutil/hwcontext.h>
#include <libavutil/parseutils.h>
}

// A key and fill pair as one alpha layer: two inputs of GPU-decoded video, the fill (`src[0]`) and
// the key (`src[1]`), whose luma is the fill's alpha, become the frames packed_to_cuda makes of a
// picture with alpha of its own (`storage` bgra or yuva, premultiplied). The broadcast way to
// carry graphics with alpha: any codec a GPU decodes serves, so such a source costs no CPU
// decode and no upload. One kernel pass reads both decoded frames where they are (alpha_convert.cu,
// the reader packed_to_cuda uses, with alpha taken from the key's luma).
//
// Which key frame goes with which fill frame is alpha_pairing.hpp's rule: `pairing` pts for two
// files (equal timestamps, never a neighbour's), latest for two live feeds. A frame without a
// partner is dropped and counted, so a key never slides against its fill.
//
// The fill may be any Y'CbCr layout the reader takes (nv12, p010le...: alpha_convert_table.h),
// the key any whose luma is a plane of its own. Both must be CUDA frames with device pointers
// (not CUarray-backed) and of one size. Timestamps, metadata and side data are the fill's.
class CudaAlphaLayer: public NodeMultiInput<av::VideoFrame>, public NodeSingleOutput<av::VideoFrame>,
                      public IVideoFormatSource, public ReportsFinishByFlag, public IReturnsObjects,
                      public IInputsObjects {
    enum Side { Fill = 0, Key = 1 };
    using Pairing = avp::mixer::AlphaPairing<av::VideoFrame>;

    std::shared_ptr<HWAccelDevice> hwaccel_;
    FrameColorTags color_, source_color_;
    AlphaLayerStorage storage_;
    std::atomic<AlphaMode> alpha_mode_{AlphaMode::Auto};   // setObject("conversion") changes it while frames flow
    bool key_full_ = false;
    std::string who_ = "cuda_alpha_layer";
    std::unique_ptr<Pairing> pairing_;
    std::unique_ptr<AlphaConverter> converter_;
    std::unique_ptr<CudaFramePool> pool_;
    AVPixelFormat fill_format_ = AV_PIX_FMT_NONE, key_format_ = AV_PIX_FMT_NONE;
    int width_ = 0, height_ = 0;
    bool interlaced_ = false;
    bool ended_[2] = {false, false};
    std::atomic<uint64_t> frames_{0}, convert_us_{0};
    std::mutex stats_mutex_;   // the three below: getObject() reads them from another thread
    avp::mixer::AlphaPairingStats pairing_stats_;
    std::string formats_[2];
    size_t waiting_[2] = {0, 0};

    // The frame's layout on the device; it must be a CUDA frame whose planes are device pointers.
    AVPixelFormat deviceFormat(const AVFrame *frame, const char *side) const {
        if (frame->format != AV_PIX_FMT_CUDA || !frame->hw_frames_ctx)
            throw Error(who_ + ": the " + side + " must be decoded on the GPU; its frames are " +
                        av_get_pix_fmt_name(static_cast<AVPixelFormat>(frame->format)) + " in host memory");
        return reinterpret_cast<const AVHWFramesContext *>(frame->hw_frames_ctx->data)->sw_format;
    }
    void open(const AVFrame *fill, const AVFrame *key) {
        const AVPixelFormat fill_format = deviceFormat(fill, "fill"), key_format = deviceFormat(key, "key");
        const bool interlaced = fill->flags & AV_FRAME_FLAG_INTERLACED;
        if (converter_ && fill_format == fill_format_ && key_format == key_format_ && fill->width == width_ &&
            fill->height == height_ && interlaced == interlaced_)
            return;
        if (key->width != fill->width || key->height != fill->height)
            throw Error(who_ + ": the key is " + std::to_string(key->width) + "x" + std::to_string(key->height) + " and the fill " +
                        std::to_string(fill->width) + "x" + std::to_string(fill->height) + ": a key and fill pair is one size");
        if (const std::string problem = avp::mixer::alphaFormatProblem(fill_format, who_ + " (fill)"); !problem.empty()) throw Error(problem);
        if (const std::string problem = avp::mixer::alphaKeyProblem(key_format, who_); !problem.empty()) throw Error(problem);
        pool_.reset();
        converter_ = std::make_unique<AlphaConverter>(hwaccel_, fill_format, fill->width, fill->height, storage_.format,
                                                      storage_.canvas, interlaced);
        converter_->setKey(key_format, key_full_);
        pool_ = std::make_unique<CudaFramePool>(hwaccel_, storage_.format, fill->width, fill->height, converter_->extraFrameBytes());
        fill_format_ = fill_format;
        key_format_ = key_format;
        width_ = fill->width;
        height_ = fill->height;
        interlaced_ = interlaced;
        std::lock_guard<std::mutex> lock(stats_mutex_);
        formats_[Fill] = av_get_pix_fmt_name(fill_format);
        formats_[Key] = av_get_pix_fmt_name(key_format);
    }
    void convert(av::VideoFrame &fill, av::VideoFrame &key) {
        open(fill.raw(), key.raw());
        const AVFrame *src = fill.raw();
        // Unshaped unless declared: a fill multiplied by its key already says so in the show file.
        converter_->setSource(source_color_.space >= 0 ? static_cast<AVColorSpace>(source_color_.space) : src->colorspace,
                              source_color_.range >= 0 ? static_cast<AVColorRange>(source_color_.range) : src->color_range,
                              alpha_mode_.load() == AlphaMode::Premultiplied);
        av::VideoFrame out;
        if (!pool_->get(out)) throw Error(who_ + ": the device has no memory for a frame");
        const auto started = std::chrono::steady_clock::now();
        converter_->convertFrames(src, key.raw(), out.raw(), pool_->extra(out.raw()));
        convert_us_ = std::chrono::duration_cast<std::chrono::microseconds>(std::chrono::steady_clock::now() - started).count();
        if (const int r = av_frame_copy_props(out.raw(), src); r < 0)
            throw Error(who_ + ": av_frame_copy_props: " + av::error2string(r));
        out.setTimeBase(fill.timeBase());
        tagAlphaLayer(out.raw(), color_);
        out.setComplete(true);
        ++frames_;
        this->sink_->put(out);
    }
    // Everything the two edges hold goes to the pairing; true when anything came.
    bool take() {
        bool any = false;
        for (int side = Fill; side <= Key; ++side) {
            auto &edge = this->source_edges_[side];
            while (av::VideoFrame *frame = edge->peek()) {
                any = true;
                if (isEofMarker(*frame)) ended_[side] = true;
                else if (*frame && frame->pts().isValid())
                    // Microseconds for both sides, whatever their time bases.
                    pairing_->push(side == Key, frame->pts().timestamp({1, 1000000}), *frame);
                edge->pop();
            }
        }
        return any;
    }

public:
    using NodeSingleOutput<av::VideoFrame>::NodeSingleOutput;

    // A pair ends when either of its inputs does: the framework's "every input ended" is not asked.
    bool consumeEofIfPresent() override { return false; }

    void process() override {
        if (this->stopping_) {
            markFinished();
            return;
        }
        const bool came = take();
        av::VideoFrame fill, key;
        bool paired = false;
        while (pairing_->pop(fill, key)) {
            convert(fill, key);
            paired = true;
        }
        {
            std::lock_guard<std::mutex> lock(stats_mutex_);
            pairing_stats_ = pairing_->stats();
            waiting_[Fill] = pairing_->waitingFill();
            waiting_[Key] = pairing_->waitingKey();
        }
        if (ended_[Fill] || ended_[Key]) {
            pairing_->finish();
            this->sink_->put(createEofMarker<av::VideoFrame>());
            markFinished();
            return;
        }
        if (!came && !paired) this->waitForInput(100);
    }

    // Upstream is the fill: its frame rate, time base and playback control are the pair's.
    std::weak_ptr<Node> sourceNode() override { return this->source_edges_[Fill]->producer(); }
    std::shared_ptr<EdgeBase> sourceEdge() override { return this->source_edges_[Fill]; }

    int width() override { return upstreamFormat()->width(); }
    int height() override { return upstreamFormat()->height(); }
    av::PixelFormat pixelFormat() override { return AV_PIX_FMT_CUDA; }
    av::PixelFormat realPixelFormat() override { return storage_.format; }

    Parameters getObject(const std::string key) override {
        if (key != "stats") throw Error("cuda_alpha_layer: unknown object " + key);
        std::lock_guard<std::mutex> lock(stats_mutex_);
        const avp::mixer::AlphaPairingStats &p = pairing_stats_;
        return {{"frames", frames_.load()}, {"convert_us", convert_us_.load()}, {"storage", storage_.name},
                {"pixel_format", formats_[Fill]}, {"key_format", formats_[Key]}, {"alpha_mode", alphaModeName(alpha_mode_.load())},
                {"pairing", {{"paired", p.paired}, {"dropped_fill", p.dropped_fill}, {"dropped_key", p.dropped_key},
                             {"waiting_key", p.waiting_key}, {"waiting_fill", p.waiting_fill}, {"resets", p.resets},
                             {"skew_max_us", p.skew_max}, {"held_fill", waiting_[Fill]}, {"held_key", waiting_[Key]}}}};
    }

    // "conversion": {"alpha_mode": ...}, from the next pair on: premultiplied for a shaped fill.
    void setObject(const std::string key, const Parameters &value) override {
        alpha_mode_ = conversionAlphaMode(key, value, "cuda_alpha_layer");
    }

    static std::shared_ptr<CudaAlphaLayer> create(NodeCreationInfo &nci) {
        EdgeManager &edges = nci.edges;
        const Parameters &params = nci.params;
        if (!params.count("hwaccel")) throw Error("cuda_alpha_layer requires hwaccel");
        if (!params.count("src") || jsonToStringList(params["src"]).size() != 2)
            throw Error("cuda_alpha_layer requires exactly 2 inputs in src: [fill, key]");
        // `stacked` (fill and key in one picture) is reserved for this node; only key_fill exists.
        if (params.value("layout", "key_fill") != "key_fill") throw Error("cuda_alpha_layer: layout must be key_fill");
        std::shared_ptr<Edge<av::VideoFrame>> out_edge = edges.find<av::VideoFrame>(params["dst"]);
        auto r = std::make_shared<CudaAlphaLayer>(make_unique<EdgeSink<av::VideoFrame>>(out_edge));
        r->who_ = params.count("source") ? "alpha input " + params["source"].get<std::string>() : "cuda_alpha_layer";
        r->storage_ = AlphaLayerStorage::parse(params, "cuda_alpha_layer");
        r->alpha_mode_ = parseAlphaMode(params.value("alpha_mode", "auto"), "cuda_alpha_layer");
        const std::string range = params.value("key_range", "limited"), pairing = params.value("pairing", "pts");
        if (range != "limited" && range != "full") throw Error("cuda_alpha_layer: key_range must be limited or full, not " + range);
        if (pairing != "pts" && pairing != "latest") throw Error("cuda_alpha_layer: pairing must be pts or latest, not " + pairing);
        r->key_full_ = range == "full";
        if (params.count("frame_color")) r->color_ = FrameColorTags::parse(params["frame_color"]);
        if (params.count("source_color")) r->source_color_ = FrameColorTags::parse(params["source_color"]);
        // How far two timestamps of one instant may lie apart: `tolerance` seconds, half a frame of
        // `fps` without it. Less than the pair's own frame distance, or a neighbour could be taken.
        AVRational fps;
        if (!params.count("fps") || av_parse_video_rate(&fps, params["fps"].get<std::string>().c_str()) < 0 || fps.num <= 0)
            throw Error("cuda_alpha_layer requires fps (the pair's frame rate, as 50 or 60000/1001)");
        const double tolerance = params.value("tolerance", 0.5 * fps.den / fps.num);
        if (!(tolerance > 0 && tolerance < 1)) throw Error("cuda_alpha_layer: tolerance is seconds, above 0 and below 1");
        const int max_skew = params.value("max_skew", 2);
        if (max_skew < 1 || max_skew > 16) throw Error("cuda_alpha_layer: max_skew is 1 to 16 frames");
        r->pairing_ = std::make_unique<Pairing>(pairing == "pts" ? avp::mixer::AlphaPairingMode::Pts : avp::mixer::AlphaPairingMode::Latest,
                                                int64_t(tolerance * 1e6), size_t(max_skew));
        r->hwaccel_ = InstanceSharedObjects<HWAccelDevice>::get(nci.instance, params["hwaccel"]);
        if (!r->hwaccel_ || r->hwaccel_->hardwarePixelFormat() != AV_PIX_FMT_CUDA)
            throw Error("cuda_alpha_layer: hwaccel must name a CUDA device");
        r->auto_eof_ = false;
        r->createSourcesFromParameters(edges, params);
        out_edge->setProducer(r);
        return r;
    }

private:
    std::shared_ptr<IVideoFormatSource> upstreamFormat() {
        auto format = this->source_edges_[Fill]->template findNodeUp<IVideoFormatSource>();
        if (!format) throw Error("cuda_alpha_layer: nothing upstream of the fill tells the picture size");
        return format;
    }
};

DECLNODE(cuda_alpha_layer, CudaAlphaLayer);
