#include "../node_common.hpp"
#include "../../frame_alpha_mode.hpp"
#include "../../frame_color_tags.hpp"
#include "../../pinned_frame_memory.hpp"
#include "AlphaConverter.hpp"

#include <atomic>
#include <chrono>

extern "C" {
#include <libavutil/frame.h>
#include <libavutil/imgutils.h>
}

// Frames with alpha in host memory as the mixer's alpha layer on the device (the mixer's alpha
// inputs). A frame in whatever layout its decoder made it (ProRes 4444's yuva444p12le, QuickTime
// Animation's argb, PNG's rgba, NDI's bgra...; alpha_convert_table.h lists the families) goes to
// the device as it is, which converts and premultiplies it (alpha_convert.cu), so no CPU converts
// a sample and no swscale runs. A frame its decoder wrote into page-locked memory of the device
// (dec_video's `pinned_frames`) is read by the device where it is: this node's thread then only
// queues the work and sleeps until it is done. Any other frame is copied once into page-locked
// memory first, the one CPU pass over the picture (about 4 ms of a core for a 1080p yuva444p12le one).
// That memory is a block of the device's avp::PinnedFrameMemory; until it has one ready for this
// node (the first frames, or its budget spent, or the device out of page-locked memory: the moment
// a decoder's frames come in libavcodec's own buffers for want of it), the device reads the frame
// where it is, through the driver's own copy: slower, but the source goes on.
//
// `storage` bgra (the default) makes 8-bit packed RGB, what the compositor's packed path draws;
// yuva the canvas's own Y'CbCr (`canvas_format`, `canvas_color`) with an alpha plane and a chroma
// alpha plane (yuva_frame.hpp). Frames without alpha (UYVY, bgr0) become opaque. What a sender
// delivers is known only from its frames, so the frames' format is the caller's choice and never
// the sender's. A layout no family covers stops the node with an error naming it: this node never
// converts on the CPU (the mixer gives such a file a filter graph instead, pyplumber/mixer/alpha.py).
//
// packed_to_cuda is the node for sources shown as video (packed pictures to nv12, alpha dropped);
// it is left as it is, and this one shares its uploader (CudaPinnedUploader's staged mode).
//
// RGB and Y'CbCr are converted by the matrix and range `source_color` declares (`colorspace`,
// `color_range`), else by the frames' own tags, else BT.709 (BT.601 below 720 rows) limited range.
// `alpha_mode` says how the pictures' colour relates to their alpha: auto (the frames' own tag,
// straight without one), straight or premultiplied; a `conversion` object changes it while frames
// flow. Timestamps, metadata and side data pass through; `frame_color` tags the frames as a
// `setparams` filter would, and every frame leaves tagged premultiplied.
class HostToCuda: public NodeSISO<av::VideoFrame, av::VideoFrame>, public IVideoFormatSource,
                  public ReportsFinishByFlag, public IReturnsObjects, public IInputsObjects {
protected:
    std::shared_ptr<HWAccelDevice> hwaccel_;
    FrameColorTags color_, source_color_;
    AlphaLayerStorage storage_;
    std::string who_ = "host_to_cuda";
    // The uploader launches the converter until it is gone: declared after it, so destroyed first.
    std::unique_ptr<AlphaConverter> converter_;
    std::unique_ptr<CudaPinnedUploader> uploader_;
    std::shared_ptr<avp::PinnedFrameMemory> pinned_;   // the device's page-locked memory: decoder frames, the uploader's block
    AVPixelFormat format_ = AV_PIX_FMT_NONE;
    int width_ = 0, height_ = 0;
    bool interlaced_ = false;
    std::atomic<AlphaMode> alpha_mode_{AlphaMode::Auto};   // setObject("conversion") changes it while frames flow
    std::atomic<bool> premultiplied_{false};    // the last frame's
    std::atomic<uint64_t> frames_{0}, direct_frames_{0}, copy_us_{0}, upload_us_{0}, convert_us_{0};

    void open(AVPixelFormat format, int width, int height, bool interlaced) {
        uploader_.reset();
        converter_.reset();
        if (const std::string problem = avp::mixer::alphaFormatProblem(format, who_); !problem.empty()) throw Error(problem);
        converter_ = std::make_unique<AlphaConverter>(hwaccel_, format, width, height, storage_.format, storage_.canvas, interlaced);
        uploader_ = std::make_unique<CudaPinnedUploader>(hwaccel_, storage_.format, width, height, format, converter_.get(),
                                                         pinned_, who_, converter_->extraFrameBytes());
        format_ = format;
        width_ = width;
        height_ = height;
        interlaced_ = interlaced;
    }

public:
    using NodeSISO::NodeSISO;

    void process() override {
        using Clock = std::chrono::steady_clock;
        av::VideoFrame in = this->source_->get();
        if (isEofMarker(in)) {
            this->sink_->put(in);
            markFinished();
            return;
        }
        if (!in) return;
        const AVFrame *src = in.raw();
        const auto format = static_cast<AVPixelFormat>(src->format);
        const bool interlaced = src->flags & AV_FRAME_FLAG_INTERLACED;
        if (!uploader_ || format != format_ || src->width != width_ || src->height != height_ || interlaced != interlaced_)
            open(format, src->width, src->height, interlaced);
        const AlphaMode mode = alpha_mode_.load();
#if AVP_HAVE_FRAME_ALPHA_MODE
        premultiplied_ = mode == AlphaMode::Premultiplied || (mode == AlphaMode::Auto && src->alpha_mode == AVALPHA_MODE_PREMULTIPLIED);
#else
        // No frame tag on this libavutil: auto is straight, as a frame without a tag is.
        premultiplied_ = mode == AlphaMode::Premultiplied;
#endif
        converter_->setSource(source_color_.space >= 0 ? static_cast<AVColorSpace>(source_color_.space) : src->colorspace,
                              source_color_.range >= 0 ? static_cast<AVColorRange>(source_color_.range) : src->color_range,
                              premultiplied_);
        // Page-locked where the decoder wrote it: the device reads it there. `in` keeps the memory
        // from being decoded into again until the upload has returned.
        const bool direct = pinned_->holds(src);
        const auto started = Clock::now();
        av::VideoFrame out = uploader_->uploadPicture(src, direct);
        const auto uploaded = Clock::now();
        if (const int r = av_frame_copy_props(out.raw(), src); r < 0)
            throw Error("host_to_cuda: av_frame_copy_props: " + av::error2string(r));
        out.setTimeBase(in.timeBase());
        tagAlphaLayer(out.raw(), color_);
        out.setComplete(true);
        ++frames_;
        if (direct) ++direct_frames_;
        copy_us_ = uploader_->copyUs();
        convert_us_ = uploader_->convertUs();
        upload_us_ = std::chrono::duration_cast<std::chrono::microseconds>(uploaded - started).count() - copy_us_.load() -
                     convert_us_.load();
        this->sink_->put(out);
    }

    // The picture size is the upstream's: frames keep it.
    int width() override { return upstreamFormat()->width(); }
    int height() override { return upstreamFormat()->height(); }
    av::PixelFormat pixelFormat() override { return AV_PIX_FMT_CUDA; }
    av::PixelFormat realPixelFormat() override { return storage_.format; }

    // `frames` all left tagged premultiplied, `direct_frames` of them read by the device where the
    // decoder wrote them (`copy_us` 0, as also for a frame read from pageable memory for want of
    // page-locked memory); `premultiplied_source`: whether the last one came so.
    // `pinned_mib`: the page-locked decoder frames of the whole device, every source's.
    Parameters getObject(const std::string key) override {
        if (key != "stats") throw Error("host_to_cuda: unknown object " + key);
        return {{"frames", frames_.load()}, {"direct_frames", direct_frames_.load()},
                {"pinned_mib", pinned_->bytes() >> 20}, {"copy_us", copy_us_.load()}, {"upload_us", upload_us_.load()},
                {"convert_us", convert_us_.load()},
                {"pixel_format", format_ == AV_PIX_FMT_NONE ? "" : av_get_pix_fmt_name(format_)},
                {"storage", storage_.name}, {"alpha_mode", alphaModeName(alpha_mode_.load())},
                {"premultiplied_source", premultiplied_.load()}};
    }

    // "conversion": {"alpha_mode": "auto" | "straight" | "premultiplied"}, from the next frame on:
    // what an operator switches when a source's edges look wrong.
    void setObject(const std::string key, const Parameters &value) override {
        alpha_mode_ = conversionAlphaMode(key, value, "host_to_cuda");
    }

    static std::shared_ptr<HostToCuda> create(NodeCreationInfo &nci) {
        const Parameters &params = nci.params;
        if (!params.count("hwaccel")) throw Error("host_to_cuda requires hwaccel");
        auto r = NodeSISO<av::VideoFrame, av::VideoFrame>::createCommon<HostToCuda>(nci.edges, params);
        if (params.count("frame_color")) r->color_ = FrameColorTags::parse(params["frame_color"]);
        if (params.count("source_color")) r->source_color_ = FrameColorTags::parse(params["source_color"]);
        r->storage_ = AlphaLayerStorage::parse(params, "host_to_cuda");
        r->alpha_mode_ = parseAlphaMode(params.value("alpha_mode", "auto"), "host_to_cuda");
        // Whose frames these are, for the error that names a layout no reader family covers.
        r->who_ = params.count("source") ? "alpha input " + params["source"].get<std::string>() : "host_to_cuda";
        r->hwaccel_ = InstanceSharedObjects<HWAccelDevice>::get(nci.instance, params["hwaccel"]);
        if (!r->hwaccel_ || r->hwaccel_->hardwarePixelFormat() != AV_PIX_FMT_CUDA)
            throw Error("host_to_cuda: hwaccel must name a CUDA device");
        r->pinned_ = InstanceSharedObjects<avp::PinnedFrameMemory>::get(nci.instance, params["hwaccel"]);
        // A source whose format is known before its first frame (a decoder's, from its stream) is
        // refused here, by name, and not when the show is on air.
        AVPixelFormat known = AV_PIX_FMT_NONE;
        try {
            if (auto format = r->findNodeUp<IVideoFormatSource>()) known = format->realPixelFormat().get();
        } catch (const std::exception &) {
            // Nothing upstream knows yet (a live receiver): the first frame tells.
        }
        if (known != AV_PIX_FMT_NONE)
            if (const std::string problem = avp::mixer::alphaFormatProblem(known, r->who_); !problem.empty()) throw Error(problem);
        return r;
    }

private:
    std::shared_ptr<IVideoFormatSource> upstreamFormat() {
        auto format = this->findNodeUp<IVideoFormatSource>();
        if (!format) throw Error("host_to_cuda: nothing upstream tells the picture size");
        return format;
    }
};

DECLNODE(host_to_cuda, HostToCuda);
