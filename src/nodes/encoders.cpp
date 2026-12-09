#include "node_common.hpp"
#include <unordered_set>
#include <avcpp/codeccontext.h>
#include <avcpp/avutils.h>
#include "../hwaccel.hpp"
#include "../hdr_metadata.hpp"
#include "../mixer/primitives/CutLatencyProbe.hpp"
#include "../ClockOrigin.hpp"

template<typename Child, typename EncoderContext, typename InputFrame> class Encoder: public NodeSISO<InputFrame, av::Packet>, public IEncoder, public ReportsFinishByFlag, public IFlushable, public avp::mixer::CutLatencyObserver {
protected:
    AVCodecParameters* codecpar_ = nullptr;
    std::unordered_set<AVCodecParameters*> codecpars_;
    av::Codec codec_;
    EncoderContext enc_;
    std::recursive_mutex mutex_;
    av::Dictionary options_;
    int enc_flags_ = 0;
    bool timestamps_passthrough_ = false;
    Parameters hdr_metadata_;   // optional static HDR side data, serialised verbatim (see hdr_metadata.hpp)
    av::Timestamp prev_ts_ = NOTS;
    std::shared_ptr<HWAccelDevice> hwaccel_;
    std::shared_ptr<avp::SyncTrace> sync_trace_;   // "sync_trace": label, read with sync.trace
    // "show_keyframes": {"every": N, "rate": "30000/1001"}: a keyframe on every frame whose index
    // on the show timeline (at this output's rate) is a multiple of N, so two hosts of one show put
    // keyframes on the same frames. Needs host sync on (avp::ShowSync); an H.264/HEVC NVENC encoder
    // also needs "forced-idr": 1 for the forced picture to be an IDR.
    std::shared_ptr<avp::ShowSync> show_;
    AVRational show_keyframe_rate_{0, 0};
    int64_t show_keyframe_every_ = 0;
    int64_t show_zero_ns_ = INT64_MIN;
    void markShowKeyframe(av::VideoFrame &frame) {
        if (show_zero_ns_ == INT64_MIN) {
            const AVRational program = show_->rate();
            if (program.den == 0)
                throw Error("enc_video show_keyframes: no program rate registered (AVP_CLOCK_ORIGIN=tai and mixer.init first)");
            show_zero_ns_ = av_rescale(avp::showZeroTicks(program), int64_t(program.den) * 1000000000, program.num);
        }
        const int64_t show_ns = frame.pts().timestamp({1, 1000000000}) + show_zero_ns_;
        const int64_t index = av_rescale_rnd(show_ns, show_keyframe_rate_.num, int64_t(show_keyframe_rate_.den) * 1000000000,
                                             AV_ROUND_NEAR_INF);
        // Set either way: a repeated frame reuses its picture, and a keyframe mark left on it
        // would put a keyframe off the show's grid.
        const bool key = index % show_keyframe_every_ == 0;   // marked as force_keyframe marks it
        frame.setPictureType(key ? AV_PICTURE_TYPE_I : AV_PICTURE_TYPE_NONE);
        frame.setKeyFrame(key);
    }
    void emitPacket(const av::Packet& pkt) {
        this->sink_->put(pkt);
        if (sync_trace_ && pkt.pts().isValid())
            sync_trace_->add(pkt.pts().timestamp({1, 1000000000}), avp::monotonicNowNs());
        const auto emitted = avp::mixer::CutLatency::Clock::now();
        if (auto probe = this->cutLatencyProbe(); probe && pkt.pts().isValid())
            probe->timing.encoderOutput(pkt.pts().timestamp(enc_.timeBase()), emitted);
    }
    virtual void initEncoderPreOpen(av::Stream&) {
    }
    virtual void initEncoderPostOpen() {
    }
    av::Rational getTimeBase() {
        std::shared_ptr<ITimeBaseSource> tbmd = this->template findNodeUp<ITimeBaseSource>();
        if (!tbmd) {
            throw Error("Unknown timebase");
        }
        av::Rational timebase = tbmd->timeBase();
        if (!(timebase.getNumerator()>0 && timebase.getDenominator()>0)) {
            logstream << "WARNING: Encoder timebase " << timebase;
        }
        logstream << "getTimeBase " << timebase;
        return timebase;
    }
public:
    Encoder(std::unique_ptr<Source<InputFrame>> &&source, std::unique_ptr<Sink<av::Packet>> &&sink, av::Codec codec, std::shared_ptr<HWAccelDevice> hwaccel):
        NodeSISO<InputFrame, av::Packet>(std::move(source), std::move(sink)),
        codec_(codec),
        hwaccel_(hwaccel) {
        this->auto_eof_ = false;
    };
    av::Dictionary& options() {
        return options_;
    }
    virtual av::Codec& encodingCodec() {
        return codec_;
    }
    virtual AVCodecParameters* codecParameters() {
        return codecpar_;
    }
    virtual void openEncoder(av::Stream stream = av::Stream()) {
        if (!enc_.isOpened()) {
            logstream << "opening encoder with stream " << (stream.isNull() ? "null" : "not null");
            
            if (!enc_.isValid()) {
                av::Stream fake_stream = av::Stream();
                initEncoderPreOpen(fake_stream /*stream*/);
            }
            enc_.setFlags(enc_flags_);
            
            if (hwaccel_) {
                enc_.raw()->hw_device_ctx = hwaccel_->refDeviceContext();
                enc_.raw()->hw_frames_ctx = av_hwframe_ctx_alloc(hwaccel_->deviceContext());
                AVHWFramesContext *frmctx = (AVHWFramesContext *)(enc_.raw()->hw_frames_ctx->data);
                frmctx->sw_format = enc_.raw()->pix_fmt;
                frmctx->width = enc_.raw()->width;
                frmctx->height = enc_.raw()->height;
                // CUDA for NVENC, VideoToolbox for the macOS encoder.
                frmctx->format = hwaccel_->hardwarePixelFormat();
                if (frmctx->format == AV_PIX_FMT_NONE) frmctx->format = AV_PIX_FMT_CUDA;
                enc_.raw()->pix_fmt = frmctx->format;
                int r = av_hwframe_ctx_init(enc_.raw()->hw_frames_ctx);
                if (r != 0) {
                    throw Error("Failed to setup hardware encoder: av_hwframe_ctx_init failed: " + av::error2string(r));
                }
            }
            
            enc_.setTimeBase(getTimeBase());
            if (hdr_metadata_.is_object()) attachHdrMetadata(enc_.raw(), hdr_metadata_);
            
            // make copy of options because otherwise enc_.open will remove all consumed ones
            av::Dictionary options(options_);
            enc_.open(options, codec_);
            if (options.count()>0) {
                logstream << "Unknown options: " << options.toString('=', ',');
            }
            
            logstream << "encoder bitrate after open: " << enc_.bitRate();
            initEncoderPostOpen();
        }
        for (AVCodecParameters* cpar: codecpars_) {
            // FIXME does it really make sense? maybe better do it right after opening and on stream adding
            avcodec_parameters_from_context(cpar, enc_.raw());
        }
    }
    virtual void setOutput(av::Stream &stream, av::FormatContext &octx) {
        if ( (!codec_.isNull()) && (!octx.outputFormat().codecSupported(codec_)) ) {
            throw Error(std::string("Codec ") + codec_.name() + " not supported by container " + octx.outputFormat().name());
        }
        stream.setTimeBase(getTimeBase());
        
        std::shared_ptr<IFrameRateSource> frs = this->template findNodeUp<IFrameRateSource>();
        if (frs) {
            av::Rational fr = frs->frameRate();
            stream.setAverageFrameRate(fr);
            stream.setFrameRate(fr);
        }
        
        codecpars_.insert(stream.raw()->codecpar);
        if (codecpar_ == nullptr) {
            codecpar_ = stream.raw()->codecpar;
        }
        enc_flags_ = octx.outputFormat().isFlags(AVFMT_GLOBALHEADER) ? AV_CODEC_FLAG_GLOBAL_HEADER : 0;

        if (!enc_.isValid()) {
            av::Stream fake_stream = av::Stream();
            initEncoderPreOpen(fake_stream /*stream*/);
        }
    }
    virtual void start() {
        openEncoder();
    }
    virtual void flush() {
        std::lock_guard<std::recursive_mutex> lock(mutex_);
        av::Packet pkt;
        do {
            try {
                pkt = enc_.encode();
                // TODO honor timestamps_passthrough_
                logstream << "enc flush out: PTS = " << pkt.pts();
                if (!pkt) {
                    // The encoder signals the end of its flush with an empty packet;
                    // a consumer (bsf, mux) would take it for end of stream.
                } else if (!(pkt.timeBase().getDenominator() && pkt.timeBase().getNumerator())) {
                    logstream << "enc flush out: invalid timebase, not outputting! " << pkt.timeBase();
                } else {
                    emitPacket(pkt);
                }
            } catch (std::exception &e) {
                logstream << "Warning: Exception " << e.what() << " when flushing encoder." << std::endl;
                break;
            }
        } while (pkt);
        this->sink_->put(createEofPacket());
        this->finished_ = true;
    }
    virtual void process() {
        // wait for frame
        InputFrame frame = this->source_->get();
        {
            std::lock_guard<std::recursive_mutex> lock(mutex_);
            if (frame.isComplete()) {
                // not a flush frame
                //logstream << "enc in: PTS = " << frame.pts() << std::endl;
                if (prev_ts_.isValid() && frame.pts().isValid() && addTS(frame.pts(), negateTS(prev_ts_)).timestamp() < 0) {
                    logstream << "input PTS went backwards " << prev_ts_ << " -> " << frame.pts() << ", discarding frame";
                    return;
                }
                if constexpr (std::is_same_v<InputFrame, av::VideoFrame>) {
                    if (show_ && frame.pts().isValid()) markShowKeyframe(frame);
                    if (auto probe = this->cutLatencyProbe(); probe && frame.pts().isValid())
                        probe->timing.encoderInput(probe->frameToken(frame), frame.pts().timestamp(enc_.timeBase()));
                }
                av::Packet pkt = enc_.encode(frame);
                if (pkt) {
                    if (timestamps_passthrough_) {
                        // HACK to support timestamps passthrough in pcm_* audio "encoders"
                        pkt.setPts(rescaleTS(frame.pts(), pkt.pts().timebase()));
                        pkt.setDts(rescaleTS(frame.pts(), pkt.dts().timebase()));
                    }
                    //logstream << "enc out: PTS = " << pkt.pts() << std::endl;
                    emitPacket(pkt);
                } else if (timestamps_passthrough_) {
                    logstream << "WARNING: encoder does buffer but we overwrite timestamps, this may cause desync!";
                }
                if (frame.pts().isValid()) {
                    prev_ts_ = frame.pts();
                }
            } else {
                // flush encoder
                flush();
            }
        }
    }
    static std::shared_ptr<Child> create(NodeCreationInfo &nci) {
        EdgeManager &edges = nci.edges;
        const Parameters &params = nci.params;
        std::string codecname = params["codec"];
        std::shared_ptr<Edge<InputFrame>> src_edge = edges.find<InputFrame>(params["src"]);
        std::shared_ptr<Edge<av::Packet>> dst_edge = edges.find<av::Packet>(params["dst"]);
        std::shared_ptr<HWAccelDevice> hwaccel;
        if (params.count("hwaccel")) {
            hwaccel = InstanceSharedObjects<HWAccelDevice>::get(nci.instance, params["hwaccel"]);
        }
        auto r = std::make_shared<Child>(src_edge->makeSource(), dst_edge->makeSink(), av::findEncodingCodec(codecname), hwaccel);
        if (params.count("options") > 0) {
            r->options() = parametersToDict(params["options"]);
        }
        if (params.count("sync_trace") > 0 && avp::SyncTrace::enabled()) {
            r->sync_trace_ = avp::namedSyncTrace(params["sync_trace"].template get<std::string>());
        }
        if (params.count("show_keyframes") > 0) {
            if constexpr (!std::is_same_v<InputFrame, av::VideoFrame>)
                throw Error("show_keyframes applies to enc_video only");
            if (!avp::clockOriginEnabled()) throw Error("enc_video show_keyframes needs AVP_CLOCK_ORIGIN=tai in the environment");
            const auto &keyframes = params["show_keyframes"];
            r->show_keyframe_every_ = keyframes.at("every").template get<int64_t>();
            if (r->show_keyframe_every_ <= 0) throw Error("enc_video show_keyframes: every must be positive");
            r->show_keyframe_rate_ = avp::parseShowRate(keyframes.at("rate").template get<std::string>());
            r->show_ = InstanceSharedObjects<avp::ShowSync>::get(nci.instance, "show_sync");
        }
        if (params.count("timestamps_passthrough") > 0) {
            r->timestamps_passthrough_ = params["timestamps_passthrough"];
        }
        if (params.count("hdr_metadata") > 0) {
            if constexpr (!std::is_same_v<InputFrame, av::VideoFrame>)
                throw Error("hdr_metadata applies to enc_video only");
            if (!params["hdr_metadata"].is_object())
                throw Error("hdr_metadata must be an object (primaries, white_point, max_luminance, min_luminance, max_cll, max_fall)");
            r->hdr_metadata_ = params["hdr_metadata"];
        }
        return r;
    }
};


class VideoEncoder: public Encoder<VideoEncoder, av::VideoEncoderContext, av::VideoFrame> {
public:
    using Encoder::Encoder;
protected:
    virtual void initEncoderPreOpen(av::Stream &stream) {
        if (stream.isNull()) {
            this->enc_ = av::VideoEncoderContext(codec_);
        } else {
            this->enc_ = av::VideoEncoderContext(stream, codec_);
        }
        std::shared_ptr<IVideoFormatSource> metadata = this->findNodeUp<IVideoFormatSource>();
        if (metadata==nullptr) {
            throw Error("Couldn't initialize video encoder: no metadata source");
        }
        this->enc_.setWidth(metadata->width());
        this->enc_.setHeight(metadata->height());
#if USE_CODECPAR
        if (codecpar_) {
            codecpar_->width = metadata->width();
            codecpar_->height = metadata->height();
        }
#endif
        if (metadata->realPixelFormat() != AV_PIX_FMT_NONE) {
            this->enc_.setPixelFormat(metadata->realPixelFormat());
        }
        // avcpp has no VideoEncoderContext::setFrameRate (only Stream::setFrameRate,
        // which the muxed/HLS path already sets in setOutput() below -- but that only
        // touches container-level AVStream metadata, not what the encoder itself
        // stamps into the bitstream's own SPS/VUI timing_info). Packet-sink branches
        // with no muxer (e.g. Gemini VLM) never call setOutput() at all, so without
        // this, AVCodecContext.framerate stays unset and h264_nvenc falls back to an
        // internal default (observed: 30000/1001) baked into the SPS -- confirmed via
        // ffprobe on a live capture: 48 packets meant to span 6s at 8fps instead
        // reported ~1.6s at 29.97fps once demuxed from the raw annex-B stream.
        std::shared_ptr<IFrameRateSource> frs = this->template findNodeUp<IFrameRateSource>();
        if (frs) {
            this->enc_.raw()->framerate = frs->frameRate().getValue();
        }
    }
};
class AudioEncoder: public Encoder<AudioEncoder, av::AudioEncoderContext, av::AudioSamples> {
public:
    using Encoder::Encoder;
protected:
    virtual void initEncoderPreOpen(av::Stream &stream) {
        if (stream.isNull()) {
            this->enc_ = av::AudioEncoderContext(codec_);
        } else {
            this->enc_ = av::AudioEncoderContext(stream, codec_);
        }
        std::shared_ptr<IAudioMetadataSource> metadata = this->findNodeUp<IAudioMetadataSource>();
        if (metadata==nullptr) {
            throw Error("Couldn't initialize audio encoder: no metadata source");
        }
        this->enc_.setSampleRate(metadata->sampleRate());
        this->enc_.setSampleFormat(metadata->sampleFormat());
        this->enc_.setChannelLayout(metadata->channelLayout());
#if USE_CODECPAR
        if (codecpar_) {
            codecpar_->sample_rate = metadata->sampleRate();
            codecpar_->format = metadata->sampleFormat().get();
#if API_NEW_CHANNEL_LAYOUT
            // TODO: support non-bitmask channel layouts
            av_channel_layout_uninit(&codecpar_->ch_layout);
            av_channel_layout_from_mask(&codecpar_->ch_layout, metadata->channelLayout());
#else
            codecpar_->channel_layout = metadata->channelLayout();
#endif
        }
#endif
    }
    virtual void initEncoderPostOpen() {
        std::shared_ptr<INeedsOutputFrameSize> ofs = this->findNodeUp<INeedsOutputFrameSize>();
        if (ofs!=nullptr) {
            ofs->setOutputFrameSize(this->enc_.frameSize());
        }
    }
};

DECLNODE(enc_video, VideoEncoder);
DECLNODE(enc_audio, AudioEncoder);
