#include "node_common.hpp"

#include <avcpp/codeccontext.h>

class PacketRelay: public TransparentNode<av::Packet>,
                   public IDecoder /* not really */, public IEncoder /* not really */,
                   public ITimeBaseSource, public IVideoFormatSource, public IFrameRateSource {
protected:
    av::Stream source_stream_;
    av::VideoDecoderContext vdec_;
    av::Codec codec_;
public:
    virtual void setOutput(av::Stream &stream, av::FormatContext &octx) override {
        // A relay copies packets, so it needs no encoder for the codec: this build may have none
        // (H.264 without libx264), and some codecs never have one (SCTE-35). The container decides.
        const AVCodecParameters *in = source_stream_.raw()->codecpar;
        const AVOutputFormat *ofmt = octx.raw()->oformat;
        if (avformat_query_codec(ofmt, in->codec_id, FF_COMPLIANCE_NORMAL) == 0) {
            throw Error(std::string("Codec ") + avcodec_get_name(in->codec_id) + " not supported by container " + octx.outputFormat().name());
        }
        stream.setTimeBase(source_stream_.timeBase());
        AVCodecParameters *out = stream.raw()->codecpar;
        avcodec_parameters_copy(out, in);
        // The source container's tag means something else in another container (MPEG-TS stream type
        // 0x1b is no FLV tag), and a muxer refuses a tag it does not know. Keep it only where the
        // output container has no tag table, maps it to this codec, or has no tag for the codec.
        unsigned int own_tag;
        if (ofmt->codec_tag && av_codec_get_id(ofmt->codec_tag, out->codec_tag) != out->codec_id
                && av_codec_get_tag2(ofmt->codec_tag, out->codec_id, &own_tag)) {
            out->codec_tag = 0;
        }
        //out_coder_.addFlags(octx.outputFormat().isFlags(AVFMT_GLOBALHEADER) ? AV_CODEC_FLAG_GLOBAL_HEADER : 0);
    }
    virtual av::Codec& encodingCodec() override {
        return codec_;
    }
    virtual AVCodecParameters* codecParameters() override {
        return source_stream_.raw()->codecpar;
    }
    virtual av::Rational timeBase() override {
        return source_stream_.timeBase();
    }
    virtual std::string codecMediaTypeString() const override {
        return mediaTypeToString(source_stream_.mediaType());
    }
    virtual std::string codecName() const override {
        if (codec_.isNull()) {
            return "";
        }
        return codec_.name();
    }
    void ensureVideo() const {
        if (source_stream_.mediaType() != AVMEDIA_TYPE_VIDEO) {
            throw Error("video-related function called for non-video packet relay");
        }
    }
    virtual std::string fieldOrderString() const override {
        ensureVideo();
        if (vdec_.isValid()) return fieldOrderToString(vdec_.raw()->field_order);
        return "";
    }
    virtual av::Rational frameRate() override {
        ensureVideo();
        if (vdec_.isValid()) return vdec_.raw()->framerate;
        return source_stream_.frameRate();
    };
    virtual int width() override {
        ensureVideo();
        if (vdec_.isValid()) return vdec_.width();
        return source_stream_.raw()->codecpar->width;
    }
    virtual int height() override {
        ensureVideo();
        if (vdec_.isValid()) return vdec_.height();
        return source_stream_.raw()->codecpar->height;
    }
    virtual av::PixelFormat pixelFormat() override {
        ensureVideo();
        if (vdec_.isValid()) return vdec_.pixelFormat();
        return av::PixelFormat(static_cast<AVPixelFormat>(source_stream_.raw()->codecpar->format));
    }
    virtual void discardUntil(av::Timestamp pts) override {
        logstream << "packet_relay ignoring discardUntil";
    }
    PacketRelay(std::unique_ptr<Source<av::Packet>> &&source, std::unique_ptr<Sink<av::Packet>> &&sink, av::Stream source_stream): TransparentNode<av::Packet>(std::move(source), std::move(sink)), source_stream_(source_stream) {
        codec_ = av::findEncodingCodec(source_stream_.raw()->codecpar->codec_id);
        if (source_stream_.direction() == av::Direction::Decoding && source_stream_.mediaType() == AVMEDIA_TYPE_VIDEO) {
            vdec_ = av::VideoDecoderContext(source_stream);
        }
    }
    static std::shared_ptr<PacketRelay> create(NodeCreationInfo &nci) {
        EdgeManager &edges = nci.edges;
        const Parameters &params = nci.params;
        std::shared_ptr<Edge<av::Packet>> src_edge = edges.find<av::Packet>(params["src"]);
        std::shared_ptr<IStreamsInput> input = src_edge->findNodeUp<IStreamsInput>();
        std::shared_ptr<InputStreamMetadata> md = nullptr;
        if (input != nullptr) md = src_edge->findMetadataUp<InputStreamMetadata>();
        if (md == nullptr) {
            throw Error("Couldn't initialize packet relay: no input stream.");
        }
        
        return NodeSISO<av::Packet, av::Packet>::template createCommon<PacketRelay>(edges, params, md->source_stream);
    }
};

DECLNODE(packet_relay, PacketRelay);
