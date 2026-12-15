#pragma once
#include <functional>
#include <mutex>
#include <string_view>
#include "node_common.hpp"
extern "C" {
#include <libavutil/channel_layout.h>
#include <libavutil/time.h>
}

// Reading one libavformat input (FFmpeg's container/demuxer layer, hence "format"): open,
// stream probing, packet reads with timeouts, and the description of its streams. Shared by
// `input` (a plain forward reader, for live ingest) and `input_rec` (files, recordings and
// replays). Playback control (seeking, looping, timestamp changes) and what to do at the end
// of the stream stay in the nodes.
class FormatInput {
private:
    av::FormatContext ictx_;
    std::atomic_bool aborted_ {false};
    std::atomic_bool eof_requested_ {false};
    AVTS wait_start_ = 0;
    AVTS wait_max_ = AV_NOPTS_VALUE;
    std::function<void()> on_timeout_;
    Parameters streams_, programs_;
    // libndi_newtek reports on the demux thread, including during idle reads.
    // The control thread must never access the receiver or its format context.
    mutable std::mutex ndi_mutex_;
    struct {
        int64_t opened = 0, sampled = 0, frames = 0, dropped = 0, reconnects = 0;
        bool connected = false;
    } ndi_;

    static int ndiMessage(AVFormatContext *ctx, int type, void *data, size_t size) {
        if (type != MKBETAG('N','D','I','S') || size != 4 * sizeof(int64_t) || !data)
            return AVERROR(ENOSYS);
        auto &self = *static_cast<FormatInput *>(ctx->opaque);
        const auto *v = static_cast<const int64_t *>(data);
        std::lock_guard<std::mutex> lock(self.ndi_mutex_);
        auto &ndi = self.ndi_;
        ndi.sampled = av_gettime_relative();
        if (!ndi.opened) ndi.opened = ndi.sampled;
        ndi.connected = v[0] != 0;
        ndi.frames = v[1];
        ndi.dropped = v[2];
        ndi.reconnects = v[3];
        return 0;
    }

    void setTimeout(int64_t timeout) {
        if (timeout < 0) {
            wait_max_ = AV_NOPTS_VALUE;
            return;
        }
        wait_start_ = wallclock.pts();
        wait_max_ = timeout * wallclock.timeBase().den / wallclock.timeBase().num;
        logstream << "Set wait_max_ to " << wait_max_ << "s";
    }
    void probeLiveMpegtsVideo(const Parameters &params) {
        // findStreamInfo buffers packets for playback, but its byte/time budget can end
        // before a mid-GOP join sees video headers. Give the next probe a fresh demuxer
        // and a bounded packet buffer while continuing on the very same live transport.
        for (;;) {
            std::error_code err;
            ictx_.findStreamInfo(err);
            auto *ctx = ictx_.raw();
            auto *io = ctx->pb;
            const auto interrupt = ctx->interrupt_callback;
            if (interrupt.callback(interrupt.opaque)) {
                throw std::system_error(AVERROR_EXIT, av::ffmpeg_category());
            }
            // avformat_find_stream_info returns a bare -1 when its probe ended before every
            // stream had codec parameters: the case this loop waits out.
            if (err && err.value() != -1 && err.value() != AVERROR_INVALIDDATA) {
                throw std::system_error(err);
            }
            for (unsigned i = 0; i < ctx->nb_streams; ++i) {
                const auto *par = ctx->streams[i]->codecpar;
                if (par->codec_type == AVMEDIA_TYPE_VIDEO) {
                    if (!err && par->width > 0 && par->height > 0 && par->format != AV_PIX_FMT_NONE) {
                        return;
                    }
                    break;
                }
            }
            if (!io || io->seekable || std::string_view(ctx->iformat->name) != "mpegts") {
                throw Error("missing video headers outside a live MPEG-TS input");
            }
            if (io->error || io->eof_reached) {
                throw std::system_error(io->error ? io->error : AVERROR_EOF, av::ffmpeg_category());
            }
            logstream << "waiting for live MPEG-TS video headers";
            const auto format = ictx_.inputFormat();
            // avcpp's close() allocates a fresh format context. Borrow the socket
            // through the reset and return ownership to libavformat after openInput.
            ctx->flags |= AVFMT_FLAG_CUSTOM_IO;
            std::unique_ptr<AVIOContext, decltype(&avio_close)> transport(io, avio_close);
            ictx_.close();
            ictx_.raw()->interrupt_callback = interrupt;
            ictx_.raw()->pb = transport.get();
            // openInput consumes the options it uses, so each reopen parses them again.
            av::Dictionary options;
            if (params.count("options")) {
                options = parametersToDict(params["options"]);
            }
            ictx_.openInput(params["url"], options, format);
            ictx_.raw()->flags &= ~AVFMT_FLAG_CUSTOM_IO;
            transport.release();
        }
    }
    void describeStreams() {
        for (size_t i=0; i<ictx_.streamsCount(); i++) {
            Parameters obj;
            av::Stream stream = ictx_.stream(i);
            obj["index"] = i;
            obj["type"] = mediaTypeToString(stream.mediaType());
            AVCodecParameters &cpar = *stream.raw()->codecpar;
            obj["codec"] = avcodec_get_name(cpar.codec_id);
            if (stream.isVideo()) {
                obj["fps"] = std::to_string(stream.frameRate().getNumerator()) + '/' + std::to_string(stream.frameRate().getDenominator());
                obj["width"] = cpar.width;
                obj["height"] = cpar.height;
                obj["pixel_format"] = av::PixelFormat((AVPixelFormat)cpar.format).name();
                obj["field_order"] = fieldOrderToString(cpar.field_order);
                obj["sar"] = std::to_string(cpar.sample_aspect_ratio.num) + '/' + std::to_string(cpar.sample_aspect_ratio.den);
            } else if (stream.isAudio()) {
                obj["sample_rate"] = cpar.sample_rate;
                char chlayout[64] = {0};
#if API_NEW_CHANNEL_LAYOUT
                av_channel_layout_describe(&cpar.ch_layout, chlayout, 63);
                obj["channels_count"] = cpar.ch_layout.nb_channels;
#else
                av_get_channel_layout_string(chlayout, 63, cpar.channels, cpar.channel_layout);
                obj["channels_count"] = cpar.channels;
#endif
                obj["channel_layout"] = chlayout;
                obj["sample_format"] = av::SampleFormat((AVSampleFormat)cpar.format).name();

                Parameters metadata_obj;
                av::Dictionary dict = av::Dictionary(stream.raw()->metadata, false);
                for (auto &item : dict) {
                    metadata_obj[item.key()] = item.value();
                }
                if (!metadata_obj.empty()) {
                    obj["metadata"] = metadata_obj;
                }
            }
            streams_.push_back(obj);
        }
        for (size_t i=0; i<ictx_.raw()->nb_programs; i++) {
            AVProgram *program = ictx_.raw()->programs[i];
            Parameters obj;
            obj["index"] = i;
            Parameters streams;
            for (size_t j=0; j<program->nb_stream_indexes; j++) {
                streams.push_back(program->stream_index[j]);
            }
            obj["streams"] = streams;
            programs_.push_back(obj);
        }
    }

public:
    // `on_timeout` (required) runs on the thread of open() or read() each time that call exceeds
    // its timeout; nodes mark themselves finished.
    explicit FormatInput(std::function<void()> on_timeout): on_timeout_(std::move(on_timeout)) {
        ictx_.setInterruptCallback([this]() -> int {
            if (eof_requested_) {
                // Interrupt further reads, not the processing loop: demuxers
                // can still return their final PES/parser packets after this.
                return 1;
            }
            if ( (wait_max_!=AV_NOPTS_VALUE) && ((wallclock.pts() - wait_start_) > wait_max_) ) {
                logstream << "Timeout " << wait_max_ << " exceeded";
                on_timeout_();
                return 1;
            }
            return aborted_ ? 1 : 0;
        });
    }
    FormatInput(const FormatInput &) = delete; // the interrupt callback holds `this`
    FormatInput &operator=(const FormatInput &) = delete;
    // Closes while on_timeout_ still exists: closing can call the interrupt callback.
    ~FormatInput() {
        close();
    }

    // Opens params["url"] with the node's `format`, `options`, `initial_timeout` (for the open
    // and the probe) and `timeout` (for every read after it), then finds stream info, or with
    // `wait_for_video_headers` waits for a live MPEG-TS input's video headers. Called once.
    void open(const Parameters &params) {
        av::InputFormat ifmt;
        if (params.count("format") > 0) {
            ifmt.setFormat(params["format"]);
        }
        av::Dictionary opts;
        if (params.count("options") > 0) {
            opts = parametersToDict(params["options"]);
        }
        int timeout = 5;
        if (params.count("timeout") > 0) {
            timeout = (int)params["timeout"];
        }
        int initial_timeout = timeout;
        if (params.count("initial_timeout") > 0) {
            initial_timeout = (int)params["initial_timeout"];
        }
        setTimeout(initial_timeout);
        ictx_.openInput(params["url"], opts, ifmt);
        warnUnusedInputOptions(opts);
        auto *ctx = ictx_.raw();
        if (std::string_view(ctx->iformat->name) == "libndi_newtek") {
            // With older FFmpeg builds keep the legacy watchdog rather than
            // leaving an abandoned receiver in an unbounded read.
            for (auto &entry : opts)
                if (std::string_view(entry.key()) == "disconnect_timeout" && timeout < 0)
                    timeout = 2;
            ctx->opaque = this;
            ctx->control_message_cb = ndiMessage;
        }
        if (params.value("wait_for_video_headers", false)) {
            probeLiveMpegtsVideo(params);
        } else {
            ictx_.findStreamInfo();
        }
        logstream << "Opened URL " << params["url"] << " . Streams:";
        for (unsigned i=0; i<ictx_.streamsCount(); i++) {
            av::Stream stream = ictx_.stream(i);
            logstream << i << ": " << ( stream.isVideo() ? "video" : (stream.isAudio() ? "audio" : "???") ) << " tb " << stream.timeBase();
        }
        setTimeout(timeout);
        describeStreams();
    }

    // The next packet; a null packet at the end of the input. Each call gets the full read
    // timeout. After requestEof() it returns what the demuxer still buffers, then a null packet.
    av::Packet read() {
        wait_start_ = wallclock.pts();
        std::error_code error;
        av::Packet packet = ictx_.readPacket(error);
        // A live MXL writer may miss several grain periods without ending its flow, and a read
        // can catch a grain it has opened but not yet committed (the demuxer's "invalid data").
        while ((error == std::error_code(AVERROR(EAGAIN), av::ffmpeg_category()) ||
                error == std::error_code(AVERROR_INVALIDDATA, av::ffmpeg_category())) &&
               std::string_view(ictx_.inputFormat().name()) == "mxl") {
            const auto &interrupt = ictx_.raw()->interrupt_callback;
            if (interrupt.callback(interrupt.opaque)) {
                error = std::error_code(AVERROR_EXIT, av::ffmpeg_category());
                break;
            }
            std::this_thread::sleep_for(std::chrono::milliseconds(1));
            packet = ictx_.readPacket(error);
        }
        if (!error) {
            return packet;
        }
        if (!eof_requested_ || error != std::error_code(AVERROR_EXIT, av::ffmpeg_category())) {
            throw std::system_error(error);
        }
        if (packet.isNull()) {
            // av_read_frame has exhausted its PES and codec-parser buffers.
            return packet;
        }
        // avcpp reports pb->error even when av_read_frame successfully returns
        // a buffered packet, before setting its time base/completeness. During
        // explicit EOF drain, retain that packet and finish avcpp's bookkeeping.
        // This context does not enable avcpp's subtract-start-time option.
        if (ictx_.raw()->pb && ictx_.raw()->pb->error == AVERROR_EXIT &&
            packet.streamIndex() >= 0 && size_t(packet.streamIndex()) < ictx_.streamsCount()) {
            packet.setTimeBase(ictx_.stream(packet.streamIndex()).timeBase());
            packet.setComplete(true);
            return packet;
        }
        throw std::system_error(error);
    }

    // Interrupts further reads for good while read() still drains buffered packets.
    void requestEof() {
        eof_requested_ = true;
    }
    bool eofRequested() const {
        return eof_requested_;
    }
    // Fails the read in progress and every later one (node.stop).
    void abort() {
        aborted_ = true;
    }
    bool aborted() const {
        return aborted_;
    }
    void close() {
        try {
            ictx_.close();
        } catch (std::exception &e) {
            logstream << "WARNING: closing input failed: " << e.what();
        }
    }

    // The opened context, for stream lookup and seeking: read and close only through this class.
    av::FormatContext &ctx() {
        return ictx_;
    }
    Parameters ndiStatus() const {
        std::lock_guard<std::mutex> lock(ndi_mutex_);
        if (!ndi_.sampled || av_gettime_relative() - ndi_.sampled > 1000000)
            return nullptr; // unknown when the reader itself is blocked
        return {{"connected", ndi_.connected}, {"video_frames", ndi_.frames},
                {"dropped_frames", ndi_.dropped}, {"reconnects", ndi_.reconnects},
                {"opened_us", ndi_.opened}, {"sampled_us", ndi_.sampled}};
    }

    // The node's "streams" and "programs" objects.
    const Parameters &streams() const {
        return streams_;
    }
    const Parameters &programs() const {
        return programs_;
    }
    void discardAllStreams() {
        for (size_t i=0; i<ictx_.streamsCount(); i++) {
            ictx_.stream(i).raw()->discard = AVDISCARD_ALL;
        }
    }
    void enableStream(size_t index) {
        ictx_.stream(index).raw()->discard = AVDISCARD_DEFAULT;
    }
};

// False, with a log line, for a packet the nodes drop: incomplete, or without PTS and DTS.
inline bool usablePacket(const av::Packet &pkt) {
    if (!pkt.isComplete()) {
        logstream << "Got incomplete packet, dropping";
        return false;
    }
    if (pkt.dts().isNoPts() && pkt.pts().isNoPts()) {
        logstream << "Got packet without PTS & DTS, dropping";
        return false;
    }
    return true;
}
