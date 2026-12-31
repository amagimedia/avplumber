#include "node_common.hpp"
#include "../MultiEventWait.hpp"
#include "../ClockOrigin.hpp"

// Interleaves packet streams for one output: what both nodes below do with the packets, and their
// parameters. How they wait for a packet is theirs.
class StreamMuxerBase: public NodeSingleOutput<av::Packet>, public IStoppable, public IMuxer, public NodeDoesNotBuffer {
protected:
    struct StreamInfo {
        int stream_index = -1;
        int out_stream_id = -1;
        av::Dictionary out_metadata;
        //av::Stream stream;
        std::shared_ptr<Edge<av::Packet>> edge;
        AVTS idle_since = AV_NOPTS_VALUE; // timebase: milliseconds
        bool idle = false; // flags that this input was idle in latest iteration of process()
        bool warned = false;
        bool known_to_be_broken = false;
        bool sparse = false; // packets are rare (SCTE-35, subtitles): never waited for
        av::Timestamp prev_dts = NOTS;
        av::Rational stream_tb {0, 0};
        AVTS shift = 0;
        size_t shifted_for = 0; // unit: packets count
    };
    std::vector<StreamInfo> streams_;
    Event stop_event_;
    AVTS sync_wait_max_ms_ = 2500;
    std::unique_ptr<MultiEventWait> event_wait_;
    /// Called when a pass has to wait for an input: until a packet comes, or `timeout_ms` at most.
    /// True when a packet came.
    virtual bool waitForPacket(int timeout_ms = -1) = 0;
    bool fix_timestamps_ = false;
    bool allow_no_encoder_ = false;
    av::Timestamp global_shift_ = {0, {1, 1}};
    // "show_time": stamp every stream on the shared show timeline (two hosts of one show write the
    // same timestamps for the same frame): shifted by the whole show frames between this host's
    // monotonic zero and the show epoch, the same amount for every stream. Needs host sync on and
    // the program's rate registered (avp::ShowSync).
    std::shared_ptr<avp::ShowSync> show_;
    av::Timestamp show_shift_ = NOTS;
    void stampShowTime(av::Packet &pkt) {
        if (show_shift_.isNoPts()) {
            const AVRational rate = show_->rate();
            if (rate.den == 0)
                throw Error("mux show_time: no program rate registered (AVP_CLOCK_ORIGIN=tai and mixer.init first)");
            show_shift_ = av::Timestamp(avp::showZeroTicks(rate) * rate.den, av::Rational(1, rate.num));
            logstream << "mux show_time: timestamps shifted by " << show_shift_ << " onto the show timeline";
        }
        if (pkt.dts().isValid()) pkt.setDts(addTSSameTB(pkt.dts(), rescaleTS(show_shift_, pkt.dts().timebase())));
        if (pkt.pts().isValid()) pkt.setPts(addTSSameTB(pkt.pts(), rescaleTS(show_shift_, pkt.pts().timebase())));
    }
    void calculateGlobalShift() {
        bool severe = false;
        for (StreamInfo &s: streams_) {
            if (s.shifted_for > 10) {
                severe = true;
                break;
            }
        }
        if (!severe) {
            return;
        }
        av::Timestamp max_shift = {0, {1, 1}};
        av::Rational max_tb = {0, 0};
        for (StreamInfo &s: streams_) {
            if (s.prev_dts.isNoPts()) {
                continue;
            }
            av::Rational tb = s.prev_dts.timebase();
            av::Timestamp shift = {s.shift, tb};
            logstream << "Stream " << s.stream_index << " was shifted by " << shift;
            if (shift > max_shift) {
                max_shift = shift;
            }
            if ( (max_tb.getNumerator()==0) || (max_tb < tb) ) {
                max_tb = tb;
            }
            s.shift = 0;
            s.shifted_for = 0;
        }
        av::Timestamp target_shift = addTS(max_shift, global_shift_);
        global_shift_ = rescaleTS(target_shift, max_tb); // use least precision timebase to prevent A-V desync
        if (rescaleTS(global_shift_, target_shift.timebase()) < target_shift) {
            // do not allow rounding down
            global_shift_ = {global_shift_.timestamp()+1, max_tb};
        }
        logstream << "Shifting everything by " << global_shift_;
    }
public:
    StreamMuxerBase(std::unique_ptr<Sink<av::Packet>> &&sink): NodeSingleOutput<av::Packet>(std::move(sink)) {
    }
    StreamInfo& addStream(int stream_index, std::shared_ptr<Edge<av::Packet>> edge) {
        streams_.emplace_back();
        streams_.back().stream_index = stream_index;
        streams_.back().edge = edge;
        return streams_.back();
    }
    void prepare() {
        std::vector<Event*> events(streams_.size()+1);
        for (size_t i=0; i<streams_.size(); i++) {
            std::shared_ptr<Edge<av::Packet>> edge = streams_[i].edge;
            events[i] = &(edge->producedEvent());
            edge->setConsumer(this->shared_from_this());
        }
        events[streams_.size()] = &stop_event_;
        event_wait_ = make_unique<MultiEventWait>(events);
    }
    virtual void stop() {
        stop_event_.signal();
    }
protected:
    void step() {
        // All inputs at EOF: merge into one EOF packet downstream and finish.
        if (!streams_.empty()) {
            bool all_eof = true;
            for (StreamInfo &s: streams_) {
                av::Packet *pkt = s.edge->peek();
                if (!pkt || !isEofMarker(*pkt)) {
                    all_eof = false;
                    break;
                }
            }
            if (all_eof) {
                for (StreamInfo &s: streams_) {
                    s.edge->pop();
                }
                sink_->put(createEofPacket());
                this->finished_ = true;
                return;
            }
        }
        // find earliest packet (least DTS) in streams:
        av::Timestamp least_ts = NOTS;
        StreamInfo* least_ts_si = nullptr;
        unsigned candidates = 0;
        bool dropped_nopts = false;
        for (StreamInfo &s: streams_) {
            s.idle = true;
            av::Packet *pkt = s.edge->peek();
            bool has_packet = pkt != nullptr;
            av::Timestamp pkt_ts = NOTS;
            if (has_packet) {
                if (isEofMarker(*pkt)) {
                    // EOF on this stream: wait until all streams have EOF (handled above), do not drop.
                    has_packet = false;
                    s.known_to_be_broken = true;
                } else {
                    pkt_ts = pkt->dts();
                    if (pkt_ts.isNoPts()) pkt_ts = pkt->pts();
                    if (pkt_ts.isNoPts()) {
                        // packet without PTS/DTS: drop as invalid and retry immediately
                        // (do NOT wait: a real EOF marker may already be behind this packet
                        // in the queue, and the event signal for it may have already been consumed)
                        logstream << "dropping NOPTS packet on stream " << s.stream_index;
                        s.edge->pop();
                        has_packet = false;
                        dropped_nopts = true;
                    }
                }
            }
            if (has_packet) {
                s.idle = false;
                s.known_to_be_broken = false;
                s.idle_since = AV_NOPTS_VALUE;
                s.warned = false;
                candidates++;
                if ( least_ts.isNoPts() || (pkt_ts < least_ts) ) {
                    least_ts = pkt_ts;
                    least_ts_si = &s;
                }
            } else {
                if (s.known_to_be_broken || s.sparse) candidates++;
            }
        }
        bool have_all = (candidates == streams_.size());
        bool should_emit = false;
        if (least_ts_si==nullptr) {
            if (dropped_nopts) {
                // Dropped at least one NOPTS packet: the next item may already be in the queue
                // (e.g. the real EOF marker). Return and retry immediately instead of sleeping,
                // because the eventfd signal for that item was already consumed.
                return;
            }
            // no packet available in queue, wait for it
            should_emit = false;
            waitForPacket();
        } else if (sync_wait_max_ms_>0 && !have_all) {
            AVTS ts = least_ts.timestamp(av::Rational(1, 1000));
            AVTS max_wait = -1;
            for (StreamInfo &s: streams_) {
                if (s.idle && !s.sparse) {
                    if (s.idle_since==AV_NOPTS_VALUE) {
                        s.idle_since = ts;
                        if (max_wait > sync_wait_max_ms_) {
                            logstream << "BUG: max_wait = " << max_wait;
                        }
                        max_wait = sync_wait_max_ms_;
                    } else {
                        AVTS diff = ts-s.idle_since;
                        if (diff < 0) {
                            logstream << "Warning: Time went backwards in muxer: [stream_index]ms: [" << s.stream_index << "]" << s.idle_since <<
                                " -> [" << least_ts_si->stream_index << "]" << ts;
                            diff = 0;
                        }
                        AVTS to_wait = sync_wait_max_ms_ - diff;
                        if (to_wait <= 0) {
                            // we waited too long -> pretend that this stream is not idle
                            candidates++;
                            if (!s.warned) {
                                logstream << "Warning: sync wait timeout exceeded: " << diff << "ms, stream " << s.stream_index;
                                s.warned = true;
                            }
                        } else {
                            // find maximum wait time and store it in max_wait
                            if (to_wait > max_wait) {
                                max_wait = to_wait;
                            }
                        }
                    }
                }
            }
            if (candidates == streams_.size()) {
                should_emit = true;
            } else {
                if ( (max_wait<=0) || (max_wait > sync_wait_max_ms_) ) {
                    logstream << "BUG: max_wait = " << max_wait << "ms";
                    if (max_wait > sync_wait_max_ms_) {
                        max_wait = sync_wait_max_ms_;
                    }
                }
                // wait for next packet
                // if timeout occured (no more packets arrived), emit without re-checking
                bool got_packet = waitForPacket(max_wait);
                should_emit = !got_packet;
                if (!got_packet) {
                    for (StreamInfo &s: streams_) {
                        if (s.idle) {
                            s.known_to_be_broken = true;
                        }
                    }
                }
            }
        } else { // have_all==true
            should_emit = true;
        }
        if (should_emit) {
            // set stream index & emit packet
            StreamInfo &s = *least_ts_si;
            av::Packet *pkt = s.edge->peek();
            if (pkt!=nullptr) {
                if (s.stream_index >= 0 && pkt->dts().isValid()) {
                    if (fix_timestamps_) {
                        // we do it here. otherwise, in output node, avcpp will do it (FormatContext::writePacket) and sabotage our forcing of increasing DTSes
                        pkt->setTimeBase(s.stream_tb);
                        
                        if (!s.prev_dts.isNoPts()) {
                            /*if (pkt->dts().timebase() != s.prev_dts.timebase()) {
                                logstream << "Timebase changed in muxer in stream " << s.stream_index << ": " << s.prev_dts << " -> " << pkt->dts();
                                throw Error("Timebase changed in muxer! Nothing to do here.");
                            }*/
                            if (global_shift_.timestamp() != 0) {
                                pkt->setDts(addTSSameTB(pkt->dts(), rescaleTS(global_shift_, pkt->dts().timebase())));
                                if (pkt->pts().isValid()) {
                                    pkt->setPts(addTSSameTB(pkt->pts(), rescaleTS(global_shift_, pkt->pts().timebase())));
                                }
                            }
                            if (pkt->dts().timestamp() <= s.prev_dts.timestamp()) {
                                logstream << "Non-increasing DTSes in stream " << s.stream_index << ": " << s.prev_dts << " -> " << pkt->dts() << ", fixing.";
                                AVTS newts = s.prev_dts.timestamp()+1;
                                s.shift = newts - pkt->dts().timestamp();
                                s.shifted_for++;
                                pkt->setDts({ newts, s.prev_dts.timebase() });
                            } else {
                                s.shift = 0;
                                s.shifted_for = 0;
                            }
                        }
                        if (pkt->pts().isValid() && (pkt->pts() < pkt->dts())) {
                            logstream << "PTS < DTS, " << pkt->pts() << " < " << pkt->dts() << ", fixing.";
                            pkt->setPts(pkt->dts());
                        }
                        s.prev_dts = pkt->dts();
                        calculateGlobalShift();
                    }
                    if (show_) stampShowTime(*pkt);
                    pkt->setStreamIndex(s.stream_index);
                    //logstream << "mux out: stream " << s.stream_index << ", PTS = " << pkt->pts() << std::endl;
                    sink_->put(*pkt);
                } else {
                    logstream << "Dropping packet which would go to stream index " << s.stream_index << " dts " << pkt->dts();
                }
                s.edge->pop();
            }
        }
    }
public:
    virtual void initFromFormatContext(av::FormatContext &octx) {
        for (StreamInfo &s: streams_) {
            std::shared_ptr<IEncoder> enc = s.edge->findNodeUp<IEncoder>();
            if (enc==nullptr && !allow_no_encoder_) {
                throw Error("Muxer init failed: No encoder above in chain!");
            }
            av::Codec codec;
            if (enc!=nullptr) {
                codec = enc->encodingCodec();
            }
            av::Stream deststream = octx.addStream(codec);
            if (s.out_stream_id!=-1) {
                deststream.raw()->id = s.out_stream_id;
            }
            if (!s.out_metadata.isNull()) {
                av_dict_copy(&deststream.raw()->metadata, s.out_metadata.raw(), 0);
            }
            s.stream_index = deststream.index();
            if (enc!=nullptr) {
                enc->setOutput(deststream, octx);
            }
        }
    }
    virtual void initFromFormatContextPostOpenPreWriteHeader(av::FormatContext &octx) {
        for (StreamInfo &s: streams_) {
            std::shared_ptr<IEncoder> enc = s.edge->findNodeUp<IEncoder>();
            if (enc==nullptr) {
                if (allow_no_encoder_) return;
                throw Error("Muxer post-open-pre-writeheader init failed: No encoder above in chain!");
            }
            av::Stream deststream = octx.stream(s.stream_index);
            enc->openEncoder(deststream);
        }
    }
    virtual void initFromFormatContextPostOpen(av::FormatContext &octx) {
        for (StreamInfo &s: streams_) {
            std::shared_ptr<IEncoder> enc = s.edge->findNodeUp<IEncoder>();
            if (enc==nullptr) {
                if (allow_no_encoder_) return;
                throw Error("Muxer post-open init failed: No encoder above in chain!");
            }
            av::Stream deststream = octx.stream(s.stream_index);
            s.stream_tb = deststream.timeBase();
            enc->setOutputPostOpen(deststream, octx);
        }
    }
protected:
    template <typename Child> static std::shared_ptr<Child> build(NodeCreationInfo &nci) {
        EdgeManager &edges = nci.edges;
        const Parameters &params = nci.params;
        std::shared_ptr<Edge<av::Packet>> out_edge = edges.find<av::Packet>(params["dst"]);
        auto r = std::make_shared<Child>(make_unique<EdgeSink<av::Packet>>(out_edge));
        if (params.count("fix_timestamps")) {
            r->fix_timestamps_ = params["fix_timestamps"];
        }
        if (params.count("ts_sort_wait")) {
            r->sync_wait_max_ms_ = params["ts_sort_wait"].get<float>() * 1000.0;
        }
        if (params.count("allow_no_encoder")) {
            r->allow_no_encoder_ = params["allow_no_encoder"];
        }
        if (params.value("show_time", false)) {
            if (!avp::clockOriginEnabled()) throw Error("mux show_time needs AVP_CLOCK_ORIGIN=tai in the environment");
            r->show_ = InstanceSharedObjects<avp::ShowSync>::get(nci.instance, "show_sync");
        }
        for (std::string sname: params["src"]) {
            std::shared_ptr<Edge<av::Packet>> edge = edges.find<av::Packet>(sname);
            r->addStream(-1, edge);
        }
        if (params.count("stream_ids")) {
            int index = 0;
            for (int id: params["stream_ids"]) {
                if (index >= r->streams_.size()) {
                    throw Error("too many stream_ids");
                }
                r->streams_[index].out_stream_id = id;
                index++;
            }
        }
        if (params.count("metadata")) {
            int index = 0;
            for (Parameters in_dict: params["metadata"]) {
                if (index >= r->streams_.size()) {
                    throw Error("too many metadata dictionaries in list");
                }
                r->streams_[index].out_metadata = parametersToDict(in_dict);
                index++;
            }
        }
        if (params.count("sparse")) {
            for (size_t index: params["sparse"]) {
                if (index >= r->streams_.size()) throw Error("mux: sparse names a stream that is not in src");
                r->streams_[index].sparse = true;
            }
        }
        r->prepare();
        out_edge->setProducer(r);
        return r;
    }
};

// On a thread of its own, sleeping until an input has a packet.
class StreamMuxer: public StreamMuxerBase {
protected:
    bool waitForPacket(int timeout_ms) override {
        return event_wait_->wait(timeout_ms);
    }
public:
    using StreamMuxerBase::StreamMuxerBase;
    virtual void process() override {
        step();
    }
    static std::shared_ptr<StreamMuxer> create(NodeCreationInfo &nci) {
        return build<StreamMuxer>(nci);
    }
};

// On an event loop (`event_loop`), run when an input signals a packet: no thread per muxer. A loop
// cannot sleep for another stream's packet, so `ts_sort_wait` must be 0, and it takes a packet only
// when the output queue has room for it.
class StreamMuxerNonBlocking: public StreamMuxerBase, public NonBlockingNode<StreamMuxerNonBlocking> {
    // Packets passed on in one go before other work on the loop gets its turn.
    static constexpr int kPacketsPerTurn = 8;
    bool idle_ = false;   // the last step found no packet
protected:
    bool waitForPacket(int) override {
        idle_ = true;
        return false;
    }
public:
    using StreamMuxerBase::StreamMuxerBase;
    virtual void processNonBlocking(EventLoop&, bool ticks) override {
        Edge<av::Packet> &out = *this->edgeSink()->edge();
        for (int passed = 0; passed < kPacketsPerTurn; ++passed) {
            if (out.occupied() >= int(out.capacity())) {
                if (!ticks) this->processWhenSignalled(out.consumedEvent());
                return;
            }
            idle_ = false;
            step();
            if (this->finished_) return;
            if (idle_) {
                if (!ticks) for (StreamInfo &s: streams_) this->processWhenSignalled(s.edge->producedEvent());
                return;
            }
        }
        if (!ticks) this->yieldAndProcess();
    }
    static std::shared_ptr<StreamMuxerNonBlocking> create(NodeCreationInfo &nci) {
        auto r = build<StreamMuxerNonBlocking>(nci);
        if (r->sync_wait_max_ms_ > 0) throw Error("mux_nb: ts_sort_wait must be 0, an event loop cannot wait for another stream's packet");
        return r;
    }
};

DECLNODE(mux, StreamMuxer);
DECLNODE(mux_nb, StreamMuxerNonBlocking);
