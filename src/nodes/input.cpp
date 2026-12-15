#include "format_input.hpp"
#include "stream_routing.hpp"

// Live ingest: reads one libavformat input once, forward, as it arrives (network streams, MXL and
// NDI flows, FIFOs). Use `input_rec` instead for anything played back: files, recordings, replays, and
// anything seeked, looped, paused or speed-controlled. Opening, probing and reading are
// FormatInput's, shared with `input_rec`.

class StreamInput: public NodeSingleOutput<av::Packet>, public IStreamsInput, public ReportsFinishByFlag,
                   public IStoppable, public IInterruptible, public IReturnsObjects, public IInputsObjects {
protected:
    FormatInput input_;
    StreamRoutingSink *routes_ = nullptr; // the sink when `routing` replaces `dst`
    av::Timestamp shift_ = NOTS;
    bool eof_mode_drain_ = false;
    bool eof_sent_ = false;
    av::Timestamp stop_delay_ = NOTS;
    av::Timestamp node_stop_ts_ = NOTS;
    void sendEofOnce() {
        if (!eof_sent_) {
            this->sink_->put(createEofPacket());
            eof_sent_ = true;
        }
    }
public:
    StreamInput(std::unique_ptr<Sink<av::Packet>> &&sink): NodeSingleOutput<av::Packet>(std::move(sink)),
        input_([this]() { this->finished_ = true; }) {
        routes_ = dynamic_cast<StreamRoutingSink*>(sink_.get());
    }
    virtual void forEachOutput(std::function<void(Sink<av::Packet>*)> cb) override {
        forEachInputOutput(*sink_, cb);
    }
    av::FormatContext& ctx() {
        return input_.ctx();
    }
    virtual av::FormatContext& formatContext() {
        return input_.ctx();
    }
    virtual size_t streamsCount() {
        return input_.ctx().streamsCount();
    }
    virtual av::Stream stream(size_t id) {
        return input_.ctx().stream(id);
    }
    virtual void discardAllStreams() {
        input_.discardAllStreams();
    }
    virtual void enableStream(size_t index) {
        input_.enableStream(index);
    }
    virtual void process() {
        if (node_stop_ts_.isValid()) {
            if (wallclock.absolute_ts() >= node_stop_ts_) {
                logstream << "stop_delay elapsed, finishing input";
                this->finished_ = true;
            } else {
                wallclock.sleepms(10);
            }
            return;
        }
        av::Packet pkt = input_.read();
        if (pkt.isNull()) {
            logstream << "Got null packet";
            if (stop_delay_.isValid()) {
                sendEofOnce();
                node_stop_ts_ = addTS(wallclock.absolute_ts(), stop_delay_);
                logstream << "EOF reached, delaying input finish by " << stop_delay_;
                return;
            }
            if (eof_mode_drain_ || input_.eofRequested()) {
                sendEofOnce();
                this->finished_ = true;
                return;
            }
            this->finished_ = true;
            //closeInput(true);
            // do not close input right now, otherwise segfaults happen because decoder tries to use demuxer data which is freed
            // TODO: check whether creating stream-independent decoder will help
        } else {
            if (!usablePacket(pkt)) return;
            if (input_.aborted() || this->finished_) return;
        }
        //logstream << "PKT OUT";
        #if 0
        if (!shift_) {
            shift_ = addTS(negateTS(pkt.dts()), av::Timestamp(10, {1,1}));
            logstream << "First PTS " << pkt.pts() << " DTS " << pkt.dts();
            logstream << "Set input shift to " << shift_;
        }
        pkt.setDts(addTS(pkt.dts(), shift_));
        pkt.setPts(addTS(pkt.pts(), shift_));
        #endif
        this->sink_->put(pkt);
    }
    virtual void stop() {
        logstream << "Stopping input";
        input_.abort();
        this->finished_ = true;
    }
    virtual void interrupt() {
        stop();
    }
    virtual ~StreamInput() {
        // see comment in process() "Got null packet"
        input_.close();
    }
    static std::shared_ptr<StreamInput> create(NodeCreationInfo &nci) {
        EdgeManager &edges = nci.edges;
        const Parameters &params = nci.params;
        return std::make_shared<StreamInput>(makeInputSink(edges, params));
    }
    virtual void init(EdgeManager &edges, const Parameters &params) {
        if (!routes_) {
            NodeSingleOutput<av::Packet>::init(edges, params);
        }
        input_.open(params);
        if (routes_) {
            connectInputRoutes(edges, *this, this->shared_from_this(), *routes_, params);
        } else {
            std::shared_ptr<Edge<av::Packet>> edge = edges.find<av::Packet>(params["dst"]);
            edge->setProducer(this->shared_from_this());
        }
        // Default drain: on EOF/null packet, enqueue an EOF marker so downstream can flush (VOD / file).
        eof_mode_drain_ = true;
        if (params.count("eof_mode") > 0) {
            std::string eof_mode = params["eof_mode"];
            if (eof_mode == "drain") {
                eof_mode_drain_ = true;
            } else if (eof_mode == "none") {
                eof_mode_drain_ = false;
            } else {
                throw Error("Unknown eof_mode " + eof_mode + " (expected drain or none)");
            }
        }
        if (params.count("stop_delay") > 0) {
            stop_delay_ = av::Timestamp(params["stop_delay"].get<int64_t>(), {1, 1000});
        }
    }
    virtual Parameters getObject(const std::string name) {
        if (name=="streams") {
            return input_.streams();
        } else if (name=="ndi_status") {
            return input_.ndiStatus();
        } else if (name=="programs") {
            return input_.programs();
        } else {
            throw Error("Unknown object to get");
        }
    }
    virtual void setObject(const std::string name, const Parameters &p) {
        if (name == "request-eof") {
            if (!p.is_boolean() || !p.get<bool>()) {
                throw Error("request-eof expects true; EOF cannot be cancelled");
            }
            input_.requestEof();
        } else {
            throw Error("Unknown object to set");
        }
    }
};

DECLNODE(input, StreamInput);
