#include <chrono>
#include "node_common.hpp"
#include <atomic>
#include <fstream>
#include "../ClockOrigin.hpp"
#include "../TsPacer.hpp"
#include <mutex>
#include <thread>
#include <pthread.h>
#include <sched.h>

#pragma pack(push)
#pragma pack(1)
struct SeekTableEntry {
    int64_t timestamp_ms;
    uint64_t bytes;
};
#pragma pack(pop)

#define SEEK_TABLE_FILES_COUNT 4
#define MAX_SEEK_TABLE_ENTRIES 60

// Writes muxed packets to a URL: what both nodes below do with a packet, and their parameters and
// objects. How they come by the packet is theirs.
class StreamOutputBase: public NodeSingleInput<av::Packet>, public IFlushable, public ReportsFinishByFlag,
                        public IInputsObjects {
public:
    std::shared_ptr<avp::SyncTrace> sync_trace_;   // "sync_trace": label, read with sync.trace
protected:
    av::FormatContext octx_;
    // `hold`: packets are taken and not written, so the chain before the output runs (an encoder
    // opens on its first frame) while nothing leaves. Released, writing starts at a key packet.
    std::atomic<bool> held_{false};
    bool wait_for_key_ = false;
    // `live_start`: a live output must not begin with what queued up while the inputs were probed
    // and the URL connected: sent, that backlog is delay the receiver keeps for the whole session.
    // Packets are dropped while they come faster than their timestamps advance, then until a key
    // packet of stream `live_start_key_stream` (the video), and writing starts there.
    struct LiveStart {
        enum class State { Off, CatchingUp, WaitingForKey, Passing } state = State::Off;
        int key_stream = -1;
        std::chrono::steady_clock::time_point first_wall{}, last_gain{};
        double first_ts = 0, least_lag = 0;
        uint64_t dropped = 0;
        bool timed = false;   // first_wall and first_ts are set
        // A packet this much earlier than any before it, against its timestamp, is backlog.
        static constexpr double kGain = 0.005;
        // No such packet for this long: the source is giving packets as it makes them.
        static constexpr double kSettled = 0.15;
        static constexpr double kGiveUp = 15;
    } live_start_;
    /// True when `pkt` is to be written.
    bool passesLiveStart(const av::Packet &pkt) {
        using State = LiveStart::State;
        LiveStart &ls = live_start_;
        if (ls.state == State::Off || ls.state == State::Passing) return true;
        const auto now = std::chrono::steady_clock::now();
        if (ls.state == State::CatchingUp) {
            const av::Timestamp stamp = pkt.dts().isValid() ? pkt.dts() : pkt.pts();
            if (stamp.isValid()) {
                const double ts = stamp.seconds();
                if (!ls.timed) {
                    ls.first_wall = ls.last_gain = now;
                    ls.first_ts = ts;
                    ls.timed = true;
                }
                const double waited = std::chrono::duration<double>(now - ls.first_wall).count();
                const double lag = waited - (ts - ls.first_ts);
                if (lag < ls.least_lag - LiveStart::kGain) {
                    ls.least_lag = lag;
                    ls.last_gain = now;
                }
                const double settled = std::chrono::duration<double>(now - ls.last_gain).count();
                if (settled >= LiveStart::kSettled || waited >= LiveStart::kGiveUp) {
                    logstream << "output live_start: dropped " << ls.dropped << " queued packet(s), "
                              << -ls.least_lag << " s of stream, in " << waited << " s"
                              << (settled >= LiveStart::kSettled ? "" : " (gave up waiting for the backlog to end)");
                    ls.state = ls.key_stream >= 0 ? State::WaitingForKey : State::Passing;
                }
            }
        }
        if (ls.state == State::WaitingForKey && pkt.streamIndex() == ls.key_stream && pkt.isKeyPacket()) {
            ls.state = State::Passing;
        }
        if (ls.state == State::Passing) return true;
        ++ls.dropped;
        return false;
    }
    bool write_seek_table_ = false;
    std::ofstream seek_table_text_[SEEK_TABLE_FILES_COUNT];
    std::ofstream seek_table_bin_[SEEK_TABLE_FILES_COUNT];
    std::vector<SeekTableEntry> seek_table_entries_;
    std::stringstream seek_table_text_stream_;
    std::string seek_table_url_;
    std::string seek_table_text_url_;
    int current_seek_table_index_ = 0;
    bool should_close_ = false;
    int errors_ = 0;
    std::chrono::steady_clock::time_point first_error_{};
    bool udp_ = false;   // the url's protocol is udp: its paced send queue can fill
    uint64_t queue_full_drops_ = 0;   // since the last line about them
    std::chrono::steady_clock::time_point queue_full_logged_{};
    void commitPendingSeekEntries() {
        if (seek_table_entries_.empty()) {
            return;
        }
        if (seek_table_text_[current_seek_table_index_].is_open()) {
            seek_table_text_[current_seek_table_index_] << seek_table_text_stream_.rdbuf();
        }
        if (seek_table_bin_[current_seek_table_index_].is_open()) {
            seek_table_bin_[current_seek_table_index_].write(
                reinterpret_cast<char*>(seek_table_entries_.data()),
                seek_table_entries_.size() * sizeof(SeekTableEntry));
        }
        seek_table_entries_.clear();
        seek_table_text_stream_.str("");
        seek_table_text_stream_.clear();
    }
    void publishCurrentSeekTables() {
        if (seek_table_text_[current_seek_table_index_].is_open()) {
            seek_table_text_[current_seek_table_index_].flush();
        }
        if (seek_table_bin_[current_seek_table_index_].is_open()) {
            seek_table_bin_[current_seek_table_index_].flush();
        }
        auto publish = [this](const std::string& url) {
            if (url.empty()) {
                return;
            }
            unlink(url.c_str());
            symlink((url + "." + std::to_string(current_seek_table_index_)).c_str(), url.c_str());
        };
        publish(seek_table_url_);
        publish(seek_table_text_url_);
    }
public:
    using NodeSingleInput<av::Packet>::NodeSingleInput;
    av::FormatContext& ctx() {
        return octx_;
    }
protected:
    void write(av::Packet pkt) {
        if (pkt && isEofMarker(pkt)) {
            flush();
            return;
        }
        if (pkt && held_.load(std::memory_order_acquire)) {
            wait_for_key_ = true;
            return;
        }
        if (pkt && wait_for_key_) {
            if (!pkt.isKeyPacket()) return;
            wait_for_key_ = false;
        }
        if (pkt && !passesLiveStart(pkt)) return;
        if (pkt) {
            try {
                if (write_seek_table_ && octx_.raw() && octx_.raw()->pb && (pkt.streamIndex() == 0)) {
                    int64_t cur_pos = avio_tell(octx_.raw()->pb);
                    int64_t ts_ms = pkt.dts().timestamp({1, 1000});

                    seek_table_entries_.push_back({ ts_ms, uint64_t(cur_pos) });
                    seek_table_text_stream_ << ts_ms << " " << cur_pos << "\n";

                    for (int i = 0; i < SEEK_TABLE_FILES_COUNT; i++) {
                        if (i == current_seek_table_index_) {
                            continue;
                        }

                        if (seek_table_text_[i].is_open()) {
                            seek_table_text_[i] << ts_ms << " " << cur_pos << "\n";
                        }
                        if (seek_table_bin_[i].is_open()) {
                            SeekTableEntry entry { ts_ms, uint64_t(cur_pos) };
                            seek_table_bin_[i].write(reinterpret_cast<char*>(&entry), sizeof(entry));
                        }
                    }

                    if (seek_table_entries_.size() >= MAX_SEEK_TABLE_ENTRIES) {
                        // rotate seek table files
                        commitPendingSeekEntries();
                        current_seek_table_index_ = (current_seek_table_index_ + 1) % SEEK_TABLE_FILES_COUNT;
                        publishCurrentSeekTables();
                    }
                }
                // The timestamp is read first: writing hands the packet's data to the muxer.
                const int64_t trace_key = sync_trace_ && pkt.pts().isValid()
                    ? pkt.pts().timestamp({1, 1000000000}) : INT64_MIN;
                writeToMuxer(pkt);
                if (trace_key != INT64_MIN) sync_trace_->add(trace_key, avp::monotonicNowNs());
                errors_ = 0;
            } catch (std::exception &e) {
                // FFmpeg's paced UDP sender (bitrate=, fifo_size=) reports its full send queue as
                // ENOMEM. An encoder catching up after a stall overfills it for a moment; that
                // packet is lost like any on the network (receivers ask for a keyframe), and the
                // output goes on. 2026-10-15: these drops reached the panic policy and restarted
                // the whole show four times. Any other protocol's ENOMEM is an error like the rest.
                const auto *code = dynamic_cast<const std::system_error *>(&e);
                if (udp_ && code && code->code().value() == AVERROR(ENOMEM)) {
                    ++queue_full_drops_;
                    const auto now = std::chrono::steady_clock::now();
                    if (now - queue_full_logged_ >= std::chrono::seconds(1)) {
                        logstream << "output: send queue full, " << queue_full_drops_ << " packet(s) dropped";
                        queue_full_drops_ = 0;
                        queue_full_logged_ = now;
                    }
                    return;
                }
                logstream << "writePacket failed: " << e.what();
                // A burst of packets after a stall can fail for a few hundred milliseconds at once
                // (2026-10-15: 21 consecutive UDP writes failed within 100 ms on both program outputs
                // and the panic policy stopped the whole show). Give up only when the failures have
                // persisted for a while, not after a packet count that one burst exceeds.
                const auto now = std::chrono::steady_clock::now();
                if (errors_ == 0) first_error_ = now;
                errors_++;
                if (errors_ > 20 && now - first_error_ > std::chrono::seconds(3)) {
                    throw;
                }
            }
        }
    }
public:
    void setObject(const std::string key, const Parameters &value) override {
        if (key != "hold") throw Error("output: unknown object key: " + key);
        held_.store(value.get<bool>(), std::memory_order_release);
    }
    virtual void flush() {
        if (should_close_) {
            return;
        }
        should_close_ = true;
        if (write_seek_table_) {
            commitPendingSeekEntries();
            publishCurrentSeekTables();
        }
        octx_.writeTrailer();
        octx_.close();
        closeSink();
        this->finished_ = true;
    }
protected:
    // What a child may do differently: read parameters of its own, open the URL, hand a packet to
    // the muxer, and release what it opened.
    virtual void configure(const Parameters&) {}
    virtual void openSink(const std::string &url, av::Dictionary &opts) {
        octx_.openOutput(url, opts);
    }
    virtual void writeToMuxer(av::Packet &pkt) {
        octx_.writePacket(pkt);
    }
    virtual void closeSink() {}
    template <typename Child> static std::shared_ptr<Child> build(NodeCreationInfo &nci) {
        EdgeManager &edges = nci.edges;
        const Parameters &params = nci.params;
        std::shared_ptr<Edge<av::Packet>> edge = edges.find<av::Packet>(params["src"]);
        auto r = std::make_shared<Child>(make_unique<EdgeSource<av::Packet>>(edge));
        av::FormatContext &octx = r->ctx();
        if (params.count("sync_trace") > 0 && avp::SyncTrace::enabled()) {
            r->sync_trace_ = avp::namedSyncTrace(params["sync_trace"].get<std::string>());
        }
        std::string format;
        if (params.count("format") > 0) {
            format = params["format"];
        }
        av::Dictionary opts;
        if (params.count("options") > 0) {
            opts = parametersToDict(params["options"]);
        }
        
        std::string url = params["url"];
        
        logstream << "output url: " << url;
        const char *protocol = avio_find_protocol_name(url.c_str());
        r->udp_ = protocol && std::string(protocol) == "udp";
        
        av::OutputFormat ofmt(format, url);
        octx.setFormat(ofmt);
        
        std::shared_ptr<IMuxer> muxer = edge->findNodeUp<IMuxer>();
        if (muxer==nullptr) {
            throw Error("Muxer is mandatory before output!");
        }
        
        muxer->initFromFormatContext(octx);
        if (params.count("metadata") > 0) {
            // The container's own metadata (MPEG-TS: service_name, service_provider). A stream's
            // metadata is the muxer node's `metadata`.
            av::Dictionary metadata = parametersToDict(params["metadata"]);
            av_dict_copy(&octx.raw()->metadata, metadata.raw(), 0);
        }
        if (params.value("live_start", false)) {
            r->live_start_.state = LiveStart::State::CatchingUp;
            r->live_start_.key_stream = params.value("live_start_key_stream", -1);
        }
        // Through the base: a child's overrides are protected, and this is the base's own code.
        StreamOutputBase &base = *r;
        base.configure(params);

        octx.raw()->url = av_strdup(url.c_str()); // workaround for avcpp not using avformat_alloc_output_context2
        base.openSink(url, opts);
        
        muxer->initFromFormatContextPostOpenPreWriteHeader(octx);

        octx.writeHeader(opts);
        edge->setConsumer(r);
        
        muxer->initFromFormatContextPostOpen(octx);

        if (params.count("hold")) r->held_.store(params["hold"].get<bool>());
        if (params.count("seek_table")) {
            r->seek_table_url_ = params["seek_table"];
            for (int i = 0; i < SEEK_TABLE_FILES_COUNT; i++) {
                r->seek_table_bin_[i].open(r->seek_table_url_ + "." + std::to_string(i), std::ios::binary);
            }
            r->write_seek_table_ = true;
        }
        if (params.count("seek_table_text")) {
            r->seek_table_text_url_ = params["seek_table_text"];
            for (int i = 0; i < SEEK_TABLE_FILES_COUNT; i++) {
                r->seek_table_text_[i].open(r->seek_table_text_url_ + "." + std::to_string(i));
            }
            r->write_seek_table_ = true;
        }
        
        return r;
    }
};

// On a thread of its own, sleeping until the muxer gives a packet.
class StreamOutput: public StreamOutputBase {
public:
    using StreamOutputBase::StreamOutputBase;
    virtual void process() override {
        write(this->source_->get());
    }
    static std::shared_ptr<StreamOutput> create(NodeCreationInfo &nci) {
        return build<StreamOutput>(nci);
    }
};

// On an event loop (`event_loop`), run when the muxer signals a packet: no thread per output. The
// write must not block the loop: a URL whose protocol queues or drops (UDP), not one that waits for
// a peer. The loop only logs an exception, so `on_error` and `auto_restart` do not apply.
class StreamOutputNonBlocking: public StreamOutputBase, public NonBlockingNode<StreamOutputNonBlocking> {
    // Packets written in one go before other work on the loop gets its turn.
    static constexpr int kPacketsPerTurn = 8;
public:
    using StreamOutputBase::StreamOutputBase;
    virtual void processNonBlocking(EventLoop&, bool ticks) override {
        for (int written = 0; written < kPacketsPerTurn; ++written) {
            av::Packet *pkt = this->source_->peek(0);
            if (!pkt) {
                if (!ticks) this->processWhenSignalled(this->edgeSource()->edge()->producedEvent());
                return;
            }
            write(*pkt);
            this->source_->pop();
            if (this->finished_) return;
        }
        if (!ticks) this->yieldAndProcess();
    }
    static std::shared_ptr<StreamOutputNonBlocking> create(NodeCreationInfo &nci) {
        return build<StreamOutputNonBlocking>(nci);
    }
};

// An MPEG-TS output that sends on the stream's own clock: the muxer's CBR stream (`muxrate` in
// `options` is mandatory) goes into a queue, and a sender thread takes one 1316-byte datagram from it
// every 1316*8/muxrate seconds and writes it to the URL. See TsPacer.hpp for what the queue does when
// the muxer is late or early. The muxer never waits for the URL, and the URL's protocol can be
// interrupted, so a peer that stopped reading does not hold the node.
class PacedTsOutput: public StreamOutput, public IReturnsObjects, private av::CustomIO {
    // Datagrams sent back to back after a late wake-up, and the lag beyond which the sender gives
    // up catching up (a suspended or starved host): replaying it would be a burst.
    static constexpr int kMaxCatchUp = 8;
    static constexpr std::chrono::milliseconds kMaxLag{250};

    struct Timing {
        double late_ms = 0, gap_ms = 0, send_ms = 0;   // worst in the window
        uint64_t catch_up = 0;
    };

    double standing_delay_ = 0.04;
    std::unique_ptr<avp::TsPacer> pacer_;
    AVIOContext *wire_ = nullptr;
    std::thread sender_;
    std::atomic<bool> stopping_{false};
    std::atomic<int> wire_error_{0};
    std::atomic<bool> realtime_{false};
    std::mutex timing_mutex_;
    Timing window_, last_window_;
    uint64_t stalls_ = 0;

    static std::string errorText(int code) {
        char text[AV_ERROR_MAX_STRING_SIZE] = "";
        av_strerror(code, text, sizeof(text));
        return text;
    }
    static int interrupted(void *self) {
        return static_cast<PacedTsOutput*>(self)->stopping_.load(std::memory_order_acquire);
    }
    int write(const uint8_t *data, size_t size) override {
        pacer_->push(data, size);
        return int(size);
    }
    const char* name() const override { return "output_ts_paced"; }

    // The sender has to wake within a fraction of a millisecond, every millisecond. As an ordinary
    // thread it waits its turn behind everything else on the host and wakes late (milliseconds, at
    // times tens of them), and each late wake-up leaves as a burst. Real-time scheduling needs
    // CAP_SYS_NICE (docker: --cap-add SYS_NICE --ulimit rtprio=10); without it the node still works.
    bool requestRealtime() {
        sched_param param{};
        param.sched_priority = 10;
        const int error = pthread_setschedparam(pthread_self(), SCHED_FIFO, &param);
        if (error != 0) {
            logstream << "output_ts_paced: no real-time scheduling for the sender (" << std::strerror(error)
                      << "); expect late wake-ups under load";
        }
        return error == 0;
    }
    void send() {
        using clock = std::chrono::steady_clock;
        realtime_.store(requestRealtime(), std::memory_order_release);
        const double interval_ns = avp::TsPacer::kDatagram * 8 * 1e9 / double(pacer_->muxrate());
        auto origin = clock::now();
        uint64_t sent = 0;   // datagrams since `origin`
        auto dueAt = [&](uint64_t n) { return origin + std::chrono::nanoseconds(int64_t(double(n) * interval_ns)); };
        auto next_tick = origin + std::chrono::seconds(1);
        clock::time_point last_send{};
        uint8_t datagram[avp::TsPacer::kDatagram];
        while (!stopping_.load(std::memory_order_acquire)) {
            std::this_thread::sleep_until(dueAt(sent));
            // A sleep always ends a little late. Every datagram due by now is sent, so the lateness is
            // made up instead of lowering the rate: a sender slower than the muxer fills the queue.
            const auto woke = clock::now();
            const int due = std::min<int64_t>(kMaxCatchUp,
                int64_t(std::chrono::duration<double, std::nano>(woke - dueAt(sent)).count() / interval_ns) + 1);
            Timing batch;
            batch.catch_up = due - 1;
            for (int n = 0; n < due; ++n) {
                pacer_->pop(datagram);
                const auto started = clock::now();
                batch.late_ms = std::max(batch.late_ms, std::chrono::duration<double, std::milli>(started - dueAt(sent + n)).count());
                if (last_send != clock::time_point{}) {
                    batch.gap_ms = std::max(batch.gap_ms, std::chrono::duration<double, std::milli>(started - last_send).count());
                }
                last_send = started;
                avio_write(wire_, datagram, sizeof(datagram));
                avio_flush(wire_);
                if (wire_->error < 0) {
                    wire_error_.store(wire_->error, std::memory_order_release);
                    return;
                }
                batch.send_ms = std::max(batch.send_ms, std::chrono::duration<double, std::milli>(clock::now() - started).count());
            }
            sent += due;
            const auto now = clock::now();
            std::lock_guard<std::mutex> lock(timing_mutex_);
            window_.late_ms = std::max(window_.late_ms, batch.late_ms);
            window_.gap_ms = std::max(window_.gap_ms, batch.gap_ms);
            window_.send_ms = std::max(window_.send_ms, batch.send_ms);
            window_.catch_up += batch.catch_up;
            if (now - dueAt(sent) > kMaxLag) {
                ++stalls_;
                origin = now;
                sent = 0;
            }
            if (now >= next_tick) {
                pacer_->tick();
                last_window_ = window_;
                window_ = Timing();
                next_tick += std::chrono::seconds(1);
                if (next_tick < now) next_tick = now + std::chrono::seconds(1);
            }
        }
    }
protected:
    void configure(const Parameters &params) override {
        standing_delay_ = params.value("standing_delay", standing_delay_);
        if (standing_delay_ <= 0 || standing_delay_ > 1) throw Error("output_ts_paced: standing_delay must be within (0, 1] seconds");
    }
    void openSink(const std::string &url, av::Dictionary &opts) override {
        if (std::string(octx_.outputFormat().name()) != "mpegts") throw Error("output_ts_paced: format must be mpegts");
        const AVDictionaryEntry *rate = av_dict_get(opts.raw(), "muxrate", nullptr, 0);
        const int64_t muxrate = rate ? std::strtoll(rate->value, nullptr, 10) : 0;
        if (muxrate <= 0) throw Error("output_ts_paced: options.muxrate is mandatory, the stream is paced at that rate");
        pacer_ = make_unique<avp::TsPacer>(muxrate, standing_delay_);
        // The protocol takes the options it knows; the muxer gets the rest, as with a plain output.
        AVDictionary *left = opts.release();
        const AVIOInterruptCB interrupt{&PacedTsOutput::interrupted, this};
        const int opened = avio_open2(&wire_, url.c_str(), AVIO_FLAG_WRITE, &interrupt, &left);
        opts.assign(left);
        if (opened < 0) throw Error("output_ts_paced: cannot open the URL: " + errorText(opened));
        octx_.openOutput(static_cast<av::CustomIO*>(this), av::throws(), avp::TsPacer::kDatagram);
    }
    void writeToMuxer(av::Packet &pkt) override {
        const int error = wire_error_.load(std::memory_order_acquire);
        if (error < 0) throw Error("output_ts_paced: sending failed: " + errorText(error));
        // Not interleaved by libavformat: the muxer node has ordered the packets already, and
        // av_interleaved_write_frame would hold them until every stream has one queued.
        octx_.writePacketDirect(pkt);
        if (!sender_.joinable()) sender_ = std::thread([this] { send(); });
    }
    void closeSink() override {
        stopping_.store(true, std::memory_order_release);
        if (sender_.joinable()) sender_.join();
        if (wire_) avio_closep(&wire_);
    }
public:
    using StreamOutput::StreamOutput;
    ~PacedTsOutput() {
        closeSink();
    }
    Parameters getObject(const std::string key) override {
        if (key != "pacer") throw Error("output_ts_paced: unknown object key: " + key);
        if (!pacer_) return Parameters::object();
        const avp::TsPacer::Stats s = pacer_->stats();
        const double ms = 1000.0 / pacer_->packetsPerSecond();   // one packet, in stream time
        Timing timing;
        uint64_t stalls;
        {
            std::lock_guard<std::mutex> lock(timing_mutex_);
            timing = last_window_;
            stalls = stalls_;
        }
        return {
            {"muxrate", pacer_->muxrate()},
            {"sending", sender_.joinable() && wire_error_.load() == 0},
            {"realtime", realtime_.load()},
            {"in_packets", s.in_packets}, {"out_packets", s.out_packets},
            {"media_dropped", s.media_dropped}, {"null_dropped", s.null_dropped},
            {"underrun_packets", s.underrun_packets}, {"shed_packets", s.shed_packets},
            {"pcr_fill_packets", s.pcr_fill_packets}, {"resyncs", s.resyncs}, {"stalls", stalls},
            {"queue_ms", s.queued_packets * ms},
            {"pcr_slip_ms", s.pcr_slip_ms},
            {"window", {
                {"floor_ms", s.floor_packets < 0 ? Parameters(nullptr) : Parameters(s.floor_packets * ms)},
                {"max_ms", s.max_packets * ms},
                {"underrun_packets", s.window_underrun}, {"shed_packets", s.window_shed},
                {"media_dropped", s.window_media_dropped},
                {"late_ms", timing.late_ms}, {"gap_ms", timing.gap_ms}, {"send_ms", timing.send_ms},
                {"catch_up", timing.catch_up},
            }},
        };
    }
    static std::shared_ptr<PacedTsOutput> create(NodeCreationInfo &nci) {
        return build<PacedTsOutput>(nci);
    }
};

DECLNODE(output, StreamOutput);
DECLNODE(output_ts_paced, PacedTsOutput);
DECLNODE(output_nb, StreamOutputNonBlocking);
