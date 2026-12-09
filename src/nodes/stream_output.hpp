#pragma once
#include <chrono>
#include "node_common.hpp"
#include <atomic>
#include <fstream>
#include "../ClockOrigin.hpp"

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
// objects. How they come by the packet is theirs. Device nodes (`decklink_output`, `dektec_output`) reuse this and
// only choose the muxer, the URL and its options.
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
    // Empty by default, so the generic `output` keeps reading `format`, `url` and `options`. A device
    // node overrides it and may rewrite all three; it sees the user's `options` already merged.
    virtual void configureOutput(const Parameters &, std::string &, std::string &, av::Dictionary &) {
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
                octx_.writePacket(pkt);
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
        this->finished_ = true;
    }
protected:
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
        
        std::string url = params.value("url", "");
        // Through a base reference: a derived node may override the (protected) hook.
        static_cast<StreamOutputBase&>(*r).configureOutput(params, format, url, opts);
        if (url.empty()) {
            throw Error("output: url is mandatory");
        }
        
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
        
        octx.raw()->url = av_strdup(url.c_str()); // workaround for avcpp not using avformat_alloc_output_context2
        octx.openOutput(url, opts);
        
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
