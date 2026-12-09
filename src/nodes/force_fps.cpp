#include "node_common.hpp"

template<typename T> class ForceFPS: public NonBlockingNode<ForceFPS<T>>, public NodeSISO<T, T>, public IFrameRateSource, public ITimeBaseSource, public IInputReset {
private:
    av::Rational fps_;
    av::Timestamp frame_delta_;
    av::Timestamp last_ts_ = NOTS;
    av::Timestamp next_ts_ = NOTS;
    std::string label_;
    T last_frame_;
    av::Rational timebase_;
    bool last_unused_ = false;
    int dropped_ = 0;
    int duplicated_ = 0;
    int total_out_ = 0;
    int64_t last_gap_log_ms_ = 0;
    int gap_bursts_since_log_ = 0;
    int total_in_ = 0;
    av::Timestamp last_printed_stats_ = NOTS;
    // center_phase: input timestamps shift by a constant, chosen on the first frame (again after a
    // discontinuity), that puts that frame exactly on an output tick. Rounding onto the grid then has
    // half a frame of slack either way, so timestamp deviations below that (e.g. realtime's set_pts
    // schedule rounded to whole milliseconds) neither duplicate nor drop, whatever the source's phase.
    bool center_phase_ = false;
    av::Timestamp phase_ = NOTS;   // in the input time base

    void setLast(T &frm, bool unused) {
        if (last_unused_) {
            // if previous frame wasn't used and we have to overwrite it, increase dropped frames count
            dropped_++;
        }
        last_frame_ = frm;
        last_unused_ = unused;
    }
    // A VideoToolbox frame has no data[0]; avcpp's isValid() would take it for empty.
    static bool hasData(const T &frm) {
        if constexpr (std::is_same_v<T, av::VideoFrame>) return hasVideoData(frm);
        else return frm.isValid();
    }
public:
    ForceFPS(std::unique_ptr<Source<T>> &&source, std::unique_ptr<Sink<T>> &&sink,
             const av::Rational fps, const av::Rational timebase, std::string label):
            NodeSISO<T, T>(std::move(source), std::move(sink)), fps_(fps), label_(std::move(label)), timebase_(timebase) {
        if (timebase_.getDenominator()==0 || timebase_.getNumerator()==0) {
            timebase_ = av_inv_q(fps_.getValue());
            frame_delta_ = av::Timestamp(1, timebase_);
        } else {
            frame_delta_ = rescaleTS(av::Timestamp(1, av_inv_q(fps_.getValue())), timebase_);
        }
        logstream << "Set timebase " << timebase_ << ", frame rate " << fps_ << ", frame delta " << frame_delta_;
    }
    virtual void processNonBlocking(EventLoop& evl, bool ticks) override {
        bool process_next;
        do {
            process_next = false;
            T* ptr = this->source_->peek(0);
            if (ptr==nullptr) {
                // no data available in queue
                if (!ticks) {
                    // retry when we have packet in source queue
                    this->processWhenSignalled(this->edgeSource()->edge()->producedEvent());
                }
                return;
            }

            T &pkt = *ptr;

            if (isEofMarker(pkt)) {
                // EOF
                if (!this->edgeSink()->tryPutForRetry(pkt)) {
                    if (!ticks) {
                        // retry when we have space in sink
                        this->processWhenSignalled(this->edgeSink()->edge()->consumedEvent());
                    }
                } else {
                    this->source_->pop();
                    if (!ticks) {
                        this->yieldAndProcess();
                    }
                }
                break;
            }

            if (!hasData(pkt)) {
                process_next = true;
                continue;
            }
            
            if (last_printed_stats_.isNoPts()) {
                last_printed_stats_ = wallclock.ts();
            }
            
            av::Timestamp in_ts = pkt.pts();
            if (center_phase_ && in_ts.isValid()) {
                if (!phase_.isValid() || phase_.timebase() != in_ts.timebase())
                    phase_ = in_ts - rescaleTS(rescaleTS(in_ts, timebase_), in_ts.timebase());
                in_ts = av::Timestamp(in_ts.timestamp() - phase_.timestamp(), in_ts.timebase());
            }
            if ((in_ts.timebase() != timebase_) || (pkt.timeBase() != timebase_)) {
                pkt.setTimeBase(timebase_);
                in_ts = rescaleTS(in_ts, timebase_);
            }
            if (last_ts_.isValid()) {
                av::Timestamp delta_from_last = in_ts - last_ts_;
                bool discontinuity = (delta_from_last.seconds() > frame_delta_.seconds() + 0.5) || (delta_from_last.timestamp() < 0);
                if (discontinuity) {
                    logstream << "force_fps[" << label_ << "]: Discontinuity " << last_ts_ << " -> " << in_ts;
                    phase_ = NOTS;   // the next frame picks the new phase
                }
                /*if (delta_from_last == frame_delta_) {
                    logstream << "Frame PTS = " << in_ts << " perfectly aligned";
                }*/
                if (! ( (delta_from_last == frame_delta_) || discontinuity ) ) {
                    // this scope is NOT executed if frame PTS is perfectly aligned
                    // or discontinuity occured
                    // because we don't want to duplicate or drop frames then
                    if (in_ts > next_ts_) {
                        // PTS too big — input fell behind the output time grid; emit duplicate(s) to catch up.
                        av::Timestamp gap_start = next_ts_;
                        size_t dup_burst = 0;
                        while (in_ts > next_ts_) {
                            dup_burst++;
                            if (!last_unused_) {
                                // if used more than once, remove side data to prevent CC duplication
                                av_frame_remove_side_data(last_frame_.raw(), AV_FRAME_DATA_A53_CC);
                            }
                            last_frame_.setPts(next_ts_);

                            if (!this->edgeSink()->tryPutForRetry(last_frame_)) {
                                if (!ticks) {
                                    // retry when we have space in sink
                                    this->processWhenSignalled(this->edgeSink()->edge()->consumedEvent());
                                }
                                return;
                            } else {
                                if (!last_unused_) {
                                    // increase number of duplicated frames only if last_frame_ was already used
                                    duplicated_++;
                                }
                                last_unused_ = false;
                                total_out_++;
                            }
                            next_ts_ = addTS(next_ts_, frame_delta_);
                        }
                        if (dup_burst > 1) {
                            ++gap_bursts_since_log_;
                            const int64_t now_ms = wallclock.pts();
                            if (now_ms - last_gap_log_ms_ >= 1000) {
                                logstream << "force_fps[" << label_ << "]: filled PTS gap with " << dup_burst
                                          << " duplicate(s); grid " << gap_start << " ..< " << in_ts
                                          << (gap_bursts_since_log_ > 1 ? " (" + std::to_string(gap_bursts_since_log_) + " gaps since last report)" : "");
                                last_gap_log_ms_ = now_ms;
                                gap_bursts_since_log_ = 0;
                            }
                        }
                        // now in_ts <= next_ts_
                        //  if in_ts == next_ts, all OK
                        //  if in_ts < next_ts_, it means that in_ts is too small and unaligned
                        //   aligning it is dangerous, so...
                        //   so continue to  the "PTS too small" logic!
                        //in_ts = next_ts_; // align
                        /*if (in_ts != next_ts_) {
                            logstream << " :/ unaligned";
                        } else {
                            logstream << " :) aligned";
                        }*/
                    }
                    if (in_ts < next_ts_) {
                        // PTS too small
                        // input frame rate too high
                        // save received frame as last_frame_
                        // and drop it!
                        setLast(pkt, true);
                        total_in_++;
                        this->source_->pop();
                        //logstream << "Dropping frame PTS = " << in_ts;
                        if (ticks) {
                            process_next = true;
                            continue;
                        } else {
                            this->yieldAndProcess();
                            break;
                        }
                    }
                }
            }

            pkt.setPts(in_ts);
            

            if (!this->edgeSink()->tryPutForRetry(pkt)) {
                if (!ticks) {
                    // retry when we have space in sink
                    this->processWhenSignalled(this->edgeSink()->edge()->consumedEvent());
                }
                return;
            } else {
                last_ts_ = in_ts;
                next_ts_ = addTS(in_ts, frame_delta_);
                setLast(pkt, false);
            }
            total_out_++;
            this->source_->pop();
            total_in_++;

            process_next = ticks;
            if (!ticks) {
                this->yieldAndProcess();
            }
        } while (process_next);

        av::Timestamp now = wallclock.ts();
        const float print_stats_every = 10;
        if ( (now-last_printed_stats_).seconds()>print_stats_every ) {
            if (dropped_>0 || duplicated_>0) {
                logstream << "force_fps[" << label_ << "] statistics: in " << total_in_ << ", out " << total_out_ << ", duplicated " << duplicated_ << ", dropped " << dropped_ << ", est. input FPS " << (fps_.getDouble() * (double)total_in_ / (double)total_out_);
                last_printed_stats_ = now;
            }
            /*dropped_ = 0;
            duplicated_ = 0;
            total_in_ = 0;
            total_out_ = 0;*/
        }
    }
    virtual av::Rational frameRate() {
        return fps_;
    }
    virtual av::Rational timeBase() {
        return timebase_;
    }
    void resetInput() override {
        last_ts_ = NOTS;
        next_ts_ = NOTS;
        phase_ = NOTS;
    }
    static std::shared_ptr<ForceFPS> create(NodeCreationInfo &nci) {
        EdgeManager &edges = nci.edges;
        const Parameters &params = nci.params;
        av::Rational fps = parseRatio(params.at("fps"));
        av::Rational timebase = {0, 0};
        std::string label;
        if (params.count("name") == 1)
            label = params["name"].get<std::string>();
        else if (params.count("dst") == 1)
            label = params["dst"].get<std::string>();
        else
            label = "<unnamed>";
        if (params.count("timebase")==1) {
            timebase = parseRatio(params["timebase"]);
        }
        auto r = NodeSISO<T, T>::template createCommon<ForceFPS<T>>(edges, params, fps, timebase, label);
        r->center_phase_ = params.value("center_phase", false);
        return r;
    }
};

class ForceVideoFPS: public ForceFPS<av::VideoFrame> {};

DECLNODE(force_fps, ForceVideoFPS);
