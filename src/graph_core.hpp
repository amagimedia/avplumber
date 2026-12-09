#pragma once
#include "graph_interfaces.hpp"
#include "util.hpp"
#include "avutils.hpp"
#include "edge_types.hpp"
#include <json.hpp>
#include <mutex>
#include <shared_mutex>
#include <readerwriterqueue/readerwriterqueue.h>
#include <unordered_map>
#include <cmath>
#include <cstdint>
#include <limits>
#include "Event.hpp"
#include "instance.hpp"
#include "EventLoop.hpp"
#include "edge_meta_utils.hpp"

class EdgeBase;

class Node: public std::enable_shared_from_this<Node> {
private:
    std::mutex mutex_;
    std::atomic_bool paused_ = false;
public:
    void pauseProcessing() {
        paused_ = true;
    }

    void resumeProcessing() {
        paused_ = false;
    }

    bool isPausedProcessing() {
        return paused_;
    }

    void lockProcessing() {
        mutex_.lock();
    }

    bool try_lockProcessing() {
        return mutex_.try_lock();
    }

    void unlockProcessing() {
        mutex_.unlock();
    }

    virtual void process() = 0;
    virtual void start() {};
    virtual bool consumeEofIfPresent() { return false; }
    virtual std::weak_ptr<Node> sourceNode() {
        return {};
    }
    virtual std::shared_ptr<EdgeBase> sourceEdge() {
        return {};
    }
    /*virtual std::weak_ptr<Node> sinkNode() {
        return {};
    }*/
    virtual ~Node() {
    }
};

class NodeLocker {
private:
    std::shared_ptr<Node> n_;
public:
    NodeLocker(std::shared_ptr<Node> n) {
        n_ = n;
        n_->lockProcessing();
    }
    ~NodeLocker() {
        n_->unlockProcessing();
    }
};

class NonBlockingNodeBase: virtual public Node {
protected:
    std::atomic_bool nonblk_should_work_ = true;
    std::shared_ptr<EventLoop> event_loop_ = nullptr;
    std::mutex process_mutex_;
    bool tickful_;
    #define processInEventLoop(how, ...) \
        if (event_loop_==nullptr) { \
            logstream << "BUG: event_loop_ unset, can't use!"; \
            return; \
        } \
        std::weak_ptr<NonBlockingNodeBase> wthis(std::dynamic_pointer_cast<NonBlockingNodeBase>(this->shared_from_this())); \
        event_loop_->how(__VA_ARGS__, [wthis](EventLoop& evl) { \
            std::shared_ptr<NonBlockingNodeBase> sthis = wthis.lock(); \
            if (!sthis) return; \
            sthis->wrappedProcessNonBlocking(evl, false); \
        });
    void processWhenSignalled(Event &event) {
        processInEventLoop(asyncWaitAndExecute, event);
    }
    void sleepAndProcess(int ms) {
        processInEventLoop(sleepAndExecute, ms);
    }
    void scheduleProcess(av::Timestamp when) {
        processInEventLoop(schedule, when);
    }
    void yieldAndProcess() {
        std::weak_ptr<NonBlockingNodeBase> wthis(std::dynamic_pointer_cast<NonBlockingNodeBase>(this->shared_from_this()));
        event_loop_->execute([wthis](EventLoop& evl) {
            std::shared_ptr<NonBlockingNodeBase> sthis = wthis.lock();
            if (!sthis) return;
            sthis->wrappedProcessNonBlocking(evl, false);
        });
    }
    #undef processInEventLoop
public:
    void setEventLoop(std::shared_ptr<EventLoop> event_loop, bool tickful) {
        event_loop_ = event_loop;
        tickful_ = tickful;
    }

    virtual void process() {
        throw Error("process() called for non-blocking node. Use wrappedProcessNonBlocking(...)");
    }
    virtual void processNonBlocking(EventLoop&, bool ticks) = 0;

    void wrappedProcessNonBlocking(EventLoop& evl, bool ticks) {
        std::lock_guard<decltype(process_mutex_)> lock(process_mutex_);
        if (!this->nonblk_should_work_) return;
        bool paused;
        {
            NodeLocker lock_(shared_from_this());
            paused = isPausedProcessing();
            if (!paused) {
                processNonBlocking(evl, ticks);
            }
        }
        if (paused) {
            yieldAndProcess();
        }
    }
    void prohibitProcessNonBlocking() {
        std::lock_guard<decltype(process_mutex_)> lock(process_mutex_);
        this->nonblk_should_work_ = false;
    }
    void doExecute() {
        yieldAndProcess();
    }
};

template<typename Child> class NonBlockingNode: public NonBlockingNodeBase {
protected:
    std::shared_ptr<Child> thisAsShared() {
        return std::dynamic_pointer_cast<Child>(this->shared_from_this());
    }
};

template <typename T> class Source {
public:
    using DataType = T;
    virtual T get(const int timeout_ms = -1) = 0;
    virtual bool tryGet(T& dest, const int timeout_ms = -1) = 0;
    virtual T* peek(const int timeout_ms = -1) = 0;
    virtual bool tryPeek(T& dest, const int timeout_ms = -1) = 0;
    virtual bool pop() = 0;
    virtual ~Source() {
    }
};
template <typename T> class Sink {
public:
    using DataType = T;
    virtual bool put(const T&, bool = false) = 0;
    virtual ~Sink() {
    }
};

template<typename T> class Edge;

template <typename T> class EdgeWrapper {
protected:
    std::shared_ptr<Edge<T>> edge_;
public:
    EdgeWrapper(std::shared_ptr<Edge<T>> e): edge_(e) {
    }
    std::shared_ptr<Edge<T>> edge() {
        return edge_;
    }
    ~EdgeWrapper() {
    }
};

template <typename T> class EdgeSource: public Source<T>, public EdgeWrapper<T> {
public:
    using EdgeWrapper<T>::EdgeWrapper;
    virtual T get(const int timeout_ms = -1) {
        T data;
        if (timeout_ms < 0) {
            this->edge_->wait_dequeue(data);
        } else {
            this->edge_->wait_dequeue_timed_ms(data, timeout_ms);
        }
        return data;
    };
    virtual bool tryGet(T& dest, const int timeout_ms = -1) {
        if (timeout_ms < 0) {
            this->edge_->wait_dequeue(dest);
            return true;
        } else {
            return this->edge_->wait_dequeue_timed_ms(dest, timeout_ms);
        }
    };
    virtual T* peek(const int timeout_ms = -1) {
        return this->edge_->wait_peek(timeout_ms);
    }
    virtual bool tryPeek(T& dest, const int timeout_ms = -1) {
        T* ptr = this->edge_->wait_peek(timeout_ms);
        if (ptr) {
            dest = *ptr;
            return true;
        } else {
            return false;
        }
    }
    virtual bool pop() {
        return this->edge_->pop();
    }
};

template <typename T> class EdgeSink: public Sink<T>, public EdgeWrapper<T> {
    void warnIfNoPts(const T &data) {
        if (!data.pts()) {
            logstream << "Warning: putting NOPTS into sink";
        }
    }
public:
    using EdgeWrapper<T>::EdgeWrapper;
    virtual bool put(const T &data, bool drop_if_full = false) {
        warnIfNoPts(data);
        if (!drop_if_full) {
            this->edge_->enqueue(data);
            return true;
        }
        if (this->edge_->try_enqueue(data)) {
            return true;
        }
        this->edge_->countDrop();
        return false;
    }

    // On backpressure the caller retains the item and tries again later.
    bool tryPutForRetry(const T &data) {
        warnIfNoPts(data);
        if (this->edge_->try_enqueue(data)) {
            return true;
        }
        this->edge_->countRetry();
        return false;
    }
};

class EdgeBase: public std::enable_shared_from_this<EdgeBase> {
protected:
    std::list<std::shared_ptr<EdgeMetadata>> metadata_;
    std::weak_ptr<Node> producer_;
    std::weak_ptr<Node> consumer_;
    // Signalled on every push and pop; written only when the other side has read the last write.
    Event produced_{Event::coalesce};
    Event consumed_{Event::coalesce};
    std::atomic_bool finish_producer_{false};
    std::atomic_bool finish_consumer_{false};
    av::Timestamp last_ts_ = NOTS;
    std::atomic_bool flushing_{false};
    std::atomic_bool flushed_{false};

    static void setNodePointer(std::weak_ptr<Node> &dest, std::weak_ptr<Node> source, std::atomic_bool &flag_to_reset) {
        // TODO? here we don't protect against race conditions but they won't happen anyway
        // unless someone really screws up the graph and uses the same node name in different groups
        // or starts a node without its group
        if (dest.expired()) {
            dest = source;
            flag_to_reset = false;
        } else {
            // TODO test whether it works for consumers, it has had some problems
            if (dest.lock() == source.lock()) {
                logstream << "Warning: setting edge more than once!" << std::endl;
            } else {
                throw Error("Edge connected to other node!");
            }
        }
    }

    // TODO: finish_producer_ / finish_consumer_ represent a state ("the node is stopping") as a one-off
    // wake-up, and the blocking calls handle them inconsistently:
    // * enqueue() and wait_dequeue*() (via waitDo) check the flag before waiting and clear it on return,
    //   so only one blocking call is interrupted and the next one blocks again.
    // * wait_peek() checks the flag only after waiting and never clears it, so a flag that is already set
    //   doesn't prevent the next call from blocking.
    // Consequences:
    // * A blocking edge operation called again after stop can block forever. NodeWrapper::threadFunction
    //   doesn't call process() after stop for this reason, but flush() still runs after stop.
    // * After stopSinks(), the first enqueue() that finds the queue full is aborted and its item is lost
    //   (EdgeSink::put ignores the result); later ones block as usual.
    // Probably should be split into a sticky "closed" state (checked before every wait, reset in
    // setNodePointer) and a one-shot interrupt. flushAndSeek_start needs the latter, because it wakes up
    // nodes that keep running afterwards.
    static inline void signalAltFinish(std::atomic_bool &flag, Event &event) {
        flag = true;
        event.signal();
    }
public:
    std::weak_ptr<Node> producer() {
        return producer_;
    }
    std::weak_ptr<Node> consumer() {
        return consumer_;
    }
    void setProducer(std::weak_ptr<Node> prod) {
        setNodePointer(producer_, prod, finish_producer_);
    }
    void setConsumer(std::weak_ptr<Node> cons) {
        setNodePointer(consumer_, cons, finish_consumer_);
    }
    av::Timestamp lastTS() {
        return last_ts_;
    }
    void startFlushing() {
        flushed_ = false;
        flushing_ = true;
    }
    void stopFlushing() {
        // A seek flush ends with the same producer and consumer still attached, so
        // the stop requests raised by flushAndSeek_start() must be cleared here;
        // they stay latched only across a real stop (see waitDo / setNodePointer).
        flushing_ = false;
        finish_producer_ = false;
        finish_consumer_ = false;
    }
    bool isFlushed() {
        return flushed_;
    }

    void finishProducer() {
        signalAltFinish(finish_producer_, consumed_);
    }
    void finishConsumer() {
        signalAltFinish(finish_consumer_, produced_);
    }

    template<typename MD> std::shared_ptr<MD> metadata(bool create_if_empty = false) {
        // TODO? race conditions as in setNodePointer
        for (std::shared_ptr<EdgeMetadata> &mdptr: metadata_) {
            std::shared_ptr<MD> r = std::dynamic_pointer_cast<MD>(mdptr);
            if (r != nullptr) {
                return r;
            }
        }
        if (create_if_empty) {
            std::shared_ptr<MD> r = std::make_shared<MD>();
            metadata_.push_back(r);
            return r;
        } else {
            return nullptr;
        }
    }
    template<typename MD> std::shared_ptr<MD> findMetadataUp() {
        std::shared_ptr<MD> md = metadata<MD>();
        std::shared_ptr<EdgeBase> edge = shared_from_this();
        while(true) {
            if (md != nullptr) return md;
            std::shared_ptr<Node> node = edge->producer().lock();
            if (node==nullptr) return nullptr;
            edge = node->sourceEdge();
            // A source node has no upstream edge to look at.
            if (edge == nullptr) return nullptr;
            md = edge->metadata<MD>();
        }
    }
    template<typename NodeType> std::shared_ptr<NodeType> findNodeUp() {
        // find Node which has type of NodeType, walking up the processing graph
        std::shared_ptr<Node> node_shr = producer_.lock();

        do {
            // check if source is defined:
            if (node_shr==nullptr) return nullptr;

            // check if source is NodeType:
            std::shared_ptr<NodeType> node_p = std::dynamic_pointer_cast<NodeType>(node_shr);
            if (node_p!=nullptr) {
                return node_p;
            }

            // else continue search...
            node_shr = node_shr->sourceNode().lock();
        } while(true);
    }
    virtual void waitEmpty() = 0;
    virtual int occupied() = 0;
    virtual void clear() = 0;
    virtual ~EdgeBase() {
    }
};

template<typename T> class Edge: public EdgeBase {
public:
    using WiretapCallback = std::function<void(const T&)>;
    static constexpr size_t default_capacity = 63;
protected:
    moodycamel::ReaderWriterQueue<T> queue_;
    int queue_limit_;
    std::list<WiretapCallback> wiretap_callbacks_;
    std::atomic_int occupied_{0};
    // queue item counters (monotonic since edge creation)
    std::atomic<uint64_t> enqueued_total_{0};
    std::atomic<uint64_t> dequeued_total_{0};
    std::atomic<uint64_t> dropped_total_{0};
    std::atomic<uint64_t> retry_total_{0};

    // Occupancy stats (items currently in queue) since last reset.
    // Updated on every enqueue/dequeue to avoid missing peaks.
    std::atomic<int> occ_min_{std::numeric_limits<int>::max()};
    std::atomic<int> occ_max_{std::numeric_limits<int>::min()};
    std::atomic<uint64_t> occ_sum_{0};
    std::atomic<uint64_t> occ_samples_{0};

    // cached rate calculation state (updated on stats serialization)
    mutable std::mutex stats_mutex_;
    mutable AVTS last_rate_ms_ = 0;
    mutable uint64_t last_rate_enq_ = 0;
    mutable uint64_t last_rate_deq_ = 0;
    mutable double last_enq_pps_ = 0.0;
    mutable double last_deq_pps_ = 0.0;

    void recordOccupancySample(int occ) {
        // relaxed is enough (best-effort stats, no correctness dependency)
        occ_sum_.fetch_add(static_cast<uint64_t>(occ), std::memory_order_relaxed);
        occ_samples_.fetch_add(1, std::memory_order_relaxed);

        int curMin = occ_min_.load(std::memory_order_relaxed);
        while (occ < curMin && !occ_min_.compare_exchange_weak(curMin, occ, std::memory_order_relaxed)) {
        }

        int curMax = occ_max_.load(std::memory_order_relaxed);
        while (occ > curMax && !occ_max_.compare_exchange_weak(curMax, occ, std::memory_order_relaxed)) {
        }
    }

    // try_func returns whether item appeared in the queue and signals the
    //   other side itself (try_enqueue, try_dequeue), so a hand-off wakes it once
    // wait_func waits and returns false if timeout, true otherwise
    // alt_finish indicates whether we're finishing without giving data
    //   (as ALTernative way of ending the wait)
    static inline bool waitDo(std::function<bool()> try_func, std::function<bool()> wait_func, std::atomic_bool &alt_finish) {
        bool finish = false;
        while (!( try_func() || (finish = alt_finish) )) {
            if (!wait_func()) {
                return false;
            }
        }
        // Stop remains latched through final process/flush calls. A newly
        // connected producer or consumer resets it in setNodePointer().
        return !finish;
    }

    bool popInternal() {
        if (queue_.pop()) {
            const int newOcc = --occupied_;
            dequeued_total_++;
            recordOccupancySample(newOcc);
            consumed_.signal();
            return true;
        } else {
            return false;
        }
    }
    bool maybeFlush() {
        bool r = false;
        if (flushing_) {
            while (true) {
                if (popInternal()) {
                    r = true;
                } else {
                    break;
                }
            };
            flushed_ = true;
        }
        return r;
    }
    bool try_dequeue(T &elem) {
        bool r = queue_.try_dequeue(elem);
        if (r) {
            /*if (occupied_ <= 0) {
                logstream << "BUG: decreasing occupied_ = " << occupied_;
            }*/ // warning disabled, gave false positives because of race conditions
            const int newOcc = --occupied_;
            dequeued_total_++;
            recordOccupancySample(newOcc);
            consumed_.signal();
        }
        return r;
    }
    std::shared_ptr<Edge<T>> thisAsShared() {
        return std::static_pointer_cast<Edge<T>>(this->shared_from_this());
    }
public:
    struct OccupancyStats {
        int cur = 0;
        int min = 0;
        int max = 0;
        double avg = 0.0;
        uint64_t samples = 0;
    };

    void countDrop() {
        dropped_total_++;
    }
    void countRetry() {
        retry_total_++;
    }
    uint64_t enqueuedTotal() const { return enqueued_total_.load(); }
    uint64_t dequeuedTotal() const { return dequeued_total_.load(); }
    uint64_t droppedTotal() const { return dropped_total_.load(); }
    uint64_t retryTotal() const { return retry_total_.load(); }

    void resetOccupancyStats() {
        occ_min_.store(std::numeric_limits<int>::max(), std::memory_order_relaxed);
        occ_max_.store(std::numeric_limits<int>::min(), std::memory_order_relaxed);
        occ_sum_.store(0, std::memory_order_relaxed);
        occ_samples_.store(0, std::memory_order_relaxed);
        recordOccupancySample(occupied_.load(std::memory_order_relaxed));
    }
    OccupancyStats occupancyStats() const {
        OccupancyStats s;
        s.cur = occupied_.load(std::memory_order_relaxed);

        const uint64_t samples = occ_samples_.load(std::memory_order_relaxed);
        s.samples = samples;
        if (samples == 0) {
            s.min = s.cur;
            s.max = s.cur;
            s.avg = static_cast<double>(s.cur);
            return s;
        }

        int mn = occ_min_.load(std::memory_order_relaxed);
        int mx = occ_max_.load(std::memory_order_relaxed);
        if (mn == std::numeric_limits<int>::max()) mn = s.cur;
        if (mx == std::numeric_limits<int>::min()) mx = s.cur;
        if (mn > mx) {
            mn = std::min(mn, s.cur);
            mx = std::max(mx, s.cur);
        }

        s.min = mn;
        s.max = mx;
        const uint64_t sum = occ_sum_.load(std::memory_order_relaxed);
        s.avg = static_cast<double>(sum) / static_cast<double>(samples);
        return s;
    }

    // Compute enqueue/dequeue rates in items/sec based on wallclock and monotonic counters.
    // Rate is updated when called (typically from queues.json).
    std::pair<double, double> ratesPps() const {
        std::lock_guard<std::mutex> lock(stats_mutex_);
        const AVTS now = wallclock.pts();
        const uint64_t enq = enqueued_total_.load();
        const uint64_t deq = dequeued_total_.load();

        if (last_rate_ms_ <= 0) {
            last_rate_ms_ = now;
            last_rate_enq_ = enq;
            last_rate_deq_ = deq;
            last_enq_pps_ = 0.0;
            last_deq_pps_ = 0.0;
            return { last_enq_pps_, last_deq_pps_ };
        }

        const AVTS dt_ms = now - last_rate_ms_;
        // Avoid unstable/meaningless rates when polling too fast.
        if (dt_ms < 100) {
            return { last_enq_pps_, last_deq_pps_ };
        }

        const double dt = static_cast<double>(dt_ms) / 1000.0;
        const uint64_t denq = enq - last_rate_enq_;
        const uint64_t ddeq = deq - last_rate_deq_;
        last_enq_pps_ = denq / dt;
        last_deq_pps_ = ddeq / dt;

        last_rate_ms_ = now;
        last_rate_enq_ = enq;
        last_rate_deq_ = deq;
        return { last_enq_pps_, last_deq_pps_ };
    }

    void addWiretapCallback(WiretapCallback cb) {
        wiretap_callbacks_.push_back(cb);
    }
    bool try_enqueue(const T &elem) {
        if (flushing_) {
            // Dropped; the consumer is woken anyway, as the blocking enqueue always did.
            produced_.signal();
            return true;
        }
        bool r = queue_.try_enqueue(elem);
        if (r) {
            last_ts_ = elem.pts();
            const int newOcc = ++occupied_;
            enqueued_total_++;
            recordOccupancySample(newOcc);
            if (occupied_ > queue_limit_) {
                queue_limit_ = occupied_;
                //logstream << "BUG: occupied_ = " << occupied_;
            }
            produced_.signal();
            for (WiretapCallback &cb: wiretap_callbacks_) {
                cb(elem);
            }
        }
        return r;
    }
    Edge(const size_t capacity): queue_(capacity), queue_limit_(capacity) {
        resetOccupancyStats();
    }
    size_t capacity() {
        return queue_limit_;
    }
    void clear() override {
        while (pop()) ;
    }
    virtual int occupied() final {
        //return queue_.size_approx();
        return occupied_;
    }
    int free() {
        //return capacity() - occupied();
        return queue_limit_ - occupied_;
    }
    decltype(queue_)& queue() {
        return queue_;
    }
    Event& producedEvent() {
        return produced_;
    }
    Event& consumedEvent() {
        return consumed_;
    }

    std::unique_ptr<EdgeSource<T>> makeSource() {
        return make_unique<EdgeSource<T>>(thisAsShared());
    }
    std::unique_ptr<EdgeSink<T>> makeSink() {
        return make_unique<EdgeSink<T>>(thisAsShared());
    }
    /*bool enqueue(T &&elem) {
        waitDo([this, &elem](){ return queue_.try_enqueue(std::move(elem)); }, finish_producer_, consumed_, produced_); // warning: old synopsis, update when uncommenting!
    }*/
    // lambdas don't support move semantics so generally the above is useless
    bool enqueue(const T &elem) {
        last_ts_ = elem.pts();
        return waitDo([this, &elem](){ return try_enqueue(elem); }, [this]() { consumed_.wait(); return true; }, finish_producer_);
    }
    T* peek() {
        return queue_.peek();
    }
    T* wait_peek(const int timeout_ms = -1) {
        maybeFlush();
        T* r = queue_.peek();
        if (timeout_ms==0) return r;
        if (r != nullptr || finish_consumer_) return r;
        AVTS remaining = timeout_ms;
        bool wait_inf = timeout_ms < 0;
        AVTS wait_till;
        if (!wait_inf) {
            wait_till = wallclock.pts() + timeout_ms;
        }
        do {
            produced_.wait(remaining);
            if (!wait_inf) remaining = wait_till - wallclock.pts();
        } while ( (!finish_consumer_) && ((r = queue_.peek()) == nullptr) && (remaining>0 || wait_inf) );
        return r;
    }
    bool pop() {
        bool r = maybeFlush();
        return popInternal() || r;
    }
    void wait_dequeue(T &elem) {
        maybeFlush();
        waitDo([this, &elem]() { return try_dequeue(elem); }, [this]() { produced_.wait(); return true; }, finish_consumer_);
    }
    bool wait_dequeue_timed_ms(T &elem, const unsigned int msec) {
        maybeFlush();
        return waitDo([this, &elem]() { return try_dequeue(elem); }, [this, msec]() { return produced_.wait(msec) > 0; }, finish_consumer_);
    }
    virtual void waitEmpty() override {
        while (occupied_.load() > 0) {
            if (!consumer_.expired()) {
                // there IS consumer
                consumed_.wait();
            } else {
                // no consumer
                // so empty the queue artificially.
                logstream << "Warning: waitEmpty() called for queue without consumer. Discarding " << occupied_.load() << " items.";
                while (popInternal()) {};
            }
        }
    }
};

template<typename T> class EdgesOfType {
private:
    std::unordered_map<std::string, std::shared_ptr<Edge<T>>> edges_;
public:
    std::shared_ptr<Edge<T>> findInternal(const std::string &name, bool create_if_empty = true, const size_t capacity = Edge<T>::default_capacity) {
        if ( create_if_empty && (edges_[name]==nullptr) ) {
            edges_[name] = std::make_shared<Edge<T>>(capacity);
        }
        return edges_[name];
    };
    template <typename OStream> void printStats(OStream &ost, bool compact = false, const std::string prefix = "") {
        for (auto &kv: edges_) {
            const std::string name = prefix + kv.first;
            std::shared_ptr<Edge<T>> edge = kv.second;
            if (edge==nullptr) continue;
            int capacity = edge->capacity();
            int occupied = edge->occupied();
            if (occupied > capacity) occupied = capacity;
            int free = capacity - occupied;
            //if (free < 0) free = 0;
            std::stringstream ss;
            if (compact) {
                ss << name << ':' << occupied << '/' << capacity << ", ";
                ost << ss.str();
            } else {
                ss << '[' << std::string(occupied, '#') << std::string(free, '.') << "]  " << edge->lastTS() << "=" << edge->lastTS().seconds() << "   " << name;
                ost << ss.str() << std::endl;
            }
        }
    }
    void toJson(nlohmann::json &arr, const std::string &prefix = "") {
        for (auto &kv: edges_) {
            const std::string name = prefix + kv.first;
            std::shared_ptr<Edge<T>> edge = kv.second;
            if (edge==nullptr) continue;
            int capacity = edge->capacity();
            int occupied = edge->occupied();
            if (occupied > capacity) occupied = capacity;
            int free = capacity - occupied;

            nlohmann::json item;
            item["name"] = name;
            item["type"] = edgeTypeName<T>();
            item["capacity"] = capacity;
            item["occupied"] = occupied;
            item["free"] = free;
            item["enqueued_total"] = edge->enqueuedTotal();
            item["dequeued_total"] = edge->dequeuedTotal();
            item["dropped_total"] = edge->droppedTotal();
            item["retry_total"] = edge->retryTotal();
            {
                auto rates = edge->ratesPps();
                // prefer dequeue rate for "flow across the edge"
                item["enq_pps"] = rates.first;
                item["deq_pps"] = rates.second;
                item["pps"] = rates.second;
            }
            av::Timestamp ts = edge->lastTS();
            double secs = ts.seconds();
            // limit precision to milliseconds for readability
            double rounded_secs = std::round(secs * 1000.0) / 1000.0;
            item["last_ts_seconds"] = rounded_secs;
            item["timebase_num"] = ts.timebase().getNumerator();
            item["timebase_den"] = ts.timebase().getDenominator();

            {
                auto os = edge->occupancyStats();
                nlohmann::json o;
                o["cur"] = os.cur;
                o["min"] = os.min;
                o["avg"] = os.avg;
                o["max"] = os.max;
                o["samples"] = os.samples;
                item["frames_in_queue"] = std::move(o);
            }
            arr.push_back(std::move(item));
        }
    }
    void clear() {
        for (auto &kv: edges_) {
            std::shared_ptr<Edge<T>> edge = kv.second;
            if (edge==nullptr) continue;
            edge->clear();
        }
    }
    void resetOccupancyStats() {
        for (auto &kv: edges_) {
            std::shared_ptr<Edge<T>> edge = kv.second;
            if (edge==nullptr) continue;
            edge->resetOccupancyStats();
        }
    }
};

class EdgeManager {
protected:
    static EdgeManager global_edge_manager_;
    edge_meta_utils::MultiContainer<EdgesOfType> storage_;
    std::unordered_map<std::string, std::string> edge_types_;
    std::unordered_map<std::string, size_t> planned_capacities_;
    size_t default_capacity_ = 63;
    std::recursive_mutex busy_;
    std::unique_lock<decltype(busy_)> getLock() {
        return std::unique_lock<decltype(busy_)>(busy_);
    }
    static bool isNameGlobal(const std::string name) {
        return name.length()>0 && name[0]=='@';
    }
public:
    EdgeManager() {
    }
    EdgeManager(const EdgeManager&) = delete;
    template<typename T> std::shared_ptr<Edge<T>> find(const std::string &name) {
        if (isNameGlobal(name)) {
            return global_edge_manager_.find<T>(name.substr(1));
        }
        auto lock = getLock();
        std::string &stored_type = edge_types_[name];
        std::string new_type = typeid(T).name();
        if (stored_type.empty() || (stored_type==new_type)) {
            // all OK
            if (stored_type.empty()) {
                stored_type = new_type;
            }
            size_t capacity = default_capacity_;
            if (planned_capacities_.count(name)>0) {
                capacity = planned_capacities_[name];
            }
            auto r = storage_.get<T>()->findInternal(name, true, capacity);
            return r;
        } else {
            throw Error(std::string("Edge ") + name + " has type " + stored_type + ", not " + new_type);
        }
    }
    std::shared_ptr<EdgeBase> findAny(const std::string &name) {
        if (isNameGlobal(name)) {
            return global_edge_manager_.findAny(name.substr(1));
        }
        auto lock = getLock();
        std::shared_ptr<EdgeBase> r = nullptr;
        storage_.some([&name, &r](auto edges) -> bool {
            r = edges->findInternal(name, false);
            return r != nullptr;
        });
        return r;
    }
    void planCapacity(const std::string &name, const size_t capacity) {
        if (isNameGlobal(name)) {
            global_edge_manager_.planCapacity(name.substr(1), capacity);
            return;
        }
        auto lock = getLock();
        if (name == std::string("*")) {
            default_capacity_ = capacity;
        } else {
            planned_capacities_[name] = capacity;
        }
    }
    template<typename T> bool exists(const std::string &name) {
        if (isNameGlobal(name)) {
            return global_edge_manager_.exists<T>(name.substr(1));
        }
        auto lock = getLock();
        return storage_.get<T>()->findInternal(name, false) != nullptr;
    }
    template <typename OStream> void printEdgesStats(OStream &ost, bool compact = false) {
        bool we_are_global = this==&global_edge_manager_;
        const std::string prefix = we_are_global ? "@" : "";
        if (!we_are_global) {
            global_edge_manager_.printEdgesStats(ost, compact);
        }
        auto lock = getLock();
        storage_.forEach([&ost, compact, &prefix](auto edges) {
            edges->printStats(ost, compact, prefix);
        });
    }
    nlohmann::json edgesStatsJson() {
        nlohmann::json arr = nlohmann::json::array();
        bool we_are_global = this==&global_edge_manager_;
        const std::string prefix = we_are_global ? "@" : "";
        if (!we_are_global) {
            nlohmann::json global_arr = global_edge_manager_.edgesStatsJson();
            for (auto &item : global_arr) {
                arr.push_back(item);
            }
        }
        auto lock = getLock();
        storage_.forEach([&arr, &prefix](auto edges) {
            edges->toJson(arr, prefix);
        });
        return arr;
    }
    void resetEdgesOccupancyStats() {
        bool we_are_global = this==&global_edge_manager_;
        if (!we_are_global) {
            global_edge_manager_.resetEdgesOccupancyStats();
        }
        auto lock = getLock();
        storage_.forEach([](auto edges) {
            edges->resetOccupancyStats();
        });
    }
    void clearEdges() {
        bool we_are_global = this==&global_edge_manager_;
        const std::string prefix = we_are_global ? "@" : "";
        if (!we_are_global) {
            global_edge_manager_.clearEdges();
        }
        auto lock = getLock();
        storage_.forEach([](auto edges) {
            edges->clear();
        });
    }
};

class NodeManager;

struct NodeCreationInfo {
    EdgeManager &edges;
    const Parameters &params;
    InstanceData &instance;
    NodeManager &nodes;
};
