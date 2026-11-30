#include "../mixer/SourceSwitcher.hpp"
#include "../mixer/orchestrator/MixerOrchestrator.hpp"
#include "../mixer/primitives/TraceRing.hpp"

// The only frame-boundary commit points: program A/B/blend, and direct/wipe.
// Both serialize with commands through MixerState, without a scheduling thread.
class MixerSelector : public MixerSourceSwitcher<av::VideoFrame>, public IReturnsObjects {
    std::shared_ptr<avp::mixer::MixerState> state_;
    // For a recompose before any take: until a take hands state_->graph over, there is none.
    std::weak_ptr<NodeManager> manager_;
    bool wipe_ = false;
    bool trace_enabled_ = false;
    avp::mixer::TraceRing trace_;
public:
    using MixerSourceSwitcher::MixerSourceSwitcher;

    void process() override {
        // Input events wake immediately. The finite wait only detects a stalled
        // take when every input is silent; it never delays an available frame. Only a
        // take at a show tick holds one (below), for its destination's frame of the tick.
        this->findSourceWithData(20);
        if (this->stopping_) return;
        if (this->edgeSink()->edge()->occupied() >= int(this->edgeSink()->edge()->capacity())) {
            this->edgeSink()->edge()->consumedEvent().wait(20);
            return;
        }
        std::unique_lock<std::mutex> lock(state_->mutex);
        std::vector<const av::VideoFrame*> frames;
        for (auto& edge : source_edges_) frames.push_back(edge->peek());
        int selected = active_input_.load();
        if (state_->graph) {
            const int64_t last = last_output_pts_.isValid() ? last_output_pts_.timestamp({1, 1000000000}) : 0;
            avp::mixer::MixerOrchestrator control(state_->graph, state_);
            const auto mode = state_->transition_mode.load();
            const auto phase = state_->take_phase;
            selected = control.selectFrame(wipe_, frames, active_input_.load(), last);
            if (selected != avp::mixer::MixerOrchestrator::kWaitForDestination) active_input_.store(selected);
            if (trace_enabled_) {
                Parameters heads = Parameters::array();
                for (const auto* frame : frames)
                    heads.push_back(frame && frame->pts().isValid()
                        ? Parameters(frame->pts().timestamp({1, 1000000000})) : Parameters());
                trace_.push({{"last_ns", last}, {"heads_ns", heads},
                    {"selected", selected}, {"mode", int(mode)}, {"phase", int(phase)},
                    {"start_ns", state_->take_start_ns}});
            }
        }
        if (selected == avp::mixer::MixerOrchestrator::kWaitForDestination) {
            // Nothing goes out yet: a take at a show tick waits for the destination's frame of
            // program's tick until take_tick_wait_until_ns (selectProgram), never with the mutex.
            const int64_t wait_ns = state_->take_tick_wait_until_ns - avp::mixer::monotonicNs();
            return holdForInput(frames, state_->pvwSourceSwitcherIndex(), wait_ns, lock);
        }
        processHeads(frames, selected);
    }

    Parameters getObject(const std::string key) override {
        if (key == "trace") {
            std::lock_guard<std::mutex> lock(state_->mutex);
            return trace_.json();
        }
        if (key == "scenes") {
            // The scenes on Program and Preview, as mixer.status names them, for the mixer's own
            // Python (mixer.item {"bus"}): a control command answers only its TCP client. Same
            // lock order as MixerOrchestrator::status(). For live scene edits also the scene a
            // take brings to Program ("taking") and each scene's accepted definitions, which tell
            // a refused mixer.scene.
            std::lock_guard<std::mutex> lock(state_->mutex);
            Parameters scenes = {{"pgm_scene", state_->pgm_scene_name}, {"pvw_slot_scene", state_->pvw_slot_scene},
                                 {"taking", state_->sceneBeingTaken()}, {"definitions", state_->scene_generations}};
            const auto& r = state_->recompose;
            scenes["recompose"] = {{"id", r.id}, {"scene", r.scene}, {"revision", r.revision},
                                   {"state", r.name()}, {"error", r.error}};
            std::lock_guard<std::mutex> feed(state_->preview_mutex);
            scenes["pvw_scene"] = state_->preview.pvw;
            return scenes;
        }
        throw Error("mixer_selector: unknown object: " + key);
    }

    void setObject(const std::string key, const Parameters& value) override {
        if (key == "trace") {
            std::lock_guard<std::mutex> lock(state_->mutex);
            trace_enabled_ = value.get<bool>();
            trace_.clear();
        } else if (key == "recompose") {
            // {"scenes": [names], "timeout_ms"}: the scenes the mixer's Python just redefined with
            // mixer.scene, live on the slots that hold them (MixerOrchestrator::recomposeScenes).
            // On the control thread: the graph as it is now, which recomposeScenes hands to process().
            const auto manager = manager_.lock();
            if (!manager) throw Error("mixer_selector: recompose while the graph is being torn down");
            const auto names = jsonToStringList(value.at("scenes"));
            avp::mixer::MixerOrchestrator(manager, state_)
                .recomposeScenes({names.begin(), names.end()}, value.value("timeout_ms", int64_t(1500)));
        } else if (key == "scene_definitions") {
            // {"owned": true}: the mixer's Python resends every AUX bus's layouts after it redefines
            // a scene, so mixer.scene stays open with AUX buses (raw-protocol users keep the guard).
            std::lock_guard<std::mutex> lock(state_->mutex);
            if (value.value("owned", false)) {
                state_->scene_definitions_owned = true;
                state_->scene_definitions_frozen = false;
            }
        } else {
            MixerSourceSwitcher::setObject(key, value);
        }
    }

    static std::shared_ptr<MixerSelector> create(NodeCreationInfo& nci) {
        auto output = nci.edges.find<av::VideoFrame>(nci.params.at("dst"));
        auto r = std::make_shared<MixerSelector>(make_unique<EdgeSink<av::VideoFrame>>(output));
        r->createSourcesFromParameters(nci.edges, nci.params);
        output->setProducer(r);
        r->configure(nci);
        r->drop_non_monotonic_ = true;
        r->state_ = InstanceSharedObjects<avp::mixer::MixerState>::get(nci.instance, nci.params.at("mixer"));
        r->wipe_ = nci.params.value("wipe", false);
        r->manager_ = nci.nodes.shared_from_this();
        return r;
    }
};

DECLNODE(mixer_selector, MixerSelector)
