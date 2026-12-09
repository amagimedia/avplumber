// Sources, scenes and slot loading: what a scene means in node parameters and
// how the PVW slot is prepared before a transition.
#include "internal.hpp"
#include "../move_plan.hpp"

namespace avp::mixer {

namespace {
void checkInputIndex(int input_index) {
    if (input_index < 0 || input_index >= kSourceMaskBits)
        throw Error("mixer source input_index must be in 0.." + std::to_string(kSourceMaskBits - 1));
}
}

void MixerOrchestrator::defineSource(const std::string& name, const std::string& otm_node, int input_index) {
    // Every take publishes the source's outputs to this node: one that does not exist would fail them all.
    requireNodeWrapper(nodes_, otm_node, "mixer.source");
    std::lock_guard<std::mutex> lock(state_->mutex);
    checkInputIndex(input_index);
    MixerState::SourceInfo info;
    info.otm_node_name = otm_node;
    info.input_index = input_index;
    state_->sources[name] = std::move(info);
}

void MixerOrchestrator::defineRoutedSource(const std::string& name, const std::string& router_node,
                                           int input_index,
                                           const std::string& route_output_label_a,
                                           const std::string& route_output_label_b) {
    const int output_count = routerOutputCount(nodes_, router_node);
    const int route_output_a = routerOutputIndexFromLabel(nodes_, router_node, route_output_label_a);
    const int route_output_b = routerOutputIndexFromLabel(nodes_, router_node, route_output_label_b);

    std::lock_guard<std::mutex> lock(state_->mutex);
    checkInputIndex(input_index);
    MixerState::SourceInfo info;
    info.input_index = input_index;
    info.routed = true;
    info.router_node_name = router_node;
    info.route_output_label_a = route_output_label_a;
    info.route_output_label_b = route_output_label_b;
    info.route_output_a = route_output_a;
    info.route_output_b = route_output_b;
    state_->sources[name] = std::move(info);

    int& stored_output_count = state_->router_output_counts[router_node];
    if (stored_output_count != 0 && stored_output_count != output_count) {
        throw Error("mixer.routed_source: router " + router_node + " output count changed from " +
                    std::to_string(stored_output_count) + " to " +
                    std::to_string(output_count));
    }
    stored_output_count = output_count;
    ensureRouteTableSize(*state_, router_node);
}

void MixerOrchestrator::defineScene(const std::string& name, const SceneDefinition& def) {
    std::lock_guard<std::mutex> lock(state_->mutex);
    if (state_->scene_definitions_frozen)
        throw Error("mixer.scene: aux-enabled setup has fixed scene definitions; reload setup to edit");
    if (const auto existing = state_->scenes.find(name); existing != state_->scenes.end()) {
        // A loaded slot keeps its composition: the edit takes effect when the scene is next
        // taken. The program's routing follows the definition on air meanwhile; the PVW slot
        // reloads. A running take has loaded its destination, and completes on that.
        if (name == state_->sceneBeingTaken())
            throw Error("mixer.scene: " + name + " is being taken; define it again after the transition");
        if (name == state_->pgm_scene_name && !state_->pgm_definition) state_->pgm_definition = existing->second;
        if (name == state_->pvw_slot_scene) {
            state_->pvw_slot_scene.clear();
            state_->pvw_slot_stale = name;
        }
    }
    if (state_->prewarm_cut_scenes.count(name) &&
            (!canPrewarmScene(def) || (state_->computeActiveInputsMask(def) & ~state_->prewarm_source_mask).any()))
        state_->prewarm_cut_scenes.erase(name); // Edited source identity takes the ordinary cold path.
    state_->scenes[name] = def;
    ++state_->scene_generations[name];
    // The AFV source arrays are held against the two scene names: an edited definition under an
    // unchanged name is the one way their contents can go stale (see resolveFadeFromTo).
    state_->afv_sets_valid = false;
}

namespace {
/// Program while its edit is pending: every source either definition draws, at the layer of
/// `drawn` (what the slot still shows, which a move or zoom planned now starts from) where both
/// draw it; the routes, controls and size of `next`, whose staged composition waits for its
/// inputs, and the routes only `drawn` has.
SceneDefinition pendingProgram(const SceneDefinition& drawn, const SceneDefinition& next) {
    SceneDefinition both = next;
    both.sources = drawn.sources;
    for (const auto& [name, layer] : next.sources) both.sources.emplace(name, layer);
    for (const auto& [name, route] : drawn.routes) both.routes.emplace(name, route);
    return both;
}
}

void MixerOrchestrator::recomposeScenes(const std::vector<std::string>& names, int64_t timeout_ms) {
    std::lock_guard<std::mutex> lock(state_->mutex);
    if (timeout_ms < 0 || timeout_ms > 10000) throw Error("mixer: recompose timeout_ms must be 0 to 10000");
    const bool idle = state_->transition_mode == MixerState::TransitionMode::Idle;
    for (const auto& name : names) {
        if (!state_->scenes.count(name)) throw Error("mixer: recompose: unknown scene: " + name);
        if (!idle && (name == state_->transition_scene_name || name == state_->pgm_scene_name))
            throw Error("mixer: recompose: " + name + " is being taken; edit it again after the transition");
    }
    if (std::find(names.begin(), names.end(), state_->pgm_scene_name) != names.end()) {
        if (!state_->pgm_zoom.is_null() && monotonicNs() < state_->pgm_zoom_end_ns)
            throw Error("mixer: recompose: a zoom glides on program; edit it again when it lands");
        if (state_->recompose.state == MixerState::Recompose::State::Pending)
            throw Error("mixer: recompose: the program scene's previous edit has not landed yet");
        const auto& scene = state_->scenes.at(state_->pgm_scene_name);
        // What the slot draws now: the definition kept on air since the redefinition.
        const SceneDefinition drawn = state_->pgmScene();
        auto& slot = state_->pgm_is_slot_a ? state_->slot_a : state_->slot_b;
        const std::string revision = std::to_string(++state_->scene_revision);
        setNodeObject(slot.compositor_name, "composition",
                      {{"layers", compositorLayersFromScene(*state_, scene)},
                       {"active_inputs", toParameters(state_->computeActiveInputsMask(scene))},
                       {"revision", revision}, {"stage_timeout_ms", timeout_ms}, {"keep_on_timeout", true}});
        slot.revision = revision;
        auto& r = state_->recompose;
        r.id += 1;
        r.scene = state_->pgm_scene_name;
        r.revision = revision;
        r.previous = drawn;
        r.deadline_ns = monotonicNs() + (timeout_ms + 500) * 1000000;
        r.state = MixerState::Recompose::State::Pending;
        r.error.clear();
        // The selector follows it (followRecompose) with this graph, also before any take gave it one.
        state_->graph = nodes_;
        state_->pgm_definition = pendingProgram(drawn, scene);
        const auto* pgm = &state_->pgmScene();
        const auto* pvw = state_->pvw_slot_scene.empty() ? nullptr : &state_->scenes.at(state_->pvw_slot_scene);
        publishSourceRoutes(state_->pgm_is_slot_a ? pgm : pvw, state_->pgm_is_slot_a ? pvw : pgm);
        logstream << "mixer: recomposing program scene " << r.scene << " as revision " << revision;
    }
    if (idle && !state_->pvw_slot_stale.empty() &&
            std::find(names.begin(), names.end(), state_->pvw_slot_stale) != names.end()) {
        const std::string scene = state_->pvw_slot_stale;
        loadSceneIntoSlot(!state_->pgm_is_slot_a, scene);
    }
}

void MixerOrchestrator::followRecompose(const std::vector<const av::VideoFrame*>& frames) {
    auto& r = state_->recompose;
    if (r.state != MixerState::Recompose::State::Pending ||
            state_->transition_mode != MixerState::TransitionMode::Idle)
        return;   // a take on its way supersedes it when it lands (completeTransition)
    const auto* frame = frames.at(state_->pgmSourceSwitcherIndex());
    const auto* tag = frame && hasVideoData(*frame) ? av_dict_get(frame->raw()->metadata, "avp.mixer.scene", nullptr, 0) : nullptr;
    const bool landed = tag && r.revision == tag->value;
    if (!landed && monotonicNs() < r.deadline_ns) return;
    const auto* pvw = state_->pvw_slot_scene.empty() ? nullptr : &state_->scenes.at(state_->pvw_slot_scene);
    if (landed) {
        state_->pgm_definition.reset();
        r.state = MixerState::Recompose::State::Applied;
    } else {
        // The slot kept the previous layout (keep_on_timeout): so do the routes.
        state_->pgm_definition = r.previous;
        r.state = MixerState::Recompose::State::Failed;
        r.error = "the scene's new inputs sent no frame in time; program keeps the previous layout";
    }
    r.previous.reset();
    const auto* pgm = &state_->pgmScene();
    try {
        publishSourceRoutes(state_->pgm_is_slot_a ? pgm : pvw, state_->pgm_is_slot_a ? pvw : pgm);
    } catch (const std::exception& e) {
        logstream << "mixer: recompose routes: " << e.what();
    }
    logstream << "mixer: recompose of " << r.scene << " " << r.name();
}

bool MixerOrchestrator::canPrewarmScene(const SceneDefinition& scene) const {
    if (!scene.routes.empty() || !scene.controls.empty()) return false;
    for (const auto& [name, layout] : scene.sources) {
        const auto source = state_->sources.find(name);
        if (source == state_->sources.end() || source->second.routed) return false;
    }
    return !scene.sources.empty();
}

void MixerOrchestrator::prewarmCuts(const std::vector<std::string>& scenes) {
    std::lock_guard<std::mutex> lock(state_->mutex);
    ensureIdle();
    SourceMask mask;
    for (const auto& name : scenes) {
        const auto scene = state_->scenes.find(name);
        if (scene == state_->scenes.end() || !canPrewarmScene(scene->second))
            throw Error("mixer.prewarm: scenes require fixed sources without routes or controls: " + name);
        mask |= state_->computeActiveInputsMask(scene->second);
    }
    for (const auto& slot : {state_->slot_a, state_->slot_b}) {
        const auto node = nodes_->node(slot.compositor_name);
        if (!node->node() || !node->parameters().contains("fps"))
            throw Error("mixer.prewarm: requires created clocked compositors");
    }
    for (const auto& slot : {state_->slot_a, state_->slot_b})
        setNodeObject(slot.compositor_name, "prewarm_inputs", toParameters(mask));
    state_->prewarm_cut_scenes = {scenes.begin(), scenes.end()};
    state_->prewarm_source_mask = mask;
    const auto* pgm = &state_->pgmScene();
    const auto* pvw = state_->pvw_slot_scene.empty() ? nullptr : &state_->scenes.at(state_->pvw_slot_scene);
    publishSourceRoutes(state_->pgm_is_slot_a ? pgm : pvw, state_->pgm_is_slot_a ? pvw : pgm);
}

void MixerOrchestrator::publishSourceRoutes(const SceneDefinition* scene_a, const SceneDefinition* scene_b) {
    auto tables = currentRouterTables(*state_);
    setRoutedSlotInTables(*state_, tables, true, scene_a);
    setRoutedSlotInTables(*state_, tables, false, scene_b);
    for (const auto& [name, source] : state_->sources) {
        if (!source.routed) {
            const uint32_t outputs = sourceOutputsForScenes(*state_, name, source, scene_a, scene_b);
            publishRuntimeObject(source.otm_node_name, "outputs", outputs);
            // Whether a slot takes this source's frames, for a producer that works only while
            // something draws it: a flattened scene's node lists this among its consumers.
            InstanceSharedObjects<avp::mixer::FrameSubscription>::get(
                nodes_->instanceData(), avp::mixer::slotDemandName(source.otm_node_name))->enable(outputs != 0);
        }
    }
    for (const auto& [router, routes] : tables) {
        publishRuntimeObject(router, "routes", routesToParameters(routes));
        state_->router_routes[router] = routes;
    }
}

void MixerOrchestrator::initializeRoutedRoutes() {
    std::lock_guard<std::mutex> lock(state_->mutex);
    for (const auto& [router_name, expected_count] : state_->router_output_counts) {
        const int actual_count = routerOutputCount(nodes_, router_name);
        if (expected_count != actual_count) {
            throw Error("mixer.init_routes: router " + router_name + " expected output count " +
                        std::to_string(expected_count) + " but node dst has " +
                        std::to_string(actual_count));
        }
        ensureRouteTableSize(*state_, router_name);
    }
    if (state_->pgm_scene_name.empty() || !state_->scenes.count(state_->pgm_scene_name))
        return;
    const auto* scene = &state_->pgmScene();
    publishSourceRoutes(state_->pgm_is_slot_a ? scene : nullptr, state_->pgm_is_slot_a ? nullptr : scene);
}

void MixerOrchestrator::switchProgramSelector(bool new_pgm_is_slot_a) {
    setNodeObject(state_->source_switcher_name, "active",
                  Parameters(new_pgm_is_slot_a ? 0 : 1));
}

void MixerOrchestrator::emitTransitionEnded(const SceneDefinition& scene, int64_t pts_ns) {
    if (state_->audio_router_node_name.empty()) return;
    Parameters sources = Parameters::array();
    for (const auto& kv : scene.sources)
        sources.push_back(kv.first);
    const char* kind = state_->takeKind();
    try {
        setNodeObject(state_->audio_router_node_name, "transition_ended",
                      {{"output", "program"},
                       {"kind", kind && *kind ? kind : "cut"},
                       {"sources", sources},
                       {"pts", pts_ns}});
    } catch (const std::exception& e) {
        logstream << "mixer: transition_ended failed: " << e.what();
    }
}

void MixerOrchestrator::applyPostTransitionRouting(bool new_pgm_is_slot_a,
                                                   const SceneDefinition& scene,
                                                   bool picture_changed, int64_t pts_ns) {
    const SourceMask active = state_->computeActiveInputsMask(scene);
    const auto& new_slot = new_pgm_is_slot_a ? state_->slot_a : state_->slot_b;
    const auto& old_slot = new_pgm_is_slot_a ? state_->slot_b : state_->slot_a;
    emitTransitionEnded(scene, pts_ns);

    // The encoder must not make the receiver wait for the next periodic keyframe:
    // a cut changes the whole picture, and a P-frame carrying it can exceed what
    // the receiver can recover from. The node coalesces bursts into one keyframe.
    if (picture_changed && !state_->keyframe_node_name.empty()) {
        try {
            setNodeObject(state_->keyframe_node_name, "trigger", Parameters(true));
        } catch (const std::exception& e) {
            logstream << "mixer: keyframe trigger failed: " << e.what();
        }
    }

    publishSourceRoutes(new_pgm_is_slot_a ? &scene : nullptr, new_pgm_is_slot_a ? nullptr : &scene);

    setNodeObject(new_slot.post_otm_name, "outputs", Parameters(1u));
    setNodeObject(old_slot.post_otm_name, "outputs", Parameters(0u));
    setNodeObject(new_slot.compositor_name, "active_inputs", toParameters(active));
    setNodeObject(old_slot.compositor_name, "active_inputs", Parameters(0u));
}

void MixerOrchestrator::loadSceneIntoSlot(bool is_slot_a, const std::string& scene_name, bool warm_cut) {
    auto& scene = state_->scenes.at(scene_name);
    auto& slot = is_slot_a ? state_->slot_a : state_->slot_b;
    // Only frames carrying the new composition revision can complete this take.
    // The compositor resets stale input on its own render thread.
    state_->pvw_slot_scene.clear();

    // A move being prepared draws both scenes: the slot takes the inputs and routes of both.
    std::optional<SceneDefinition> together;
    if (!state_->pending_move.is_null()) {
        std::string why;
        together = moveUnionScene(state_->pgmScene(), scene, why);
        if (!together) throw Error("mixer: move: " + why);
    }
    const SceneDefinition& drawn = together ? *together : scene;
    const SourceMask active_mask = state_->computeActiveInputsMask(drawn);
    slot.revision = std::to_string(++state_->scene_revision);
    Parameters composition = {
        {"layers", compositorLayersFromScene(*state_, scene)},
        {"active_inputs", toParameters(active_mask)}, {"revision", slot.revision},
        {"warm", warm_cut && state_->prewarm_cut_scenes.count(scene_name) && canPrewarmScene(scene)}};
    if (!state_->pending_zoom.is_null()) composition["zoom"] = state_->pending_zoom;   // the cut being prepared
    if (!state_->pending_move.is_null()) composition["move"] = state_->pending_move;   // the move being prepared
    setNodeObject(slot.compositor_name, "composition", composition);

    const auto* pgm = &state_->pgmScene();
    publishSourceRoutes(is_slot_a ? &drawn : pgm, is_slot_a ? pgm : &drawn);
    state_->pvw_slot_stale.clear();
    // The incoming scene, which fade/dip/wipe progress reports as its "to"; completeTake emits
    // transition_ended.
    state_->pvw_slot_scene = scene_name;
}

void MixerOrchestrator::applySceneControls(const SceneDefinition& scene) {
    for (const auto& control : scene.controls) {
        setNodeObject(control.node_name, control.key, control.value);
        logstream << "mixer scene control: " << control.node_name << "." << control.key
                  << " -> " << control.value;
    }
}

void MixerOrchestrator::preview(const std::string& scene_name) {
    avp::timeline::mark("preview: " + scene_name);
    std::lock_guard<std::mutex> lock(state_->mutex);
    if (!state_->scenes.count(scene_name))
        throw Error("mixer.preview: unknown scene: " + scene_name);
    if (state_->takeOnAir()) {
        // A preset selection during a transition changes its incoming picture, as on a switcher.
        if (scene_name != state_->transition_scene_name) replacePreset(scene_name);
        return;
    }
    ensureIdle();

    bool pvw_is_slot_a = !state_->pgm_is_slot_a;
    const auto& slot = state_->pvwSlot();

    if (state_->pvw_slot_scene == scene_name) {
        logstream << "mixer preview: scene already loaded in PVW: " << scene_name;
    } else {
        loadSceneIntoSlot(pvw_is_slot_a, scene_name);
    }

    int64_t prep_ms = wallclock.pts();
    setNodeObject(slot.post_otm_name, "outputs", Parameters(1u));
    // Direct transitions also load this slot; only an explicit preview should
    // publish its scene to the control UI and the AUX preview followers.
    state_->publishPreview(scene_name, 0);
    logstream << "mixer preview armed: scene=" << scene_name
              << " slot=" << (pvw_is_slot_a ? 'A' : 'B')
              << " post_otm " << slot.post_otm_name << "->1";
}

}  // namespace avp::mixer
