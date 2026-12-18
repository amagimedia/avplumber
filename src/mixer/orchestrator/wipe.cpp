#include "internal.hpp"
#include "../primitives/ClipScrub.hpp"
#include "../../nodes/clip_cache/ClipCache.hpp"

namespace avp::mixer {

void MixerOrchestrator::wipe(const std::string& scene_name, const std::string& wipe_file, double duration_sec,
                             double switch_at, std::optional<WipeHold> hold) {
    if (!std::isfinite(duration_sec) || duration_sec <= 0) throw Error("mixer: invalid wipe duration");
    if (!(switch_at > 0 && switch_at < 1)) throw Error("mixer: wipe switch_at must be between 0 and 1");
    if (hold) {
        if (!(hold->at > 0 && hold->at < 1)) throw Error("mixer: wipe hold.at must be between 0 and 1");
        if (!std::isfinite(hold->sec) || hold->sec < 0) throw Error("mixer: wipe hold.sec must be >= 0");
        if (hold->sec == 0) hold.reset();   // no hold: the wipe exactly as without one
    }
    avp::timeline::mark("wipe pressed: " + scene_name);
    const auto check = [&] {
        if (!state_->scenes.count(scene_name)) throw Error("mixer: unknown scene: " + scene_name);
        if (!state_->wipeSubgraph()) throw Error("mixer: wipe requires the wipe subgraph");
    };
    std::string decode_group;
    {
        std::lock_guard<std::mutex> lock(state_->mutex);
        check();
        // Decoding per take plays the clip at its own rate: nothing could hold it, and a wipe ending
        // before the art it must cover does would show that art. Refused, as an uncached clip is.
        if (hold && !state_->wipeChainStaysRunning())
            throw Error("mixer: wipe hold needs the clip cache (mixer.init wipe_cache_store)");
        if (actOnTransitionOnAir(scene_name, MixerState::TransitionMode::Wipe)) return;
        if (!state_->wipeChainStaysRunning()) {
            // Decoding per take, the previous clip's decoder must stop first, which joins its
            // threads. Both selectors take the mutex every frame, so wait without it. A wipe
            // armed but not on air owns that decoder: drop it first, which nothing shows.
            if (state_->transition_mode == MixerState::TransitionMode::Wipe)
                interruptTransition(Interruption::Replaced);
            decode_group = state_->wipe_group_name;
        }
    }
    if (!decode_group.empty()) nodes_->group(decode_group)->stopNodesAndWait();
    std::lock_guard<std::mutex> lock(state_->mutex);
    check();   // another client may have changed the show meanwhile
    if (actOnTransitionOnAir(scene_name, MixerState::TransitionMode::Wipe)) return;
    // A clip the cache does not hold (never loaded, or failed to load whole) is refused
    // before the take begins: Program, Preview and the wipe chain stay as they are.
    if (state_->wipeChainStaysRunning()) {
        const std::string why = InstanceSharedObjects<avp::clipcache::ClipCache>::get(
            nodes_->instanceData(), state_->wipe_cache_store)->unavailable(wipe_file);
        if (!why.empty()) throw Error("mixer: wipe clip unavailable: " + wipe_file + ": " + why);
    }
    armWipe(scene_name, wipe_file, duration_sec, switch_at, hold);
}

void MixerOrchestrator::armWipe(const std::string& scene_name, const std::string& wipe_file,
                                std::optional<double> duration_sec, double switch_at,
                                std::optional<WipeHold> hold) {
    try {
        beginTake(scene_name, MixerState::TransitionMode::Wipe, /*at_staged_tick=*/false);
        state_->wipe_switch_at = switch_at;
        state_->take_received_ns = monotonicNs();
        state_->take_duration_ns = int64_t(duration_sec.value_or(0) * 1000000000);
        state_->take_deadline_ns = monotonicNs() + kWipeReadyTimeoutMs * 1000000;
        state_->take_phase = MixerState::TakePhase::WipeReady;
        resetInputIf(nodes_, state_->wipe_base_fps_name);
        if (state_->wipeChainStaysRunning()) {
            // The clip follows the take's schedule, as a mix's alpha does: the lever's held at its
            // first frame until the lever moves it, AUTO's running from the clip's first tick, so
            // AUTO pressed again holds and resumes a wipe as it does a mix.
            const int64_t now_ms = monotonicNs() / 1000000;
            FadeRequest held{now_ms, 1.0, !state_->pgm_is_slot_a};
            held.time_floor_ms = held.time_ceiling_ms = now_ms;
            state_->scheduleTake(held, true);
            const Parameters player = armWipeChain(wipe_file, rampTimesNs(held));
            state_->wipe_first_ns = av::Timestamp(player.at("start_tick").get<int64_t>(),
                                                  {state_->fps_den, state_->fps_num}).timestamp({1, 1000000000});
            state_->wipe_scrub_delay_ns = player.at("scrub_delay_ns").get<int64_t>();
            if (!duration_sec) {
                // AUTO runs the lever's wipe on at the clip's own rate.
                state_->take_duration_ns = player.at("length_ns").get<int64_t>();
                state_->take_manual = true;
            } else {
                // The player pushes the first tick scrub_delay after it begins, long after this change.
                FadeRequest run{state_->wipe_first_ns / 1000000, *duration_sec, !state_->pgm_is_slot_a};
                run.time_floor_ms = run.start_ms;
                // A hold's plateau and release go now, each to the player and the take alike: the
                // take ends where the picture's exit does (selectWipe), never a hold earlier.
                const std::vector<FadeRequest> changes = heldWipeRequests(run, hold);
                for (const FadeRequest& change : changes) {
                    state_->scheduleTake(change, false);
                    applyTakeSchedule();
                }
                if (changes.size() == 2)
                    state_->held_wipe = {state_->transition_generation.load(), *hold,
                                         *changes.front().time_ceiling_ms * 1000000,
                                         *changes.back().time_floor_ms * 1000000};
            }
        } else {
            // wipe() waited for it unlocked; at once now unless another client's wipe started it.
            nodes_->group(state_->wipe_group_name)->stopNodesAndWait();
            const auto previous = edgeLastTsIfExists(nodes_, edgeNameAt(nodes_, state_->wipe_selector_name, "src", 1));
            state_->wipe_first_ns = previous.isValid() ? previous.timestamp({1, 1000000000}) + 1 : 0;
            startWipeDecode(wipe_file);
        }
        setNodeObject(state_->wipe_otm_name, "outputs", Parameters(3u));
        setNodeObject(state_->wipe_selector_name, "active", Parameters(0));
        // take_duration_ns/take_manual are now at their final value regardless of which branch
        // above ran (explicit duration, lever's clip-length duration, or decode-per-take).
        // Curve is always Linear here: a wipe has no FadeCurve knob of its own (wipe()/armWipe()
        // never take or set state_->take_curve, which stays whatever a previous crossfade left
        // it at) -- its audio progress (selectWipe's rampAt()/linear clamp) is unrelated to
        // fade_curve.hpp's easing and is not itself eased.
        // A held wipe lasts its clip's duration plus the hold; take_duration_ns stays the rate.
        const int64_t hold_ns = state_->wipeHold() ? state_->held_wipe.release_ns - state_->held_wipe.plateau_ns : 0;
        emitTransitionStart("wipe", state_->take_duration_ns + hold_ns, FadeCurve::Linear, state_->take_manual,
                            state_->take_received_ns);
    } catch (...) {
        abortTransition(state_->transition_generation);
        throw;
    }
}

int MixerOrchestrator::selectWipe(const std::vector<const av::VideoFrame*>& frames, int active, int64_t last_ns) {
    // A cut pressed during the wipe keeps the overlay on air until the cut lands (completeTake).
    if (state_->transition_mode != MixerState::TransitionMode::Wipe) return state_->wipe_on_air ? active : 0;
    const auto pts = [&](int input) {
        const auto* frame = frames.at(input);
        return frame && frame->isValid() && frame->pts().isValid()
            ? frame->pts().timestamp({1, 1000000000}) : int64_t(0);
    };
    if (state_->take_phase == MixerState::TakePhase::WipeReady) {
        const auto overlay = pts(1);
        if (state_->destination_ready && overlay > 0 && overlay >= state_->wipe_first_ns) {
            state_->take_start_ns = overlay;
            state_->take_phase = MixerState::TakePhase::Wipe;
            state_->wipe_on_air = true;
            avp::timeline::mark("wipe on air");
            if (state_->take_request) {
                // The keys going with the lever's wipe switch where its background does, both ways.
                // Its clip followed the lever below the switch point (leverTo) and goes on to the
                // lever's position from a tick the program selector has not decided yet.
                startTakeClock(overlay, state_->take_duration_ns, FadeCurve::Linear, state_->wipe_switch_at);
                if (state_->take_manual && state_->take_lever > kLeverWipeArmedAt) moveLever(state_->take_lever, std::nullopt);
                else clampTakeClock();
            }
            return 1;
        }
        return 0;
    }
    // The wipe's progress for the status, as fade.cpp reports a mix's: at the newest direct frame;
    // the lever's (or AUTO running it on) on its schedule. That frame's tick may be out already: the
    // overlay's frame of a tick usually comes first (below).
    const auto direct = pts(0);
    if (direct >= last_ns && direct > 0 && (state_->take_request || state_->take_duration_ns > 0)) {
        state_->take_progress = state_->take_request ? rampAt(state_->take_schedule, direct)
            : std::clamp(double(direct - state_->take_start_ns) / double(state_->take_duration_ns), 0.0, 1.0);
        // Audio crossfades over the wipe at its progress: the clip gives video no alpha to follow.
        if (state_->take_phase == MixerState::TakePhase::Wipe)
            emitTransitionProgress("wipe", state_->take_progress, direct);
    }
    // The overlay's frame of a tick can reach this selector before the direct frame of that tick
    // on every tick (2026-10-15 on the L4 show: wipes completed 3 to 8 s late, when timing jitter
    // let a direct frame through first). The equal tick completes the take without being emitted.
    // The lever's end lands on the frame its ramp reaches, AUTO's where its schedule ends (never
    // while held), or at the end of the clip it decodes per take.
    const bool ran_out = !state_->take_manual && (state_->take_request
        ? rampAt(state_->take_schedule, direct) >= 1.0
        : direct >= state_->take_start_ns + state_->take_duration_ns);
    if (direct > 0 && direct >= last_ns &&
        endTakeAt(direct, state_->wipe_switched && state_->destination_ready, ran_out))
        return direct == last_ns ? -1 : 0;   // completeTake retired the overlay
    return active;
}

void MixerOrchestrator::warmupWipe(const std::string& wipe_file, int64_t timeout_ms) {
    std::string overlay_edge_name;
    av::Timestamp overlay_initial_ts = NOTS;
    uint64_t generation;
    const int64_t t0 = wallclock.pts();
    {
        std::lock_guard<std::mutex> lock(state_->mutex);
        if (!state_->wipeSubgraph())
            throw Error("mixer: wipe warm-up requires the wipe subgraph (see mixer.init)");
        if (state_->wipeChainStaysRunning())
            throw Error("mixer: wipe warm-up is for decoding per take; with the clip cache the wipe "
                        "chain stays running and the clips are preloaded instead");
        if (state_->transition_mode.load() != MixerState::TransitionMode::Idle)
            throw Error("mixer: cannot warm up the wipe during a transition");
        generation = state_->transition_generation.load();
        overlay_edge_name = edgeNameAt(nodes_, state_->wipe_selector_name, "src", 1);
        overlay_initial_ts = edgeLastTsIfExists(nodes_, overlay_edge_name);
        nodes_->group(state_->wipe_group_name)->stopNodesAndWait();
        resetInputIf(nodes_, state_->wipe_base_fps_name);
        startWipeDecode(wipe_file);
        // Feed the overlay's program input as a real wipe would; the selector
        // stays on the direct branch so nothing of this reaches the output.
        setNodeObject(state_->wipe_otm_name, "outputs", Parameters(3u));
    }
    WipeReadyResult ready = waitForWipeOverlayReady(nodes_, overlay_edge_name, overlay_initial_ts,
                                                    state_, generation, timeout_ms);
    {
        std::lock_guard<std::mutex> lock(state_->mutex);
        setNodeObject(state_->wipe_otm_name, "outputs", Parameters(1u));
        stopGroup(state_->wipe_group_name);
        flushWipeEdges();
    }
    logstream << "mixer wipe warm-up: file=" << wipe_file << (ready.ready ? " ready" : " NOT ready")
              << " after " << (wallclock.pts() - t0) << "ms (overlay waited " << ready.waited_ms << "ms)";
    if (!ready.ready)
        throw Error("mixer: wipe warm-up did not produce an overlay frame within " + std::to_string(timeout_ms) + "ms");
}


} // namespace avp::mixer
