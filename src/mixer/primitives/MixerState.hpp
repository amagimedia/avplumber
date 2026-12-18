#pragma once
#include "../../instance_shared.hpp"
#include "../../util.hpp"
#include <condition_variable>
#include <cstdint>
#include <map>
#include <mutex>
#include <optional>
#include <unordered_map>
#include <unordered_set>
#include <string>
#include <memory>
#include <vector>
#include <atomic>
#include "CutLatencyProbe.hpp"
#include "Lever.hpp"
#include "MonotonicClock.hpp"
#include "source_mask.hpp"
#include "TakeClock.hpp"
#include "../transition_control.hpp"

extern "C" {
#include <libavutil/pixfmt.h>
}

namespace avp::mixer {

class MixerGraph;

struct SceneControl {
    std::string node_name;
    std::string key;
    Parameters value;
};

struct SceneDefinition {
    std::string name;
    /// Logical source name -> compositor layer (see mixer.source input_index).
    std::unordered_map<std::string, Parameters> sources;
    /// Logical routed source name -> router input index selected by this scene.
    std::unordered_map<std::string, int> routes;
    std::vector<SceneControl> controls;
    int width = 1920;
    int height = 1080;

};

struct MixerState : public InstanceShared<MixerState> {
    std::mutex mutex;
    TransitionControl transition_control = transitionControl("cuda");

    struct SourceInfo {
        std::string otm_node_name;          // "otm_cam1"
        int input_index;                    // index within compositor src array (0..kSourceMaskBits-1)
        bool routed = false;
        std::string router_node_name;
        std::string route_output_label_a;
        std::string route_output_label_b;
        int route_output_a = -1;
        int route_output_b = -1;
        /// mixer.source_picture: where the source's picture is 1:1 and its framings' metadata key
        /// (layer_zoom.hpp SourcePicture as JSON); null when undeclared, so no layer zooms.
        Parameters picture;
    };
    std::unordered_map<std::string, SourceInfo> sources;

    std::unordered_map<std::string, SceneDefinition> scenes;
    /// Per scene, the mixer.scene definitions accepted: the mixer's Python reads it back
    /// (mixer_selector "scenes"), as executeCommandsFromString only logs a refused command.
    std::unordered_map<std::string, uint64_t> scene_generations;
    bool scene_definitions_frozen = false;
    /// The mixer's own Python resends every AUX bus's layouts after it redefines a scene
    /// (mixer_selector "scene_definitions"): an AUX compositor created later no longer freezes them.
    bool scene_definitions_owned = false;
    /// A scene redefined while the PVW slot held it: the slot is cold now, and a recompose of the
    /// scene loads it again so the next take stays a warm one.
    std::string pvw_slot_stale;
    /// A live recomposition of the program scene (mixer_selector "recompose", recomposeScenes):
    /// the program slot draws the scene's new definition from the first tick its new inputs are
    /// warm. Until then the program's routes carry both definitions (pgm_definition is their
    /// union), so a layer the edit removes keeps moving until the switch.
    struct Recompose {
        enum class State { None, Pending, Applied, Failed, Superseded };
        uint64_t id = 0;              // counts requests; the Python mixer polls it
        std::string scene;
        std::string revision;         // the program slot's composition revision that completes it
        std::optional<SceneDefinition> previous;   // the definition drawn before, for a failure
        int64_t deadline_ns = 0;      // monotonic: no frame of `revision` by then is a failure
        State state = State::None;
        std::string error;
        const char* name() const {
            switch (state) {
                case State::Pending: return "pending";
                case State::Applied: return "applied";
                case State::Failed: return "failed";
                case State::Superseded: return "superseded";
                default: return "none";
            }
        }
    };
    Recompose recompose;
    std::unordered_set<std::string> prewarm_cut_scenes;
    SourceMask prewarm_source_mask;
    uint32_t sourceOutputMask(const SourceInfo& source, uint32_t requested) const {
        return prewarm_source_mask.test(source.input_index) ? requested | 3u : requested;
    }
    std::unordered_map<std::string, int> router_output_counts;
    std::unordered_map<std::string, std::vector<int>> router_routes;

    bool pgm_is_slot_a = true;
    std::string pgm_scene_name;
    /// The program scene as its slot draws it, when `scenes` holds a newer definition: a
    /// redefinition of the program scene takes effect when that scene is next taken, so the
    /// program's routing follows this one until then.
    std::optional<SceneDefinition> pgm_definition;
    const SceneDefinition& pgmScene() const { return pgm_definition ? *pgm_definition : scenes.at(pgm_scene_name); }
    /// The scene loaded in the PVW slot, "" while the slot is cold (after every completed or
    /// dropped transition: the old program slot's sources are routed away). A take reuses the
    /// slot only for this scene; anything else reloads it, so a swapped preview costs no GPU
    /// time until it is taken.
    std::string pvw_slot_scene;
    /// The preview change feed for the followers (mixer_pvw_follow): the newest change, under
    /// `preview_mutex`, a lock of its own that is never held while any other is taken, so a take
    /// publishes right after switching the selector and a follower wakes on `preview_changed`
    /// while the take's routing still holds `mutex`. Writers hold `mutex` too (`mutex`, then
    /// `preview_mutex`), so either lock is enough to read it; a follower takes `preview_mutex`
    /// alone. `pvw` is the preview as shown to the operator (`mixer.status` `pvw_scene`): what
    /// `mixer.preview` armed, or after a take the scene that just left program (the swap); it
    /// says nothing about the PVW slot's contents, see pvw_slot_scene.
    struct PreviewChange {
        uint64_t revision = 0;
        std::string pvw;           // the preview shown, "" for none
        std::string pgm;           // the program shown beside it (a take: the program it moves to)
        int64_t effective_ns = 0;  // pts (ns, the compositors' monotonic clock) of the first program
                                   // frame that shows the new program; 0: the change is immediate
        int64_t published_ns = 0;  // when it was published (monotonic ns)
        int64_t received_ns = 0;   // when the take that ended in it was received (monotonic ns;
                                   // 0: not a take), for the followers' latency from the command
        std::string kind;          // the take: "cut", "fade", "dip", "wipe", "move"; "" for a preview or a clear
    };
    std::mutex preview_mutex;
    PreviewChange preview;
    std::condition_variable preview_changed;
    std::atomic<int> preview_followers{0};
    /// The last timed preview change every follower (keyed by its node name) applied:
    /// pvw_latency_ms, pgm_latency_ms, pvw_minus_pgm_ms and the rest of the follower's status,
    /// for `mixer.status` `pvw_latency`. Under `preview_mutex`.
    std::map<std::string, Parameters> preview_follow_samples;
    /// Receipt (monotonic ns) of the take command being prepared or running, 0 without one;
    /// publishTakePreview hands it to the followers.
    int64_t take_received_ns = 0;
    /// Layer zoom (layer_zoom.hpp ZoomSpec as JSON). pending_zoom: what the cut being prepared puts
    /// in the destination's composition; take_zoom: the running take's zoom, sent on air by
    /// completeTake when its generation matches; pgm_zoom: the glide on air with its start, until
    /// pgm_zoom_end_ns (monotonic) or the next take. last_zoom: the last zoom request's outcome.
    Parameters pending_zoom, take_zoom, pgm_zoom, last_zoom;
    int64_t pgm_zoom_end_ns = 0;
    /// Move transition (layer_move.hpp MoveSpec as JSON). pending_move: what the move being
    /// prepared puts in the destination's composition, with the inputs and routes of both scenes
    /// (move_plan.hpp); take_move: the running move's; last_move: the last move request's outcome.
    Parameters pending_move, take_move, last_move;
    /// The running take published its preview already (publishTakePreview), so
    /// completeTransition does not publish a second revision.
    bool take_preview_published = false;

    /// Caller holds `mutex`. Shows `scene` ("" clears) as the preview from the program frame at
    /// `effective_ns` (0: now) beside the program `pgm` (the current one when empty), received
    /// as a take of `kind` at `received_ns` (0: not one), and wakes every follower.
    void publishPreview(const std::string& scene, int64_t effective_ns, int64_t received_ns = 0,
                        const std::string& pgm = "", const std::string& kind = "") {
        std::lock_guard<std::mutex> lock(preview_mutex);
        preview = {preview.revision + 1, scene, pgm.empty() ? pgm_scene_name : pgm, effective_ns,
                   monotonicNs(), received_ns, kind};
        preview_changed.notify_all();
    }

    /// Caller holds `mutex`. The running take has switched the program to `new_pgm` from the
    /// frame at `effective_ns` (0: not timed): previews the scene that leaves program (OBS's
    /// "Swap Preview/Program Scenes After Transitioning", always on) or nothing when the take
    /// keeps the program scene, timed for the followers with the take's receipt and kind. Once
    /// per take, right after the selector switch and before its routing,
    /// so the followers start meanwhile; completeTransition publishes for a take that did not.
    void publishTakePreview(const std::string& new_pgm, int64_t effective_ns) {
        publishPreview(pgm_scene_name != new_pgm ? pgm_scene_name : "", effective_ns,
                       take_received_ns, new_pgm, takeKind());
        take_received_ns = 0;
        take_preview_published = true;
    }

    /// Caller holds `mutex`. Program moves to `new_pgm` on slot A or B from the frame at
    /// `effective_ns`; the other slot is cold, and the preview is what publishTakePreview
    /// published (here, for a take that did not). Ends the transition.
    void completeTransition(bool new_pgm_is_slot_a, std::string new_pgm, int64_t effective_ns) {
        if (!take_preview_published) publishTakePreview(new_pgm, effective_ns);
        take_preview_published = false;
        pgm_is_slot_a = new_pgm_is_slot_a;
        pgm_scene_name = std::move(new_pgm);
        pgm_definition.reset();
        pvw_slot_scene.clear();
        pvw_slot_stale.clear();
        // A take that lands while a recomposition waits draws every scene's current definition.
        if (recompose.state == Recompose::State::Pending) {
            recompose.state = Recompose::State::Superseded;
            recompose.previous.reset();
        }
        transition_mode = TransitionMode::Idle;
    }

    /// Caller holds `mutex`. The take being prepared or running is dropped: its receipt and
    /// its publish are forgotten, the preview shown stays. For a take replaced by another,
    /// whose switch publishes the next change (a PVW tile does not blank between takes).
    void forgetTake() {
        take_received_ns = 0;
        take_preview_published = false;
    }

    /// Caller holds `mutex`. A failed take, or one dropped with nothing to follow it: its
    /// preview is cleared, at once.
    void clearTakePreview() {
        forgetTake();
        publishPreview("", 0);
    }

    int fps_num = 30, fps_den = 1;
    /// The compositors' canvas transfer (mixer.init "color"); a dip colour is converted for it.
    AVColorTransferCharacteristic canvas_transfer = AVCOL_TRC_BT709;

    enum class TransitionMode { Idle, Cut, Crossfade, Wipe, Move };
    std::atomic<TransitionMode> transition_mode{TransitionMode::Idle};
    uint64_t timeline_take = 0;   // the take's range on the Nsight timeline (timeline.hpp)
    /// The running take's kind as the followers and transition events report it; "" while idle.
    /// Crossfade with take_dip is "dip", otherwise "fade"; Move is "move".
    const char* takeKind() const {
        switch (transition_mode.load()) {
            case TransitionMode::Cut: return "cut";
            case TransitionMode::Crossfade: return take_dip ? "dip" : "fade";
            case TransitionMode::Wipe: return "wipe";
            case TransitionMode::Move: return "move";
            default: return "";
        }
    }
    std::atomic<uint64_t> transition_generation{0};
    std::string transition_scene_name;
    /// The scene a running take brings to Program, "" while idle: the take loaded its definition,
    /// so mixer.scene refuses to redefine it until the take lands.
    const std::string& sceneBeingTaken() const {
        static const std::string none;
        return transition_mode != TransitionMode::Idle ? transition_scene_name : none;
    }
    // One take, advanced by the selector's input frames. No task queue or
    // timestamped property history; replacing a take replaces this state.
    enum class TakePhase { Ready, Fade, WipeReady, Wipe };
    TakePhase take_phase = TakePhase::Ready;
    std::shared_ptr<MixerGraph> graph;
    int64_t take_deadline_ns = 0;
    /// A take that must not reach program before a given tick (mixer.cut/fade/move "at_show_tick",
    /// for two hosts cutting on the same frame): next_take_not_before_ns is set by the command just
    /// before the take, and only that command's beginTake moves it to take_not_before_ns (local
    /// monotonic ns of that tick's frame); selectProgram holds the take until a ready destination
    /// frame of that tick or later is taken. 0: none.
    int64_t next_take_not_before_ns = 0;
    int64_t take_not_before_ns = 0;
    /// Program's frame of a tick from that one on waits for the destination's (selectProgram)
    /// until this monotonic ns: half a frame from the wait's start. 0: not waiting; -1: a wait
    /// ran out, the take lands late and never waits again.
    int64_t take_tick_wait_until_ns = 0;
    /// The newest destination frame (pts ns) selectProgram saw while the take waited for its tick:
    /// a frame of program's tick already came and went, ready or not, so nothing waits for it.
    int64_t take_tick_destination_ns = 0;
    int64_t take_start_ns = 0;
    int64_t take_duration_ns = 0;
    int64_t wipe_first_ns = 0;
    double wipe_switch_at = kWipeSwitchAt;
    /// The held wipe (mixer.wipe "hold") of take `generation`: its plateau and release are in
    /// take_schedule and the clip player's schedule from its arm on, nothing applies them later, so
    /// a take that replaces it (a new generation) never sees them. Read through wipeHold().
    struct HeldWipe {
        uint64_t generation = 0;   // 0: none
        WipeHold hold;
        int64_t plateau_ns = 0;    // progress reaches hold.at here
        int64_t release_ns = 0;    // and leaves it here
    } held_wipe;
    /// The take on air's hold, or null when it has none (or it was another take's).
    const HeldWipe* wipeHold() const {
        return held_wipe.generation != 0 && held_wipe.generation == transition_generation.load() ? &held_wipe : nullptr;
    }
    bool wipe_switched = false;
    bool destination_ready = false;
    FadeCurve take_curve = FadeCurve::Linear;
    std::optional<std::array<uint8_t, 3>> take_dip;
    // What program shows besides a slot's direct picture: the crossfade compositor (program
    // selector on input 2) or the wipe overlay (wipe selector on input 1). While one is on air
    // a take acts on that transition, as a switcher's CUT and AUTO do, and never starts another.
    bool blend_on_air = false;
    bool wipe_on_air = false;
    // A move on air: program shows the destination slot, which draws the glide (layer_move.hpp).
    bool move_on_air = false;
    bool takeOnAir() const { return blend_on_air || wipe_on_air || move_on_air; }
    // The crossfade on air, kept to re-send its alpha when AUTO pauses or resumes it; for a wipe
    // the lever started, the schedule its clip, its background and its keys follow.
    std::optional<FadeRequest> take_request;
    // Its schedule, each change applying from its floor on (RampHistory): what the lever's wipe
    // clip, its background and the keys read a tick by.
    RampHistory take_schedule;
    /// The take follows `request`: all of it (`whole`), else from the request's floor on.
    void scheduleTake(const FadeRequest& request, bool whole) {
        take_request = request;
        if (whole) take_schedule = RampHistory(rampTimesNs(request));
        else take_schedule.change(rampTimesNs(request));
    }
    // Paused by AUTO pressed again: the mix holds at the program time `take_hold_ns` and both
    // sources keep moving; nothing is captured.
    bool take_paused = false;
    int64_t take_hold_ns = 0;
    // The lever arm (mixer.lever). A crossfade or wipe it started is manual: held at take_lever's
    // progress, as a pause holds, until the lever reaches one of its ends (take_lever_end: the
    // take completes or cancels once the picture got there), or AUTO runs it on from there.
    Lever lever;
    // The take the newest lever position asked for, which a position kept while the lever's end
    // landed starts once it has.
    struct LeverTake {
        double duration_sec = 1;
        FadeCurve curve = FadeCurve::Linear;
        std::optional<std::array<uint8_t, 3>> dip;
        std::string wipe_file;   // empty: a mix
        bool move = false;       // a move instead of a mix (no wipe_file)
        std::string unmatched = "fade";
    } lever_take;
    bool take_manual = false;
    double take_lever = 0;
    LeverEnd take_lever_end = LeverEnd::None;
    int64_t lever_at_ns = 0;    // monotonic time of the last lever position, for the ramp to the next
    int64_t wipe_scrub_delay_ns = 0;   // the clip player's scrub_delay_ms of the lever's wipe
    double take_progress = 0;   // the background transition's progress at the newest program frame
    // The background transition's clock for the downstream keyer's Next Transition keys. Replaced,
    // never edited, so the keyer's render thread reads it without this mutex.
    std::shared_ptr<const TakeClock> take_clock = std::make_shared<const TakeClock>();
    std::shared_ptr<const TakeClock> clock() const { return std::atomic_load(&take_clock); }
    void publishClock(TakeClock clock) { std::atomic_store(&take_clock, std::make_shared<const TakeClock>(clock)); }
    uint64_t scene_revision = 0;


    struct SlotNodes {
        std::string revision;
        std::string compositor_name;   // "comp_a" / "comp_b"
        std::string post_otm_name;     // "otm_scene_a" / "otm_scene_b"
    };
    SlotNodes slot_a, slot_b;
    std::string source_switcher_name;  // "out_sel"
    /// Optional audio-router node (any IInputsObjects impl). Orchestrator and AUX followers
    /// emit transition_ended / transition_progress to this single name; the node maps them to
    /// its own mix model (e.g. multi-bus audio_mixer). To fan out to several consumers or drop
    /// some outputs, point this at a thin IInputsObjects forwarder — see
    /// doc/mixer_audio_follow_video.md.
    std::string audio_router_node_name;
    /// The `from`/`to` source arrays last built for AFV, with the scene names they came from:
    /// a take sends one transition_progress per program frame, all with the same two scenes, and
    /// the names are the whole input, so a change of either rebuilds them (see resolveFadeFromTo).
    /// A scene cannot be redefined while it is being taken, so its contents cannot go stale here.
    std::string afv_from_scene, afv_to_scene;
    Parameters afv_from, afv_to;
    bool afv_sets_valid = false;
    /// Optional force_keyframe node triggered when a transition reaches the output,
    /// so a WebRTC receiver can decode the new picture immediately instead of
    /// waiting for the next periodic keyframe.
    std::string keyframe_node_name;
    std::shared_ptr<avp::mixer::CutLatencyProbe> cut_latency;
    std::string hwaccel_name;          // "@gpu"

    // Static nodes for wipe output path (otm splits mixer_out, selector chooses direct vs overlay)
    std::string wipe_otm_name;         // "otm_final"
    std::string wipe_base_fps_name;    // "wipe_base_fps"
    std::string wipe_selector_name;    // "wipe_sel"

    // Pre-created wipe subgraph. Decoding per take: the group is started at wipe begin and
    // stopped at wipe end. With the clip cache it runs for the life of the graph and a take
    // only arms it (see wipeChainStaysRunning()).
    std::string wipe_group_name;       // "mixer_wipe"
    std::string wipe_input_node_name;  // "wipe_input" (input_rec whose url is set per wipe)
                                       // or the clip_cache player armed with "play"
    /// ClipCache store holding decoded wipe clips ("clips"), reported by mixer.status.
    /// Empty when wipes decode per take.
    std::string wipe_cache_store;
    /// The wipe compositor (mixer_compositor), parked with active_inputs=0 between cached
    /// wipes and armed per take. Required when wipe_cache_store is set.
    std::string wipe_overlay_name;
    /// Cached wipes keep the player group running: no node is created, started or stopped
    /// for a take, so its CUDA allocations and threads never churn under the program.
    bool wipeChainStaysRunning() const { return !wipe_cache_store.empty(); }
    /// mixer.init declared the wipe subgraph; without it there is no wipe.
    bool wipeSubgraph() const {
        return !wipe_otm_name.empty() && !wipe_selector_name.empty() &&
               !wipe_group_name.empty() && !wipe_input_node_name.empty();
    }
    // Edges to flush before each wipe starts and after each wipe stops.
    // Prevents frames from a previous wipe run from bleeding into the next one.
    std::vector<std::string> wipe_flush_edges;

    const SlotNodes& pgmSlot() const { return pgm_is_slot_a ? slot_a : slot_b; }
    const SlotNodes& pvwSlot() const { return pgm_is_slot_a ? slot_b : slot_a; }

    int pgmSourceSwitcherIndex() const { return pgm_is_slot_a ? 0 : 1; }
    int pvwSourceSwitcherIndex() const { return pgm_is_slot_a ? 1 : 0; }
    static constexpr int transSourceSwitcherIndex() { return 2; }

    uint32_t pgmOutputBit() const { return pgm_is_slot_a ? 1u : 2u; }
    uint32_t pvwOutputBit() const { return pgm_is_slot_a ? 2u : 1u; }

    SourceMask computeActiveInputsMask(const SceneDefinition& scene) const {
        SourceMask mask;
        for (const auto& [src_name, layout] : scene.sources) {
            auto it = sources.find(src_name);
            if (it != sources.end())
                mask.set(it->second.input_index);
        }
        return mask;
    }
};

}  // namespace avp::mixer
