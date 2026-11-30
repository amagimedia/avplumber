// Fade state of named scene items (layer_fades.hpp): the map every compositor keeps, whatever it
// draws. A key's state beats its description, reset hands it back, opacity applies at once, a fade
// reversed mid-way continues from where it is, and the same item id in two scenes is two keys.
// A layer of a scene drawn inside another scene's named item (fade_keys) answers to both items;
// its level and opacity are the products of theirs.
//   g++ -std=c++17 -D__STDC_CONSTANT_MACROS -Isrc -Ideps/avcpp/src -Ideps/include $(pkg-config --cflags --libs libavutil)
//     tests/mixer/test_layer_fades.cpp -o /tmp/test_layer_fades   (tests/mixer/test_items.py runs it)
#include "mixer/primitives/layer_fades.hpp"
#include <cassert>
#include <cmath>

void print_stack_trace() {}

using namespace avp::mixer;

static constexpr double kPeriod = 0.02;   // 50 fps
static bool near(double a, double b, double eps = 1e-6) { return std::fabs(a - b) <= eps; }

// X/lt on, X/bug described off at 80 %, Y/lt (the same item id in another scene), an unnamed layer.
static const char *kFlat = R"([
    {"input": 0, "fade_key": "X/lt"},
    {"input": 1, "fade_key": "X/bug", "off": true, "opacity": 0.8},
    {"input": 2, "fade_key": "Y/lt"},
    {"input": 3}])";
// studio/monitor holds scene two_box: two_box/cam on, two_box/cam2 described off; pack drawn
// inline without an id on its item keeps its single key; a plain layer.
static const char *kNested = R"([
    {"input": 0, "fade_keys": [{"key": "studio/monitor"}, {"key": "two_box/cam"}], "opacity": 0.5},
    {"input": 1, "fade_keys": [{"key": "studio/monitor"}, {"key": "two_box/cam2", "off": true}]},
    {"input": 2, "fade_keys": [{"key": "studio/monitor", "off": true}, {"key": "two_box/cam"}]},
    {"input": 3, "fade_key": "pack/bug"},
    {"input": 4}])";

static std::vector<LayerSpec> scene(const char *json = kFlat) { return parseLayersArray(Parameters::parse(json)); }

// The layers' opacities at tick `t`, as the compositor resolves them.
static std::vector<float> at(LayerFades &fades, double t, const char *json = kFlat) {
    auto layers = scene(json);
    fades.advance(t, kPeriod, t);
    fades.resolve(layers);
    std::vector<float> out;
    for (const auto &l : layers) out.push_back(l.opacity);
    return out;
}

static void set(LayerFades &fades, const char *key, bool on, double t) {
    fades.apply({{"key", key}, {"on", on}, {"seconds", 0}}, t);
}

static void description_decides_until_a_command() {
    LayerFades fades;
    auto o = at(fades, 1.0);
    assert(o[0] == 1.f && o[1] == 0.f && o[2] == 1.f && o[3] == 1.f);
    assert(fades.empty() && fades.status().empty());
    o = at(fades, 1.0, kNested);
    assert(near(o[0], 0.5) && o[1] == 0.f && o[2] == 0.f && o[3] == 1.f && o[4] == 1.f);
}

static void a_state_beats_the_description_and_reset_returns_it() {
    LayerFades fades;
    set(fades, "X/bug", true, 1.0);                                         // described off: now on, cut
    set(fades, "X/lt", false, 1.0);                                         // described on: now off; Y/lt is another key
    auto o = at(fades, 1.0);
    assert(o[0] == 0.f && near(o[1], 0.8) && o[2] == 1.f);                  // description opacity still applies
    // A new composition does not touch the map: the same layers parsed again resolve the same.
    o = at(fades, 1.02);
    assert(o[0] == 0.f && near(o[1], 0.8));
    fades.apply({{"key", "X/bug"}, {"reset", true}}, 1.04);
    o = at(fades, 1.04);
    assert(o[0] == 0.f && o[1] == 0.f);
    assert(fades.status().size() == 1 && fades.status()[0].at("key") == "X/lt" && fades.status()[0].at("target") == false);
}

static void opacity_is_instant_and_multiplies() {
    LayerFades fades;
    fades.apply({{"key", "X/lt"}, {"opacity", 0.5}}, 1.0);
    auto o = at(fades, 1.0);
    assert(near(o[0], 0.5) && o[2] == 1.f);
    fades.apply({{"key", "X/bug"}, {"on", true}, {"seconds", 0}, {"opacity", 0.5}}, 1.0);
    o = at(fades, 1.02);
    assert(near(o[1], 0.4));   // 0.8 described x 0.5
}

static void a_fade_runs_on_tick_time_and_reverses_from_where_it_is() {
    LayerFades fades;
    fades.apply({{"key", "X/lt"}, {"on", false}, {"seconds", 0.2}, {"curve", "linear"}}, 1.0);   // 10 ticks
    // The first tick after the command already shows the first step (KeyFade's rule).
    assert(near(at(fades, 1.00)[0], 0.9));
    assert(near(at(fades, 1.02)[0], 0.8));
    assert(near(at(fades, 1.08)[0], 0.5));
    assert(fades.status()[0].at("moving") == true);
    fades.apply({{"key", "X/lt"}, {"on", true}, {"seconds", 0.2}}, 1.09);
    const float back = at(fades, 1.10)[0];
    assert(back > 0.5f && back < 0.7f);          // continues from 0.5, no jump to either end
    assert(at(fades, 1.30)[0] == 1.f);
    assert(fades.status()[0].at("moving") == false);
}

static void an_idle_node_does_not_replay_a_fade() {
    // The command came 2 s before this node drew again: the fade is over, not starting.
    LayerFades fades;
    fades.apply({{"key", "X/lt"}, {"on", false}, {"seconds", 0.5}}, 10.0);
    auto layers = scene();
    fades.advance(5.0, kPeriod, 12.0);   // tick time is its own clock; the command is 2 s old
    fades.resolve(layers);
    assert(layers[0].opacity == 0.f);
}

static void the_outer_item_switches_every_layer_inside_it() {
    LayerFades fades;
    set(fades, "studio/monitor", false, 1.0);
    auto o = at(fades, 1.0, kNested);
    assert(o[0] == 0.f && o[1] == 0.f && o[2] == 0.f && o[3] == 1.f);
    // On again: each inner item's own description decides again (cam2 stays off).
    set(fades, "studio/monitor", true, 1.02);
    o = at(fades, 1.02, kNested);
    assert(near(o[0], 0.5) && o[1] == 0.f && o[2] == 1.f);
    // The inner item on with the outer one on: drawn; the outer off again hides it whatever the inner says.
    set(fades, "two_box/cam2", true, 1.04);
    assert(at(fades, 1.04, kNested)[1] == 1.f);
    set(fades, "studio/monitor", false, 1.06);
    assert(at(fades, 1.06, kNested)[1] == 0.f);
    // Reset of the outer key: back to its description (on for input 1), the inner state kept.
    fades.apply({{"key", "studio/monitor"}, {"reset", true}}, 1.08);
    o = at(fades, 1.08, kNested);
    assert(o[1] == 1.f && o[2] == 0.f);
}

static void nested_levels_and_opacities_multiply() {
    LayerFades fades;
    fades.apply({{"key", "studio/monitor"}, {"on", false}, {"seconds", 1}, {"curve", "linear"}}, 1.0);
    fades.apply({{"key", "two_box/cam"}, {"opacity", 0.5}}, 1.0);
    fades.apply({{"key", "studio/monitor"}, {"opacity", 0.8}}, 1.0);
    at(fades, 1.0, kNested);
    const auto o = at(fades, 1.48, kNested);   // half way out (KeyFade's ramp starts a tick before the command's)
    assert(near(fades.level(scene(kNested)[0]), 0.5, 1e-3));
    assert(near(o[0], 0.5 * 0.5 * 0.8 * 0.5, 1e-3));   // description x cam's x monitor's opacity x level
}

static void identity_is_not_appearance() {
    // A move pairs and reuses tables by appearance.
    auto layers = scene();
    LayerSpec named = layers[3], plain = layers[3];
    named.fade_key = "X/other";
    assert(named == plain);
    plain.off = true;
    assert(!(named == plain));
    auto a = scene(kNested), b = scene(kNested);
    b[0].fade_keys.pop_back();
    b[1].fade_keys.clear();
    assert(a[0] == b[0] && a[1] == b[1]);
}

template <class F> static bool refused(F &&f) {
    try { f(); } catch (const std::exception &) { return true; }
    return false;
}

static void malformed_commands_and_layers_are_refused() {
    LayerFades fades;
    for (const char *bad : {R"({"on": true})", R"({"key": "", "on": true})", R"({"key": "k"})", R"({"key": "k", "on": 1})",
                            R"({"key": "k", "opacity": 1.5})", R"({"key": "k", "on": true, "seconds": -1})",
                            R"({"key": "k", "on": true, "curve": "bounce"})"})
        assert(refused([&] { fades.apply(Parameters::parse(bad), 0); }));
    assert(fades.empty());
    for (const char *bad : {R"([{"opacity": 0}])", R"([{"opacity": 2}])", R"([{"off": 1}])", R"([{"fade_key": 3}])",
                            R"([{"input": 0, "fade_keys": "a/b"}])",
                            R"([{"input": 0, "fade_keys": [{"key": "a/b"}], "fade_key": "a/b"}])",
                            R"([{"input": 0, "fade_keys": [{"key": "a/b"}], "off": true}])",
                            R"([{"input": 0, "fade_keys": [{"key": ""}]}])",
                            R"([{"input": 0, "fade_keys": [{"key": "a/b", "off": 1}]}])",
                            R"([{"input": 0, "fade_keys": ["a/b"]}])"})
        assert(refused([&] { scene(bad); }));
}

int main() {
    description_decides_until_a_command();
    a_state_beats_the_description_and_reset_returns_it();
    opacity_is_instant_and_multiplies();
    a_fade_runs_on_tick_time_and_reverses_from_where_it_is();
    an_idle_node_does_not_replay_a_fade();
    the_outer_item_switches_every_layer_inside_it();
    nested_levels_and_opacities_multiply();
    identity_is_not_appearance();
    malformed_commands_and_layers_are_refused();
    return 0;
}
