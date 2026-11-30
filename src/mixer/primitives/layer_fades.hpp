#pragma once
// Fade state of named scene items: whether each is on, how far its fade has come and its
// opacity, kept by every compositor under the item's name ("<scene>/<item>", LayerSpec::fade_key).
// The state belongs to the scene item, not to the node drawing it: the two scene slots swap
// roles on every take and AUX cells, multiviews and flattened scenes draw the same scenes, so
// each node holds the whole map, whether or not it draws that scene now, and a composition
// change never resets it. One writer (pyplumber/mixer/items.py) sends every node the same
// commands. The envelope is KeyFade, the downstream keys' own. No CUDA and no clock here: the
// caller passes the tick's time and, for commands, the monotonic time.
#include "compositor_layers.hpp"
#include "key_fade.hpp"

#include <map>
#include <optional>
#include <string>
#include <vector>

namespace avp::mixer {

class LayerFades {
    struct Command {
        bool on;
        double seconds;
        FadeCurve curve;
        double at_s;   // monotonic time it arrived
    };
    struct Entry {
        std::optional<KeyFade> fade;   // none: the description decides on or off
        std::optional<Command> command;
        std::optional<float> opacity;
        double level = 1;              // of `fade` at the last advance()
    };
    std::map<std::string, Entry> entries_;

    /// `f(entry or null, described off)` for each key of `layer`: its `fade_keys`, else its
    /// `fade_key` with the layer's `off` (a layer with neither: no key, its own `off`).
    template <class F> void forEachKey(const LayerSpec &layer, F &&f) const {
        const auto find = [&](const std::string &key) {
            const auto it = key.empty() ? entries_.end() : entries_.find(key);
            return it == entries_.end() ? nullptr : &it->second;
        };
        if (layer.fade_keys.empty()) {
            f(find(layer.fade_key), layer.off);
            return;
        }
        for (const auto &ref : layer.fade_keys) f(find(ref.key), ref.off);
    }

public:
    // A node that draws shows a command on its next tick. One that was idle (a scene slot off
    // duty) first sees it whenever it draws again: past this many seconds the fade is taken to
    // have started when the command came, so a scene loaded later does not replay it.
    static constexpr double kLateCommandSeconds = 0.25;

    /// One command, at monotonic time `now_s`:
    ///   {"key", "on": bool, "seconds": s, "curve": name}   fade (or cut, seconds 0) to on or off;
    ///   {"key", "opacity": o}                               0..1, at once;
    ///   {"key", "reset": true}                              forget the key: its description decides.
    /// The first `on` for a key fades from the other state: the writer sends one only for a change,
    /// and `seconds` 0 to bring a node up to date. Throws on a malformed command.
    void apply(const Parameters &command, double now_s) {
        if (!command.is_object() || !command.contains("key") || !command.at("key").is_string())
            throw Error("layer_fades: a command needs a string key");
        const std::string key = command.at("key").get<std::string>();
        if (key.empty()) throw Error("layer_fades: empty key");
        if (command.value("reset", false)) {
            entries_.erase(key);
            return;
        }
        std::optional<Command> fade;
        if (command.contains("on")) {
            if (!command.at("on").is_boolean()) throw Error("layer_fades: on must be a boolean");
            const double seconds = command.value("seconds", 0.);
            if (!(seconds >= 0)) throw Error("layer_fades: seconds must not be negative");
            fade = Command{command.at("on").get<bool>(), seconds,
                           parseFadeCurve(command.value("curve", std::string("linear"))), now_s};
        }
        std::optional<float> opacity;
        if (command.contains("opacity")) {
            if (!command.at("opacity").is_number()) throw Error("layer_fades: opacity must be a number");
            opacity = command.at("opacity").get<float>();
            if (!(*opacity >= 0.f && *opacity <= 1.f)) throw Error("layer_fades: opacity must be within 0..1");
        }
        if (!fade && !opacity) throw Error("layer_fades: a command needs on, opacity or reset");
        Entry &entry = entries_[key];
        if (fade) entry.command = fade;
        if (opacity) entry.opacity = opacity;
    }

    /// Once per drawn tick, before resolve(): starts the fades commanded since the last tick and
    /// steps the running ones to the tick at `t_s` (non-decreasing; `period_s` one tick).
    void advance(double t_s, double period_s, double now_s) {
        for (auto &[key, entry] : entries_) {
            if (entry.command) {
                const Command c = *std::exchange(entry.command, std::nullopt);
                if (!entry.fade) entry.fade.emplace(!c.on);
                const double late = now_s - c.at_s;
                entry.fade->retarget(c.on, c.seconds, c.curve, late > kLateCommandSeconds ? t_s - late : t_s, period_s);
            }
            if (entry.fade) entry.level = entry.fade->level(t_s);
        }
    }

    /// The level of `layer` now: per key, its description's (`off`: 0, else 1) unless the key has
    /// a state; the product over its keys (`fade_keys`: it is drawn inside a scene's named item).
    double level(const LayerSpec &layer) const {
        double level = 1;
        forEachKey(layer, [&](const Entry *entry, bool off) { level *= entry && entry->fade ? entry->level : off ? 0. : 1.; });
        return level;
    }

    /// Each layer's opacity becomes description opacity x its keys' opacities x its level. A layer
    /// at 0 stays in the list (a move may still pair it); the caller leaves it out of the draw.
    void resolve(std::vector<LayerSpec> &layers) const {
        for (LayerSpec &layer : layers) {
            float opacity = 1.f;
            forEachKey(layer, [&](const Entry *entry, bool) { opacity *= entry && entry->opacity ? *entry->opacity : 1.f; });
            layer.opacity = float(layer.opacity * opacity * level(layer));
        }
    }

    bool empty() const { return entries_.empty(); }

    /// [{key, level, target, opacity, moving}]: `target` is absent while the description decides.
    Parameters status() const {
        Parameters rows = Parameters::array();
        for (const auto &[key, entry] : entries_) {
            Parameters row = {{"key", key}, {"opacity", entry.opacity ? *entry.opacity : 1.f},
                              {"moving", entry.command.has_value() || (entry.fade && entry.fade->moving())}};
            if (entry.command) row["target"] = entry.command->on;
            else if (entry.fade) row["target"] = entry.fade->target();
            if (entry.fade) row["level"] = entry.level;
            rows.push_back(std::move(row));
        }
        return rows;
    }
};

}  // namespace avp::mixer
