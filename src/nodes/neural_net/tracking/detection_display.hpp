#pragma once
// The debug view's steady boxes: a detections payload per frame in, the same payload out with each
// tracked box smoothed, shown only once it has been seen a few times, held through short gaps, and
// its label changed only when a new one keeps coming. Drawn as they come, tracker boxes jitter at
// the frame rate, blink on the frames a detector skips, and near-tie classes flip colour every
// sample. One filter serves every sport: the hoop, the tennis activity boxes and the players are
// the same filter with other settings. Nothing here feeds tracking or framing: debug drawing only.
#include <json.hpp>

#include <array>
#include <cmath>
#include <deque>
#include <optional>
#include <string>
#include <utility>
#include <vector>

namespace avp {

class DetectionDisplay {
public:
    struct Config {
        double alpha = 0.70;            // share of a sighting's error the shown box takes
        double beta = 0.12;             // share of it the box's per-corner velocity takes; 0: no velocity,
                                        // a held box stays where it was last seen
        int min_observations = 3;       // a track is shown from this sighting on
        int hold_frames = 3;            // unseen frames a track, or the untracked boxes, stay shown
        int label_switch_samples = 1;   // labelled sightings in a row a different label needs
        std::string placeholder_label;  // shown until a track's first labelled sighting; empty: none
        bool show_untracked = false;    // detections without a track id (a hoop detector's) are shown,
                                        // and held while the key is absent; else dropped, as a tracker's
                                        // unmatched one-frame boxes (track_id -1) should be
        int trail_frames = 0;           // > 0: trail() holds the centres of the most confident fresh
                                        // detection over the last this many sightings (a ball's path)
        double trail_min_conf = 0.0;    // a sighting below this confidence is no trail point
        double trail_max_step = 0.0;    // > 0: a longer jump between two points starts the trail again
    };

    explicit DetectionDisplay(Config config) : config_(std::move(config)) {}

    void reset() {
        tracks_.clear();
        untracked_ = nlohmann::json::array();
        untracked_age_ = 0;
        trail_.clear();
        trail_gap_ = 0;
    }

    /// The trail payload: the fields of the last payload seen and `trail`, the points from oldest to
    /// newest (empty without trail_frames). A frame without a fresh sighting adds none; more than
    /// hold_frames of them in a row clear it.
    nlohmann::json trail() const {
        nlohmann::json out = fields_.is_object() ? fields_ : nlohmann::json::object();
        auto& points = out["trail"] = nlohmann::json::array();
        for (const auto& point : trail_) points.push_back({point[0], point[1]});
        return out;
    }

    /// The display payload of one frame. `payload` is the frame's detections payload, null when the
    /// frame does not carry the key (a detector that skips frames leaves it off). `shot_changed`
    /// forgets every track first. The other fields of the last payload seen (coordinate space,
    /// model size) are kept on the output, so held boxes stay where they were drawn.
    nlohmann::json update(const nlohmann::json* payload, bool shot_changed) {
        if (shot_changed) reset();
        std::vector<std::pair<std::string, const nlohmann::json*>> observed;
        nlohmann::json untracked_now = nlohmann::json::array();
        if (payload && payload->is_object()) {
            fields_ = *payload;
            fields_.erase("detections");
            auto list = payload->find("detections");
            if (list != payload->end() && list->is_array()) {
                for (const auto& det : *list) {
                    if (!det.is_object() || !boxOf(det)) continue;
                    if (auto key = trackKey(det)) observed.emplace_back(*key, &det);
                    else if (config_.show_untracked) untracked_now.push_back(det);
                }
            }
        }

        for (const auto& [key, det] : observed) observe(key, *det);
        for (auto it = tracks_.begin(); it != tracks_.end();) {
            if (it->observed) {
                it->observed = false;
                ++it;
            } else if (++it->missed > config_.hold_frames) {
                it = tracks_.erase(it);
            } else {
                for (size_t i = 0; i < 4; ++i) it->box[i] += it->velocity[i];
                ++it;
            }
        }
        if (config_.trail_frames > 0) extendTrail(observed, untracked_now);
        if (payload) {
            untracked_ = std::move(untracked_now);
            untracked_age_ = 0;
        } else if (++untracked_age_ > config_.hold_frames) {
            untracked_ = nlohmann::json::array();
        }

        nlohmann::json out = fields_.is_object() ? fields_ : nlohmann::json::object();
        auto& shown = out["detections"] = nlohmann::json::array();
        for (const auto& track : tracks_) {
            if (track.seen < config_.min_observations) continue;
            nlohmann::json det = track.last;
            det.erase("predicted_xyxy");
            det["xyxy"] = {track.box[0], track.box[1], track.box[2], track.box[3]};
            det["display_held"] = track.missed > 0;
            const std::string& label = track.label.empty() ? config_.placeholder_label : track.label;
            if (!label.empty()) det["label"] = label;
            shown.push_back(std::move(det));
        }
        for (auto det : untracked_) {
            auto box = boxOf(det);
            det["xyxy"] = {(*box)[0], (*box)[1], (*box)[2], (*box)[3]};
            det["display_held"] = untracked_age_ > 0;
            shown.push_back(std::move(det));
        }
        return out;
    }

private:
    using Box = std::array<double, 4>;

    struct Track {
        std::string key;
        Box box{};
        Box velocity{};
        int seen = 0;
        int missed = 0;
        bool observed = false;
        nlohmann::json last;        // the last sighting: every field but the box is shown as it came
        std::string label;
        std::string pending;
        int pending_count = 0;
    };

    static std::optional<Box> boxFrom(const nlohmann::json& value) {
        if (!value.is_array() || value.size() != 4) return std::nullopt;
        Box box{};
        for (size_t i = 0; i < 4; ++i) {
            if (!value[i].is_number()) return std::nullopt;
            box[i] = value[i].get<double>();
        }
        return box;
    }

    /// The tracker's own filtered rectangle where there is one: switching between it and the raw
    /// detection on the frames a detector skips makes widths pulse at the frame rate.
    static std::optional<Box> boxOf(const nlohmann::json& det) {
        for (const char* field : {"predicted_xyxy", "xyxy", "bbox"}) {
            auto value = det.find(field);
            if (value == det.end()) continue;
            if (auto box = boxFrom(*value)) return box;
        }
        return std::nullopt;
    }

    static const nlohmann::json* firstOf(const nlohmann::json& det, std::initializer_list<const char*> fields) {
        for (const char* field : fields) {
            auto value = det.find(field);
            if (value != det.end() && !value->is_null()) return &*value;
        }
        return nullptr;
    }

    static std::string text(const nlohmann::json& value) {
        return value.is_string() ? value.get<std::string>() : value.dump();
    }

    static std::optional<std::string> trackKey(const nlohmann::json& det) {
        const auto* id = firstOf(det, {"track_id", "bytetrack_id", "id"});
        if (!id || !(id->is_number_integer() || id->is_string())) return std::nullopt;
        const std::string id_text = text(*id);
        if (id_text.empty() || id_text == "-1") return std::nullopt;
        const auto* epoch = firstOf(det, {"track_epoch", "bytetrack_epoch"});
        return (epoch ? text(*epoch) : std::string("0")) + "/" + id_text;
    }

    void observe(const std::string& key, const nlohmann::json& det) {
        const Box measured = *boxOf(det);
        Track* track = nullptr;
        for (auto& candidate : tracks_) {
            if (candidate.key == key) track = &candidate;
        }
        if (!track) {
            tracks_.push_back(Track{key, measured, {}, 0, 0, false, {}, {}, {}, 0});
            track = &tracks_.back();
        } else {
            for (size_t i = 0; i < 4; ++i) {
                const double predicted = track->box[i] + track->velocity[i];
                const double error = measured[i] - predicted;
                track->box[i] = predicted + config_.alpha * error;
                track->velocity[i] += config_.beta * error;
            }
        }
        ++track->seen;
        track->missed = 0;
        track->observed = true;
        track->last = det;
        auto label = det.find("label");
        if (label != det.end() && label->is_string()) relabel(*track, label->get<std::string>());
    }

    void relabel(Track& track, const std::string& label) {
        if (track.label.empty() || track.label == label) {
            track.label = label;
            track.pending.clear();
            track.pending_count = 0;
            return;
        }
        if (label == track.pending) ++track.pending_count;
        else {
            track.pending = label;
            track.pending_count = 1;
        }
        if (track.pending_count >= config_.label_switch_samples) {
            track.label = label;
            track.pending.clear();
            track.pending_count = 0;
        }
    }

    static double confOf(const nlohmann::json& det) {
        auto conf = det.find("conf");
        return conf != det.end() && conf->is_number() ? conf->get<double>() : 1.0;
    }

    /// Adds the centre of this frame's most confident sighting (tracked or not) to the trail.
    void extendTrail(const std::vector<std::pair<std::string, const nlohmann::json*>>& observed,
                     const nlohmann::json& untracked) {
        const nlohmann::json* best = nullptr;
        auto consider = [&](const nlohmann::json& det) {
            if (confOf(det) >= config_.trail_min_conf && (!best || confOf(det) > confOf(*best))) best = &det;
        };
        for (const auto& item : observed) consider(*item.second);
        for (const auto& det : untracked) consider(det);
        if (!best) {
            if (++trail_gap_ > config_.hold_frames) trail_.clear();
            return;
        }
        const Box box = *boxOf(*best);
        const std::array<double, 2> point{(box[0] + box[2]) / 2.0, (box[1] + box[3]) / 2.0};
        if (!trail_.empty() && config_.trail_max_step > 0 &&
            std::hypot(point[0] - trail_.back()[0], point[1] - trail_.back()[1]) > config_.trail_max_step) {
            trail_.clear();
        }
        trail_gap_ = 0;
        trail_.push_back(point);
        while ((int)trail_.size() > config_.trail_frames) trail_.pop_front();
    }

    Config config_;
    std::vector<Track> tracks_;     // in the order they were first seen: the draw order
    nlohmann::json untracked_ = nlohmann::json::array();
    int untracked_age_ = 0;
    nlohmann::json fields_ = nlohmann::json::object();
    std::deque<std::array<double, 2>> trail_;
    int trail_gap_ = 0;
};

} // namespace avp
