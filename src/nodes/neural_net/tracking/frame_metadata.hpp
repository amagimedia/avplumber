#pragma once
// The JSON metadata of a frame as the tracking nodes read it: a key's payload, and the camera shot
// record (camera_shot_info) whose transition flag makes them forget their tracks.
#include "../../../util.hpp"

extern "C" {
#include <libavutil/dict.h>
#include <libavutil/frame.h>
}

#include <optional>
#include <string>

namespace tracking_metadata {

/// The payload of `key`: none when the frame has no such key or its value is not JSON.
inline std::optional<Parameters> readJson(const AVFrame* raw, const std::string& key) {
    if (!raw || !raw->metadata || key.empty()) return std::nullopt;
    const AVDictionaryEntry* entry = av_dict_get(raw->metadata, key.c_str(), nullptr, 0);
    if (!entry || !entry->value) return std::nullopt;
    try {
        return Parameters::parse(entry->value);
    } catch (...) {
        return std::nullopt;
    }
}

struct ShotInfo {
    std::string type;           // camera_shot_type, e.g. "wide"
    bool transition = false;    // camera_shot_transition: this frame starts a new shot
};

/// The shot record under `key`: none when it is absent or malformed.
inline std::optional<ShotInfo> readShotInfo(const AVFrame* raw, const std::string& key) {
    auto payload = readJson(raw, key);
    if (!payload) return std::nullopt;
    try {
        return ShotInfo{payload->value("camera_shot_type", std::string()), payload->value("camera_shot_transition", false)};
    } catch (...) {
        return std::nullopt;
    }
}

} // namespace tracking_metadata
