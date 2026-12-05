// detection_display: detections payloads made steady for the debug view (detection_display.hpp),
// each written under another key of the same frame. One node serves every payload of a camera
// (players, hoop, activity), so a camera's debug view costs one node and the shot record is read
// once a frame. The payloads it reads are left as they are.
#include "../../node_common.hpp"
#include "detection_display.hpp"
#include "frame_metadata.hpp"

#include <memory>
#include <string>
#include <vector>

class DetectionDisplayNode : public NodeSISO<av::VideoFrame, av::VideoFrame>, public IInputReset, public ReportsFinishByFlag {
    struct Display {
        std::string in_key;
        std::string out_key;
        avp::DetectionDisplay filter;
        std::string trail_key;      // empty: no trail
    };
    std::vector<Display> displays_;
    std::string shot_key_ = "camera_shot_info";

    void resetAll() {
        for (auto& display : displays_) display.filter.reset();
    }

    static Display parseDisplay(const Parameters& params) {
        if (!params.is_object()) throw Error("detection_display: every entry of displays must be an object");
        Display display{params.value("metadata_key_in", std::string()), params.value("metadata_key_out", std::string()),
                        avp::DetectionDisplay({}), params.value("trail_metadata_key_out", std::string())};
        if (display.in_key.empty() || display.out_key.empty() || display.in_key == display.out_key) {
            throw Error("detection_display: metadata_key_in and metadata_key_out are required and must differ");
        }
        avp::DetectionDisplay::Config config;
        config.alpha = params.value("alpha", config.alpha);
        config.beta = params.value("beta", config.beta);
        config.min_observations = params.value("min_observations", config.min_observations);
        config.hold_frames = params.value("hold_frames", config.hold_frames);
        config.label_switch_samples = params.value("label_switch_samples", config.label_switch_samples);
        config.placeholder_label = params.value("placeholder_label", config.placeholder_label);
        config.show_untracked = params.value("show_untracked", config.show_untracked);
        config.trail_frames = params.value("trail_frames", config.trail_frames);
        config.trail_min_conf = params.value("trail_min_conf", config.trail_min_conf);
        config.trail_max_step = params.value("trail_max_step", config.trail_max_step);
        if (!(config.alpha > 0 && config.alpha <= 1) || config.beta < 0 || config.min_observations < 1 ||
            config.hold_frames < 0 || config.label_switch_samples < 1) {
            throw Error("detection_display: needs 0 < alpha <= 1, beta >= 0, min_observations >= 1, "
                        "hold_frames >= 0 and label_switch_samples >= 1");
        }
        if (display.trail_key.empty() != (config.trail_frames <= 0) || config.trail_frames < 0 ||
            config.trail_max_step < 0 || display.trail_key == display.in_key || display.trail_key == display.out_key) {
            throw Error("detection_display: trail_metadata_key_out and trail_frames > 0 go together, "
                        "and the trail key differs from metadata_key_in and metadata_key_out");
        }
        display.filter = avp::DetectionDisplay(config);
        return display;
    }

public:
    using NodeSISO<av::VideoFrame, av::VideoFrame>::NodeSISO;

    bool consumeEofIfPresent() override { return false; }

    void resetInput() override { resetAll(); }

    void process() override {
        av::VideoFrame frm = this->source_->get();
        if (isEofMarker(frm)) {
            resetAll();
            this->sink_->put(frm);
            this->finished_ = true;
            return;
        }
        if (!frm) return;
        const AVFrame* raw = frm.raw();
        const auto shot = tracking_metadata::readShotInfo(raw, shot_key_);
        const bool cut = shot && shot->transition;
        for (auto& display : displays_) {
            const auto payload = tracking_metadata::readJson(raw, display.in_key);
            const auto shown = display.filter.update(payload ? &*payload : nullptr, cut);
            av_dict_set(&frm.raw()->metadata, display.out_key.c_str(), shown.dump().c_str(), 0);
            if (!display.trail_key.empty()) {
                av_dict_set(&frm.raw()->metadata, display.trail_key.c_str(), display.filter.trail().dump().c_str(), 0);
            }
        }
        this->sink_->put(frm);
    }

    static std::shared_ptr<DetectionDisplayNode> create(NodeCreationInfo& nci) {
        const Parameters& params = nci.params;
        auto r = NodeSISO<av::VideoFrame, av::VideoFrame>::template createCommon<DetectionDisplayNode>(nci.edges, params);
        r->auto_eof_ = false;
        r->shot_key_ = params.value("shot_metadata_key", r->shot_key_);
        if (!params.contains("displays") || !params["displays"].is_array() || params["displays"].empty()) {
            throw Error("detection_display: displays must be a non-empty array");
        }
        for (const auto& entry : params["displays"]) {
            Display display = parseDisplay(entry);
            auto written = [](const Display& d) {
                std::vector<std::string> keys{d.out_key};
                if (!d.trail_key.empty()) keys.push_back(d.trail_key);
                return keys;
            };
            for (const auto& other : r->displays_) {
                for (const auto& mine : written(display)) {
                    for (const auto& theirs : written(other)) {
                        if (mine == theirs || mine == other.in_key || theirs == display.in_key) {
                            throw Error("detection_display: a display writes a key another display reads or writes");
                        }
                    }
                }
            }
            r->displays_.push_back(std::move(display));
        }
        return r;
    }
};

DECLNODE(detection_display, DetectionDisplayNode)
