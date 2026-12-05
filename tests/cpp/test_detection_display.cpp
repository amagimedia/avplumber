// DetectionDisplay: the debug view's steady boxes, from a detections payload per frame.
// The expected values are those of the sports reframer's Python display classes it replaces
// (PlayerDisplayStabilizer, TennisPlayerDisplay, HoopDisplay's hold), worked by hand.
#include "nodes/neural_net/tracking/detection_display.hpp"
#include <cassert>
#include <cmath>
#include <iostream>

using nlohmann::json;
using avp::DetectionDisplay;

static bool near(double a, double b) { return std::fabs(a - b) < 1e-9; }

static void expectBox(const json& det, double x1, double y1, double x2, double y2) {
    const auto& b = det.at("xyxy");
    if (!(near(b[0], x1) && near(b[1], y1) && near(b[2], x2) && near(b[3], y2))) {
        std::cerr << "box " << b << " != [" << x1 << "," << y1 << "," << x2 << "," << y2 << "]\n";
        assert(false);
    }
}

static json one(json det) { return json{{"coord_space", "model"}, {"model_width", 640}, {"detections", json::array({det})}}; }

static json player(int id, double x1, double x2) {
    return json{{"track_id", id}, {"label", "Player"}, {"conf", 0.9}, {"xyxy", {x1, 0, x2, 10}}};
}

int main() {
    // Players: alpha 0.70, beta 0.12, shown from the 3rd sighting, coasted 3 frames.
    {
        DetectionDisplay d({0.70, 0.12, 3, 3, 1, ""});
        auto p1 = one(player(5, 0, 10));
        assert(d.update(&p1, false)["detections"].empty());
        auto p2 = one(player(5, 10, 20));
        assert(d.update(&p2, false)["detections"].empty());
        auto p3 = one(player(5, 20, 30));
        auto o3 = d.update(&p3, false);
        assert(o3["coord_space"] == "model" && o3["model_width"] == 640);
        assert(o3["detections"].size() == 1);
        expectBox(o3["detections"][0], 16.46, 0, 26.46, 10);
        assert(o3["detections"][0]["display_held"] == false);
        assert(o3["detections"][0]["track_id"] == 5 && o3["detections"][0]["label"] == "Player");
        // Unseen: coasts on its velocity (2.616 px a frame) for 3 frames, then goes.
        auto empty = json{{"coord_space", "model"}, {"model_width", 640}, {"detections", json::array()}};
        auto o4 = d.update(&empty, false);
        assert(o4["detections"].size() == 1);
        expectBox(o4["detections"][0], 19.076, 0, 29.076, 10);
        assert(o4["detections"][0]["display_held"] == true);
        assert(d.update(nullptr, false)["detections"].size() == 1);   // a frame without the key is unseen too
        auto o6 = d.update(&empty, false);
        assert(o6["detections"].size() == 1 && o6["model_width"] == 640);
        assert(d.update(&empty, false)["detections"].empty());
    }
    // The tracker's own filtered rectangle is preferred to the raw detection.
    {
        DetectionDisplay d({0.70, 0.12, 1, 3, 1, ""});
        auto det = player(1, 0, 10);
        det["predicted_xyxy"] = {100, 0, 110, 10};
        auto p = one(det);
        expectBox(d.update(&p, false)["detections"][0], 100, 0, 110, 10);
    }
    // A cut forgets every track: the next sightings count from one again.
    {
        DetectionDisplay d({0.70, 0.12, 2, 3, 1, ""});
        auto p = one(player(1, 0, 10));
        d.update(&p, false);
        assert(d.update(&p, false)["detections"].size() == 1);
        assert(d.update(&p, true)["detections"].empty());
        assert(d.update(&p, false)["detections"].size() == 1);
    }
    // Tennis activity: plain smoothing (alpha 0.6, no velocity), held 13 frames without
    // moving, shown from the 2nd sighting; "PLAYER" until a class comes, and a new class
    // replaces the shown one only after 3 samples in a row.
    {
        DetectionDisplay d({0.6, 0.0, 2, 13, 3, "PLAYER"});
        auto unscored = [](double x1, double x2) {
            return one(json{{"track_id", 7}, {"conf", 1.0}, {"xyxy", {x1, 0, x2, 10}}});
        };
        auto scored = [](const char* label) {
            return one(json{{"track_id", 7}, {"conf", 1.0}, {"label", label}, {"xyxy", {0, 0, 10, 10}}});
        };
        auto a = unscored(0, 10);
        assert(d.update(&a, false)["detections"].empty());
        auto b = unscored(10, 20);
        auto ob = d.update(&b, false);
        expectBox(ob["detections"][0], 6, 0, 16, 10);
        assert(ob["detections"][0]["label"] == "PLAYER");
        auto act = scored("ACTIVE"), pas = scored("PASSIVE");
        assert(d.update(&act, false)["detections"][0]["label"] == "ACTIVE");
        assert(d.update(&pas, false)["detections"][0]["label"] == "ACTIVE");
        assert(d.update(&pas, false)["detections"][0]["label"] == "ACTIVE");
        assert(d.update(&act, false)["detections"][0]["label"] == "ACTIVE");   // agreement resets the count
        assert(d.update(&pas, false)["detections"][0]["label"] == "ACTIVE");
        assert(d.update(&pas, false)["detections"][0]["label"] == "ACTIVE");
        auto unscoredNow = unscored(0, 10);
        assert(d.update(&unscoredNow, false)["detections"][0]["label"] == "ACTIVE");  // no sample: no change
        assert(d.update(&pas, false)["detections"][0]["label"] == "PASSIVE");
        auto none = json{{"detections", json::array()}};
        for (int i = 0; i < 13; ++i) {
            auto o = d.update(&none, false);
            assert(o["detections"].size() == 1 && o["detections"][0]["display_held"] == true);
        }
        assert(d.update(&none, false)["detections"].empty());
    }
    // Untracked detections (the hoop): shown as they come; a frame without the key (the
    // detector skipped it) shows the last ones again, for up to the hold; a payload that
    // has the key replaces them, even with none.
    {
        DetectionDisplay d({0.70, 0.12, 3, 2, 1, "", true});
        auto hoop = one(json{{"cls", 1}, {"label", "hoop"}, {"conf", 0.8}, {"xyxy", {1, 2, 3, 4}}});
        auto o1 = d.update(&hoop, false);
        assert(o1["detections"].size() == 1);
        expectBox(o1["detections"][0], 1, 2, 3, 4);
        assert(o1["detections"][0]["display_held"] == false);
        auto o2 = d.update(nullptr, false);
        assert(o2["detections"].size() == 1 && o2["detections"][0]["display_held"] == true);
        assert(o2["model_width"] == 640);
        assert(d.update(nullptr, false)["detections"].size() == 1);
        assert(d.update(nullptr, false)["detections"].empty());
        d.update(&hoop, false);
        auto none = json{{"detections", json::array()}};
        assert(d.update(&none, false)["detections"].empty());
        assert(d.update(nullptr, false)["detections"].empty());
    }
    // Without show_untracked, a box without a track id (a tracker's unmatched one-frame box,
    // track_id -1) is dropped, as the reframer's player display did.
    {
        DetectionDisplay d({0.70, 0.12, 1, 3, 1, ""});
        auto unmatched = one(json{{"track_id", -1}, {"label", "Player"}, {"xyxy", {1, 2, 3, 4}}});
        assert(d.update(&unmatched, false)["detections"].empty());
        auto bare = one(json{{"label", "stumps"}, {"xyxy", {1, 2, 3, 4}}});
        assert(d.update(&bare, false)["detections"].empty());
    }
    // Malformed entries are skipped, never thrown on.
    {
        DetectionDisplay d({0.70, 0.12, 1, 3, 1, ""});
        auto bad = json{{"detections", json::array({json{{"track_id", 1}, {"xyxy", {1, 2}}}, json("x"),
                                                    json{{"track_id", 2}, {"xyxy", {"a", 0, 1, 1}}}})}};
        assert(d.update(&bad, false)["detections"].empty());
        auto notList = json{{"detections", 3}};
        assert(d.update(&notList, false)["detections"].empty());
    }
    // Ball trail: the centres of the most confident fresh detection, the last trail_frames of
    // them; kept through up to hold_frames frames without one, then cleared; restarted by a
    // jump longer than trail_max_step and by a cut.
    {
        DetectionDisplay::Config c;
        c.alpha = 1.0; c.beta = 0.0; c.min_observations = 1; c.hold_frames = 2; c.show_untracked = true;
        c.trail_frames = 4; c.trail_min_conf = 0.1; c.trail_max_step = 50;
        DetectionDisplay d(c);
        auto ball = [](double cx, double cy, double conf) {
            return json{{"coord_space", "model"}, {"model_width", 640}, {"model_height", 640},
                        {"detections", json::array({json{{"label", "ball"}, {"conf", conf},
                                                         {"xyxy", {cx - 2, cy - 2, cx + 2, cy + 2}}}})}};
        };
        auto points = [&]() { return d.trail()["trail"]; };
        assert(d.trail()["trail"].empty());
        for (double x : {10.0, 20.0, 30.0}) { auto b = ball(x, 10, 0.9); d.update(&b, false); }
        assert(points() == json::parse("[[10.0,10.0],[20.0,10.0],[30.0,10.0]]"));
        assert(d.trail()["model_width"] == 640 && d.trail()["coord_space"] == "model");
        for (double x : {40.0, 50.0}) { auto b = ball(x, 10, 0.9); d.update(&b, false); }
        assert(points() == json::parse("[[20.0,10.0],[30.0,10.0],[40.0,10.0],[50.0,10.0]]"));
        auto weak = ball(60, 10, 0.05);
        d.update(&weak, false);                                   // below trail_min_conf: a gap
        d.update(nullptr, false);                                 // no payload: a gap
        assert(points().size() == 4);
        auto back = ball(60, 10, 0.9);
        d.update(&back, false);
        assert(points().back() == json::parse("[60.0,10.0]") && points().size() == 4);
        auto none = json{{"detections", json::array()}};
        for (int i = 0; i < 3; ++i) d.update(&none, false);      // 3 > hold_frames: cleared
        assert(points().empty());
        auto a1 = ball(0, 0, 0.9), a2 = ball(100, 0, 0.9);
        d.update(&a1, false);
        d.update(&a2, false);                                     // a 100 px jump: starts again
        assert(points() == json::parse("[[100.0,0.0]]"));
        d.update(&a2, true);                                      // a cut: starts again
        assert(points() == json::parse("[[100.0,0.0]]"));
        auto two = json{{"detections", json::array({json{{"conf", 0.3}, {"xyxy", {0, 0, 2, 2}}},
                                                    json{{"conf", 0.8}, {"xyxy", {100, 0, 104, 4}}}})}};
        d.update(&two, false);                                    // the most confident one
        assert(points().back() == json::parse("[102.0,2.0]"));
    }
    // Without trail_frames there is no trail.
    {
        DetectionDisplay d({0.70, 0.12, 1, 3, 1, "", true});
        auto b = one(json{{"conf", 0.9}, {"xyxy", {1, 2, 3, 4}}});
        d.update(&b, false);
        d.update(&b, false);
        assert(d.trail()["trail"].empty());
    }
    std::cout << "detection_display ok\n";
}
