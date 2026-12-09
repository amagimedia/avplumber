#include "device_nodes.hpp"

// Blackmagic DeckLink capture and playout. Both nodes drive FFmpeg's own `decklink` devices
// (libavdevice), so the FFmpeg in use must be built with `--enable-decklink` and the Blackmagic
// DeckLink SDK (see deps/ffmpeg/install-decklink-sdk.sh). The nodes add what the generic `input`
// and `output` nodes cannot: device-name addressing, checked option names, the leanings of a live
// SDI/HDMI signal (never time out, never end on loss of signal), and a device listing.

namespace {

using avp::device::DeviceKind;
using avp::device::DeviceOption;

const DeviceKind kDeckLink = {
    "decklink", "DeckLink",
    "rebuild FFmpeg with --enable-decklink and the Blackmagic DeckLink SDK"
    " (deps/ffmpeg/install-decklink-sdk.sh)"};

// FFmpeg's decklink devices match the URL against BMDDeckLinkDisplayName or BMDDeckLinkDeviceHandle,
// not against a device index, so `device` is a name as printed by `list_devices` (or by
// `ffmpeg -sources decklink`). `url` is accepted as well because every other source node uses it.
std::string decklinkDevice(const Parameters &params, const char *node) {
    for (const char *key : {"device", "url"}) {
        if (params.count(key) == 0) continue;
        const json &value = params[key];
        if (!value.is_string()) {
            throw Error(std::string(node) + ": " + key + " must be the card name, not " + value.dump()
                        + " (names are listed by \"list_devices\": true and by `ffmpeg -sources decklink`)");
        }
        if (!value.get<std::string>().empty()) {
            return value.get<std::string>();
        }
    }
    throw Error(std::string(node) + ": device is mandatory, e.g. \"device\": \"DeckLink SDI 4K\""
                " (names are listed by \"list_devices\": true and by `ffmpeg -sources decklink`)");
}

const DeviceOption kInputOptions[] = {
    {"raw_format", {"auto", "uyvy422", "yuv422p10", "argb", "bgra", "rgb10"}},
    {"video_input", {"unset", "sdi", "hdmi", "optical_sdi", "component", "composite", "s_video"}},
    {"audio_input", {"unset", "embedded", "aes_ebu", "analog", "analog_xlr", "analog_rca", "microphone"}},
    {"video_pts", {"audio", "video", "reference", "wallclock", "abs_wallclock"}},
    {"audio_pts", {"audio", "video", "reference", "wallclock", "abs_wallclock"}},
    {"timecode_format", {"none", "rp188vitc", "rp188vitc2", "rp188ltc", "rp188any", "vitc", "vitc2", "serial", "rp188hfr"}},
    {"signal_loss_action", {"none", "bars", "repeat"}},
    {"duplex_mode", {"unset", "half", "full", "one_sub_device_full", "one_sub_device_half", "two_sub_device_full", "four_sub_device_half"}},
    {"format_code", {}},
    {"channels", {}},
    {"audio_depth", {}},
    {"enable_klv", {}},
    {"wait_for_tc", {}},
    {"decklink_copyts", {}},
    {"timestamp_align", {}},
    {"queue_size", {}},
    {"teletext_lines", {}},
    {"list_formats", {}},
};

const DeviceOption kOutputOptions[] = {
    {"duplex_mode", {"unset", "half", "full", "one_sub_device_full", "one_sub_device_half", "two_sub_device_full", "four_sub_device_half"}},
    {"link", {"unset", "single", "dual", "quad"}},
    {"sqd", {}},
    {"level_a", {}},
    {"timing_offset", {}},
    {"preroll", {}},
    {"vanc_queue_size", {}},
    {"list_formats", {}},
};

}   // namespace

// Capture: raw SDI/HDMI packets (v210 or uyvy422 video, PCM audio) for `dec_video`/`dec_audio`. A
// card without a signal still delivers frames (signal_loss_action), so the capture does not end
// with the signal.
class DeckLinkInput: public LiveDeviceInput {
public:
    using LiveDeviceInput::LiveDeviceInput;
protected:
    virtual const DeviceKind &kind() const override {
        return kDeckLink;
    }
    virtual void configureInput(const Parameters &params, Parameters &open, Parameters &options) override {
        open["url"] = decklinkDevice(params, "decklink_input");
        avp::device::applyDeviceOptions(params, kInputOptions, options, "decklink_input");
        // On loss of signal the card keeps calling back at the last mode's rate. "repeat" keeps
        // sending frames whatever raw_format is (bars are 8-bit only), so the graph keeps running
        // and the node's blocking read returns, which is also what lets a stop finish.
        if (options.count("signal_loss_action") == 0) {
            options["signal_loss_action"] = "repeat";
        }
    }
public:
    static std::shared_ptr<DeckLinkInput> create(NodeCreationInfo &nci) {
        return build<DeckLinkInput>(nci);
    }
};

// Playout: raw packets from `mux` (v210 video, PCM s16le audio), written to the card by FFmpeg's
// decklink muxer, which schedules each frame on the card's own clock.
class DeckLinkOutput: public LiveDeviceOutput {
public:
    using LiveDeviceOutput::LiveDeviceOutput;
protected:
    virtual const DeviceKind &kind() const override {
        return kDeckLink;
    }
    virtual void configureDevice(const Parameters &params, std::string &url, Parameters &options) override {
        url = decklinkDevice(params, "decklink_output");
        avp::device::applyDeviceOptions(params, kOutputOptions, options, "decklink_output");
        logstream << "decklink_output: " << url << ": the device plays in real time and buffers about a"
                  << " second of video, so the graph must deliver packets at the signal rate";
    }
public:
    static std::shared_ptr<DeckLinkOutput> create(NodeCreationInfo &nci) {
        return build<DeckLinkOutput>(nci);
    }
};

DECLNODE(decklink_input, DeckLinkInput);
DECLNODE(decklink_output, DeckLinkOutput);
