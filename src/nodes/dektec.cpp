#include "device_nodes.hpp"

// DekTec SDI and SMPTE ST 2110 capture and playout. Both nodes drive FFmpeg's own `dektec`
// devices (libavdevice), which DekTec adds in its FFmpeg fork
// (https://github.com/dektec-com/ffmpeg-dektec) and which talk to the cards through CDTAPI. The
// FFmpeg in use must be built with `--enable-libcdtapi` and find CDTAPI through pkg-config (see
// README). The nodes add what the generic `input` and `output` nodes cannot: device-name
// addressing, checked option names, live-capture defaults and a device listing.
//
// A port is addressed by the card's serial number and port, `2178000132:4`; without a port the
// device takes port 1. `list_devices` prints the names in that form.

namespace {

using avp::device::DeviceKind;
using avp::device::DeviceOption;

const DeviceKind kDekTec = {
    "dektec", "DekTec",
    "rebuild FFmpeg with --enable-libcdtapi against CDTAPI"
    " (https://github.com/dektec-com/cdtapi), using DekTec's FFmpeg from"
    " https://github.com/dektec-com/ffmpeg-dektec"};

// `<serial>[:<port>]`, both decimal and positive. CDTAPI parses the same URL at open; checking it
// here turns a typo into a graph-build error that names the parameter. A JSON integer is taken as
// a serial number, which offers port 1.
std::string dektecDevice(const Parameters &params, const char *node) {
    for (const char *key : {"device", "url"}) {
        if (params.count(key) == 0) continue;
        const json &value = params[key];
        std::string device;
        if (value.is_string()) {
            device = value.get<std::string>();
        } else if (value.is_number_integer() && value.get<int64_t>() > 0) {
            device = std::to_string(value.get<int64_t>());
        } else {
            throw Error(std::string(node) + ": " + key + " must be the card's serial number and"
                        " port, e.g. \"2178000132:4\", not " + value.dump()
                        + " (names are listed by \"list_devices\": true and by `ffmpeg -sources dektec`)");
        }
        if (device.empty()) continue;
        const size_t colon = device.find(':');
        const std::string serial = device.substr(0, colon);
        const std::string port = colon == std::string::npos ? std::string("1") : device.substr(colon + 1);
        const bool well_formed =
            !serial.empty() && !port.empty()
            && device.find(':', colon == std::string::npos ? 0 : colon + 1) == std::string::npos
            && serial.find_first_not_of("0123456789") == std::string::npos
            && port.find_first_not_of("0123456789") == std::string::npos
            && serial.find_first_not_of('0') != std::string::npos
            && port.find_first_not_of('0') != std::string::npos;
        if (!well_formed) {
            throw Error(std::string(node) + ": " + device + " is not <serial>[:<port>], e.g."
                        " \"2178000132:4\" (names are listed by \"list_devices\": true and by"
                        " `ffmpeg -sources dektec`)");
        }
        return device;
    }
    throw Error(std::string(node) + ": device is mandatory, e.g. \"device\": \"2178000132:4\""
                " (names are listed by \"list_devices\": true and by `ffmpeg -sources dektec`)");
}

const DeviceOption kInputOptions[] = {
    {"sdi_standard", {}},
    {"timestamp_align", {}},
    {"signal_timeout", {}},
    {"threads", {}},
    {"v210", {}},           // bool
    {"smpte2038", {}},      // bool
    {"pt", {}},
    {"url:v", {}},
    {"url:a", {}},
    {"url:a:0", {}},
    {"url:a:1", {}},
    {"url:a:2", {}},
    {"url:a:3", {}},
    {"url:a:4", {}},
    {"url:a:5", {}},
    {"url:a:6", {}},
    {"url:a:7", {}},
    {"sample_rate", {"32000", "44100", "48000", "96000"}},
    {"bps", {"16", "24"}},
    {"n_channels", {}},
    {"nmos_registry", {}},
    {"nmos_label", {}},
    {"nmos_host", {}},
    {"nmos_port", {}},
    {"nmos_wait", {}},
};

const DeviceOption kOutputOptions[] = {
    {"sdi_standard", {}},
    {"threads", {}},
    {"aspp", {}},
    {"pf", {"auto", "8", "10"}},
    {"pm", {"block", "line", "general"}},
    {"ps", {}},
    {"pt", {}},
    {"sch", {"gapped", "linear"}},
    {"url:v", {}},
    {"url:a", {}},
    {"url:a:0", {}},
    {"url:a:1", {}},
    {"url:a:2", {}},
    {"url:a:3", {}},
    {"url:a:4", {}},
    {"url:a:5", {}},
    {"url:a:6", {}},
    {"url:a:7", {}},
    {"nmos_registry", {}},
    {"nmos_label", {}},
    {"nmos_host", {}},
    {"nmos_port", {}},
};

}   // namespace

// Capture: on an SDI port, yuv422p10le wrapped_avframe video (or v210 packets with `v210`) and
// pcm_s24le audio, for `dec_video`/`dec_audio`; on a SMPTE 2110 port, the streams named by `url:v`
// and `url:a`. A port without a signal waits forever unless `signal_timeout` is set.
class DekTecInput: public LiveDeviceInput {
public:
    using LiveDeviceInput::LiveDeviceInput;
protected:
    virtual const DeviceKind &kind() const override {
        return kDekTec;
    }
    virtual void configureInput(const Parameters &params, Parameters &open, Parameters &options) override {
        open["url"] = dektecDevice(params, "dektec_input");
        avp::device::applyDeviceOptions(params, kInputOptions, options, "dektec_input");
        // Wait for the signal without a limit: a live capture must come up when the feed does, not
        // fail five seconds after the graph starts (FFmpeg's default).
        if (options.count("signal_timeout") == 0) {
            options["signal_timeout"] = -1;
        }
    }
public:
    static std::shared_ptr<DekTecInput> create(NodeCreationInfo &nci) {
        return build<DekTecInput>(nci);
    }
};

// Playout: raw packets from `mux` written to the card by FFmpeg's dektec muxer. On an SDI port it
// takes yuv422p10le wrapped_avframe frames or v210; a mux of `v210` packets plays without a
// conversion, as does an sdi file copied through it. On a SMPTE 2110 port, `url:v` and `url:a`
// name the destinations.
class DekTecOutput: public LiveDeviceOutput {
public:
    using LiveDeviceOutput::LiveDeviceOutput;
protected:
    virtual const DeviceKind &kind() const override {
        return kDekTec;
    }
    virtual void configureDevice(const Parameters &params, std::string &url, Parameters &options) override {
        url = dektecDevice(params, "dektec_output");
        avp::device::applyDeviceOptions(params, kOutputOptions, options, "dektec_output");
        logstream << "dektec_output: " << url << ": the device plays in real time and fills three"
                  << " quarters of its buffer before it starts, so the graph must deliver packets"
                  << " at the signal rate";
    }
public:
    static std::shared_ptr<DekTecOutput> create(NodeCreationInfo &nci) {
        return build<DekTecOutput>(nci);
    }
};

DECLNODE(dektec_input, DekTecInput);
DECLNODE(dektec_output, DekTecOutput);
