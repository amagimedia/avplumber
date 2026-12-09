#pragma once
extern "C" {
#include <libavdevice/avdevice.h>
}
#include "format_input.hpp"
#include "stream_output.hpp"

// Capture and playout nodes over a libavdevice device (`decklink`, `dektec`, ...). A device node
// names its family (DeviceKind), its option table and how its `device` parameter is read; this
// header does the rest: the missing-device error, the `list_devices` listing, option checking,
// and a live capture that opens without time limit and never ends by itself.

namespace avp::device {

// One device family in libavdevice.
struct DeviceKind {
    const char *format;         // libavdevice name: "decklink"
    const char *label;          // for the log: "DeckLink"
    const char *build_hint;     // what to do when this FFmpeg has no such device
};

// A device option: its libavdevice name, and the values an enumerated option accepts (empty: any
// value, the device checks it). Checking here turns a typo into a graph-build error that names the
// parameter, instead of a silently kept default.
struct DeviceOption {
    const char *name;
    std::initializer_list<const char *> values;
};

inline void requireDevice(const DeviceKind &kind, bool input, const char *node) {
    const bool found = input
        ? av_find_input_format(kind.format) != nullptr
        : av_guess_format(kind.format, nullptr, nullptr) != nullptr;
    if (!found) {
        throw Error(std::string(node) + ": this FFmpeg has no " + kind.format + " "
                    + (input ? "input" : "output") + " device; " + kind.build_hint);
    }
}

// Logs the devices and then throws: `list_devices` stops node creation by design.
[[noreturn]] inline void logDevices(const DeviceKind &kind, bool input, const char *node) {
    requireDevice(kind, input, node);
    AVDeviceInfoList *list = nullptr;
    const int count = input
        ? avdevice_list_input_sources(av_find_input_format(kind.format), nullptr, nullptr, &list)
        : avdevice_list_output_sinks(av_guess_format(kind.format, nullptr, nullptr), nullptr, nullptr, &list);
    if (count < 0) {
        avdevice_free_list_devices(&list);
        throw Error(std::string(node) + ": listing " + kind.format + " devices failed: " + av::error2string(count));
    }
    logstream << kind.label << (input ? " input" : " output") << " devices (use the quoted name as \"device\"):";
    for (int i = 0; i < count; ++i) {
        logstream << "  \"" << list->devices[i]->device_name << "\" " << list->devices[i]->device_description;
    }
    avdevice_free_list_devices(&list);
    throw Error(std::string(node) + ": list_devices listed the devices above; remove it to open one");
}

inline std::string optionValueString(const json &value, const char *name, const char *node) {
    if (value.is_string()) return value.get<std::string>();
    if (value.is_boolean()) return value.get<bool>() ? "1" : "0";
    if (value.is_number()) return value.dump();
    throw Error(std::string(node) + ": " + name + " must be a string, a number or a boolean");
}

// Collects the device options the node names into a libavdevice `options` dictionary (as JSON, the
// form FormatInput's open() takes). `options` carries anything the table does not name, as it does
// for `input` and `output`; a named parameter overrides it.
template <size_t N>
void applyDeviceOptions(const Parameters &params, const DeviceOption (&specs)[N],
                        Parameters &options, const char *node) {
    if (params.count("options") > 0) {
        if (!params["options"].is_object()) {
            throw Error(std::string(node) + ": options must be an object");
        }
        for (auto &item : params["options"].items()) {
            options[item.key()] = item.value();
        }
    }
    for (const DeviceOption &spec : specs) {
        if (params.count(spec.name) == 0) continue;
        const std::string value = optionValueString(params[spec.name], spec.name, node);
        if (spec.values.size() > 0) {
            bool known = false;
            std::string accepted;
            for (const char *allowed : spec.values) {
                known = known || value == allowed;
                if (!accepted.empty()) accepted += ", ";
                accepted += allowed;
            }
            if (!known) {
                throw Error(std::string(node) + ": " + value + " is not a valid " + spec.name
                            + " (expected one of " + accepted + ')');
            }
        }
        options[spec.name] = value;
    }
}

}   // namespace avp::device

// Capture from a device: packets for `demux` (or the decoders). A live source: FormatInput does the
// opening and reading, and the node never ends on its own, because a device that loses its signal
// must not look like the end of a file. A subclass names its family and fills in the open request.
class LiveDeviceInput: public NodeSingleOutput<av::Packet>, public IStreamsInput,
                       public ReportsFinishByFlag, public IStoppable, public IInterruptible,
                       public IReturnsObjects {
protected:
    FormatInput input_;

    virtual const avp::device::DeviceKind &kind() const = 0;
    // Sets `url` (the device address) in `open` and the device options in `options`, and may
    // default them for a live capture. `format` and `options` are put into `open` afterwards.
    virtual void configureInput(const Parameters &params, Parameters &open, Parameters &options) = 0;

    std::string nodeName() const {
        return std::string(kind().format) + "_input";
    }
public:
    LiveDeviceInput(std::unique_ptr<Sink<av::Packet>> &&sink):
        NodeSingleOutput<av::Packet>(std::move(sink)),
        input_([this]() { this->finished_ = true; }) {
    }
    virtual av::FormatContext& formatContext() override {
        return input_.ctx();
    }
    virtual size_t streamsCount() override {
        return input_.ctx().streamsCount();
    }
    virtual av::Stream stream(size_t id) override {
        return input_.ctx().stream(id);
    }
    virtual void discardAllStreams() override {
        input_.discardAllStreams();
    }
    virtual void enableStream(size_t index) override {
        input_.enableStream(index);
    }
    virtual void process() override {
        av::Packet pkt = input_.read();
        if (pkt.isNull()) {
            // Live: only a stop or a device failure ends the reads here.
            this->finished_ = true;
            return;
        }
        if (!usablePacket(pkt)) return;
        if (input_.aborted() || this->finished_) return;
        this->sink_->put(pkt);
    }
    virtual void stop() override {
        logstream << "Stopping " << nodeName();
        input_.abort();
        this->finished_ = true;
    }
    virtual void interrupt() override {
        stop();
    }
    virtual ~LiveDeviceInput() {
        input_.close();
    }
    virtual Parameters getObject(const std::string name) override {
        if (name == "streams") {
            return input_.streams();
        } else if (name == "programs") {
            return input_.programs();
        } else {
            throw Error(nodeName() + ": unknown object to get: " + name);
        }
    }
    virtual void init(EdgeManager &edges, const Parameters &params) override {
        NodeSingleOutput<av::Packet>::init(edges, params);
        const std::string node = nodeName();
        if (params.value("list_devices", false)) {
            avp::device::logDevices(kind(), true, node.c_str());
        }
        avp::device::requireDevice(kind(), true, node.c_str());
        Parameters open = params;
        Parameters options;
        configureInput(params, open, options);
        open["format"] = kind().format;
        open["options"] = options;
        // A live capture never ends by itself: neither the open nor a read may time out.
        if (params.count("timeout") == 0) {
            open["timeout"] = -1;
        }
        if (params.count("initial_timeout") == 0) {
            open["initial_timeout"] = -1;
        }
        input_.open(open);
        std::shared_ptr<Edge<av::Packet>> edge = edges.find<av::Packet>(params["dst"]);
        edge->setProducer(this->shared_from_this());
    }
protected:
    template <typename Child> static std::shared_ptr<Child> build(NodeCreationInfo &nci) {
        std::shared_ptr<Edge<av::Packet>> edge = nci.edges.find<av::Packet>(nci.params["dst"]);
        return std::make_shared<Child>(make_unique<EdgeSink<av::Packet>>(edge));
    }
};

// Playout to a device: packets from `mux`, written by the device's muxer on the device's own clock.
class LiveDeviceOutput: public StreamOutput {
public:
    using StreamOutput::StreamOutput;
protected:
    virtual const avp::device::DeviceKind &kind() const = 0;
    // Sets `url` (the device address) and the device options in `options`, and logs what the
    // device expects of the graph.
    virtual void configureDevice(const Parameters &params, std::string &url, Parameters &options) = 0;

    virtual void configureOutput(const Parameters &params, std::string &format, std::string &url, av::Dictionary &options) override {
        const std::string node = std::string(kind().format) + "_output";
        if (params.value("list_devices", false)) {
            avp::device::logDevices(kind(), false, node.c_str());
        }
        avp::device::requireDevice(kind(), false, node.c_str());
        format = kind().format;
        Parameters mapped;
        configureDevice(params, url, mapped);
        av::Dictionary mapped_dict = parametersToDict(mapped);
        for (auto &item : mapped_dict) {
            options.set(std::string(item.key()), std::string(item.value()));
        }
    }
};
