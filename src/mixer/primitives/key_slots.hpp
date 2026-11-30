#pragma once
// Which keyer input each downstream key draws (mixer_keyer, pyplumber/mixer/dsk.py).
//
// The keyer subscribes once per keyable source (its pool, like an AUX bus subscribes once per
// source) and each key is a slot: a layer that names one pool input. Two keys may name the same
// input, so one flattened scene rendered once feeds both. Reassigning a key changes the slot's
// input, never the graph.
//
// A key that is on air switches source only once the new source can be drawn: the slot keeps the
// old input until the new one has a frame for the program tick being drawn, or until a deadline,
// after which it switches anyway (the tally then shows the source unavailable). An invisible key
// switches at once: nothing on screen depends on it.
//
// A switch may carry the key's layer row for the new source (its rectangle, crop and alignment
// depend on the source's size and format). The row takes effect on the frame the input does, so
// an on-air key never shows its old source in the new one's place while the swap waits.
//
// Pure state, no CUDA and no FFmpeg (tests/mixer/test_key_slots.cpp). Not thread-safe: the keyer
// holds its masks mutex around every call.
#include <cstddef>
#include <cstdint>
#include <optional>
#include <utility>
#include <variant>
#include <vector>

namespace avp::mixer {

enum class KeySwap { WhenReady, Cut };

/// `Layer` is the keyer's layer row (LayerSpec); the tests use a plain value.
template <class Layer = std::monostate>
struct BasicKeySlots {
    using Swap = KeySwap;
    struct Slot {
        std::optional<size_t> input;     // what the slot draws now; none: the key draws nothing
        std::optional<size_t> pending;   // what it switches to; none while no swap waits
        int64_t deadline_ns = 0;         // when the swap happens whether or not the source has a frame
        std::optional<Layer> layer;      // the row the latest switch carried, until the keyer takes it
    };
    std::vector<Slot> slots;   // index = keyer layer; the program and the fade to black have none

    explicit BasicKeySlots(size_t layers = 0) : slots(layers) {}

    /// Points `slot` at `input`. WhenReady on a `visible` slot waits for the input's first frame,
    /// at most `timeout_ns` from `now_ns`; Cut, an invisible slot, a slot without an input yet and
    /// clearing a slot switch at once. Assigning the input the slot already shows cancels a waiting swap.
    /// `layer` goes with this switch (takeLayer); a switch without one drops a row an earlier
    /// switch left waiting, a cancelled swap's included.
    void assign(size_t slot, std::optional<size_t> input, Swap swap, int64_t now_ns, int64_t timeout_ns, bool visible,
                std::optional<Layer> layer = std::nullopt) {
        Slot &s = slots.at(slot);
        s.layer = std::move(layer);
        if (input == s.input || swap == Swap::Cut || !visible || !s.input || !input) {
            s.input = input;
            s.pending.reset();
            return;
        }
        s.pending = input;
        s.deadline_ns = now_ns + (timeout_ns > 0 ? timeout_ns : 0);
    }

    /// Once per program frame, before drawing it: a waiting swap takes over when its input has a
    /// frame for this tick (`pending_has_frame`), at its deadline, or when the slot became
    /// invisible meanwhile. True when the slot's input changed.
    bool resolve(size_t slot, bool pending_has_frame, int64_t now_ns, bool visible = true) {
        Slot &s = slots.at(slot);
        if (!s.pending || !(pending_has_frame || now_ns >= s.deadline_ns || !visible)) return false;
        s.input = s.pending;
        s.pending.reset();
        return true;
    }

    /// The row the slot's latest switch carried, once the input it belongs to is the one drawn:
    /// on the next frame for a switch made at once, on the frame resolve() switches for a waiting
    /// swap. Each row is taken once.
    std::optional<Layer> takeLayer(size_t slot) {
        Slot &s = slots.at(slot);
        if (s.pending || !s.layer) return std::nullopt;
        return std::exchange(s.layer, std::nullopt);
    }

    /// A row for `slot` from a whole new set of layers (a geometry edit). While a swap waits the row
    /// describes the new source, so it joins the swap and true tells the caller to keep drawing
    /// the old row. Otherwise it applies at once and replaces any row still waiting to be taken.
    bool deferLayer(size_t slot, Layer layer) {
        Slot &s = slots.at(slot);
        if (!s.pending) {
            s.layer.reset();
            return false;
        }
        s.layer = std::move(layer);
        return true;
    }

    /// Per input of `inputs`: whether some slot draws it or waits for it. The keyer keeps exactly
    /// these subscribed, so a pool source no key names costs its producer nothing.
    std::vector<bool> wanted(size_t inputs) const {
        std::vector<bool> out(inputs, false);
        for (const Slot &s : slots) {
            if (s.input && *s.input < inputs) out[*s.input] = true;
            if (s.pending && *s.pending < inputs) out[*s.pending] = true;
        }
        return out;
    }
};

using KeySlots = BasicKeySlots<>;

}
