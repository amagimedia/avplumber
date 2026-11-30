// Codec and color routing shared by /wall, the mixer and the standalone player.
import assert from "node:assert/strict";
import fs from "node:fs";
import vm from "node:vm";
import {playerOutputs} from "../../docker-compose/images/preview/output-selection.mjs";

const settings = {
  canvas: {width: 1920, height: 1080, fps: 60, working_format: "p010le"},
  preview_codecs: ["h265"],
  program_outputs: [
    {rendition: "sdr", mountpoint: 1, codec: "h265", color: "sdr", fps: 60},
    {rendition: "hdr", mountpoint: 2, codec: "h265", color: "hdr", fps: 60},
  ],
  preview_outputs: [{bus: "mv", mountpoint: 5008, codec: "h265", color: "sdr"}],
};
const source = fs.readFileSync(new URL("../../pyplumber/mixer/gui/assets/outputs.js", import.meta.url), "utf8");
function page(hevc) {
  const context = vm.createContext({URL, URLSearchParams,
    location: {href: "http://127.0.0.1/mixer/", search: ""},
    document: {getElementById: () => ({textContent: '{"preview_base":"/preview/"}'})},
    RTCRtpReceiver: {getCapabilities: () => ({codecs: hevc ? [{mimeType: "video/H265"}] : []})}, settings});
  vm.runInContext(source, context);
  return expression => JSON.parse(JSON.stringify(vm.runInContext(expression, context)));
}
const evaluate = page(true);
const programs = evaluate("programOptions(settings, false)");
assert.equal(programs.length, 2);
assert.deepEqual(programs.map(o => o.value), ["program:sdr", "program:hdr"]);
assert.match(programs[0].label, /SDR.*H\.265/);
assert.match(programs[1].label, /HDR.*H\.265/);
assert.equal(programs[1].preferred, true);
for (const [index, output] of programs.entries()) {
  const query = new URL(output.url).searchParams;
  assert.equal(query.get("mountpoint"), String(index + 1));
  assert.equal(query.get("codec"), "h265");
  assert.equal(query.get("color"), index ? "hdr" : "sdr");
}
assert.equal(new URL(evaluate("previewOption(settings.preview_outputs[0])").url).searchParams.get("codec"), "h265");
assert.ok(page(false)("programOptions(settings, false)").every(o => o.unplayable));
assert.equal(evaluate("programOptions({preview_codecs:['h264'], canvas:settings.canvas}, false)")[0].value, "program");

// The canvas label: bits and chroma from the working format, the transfer from the canvas colour, not the format.
const canvas = (format, transfer) => JSON.stringify({width: 1920, height: 1080, fps: 25, working_format: format, transfer});
for (const [format, transfer, label] of [
  ["nv12", "sdr", "8-bit 4:2:0 SDR"], ["nv16", "sdr", "8-bit 4:2:2 SDR"],
  ["p010le", "sdr", "10-bit 4:2:0 SDR"], ["p010le", "hlg", "10-bit 4:2:0 HLG"], ["p010le", "pq", "10-bit 4:2:0 PQ"],
  ["p210le", "sdr", "10-bit 4:2:2 SDR"], ["p210le", "hlg", "10-bit 4:2:2 HLG"], ["p210le", "pq", "10-bit 4:2:2 PQ"],
  // Settings from before the transfer: an 8-bit canvas is SDR, a 10-bit one's transfer is not guessed.
  ["nv16", undefined, "8-bit 4:2:2 SDR"], ["p210le", undefined, "10-bit 4:2:2"]]) {
  assert.equal(evaluate(`formatName(${canvas(format, transfer)})`), label);
  assert.equal(evaluate(`shortFormat(${canvas(format, transfer)})`), `1080p25 · ${label}`);
  assert.equal(evaluate(`longFormat(${canvas(format, transfer)})`), `1920×1080p25 · ${label}`);
}
// Two program codecs from older settings: H.265 is named HDR only on an HDR canvas, never for 10-bit SDR.
const legacy = (format, transfer) => evaluate(`programOptions({preview_codecs: ["h265", "h264"], canvas: ${canvas(format, transfer)}}, false)`);
assert.deepEqual(legacy("p210le", "sdr").map(o => o.label), ["Program · H.265", "Program · H.264"]);
assert.deepEqual(legacy("p210le", "pq").map(o => o.label), ["Program · HDR", "Program · SDR"]);

let player = playerOutputs(settings, new URLSearchParams("codec=h265&rendition=hdr"));
assert.equal(player.choices.length, 2);
assert.equal(player.selected.mountpoint, 2);
player = playerOutputs(settings, new URLSearchParams("codec=h265&rendition=sdr"));
assert.equal(player.selected.mountpoint, 1);
player = playerOutputs(settings, new URLSearchParams("mountpoint=5008&codec=h264"));
assert.equal(player.choices.length, 1);
assert.equal(player.selected.codec, "h265"); // current contract overrides a stale iframe URL
assert.equal(player.selected.mountpoint, 5008);
player = playerOutputs(undefined, new URLSearchParams("mountpoint=5020&codec=h265"));
assert.equal(player.selected.codec, "h265");
assert.equal(playerOutputs({preview_codecs: ["h264"]}).selected.mountpoint, 1);
assert.equal(playerOutputs({}, new URLSearchParams("codec=h265"), false).selected.mountpoint, 2);
console.log("Output routing: SDR/HDR HEVC, AUX HEVC, unavailable HEVC, legacy H.264 and canvas labels passed");
