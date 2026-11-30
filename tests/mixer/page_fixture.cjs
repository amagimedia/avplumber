// The operator page (pyplumber/mixer/gui/assets/index.html) behind a mocked mixer, for the Playwright page checks.
// Every request is intercepted, so a check never controls a live mixer.
const fs = require('node:fs');
const path = require('node:path');
const {chromium} = require('playwright');

const ASSETS = path.join(__dirname, '../../pyplumber/mixer/gui/assets');
const launch = () => chromium.launch(process.env.CHROMIUM ? {executablePath: process.env.CHROMIUM} : {});
// A check's body: *check* gets a launched browser, closed after it; a failure is printed and exits 1.
const withBrowser = (check) => (async () => {
  const browser = await launch();
  try { await check(browser); } finally { await browser.close(); }
})().catch((error) => { console.error(error); process.exit(1); });

// A Keys panel row of /api/state.dsk, off and available unless *extra* says otherwise; dskKeys, its settings.dsk_keys.
const dskKey = (id, source, extra = {}) => ({id, source, on: false, phase: 'off', on_air: false, available: true, next_take: false,
                                            rate: null, all_rate: 0.4, ...extra});
const dskKeys = (dsk) => dsk.map((k) => ({id: k.id, source: k.source}));

// What the mixer does with a command, as far as the next /api/state shows it.
function applyCommand(state, command) {
  const key = (id) => state.dsk.find((k) => k.id === id);
  if (command.command === 'preview') state.status.pvw_scene = command.scene;
  else if (command.command === 'dsk' && command.prepare) state.dsk.forEach((k) => { k.next_take = command.keys.includes(k.id); });
  else if (command.command === 'dsk' && command.keys)
    state.dsk.filter((k) => command.keys.includes(k.id)).forEach((k) => { k.on = command.toggle ? !k.on : command.on; });
  else if (command.command === 'dsk' && 'all_rate' in command) state.dsk.forEach((k) => { k.all_rate = command.all_rate; });
  else if (command.command === 'dsk' && 'rate' in command) key(command.key).rate = command.rate;
  // Downstream keys (R2): a key switched to another source; a combo's item taken in or out.
  else if (command.command === 'dsk' && 'source' in command) key(command.key).source = command.source;
  else if (command.command === 'item')
    state.dsk.filter((k) => k.source === command.scene).flatMap((k) => k.items || []).filter((i) => i.id === command.item)
      .forEach((i) => { i.on = command.on; });
  else if (command.command === 'dsk') key(command.key).on = command.on;
  else if (command.command === 'ftb') state.ftb = {on: !state.ftb.on, phase: state.ftb.on ? 'off' : 'on'};
}

// A stand-in for the player at /preview/: it posts its stream stats about twice a second, as the player does,
// [rtt, fps, buffer] by mountpoint.
const playerPage = (stats) => `<!doctype html><body style="margin:0;background:#050607"><script>
const STATS = ${JSON.stringify(stats)}, mp = new URLSearchParams(location.search).get('mountpoint');
const [rtt, fps, buf] = STATS[mp] || STATS.default;
const post = () => parent.postMessage({type: 'avp-preview-stats', search: location.search, rtt_ms: rtt, fps, buffer_ms: buf, status: ''}, '*');
post(); setInterval(post, 400);
</script>`;

// A page on the mocked mixer. `state` is served as /api/state and changed by the commands the page sends, which
// `commands` records; `config` fills the page's config placeholder; `storage` seeds the page's own localStorage
// keys (avplumber.mixer.<key>) where they are not set yet, so a reload keeps what the page stored since. `api` answers
// other paths: {pathname: (route) => route.fulfill(...)}.
async function openPage(browser, {state, config = {}, viewport = {width: 1920, height: 1080}, scale = 1, storage = {}, init,
                                  stats = {default: [38, 30, 12]}, api = {}}) {
  const context = await browser.newContext({viewport, deviceScaleFactor: scale});
  const page = await context.newPage(), errors = [], commands = [], requests = [];
  page.on('pageerror', (e) => errors.push(e.message));
  page.on('request', (r) => requests.push(r.url()));
  await page.addInitScript((seed) => {
    for (const [key, value] of Object.entries(seed))
      if (localStorage.getItem(`avplumber.mixer.${key}`) === null) localStorage.setItem(`avplumber.mixer.${key}`, JSON.stringify(value));
  }, storage);
  if (init) await page.addInitScript(init);
  await page.route('**/*', (route) => {
    const url = new URL(route.request().url());
    if (url.pathname === '/api/state') return route.fulfill({json: state});
    if (api[url.pathname]) return api[url.pathname](route);
    if (url.pathname === '/api/command') {
      const command = route.request().postDataJSON();
      commands.push(command);
      applyCommand(state, command);
      return route.fulfill({json: {ok: true}});
    }
    if (url.pathname === '/outputs.js')
      return route.fulfill({contentType: 'text/javascript', body: fs.readFileSync(path.join(ASSETS, 'outputs.js'), 'utf8')});
    if (url.pathname === '/') return route.fulfill({contentType: 'text/html', body: fs.readFileSync(path.join(ASSETS, 'index.html'), 'utf8')
      .replace('<script id="config" type="application/json">{}</script>',
        `<script id="config" type="application/json">${JSON.stringify({preview_base: '/preview/', ...config})}</script>`)});
    if (url.pathname === '/preview/') return route.fulfill({contentType: 'text/html', body: playerPage(stats)});
    return route.fulfill({contentType: 'text/html', body: ''});
  });
  await page.goto('http://mixer.test/');
  // The next answer to a command the page sends.
  const sent = () => page.waitForResponse((r) => r.url().endsWith('/api/command'));
  return {context, page, errors, commands, requests, sent};
}
// Two frames: what a layout change scheduled has been drawn.
const settle = (page) => page.evaluate(() => new Promise((r) => requestAnimationFrame(() => requestAnimationFrame(r))));

// A show like the demo's: 256 scenes of five families, four keys, eight slots on the Program preview, a
// Multiviewer of 12 pages and 13 aux buses; meters with the figures the redesign's mock-up prints.
function bigShow() {
  const fps = 30, families = [['random', 48], ['grid', 96], ['fullscreen', 32], ['pip', 48], ['alpha_overlay', 32]];
  let n = 0;
  const scenes = families.flatMap(([family, count]) => Array.from({length: count}, () => `${family}_${String(++n).padStart(3, '0')}`));
  const slots = ['grid_100', 'alpha_overlay_247', 'grid_060', 'random_007', 'random_021', 'random_023', 'random_018', 'random_017'];
  const key = (id, rate, armed = false) => ({id, source: `dsk_${id}`, on: true, phase: 'on', next_take: armed, rate, all_rate: 0.4});
  const dsk = [key('lower_third', 0.5, true), key('ticker', null), key('bug_left', 0), key('bug_right', null)];
  const wipes = ['Diagonal sweep', 'Sliding panels'].map((name) => {
    const id = name.toLowerCase().replace(' ', '_');
    return {id, name, path: `/wipes/${id}.mov`, duration_seconds: null};
  });
  let mountpoint = 100;
  const rendition = () => ({codec: 'h264', color: 'sdr', mountpoint: mountpoint++, fps});
  const sourceCells = (first, count, cols) => Array.from({length: count}, (_, i) => ({role: 'source', id: `sdr420_${String(first + i).padStart(3, '0')}`,
    kind: 'nv12', x: (i % cols) * (1920 / cols), y: Math.floor(i / cols) * (1080 / cols), w: 1920 / cols, h: 1080 / cols}));
  const bus = (id, label, layout, cells, extra = {}) => ({id, label, layout, layouts: [], cells, canvas: {w: 1920, h: 1080}, fps, running: true,
    revision: `${id}-r1`, playout: {frames: 18000, missed_deadlines: 0}, output_drops: 0, ...extra});
  const slotCells = [{role: 'pgm', x: 0, y: 0, w: 960, h: 540}, {role: 'pvw', x: 960, y: 0, w: 960, h: 540},
    ...slots.map((_, i) => ({role: 'slot', slot: i, x: (i % 4) * 480, y: 540 + Math.floor(i / 4) * 270, w: 480, h: 270}))];
  const aux = [
    bus('pvw', 'Program preview', {preset: 'pgm_pvw_grid'}, slotCells,
        {scenes: [...slots], pvw_scene: 'alpha_overlay_230', layouts: [{preset: 'pgm_pvw_grid'}, {preset: 'source_pages'}]}),
    bus('mv', 'Multiviewer', {preset: 'source_pages'}, sourceCells(0, 16, 4), {page: 0, pages: 12, first: 1, total: 192}),
    ...Array.from({length: 13}, (_, i) => bus(`aux${i}`, `Aux ${i}`, {cells: []}, sourceCells(4 * i, 4, 2))),
  ];
  const program_outputs = [{rendition: 'program', ...rendition()}];
  const preview_outputs = [{bus: 'clean_program', label: 'Program clean', rendition: 'program_clean', ...rendition()},
    ...aux.map((a) => ({bus: a.id, label: a.label, layout: a.layout.preset || 'cells', rendition: `aux_${a.id}`, ...rendition()}))];
  const clips = wipes.map((w) => ({path: w.path, frames: 32, bytes: 32 * 1920 * 1080 * 1.5, complete: true}));
  const cuts = [74, 90, 106, 62, 58, 71, 66, 49, 44, 36, 38, 41].map((ms, i) => ({id: i + 1, ms, state: 'measured'}));
  const row = ([name, count, pct, max_pct]) => ({name, count, pct, avg_pct: Math.round(pct / count * 10) / 10, max_pct});
  const state = {
    setup_revision: 1, scenes, dsk, ftb: {on: false, phase: 'off'}, aux_buses: aux,
    status: {pgm_scene: 'grid_100', pvw_scene: 'alpha_overlay_230', transition: 'idle', lever: {origin: 0},
      playout: {A: {missed_deadlines: 0}, B: {missed_deadlines: 0}}, cut_latency: {direct: {...cuts.at(-1), recent: cuts}},
      wipe_cache: {bytes: clips.reduce((total, c) => total + c.bytes, 0), budget_bytes: 6e8, clips}},
    settings: {source_count: 192, source_counts: {video: 105, browser: 40, nv12: 47}, preview_codecs: ['h264'], program_outputs,
      canvas: {width: 1920, height: 1080, fps, working_format: 'nv12'}, direct: false, fade_seconds: 0.5, fade_curve: 'linear',
      fade_color: null, transition: 'fade', wipes, dsk_keys: dskKeys(dsk),
      aux_buses: aux.map((a) => a.id), preview_outputs,
      decode: {count: 105, fps: 3150, mpix_s: 6531.84, by_codec: [{codec: 'hevc', sources: 105, fps: 3150}]},
      encode_by_codec: [{codec: 'h264', sessions: 17, fps: 503}]},
    gpus: [{index: 0, gpu: 71, decoder: 66, encoder: 38, memory_used_mib: 18432, memory_total_mib: 24576, power_draw_w: 57,
      power_limit_w: 72, encoder_sessions: 17, encoder_fps: 503, encoder_mpix_s: 1043.0, name: 'NVIDIA L4', driver: '615.71.09',
      cuda: '13.4', compute_capability: '8.9', clocks_sm_mhz: 2040, clocks_mem_mhz: 6251, temperature_c: 76, pstate: 'P0',
      pcie_gen: 3, pcie_width: 16, persistence: true, compute_timeslice: 'Long'}],
    host: {load1: 5.5, vcpus: 12, cpu_pct: 47, mixer_cpu_pct: 237, thread_pct: 12, thread_name: 'mixer_comp_a',
      thread_kinds: [['decode_N', 106, 52, 0.8], ['mixer_comp_a', 1, 12, 12], ['other', 498, 53, 11]].map(row)},
    chromium: {cores_used: 2.68, vcpus: 12, processes: [['GPU process', 4, 156, 40]].map(row), gpu_threads: []},
    recent: {window_s: 600, covered_s: 600, missed_deadlines: 0, output_drops: 0,
      inputs: {browser: {sources: 36, repeats: 0, dropped: 0, worst: null}, other: {sources: 152, repeats: 0, dropped: 0}}},
  };
  const config = {setup: true, compute_price: {hourly_usd: 1.2}};
  // Viewer 1 plays Program dirty, viewer 2 the Program preview.
  const stats = {[program_outputs[0].mountpoint]: [38, 30, 12], default: [41, 30, 14]};
  return {state, config, stats, storage: {viewers: ['program', 'pvw']}};
}

// The graphics pack's deck (demos/mixer/graphics_pack/show.py) over bigShow: its seven keys with their long labels, the
// first a combo of four items, the first two on air, and the four key pages; its 12 labelled scenes and six cameras.
// `keys` repeats the eleven to any count (0 for none); `scenes` other than 12 keeps bigShow's 256 scene ids.
const ALPHA_KEYS = [
  ['pack_combo', 'Graphics package (combo: L3 + 2 bugs + clock, flattened)', 'gfx_package'],
  ['pack_ticker', 'Ticker (qtrle ARGB)', 'gfx_ticker'],
  ['pack_score', 'Score bug (WebM VP9 alpha)', 'gfx_bug_score'],
  ['pack_weather', 'Weather bug (WebM VP8 alpha)', 'gfx_bug_weather'],
  ['pack_guest', 'Guest L3 (ProRes 4444 XQ 10-bit, animates in and out by itself)', 'gfx_l3_guest'],
  ['pack_sponsor', 'Sponsor tag (TIFF still, turned 6 degrees, 75 % size)', 'gfx_sponsor'],
  ['pack_spare', 'Spare key: pick any alpha source (live swap; now PNG still)', 'gfx_station'],
  ['lower_third', 'Lower third page', 'dsk_lower_third'],
  ['ticker', 'Ticker page', 'dsk_ticker'],
  ['bug_left', 'Corner bug page', 'dsk_bug_left'],
  ['bug_right', 'Clock bug page', 'dsk_bug_right'],
];
const ALPHA_SCENES = {
  gfx_cam_full: 'Camera 1 full screen', gfx_cam_grid: 'Cameras 1-4, 2x2 grid',
  gfx_studio_wide: 'Studio wide: camera 2 + camera 3 inset', gfx_studio_wide_flat: 'Studio wide, flattened (same items, rendered once)',
  gfx_l3_upstream: 'L3 over camera 1 (upstream key: ProRes 4444)', gfx_l3_upstream_live: 'L3 + LIVE over camera 4 (upstream keys: ProRes + key+fill)',
  gfx_pip_inline: 'PiP of "Studio wide" over camera 5 (scene re-entry, inline)', gfx_pip_flat: 'PiP of "Studio wide" over camera 6 (scene re-entry, flattened)',
  gfx_two_box: '"Studio wide" twice, left and right (one scene in two places, inline)',
  gfx_package: 'Graphics package (combo: L3 + 2 bugs + clock, flattened)',
  gfx_cam_package: 'Camera 3 + Graphics package as a scene layer (flattened scene re-entry)',
  gfx_formats: 'Every alpha format over camera 2 (one card per format)',
};
// The pack's two scenes with upstream keys (settings.scene_keys): its lower third, and the LIVE bug beside it.
const PACK_SCENE_KEYS = {
  gfx_l3_upstream: [{id: 'l3', source: 'gfx_l3_news', alpha_label: 'clip', on: true, opacity: 1, z: 1}],
  gfx_l3_upstream_live: [{id: 'l3', source: 'gfx_l3_news', alpha_label: 'clip', on: true, opacity: 1, z: 1},
                         {id: 'live', source: 'gfx_bug_live', alpha_label: 'clip', on: true, opacity: 1, z: 2}],
};
// The pack scenes' config.scene_info, with what makes the tiles' INLINE, FLAT and KEY badges as the pack has them; its
// L3 + LIVE scene, with two upstream keys, carries all three too: the most a tile holds beside its label.
function packSceneInfo() {
  const info = Object.fromEntries(Object.entries(ALPHA_SCENES).map(([id, label]) => [id, {label, description: `Items of ${id}.`}]));
  const inline = (scene) => ({scene, flattened: false}), flattened = (scene) => ({scene, flattened: true});
  for (const [id, more] of Object.entries({
    gfx_studio_wide_flat: {flatten: true}, gfx_pip_inline: {uses: [inline('gfx_studio_wide')]},
    gfx_pip_flat: {uses: [flattened('gfx_studio_wide_flat')]}, gfx_two_box: {uses: [inline('gfx_studio_wide')]},
    gfx_package: {flatten: true, keyed_by: ['gfx_package']}, gfx_cam_package: {uses: [flattened('gfx_package')]},
    gfx_l3_upstream_live: {flatten: true, keyed_by: ['l3_live'], uses: [inline('gfx_cam_full')]}}))
    Object.assign(info[id], more);
  return info;
}
function alphaDemoShow({keys = 11, scenes = 12} = {}) {
  const show = bigShow(), {state} = show;
  const kind = (id) => id === 'gfx_package' ? ['scene', 'scene'] : id.startsWith('dsk_') ? ['browser', 'web'] : ['video', 'clip'];
  const sources = ALPHA_KEYS.map(([, label, id]) => ({id, kind: kind(id)[0], alpha_label: kind(id)[1],
                                                     label: id, description: label, width: 1920, height: 1080}));
  state.dsk = Array.from({length: keys}, (_, i) => {
    const [id, label, source] = ALPHA_KEYS[i % ALPHA_KEYS.length], n = Math.floor(i / ALPHA_KEYS.length);
    const on = i < 2;
    return dskKey(n ? `${id}_${n + 1}` : id, source, {label: n ? `${label} #${n + 1}` : label, on, phase: on ? 'on' : 'off', on_air: on,
      ...(source === 'gfx_package' && {items: ['l3', 'logo', 'live', 'clock'].map((item) => ({id: item, source: `gfx_${item}`, on: item !== 'clock'}))})});
  });
  if (scenes === 12) {
    state.scenes = Object.keys(ALPHA_SCENES);
    state.settings.scene_info = packSceneInfo();
    Object.assign(state.status, {pgm_scene: 'gfx_cam_full', pvw_scene: 'gfx_cam_full'});
    state.aux_buses[0].scenes = state.aux_buses[0].scenes.map(() => null);
    state.aux_buses[0].pvw_scene = 'gfx_cam_full';
  }
  Object.assign(state.settings, {alpha_sources: sources, dsk_sources: sources, dsk_max_keys: 32,
                                 dsk_keys: dskKeys(state.dsk)});
  return show;
}

// The 192-input show with the graphics pack: bigShow's scene families less 12 grids, then the pack's 12 scenes, two of
// them with upstream keys beside the overlay family's; the four key pages and the pack's seven keys.
function packShow() {
  const show = alphaDemoShow({keys: 11, scenes: 0}), {state} = show;
  const grids = state.scenes.filter((id) => id.startsWith('grid_')).slice(-12);
  state.scenes = [...state.scenes.filter((id) => !grids.includes(id)), ...Object.keys(ALPHA_SCENES)];
  state.settings.scene_info = packSceneInfo();
  const overlay = [{id: 'lt', source: 'dsk_lower_third', alpha_label: 'web', on: true, opacity: 1, z: 1}];
  state.settings.scene_keys = {...Object.fromEntries(state.scenes.filter((id) => id.startsWith('alpha_overlay_')).map((id) => [id, overlay])),
                               ...PACK_SCENE_KEYS};
  state.scene_keys = {revision: 0, scenes: JSON.parse(JSON.stringify(state.settings.scene_keys))};
  return show;
}

module.exports = {launch, withBrowser, openPage, settle, dskKey, dskKeys, bigShow, alphaDemoShow, packShow};
