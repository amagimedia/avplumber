// Run with Playwright installed (or NODE_PATH pointing to its node_modules) and python3 (or PYTHON).
// All HTTP requests are intercepted; this never applies settings to a live mixer.
const assert = require('node:assert/strict');
const { execFileSync } = require('node:child_process');
const fs = require('node:fs');
const path = require('node:path');
const { chromium } = require('playwright');
// The JSON a Python snippet (lines, run in the repository) prints.
const python = (...lines) => JSON.parse(execFileSync(process.env.PYTHON || 'python3', ['-c', lines.join('\n')],
                                                     {cwd: path.join(__dirname, '../..')}));

(async () => {
  const browser = await chromium.launch({args: ['--no-sandbox'], ...(process.env.CHROMIUM ? {executablePath: process.env.CHROMIUM} : {})});
  try {
    const page = await browser.newPage();
    const errors = [], submissions = [];
    // showCounts: the running show's counts (status.show_counts, setup_runtime.show_counts), when the backend has them.
    let initialSettings = null, showCounts = undefined, rejectApply = false, phase = 'idle';
    // The live show's own aux buses (Program preview and Multiviewer) and a Janus API for extra ones.
    const ownAux = [{id: 'mv', label: 'Program preview', full_rate: false}, {id: 'mv2', label: 'Multiviewer', full_rate: false}];
    let auxStatus = {aux_buses: ownAux, janus_api: true};
    let demoStatus = {};   // status.demos: the fixed demo shows the page offers
    page.on('pageerror', error => errors.push(error.message));
    const html = fs.readFileSync(path.join(__dirname, '../../demos/mixer/setup.html'), 'utf8');
    // The status carries the instance's profile as webui.py serves it: the limits asserted below are tesla_t4's.
    const profiles = python(
      'import json',
      'from demos.mixer.instance_profiles import INSTANCE_PROFILES, InstanceType, mxl_sources',
      'profiles = {t.value: dict(p) for t, p in INSTANCE_PROFILES.items()}',
      // As on the MXL-enabled L4 backend, add the capability detected at runtime.
      'profiles[InstanceType.NVIDIA_L4_CUARRAY]["mxl_sources"] = mxl_sources("8.9")',
      'print(json.dumps(profiles))');
    let instanceType = 'tesla_t4';
    await page.route('http://mixer.test/**', route => {
      if (route.request().url().endsWith('/setup.js')) return route.fulfill({contentType: 'text/javascript',
        body: fs.readFileSync(path.join(__dirname, '../../pyplumber/mixer/gui/assets/setup.js'), 'utf8')});
      if (route.request().url().endsWith('/api/setup')) {
        if (route.request().method() === 'POST') {
          submissions.push(route.request().postDataJSON());
          if (rejectApply) return route.fulfill({status: 400, json: {error: 'Rejected by fixture'}});
        }
        return route.fulfill({json: {phase, message: 'Ready', settings: initialSettings, show_counts: showCounts,
          instance_type: instanceType, profile: profiles[instanceType], ...auxStatus, ...demoStatus}});
      }
      return route.fulfill({contentType: 'text/html', body: html});
    });
    const reset = async (settings = null, counts = undefined) => {
      initialSettings = settings; showCounts = counts;
      await page.goto('http://mixer.test/setup/');
      await page.waitForFunction(() => !document.getElementById('apply').disabled);
    };
    const apply = async () => {
      const count = submissions.length;
      const reply = page.waitForResponse(response => response.url().endsWith('/api/setup') &&
        response.request().method() === 'POST');
      await page.locator('#apply').click();
      await reply;
      assert.equal(submissions.length, count + 1);
      return submissions.at(-1);
    };
    const text = id => page.locator(`#${id}`).textContent();
    const sources = page.locator('#sources'), extraAux = page.locator('#extra-aux');
    await reset();
    const browserMotion = page.locator('#browser-motion');
    assert.equal(await browserMotion.inputValue(), 'static');
    const pending = page.locator('#pending-changes');
    assert.ok(await pending.isHidden());
    await browserMotion.selectOption('dynamic');
    assert.equal(await text('change-heading'), 'Changes from initial settings');
    assert.equal(await text('change-list'), 'Browser overlay: Centered → Moving');
    await browserMotion.selectOption('static');
    assert.ok(await pending.isHidden(), 'reverting an edit clears the review');
    await browserMotion.selectOption('dynamic');
    const movingSettings = await apply();
    assert.equal(movingSettings.browser_motion, 'dynamic');
    assert.ok(await pending.isVisible(), 'POST alone does not confirm the show');
    phase = 'preparing';
    initialSettings = movingSettings;
    await page.waitForFunction(() => document.getElementById('apply').disabled);
    assert.ok(await pending.isVisible(), 'preparation still shows the unconfirmed changes');
    phase = 'running';
    await pending.waitFor({state: 'hidden'});
    assert.equal(await browserMotion.inputValue(), 'dynamic');
    await browserMotion.selectOption('half');
    rejectApply = true;
    await apply();
    assert.equal(await text('feedback'), 'Rejected by fixture');
    assert.equal(await text('change-heading'), 'Changes to apply');
    assert.equal(await text('change-list'), 'Browser overlay: Moving → Half dynamic');
    rejectApply = false;
    await reset({...movingSettings, decode_mix: 'mixed', weights: movingSettings.weights.slice(0,7)});
    assert.ok(await pending.isHidden(), 'older source arrays match the loaded form');
    await browserMotion.selectOption('half');
    const halfSettings = await apply();
    assert.equal(halfSettings.decode_mix, 'mixed', 'unrelated edits preserve the show’s decoder mix');
    assert.equal(halfSettings.browser_motion, 'half');
    await reset(halfSettings);
    assert.equal(await browserMotion.inputValue(), 'half');
    await browserMotion.selectOption('static');
    assert.equal((await apply()).browser_motion, 'static');
    await reset();
    // Unique sources start at the maximum of the default canvas, 10-bit 4:2:2 at 60 fps.
    assert.match(await text('source-limit'), /^Maximum 55 .* measured on tesla_t4\.$/);
    assert.equal(await sources.inputValue(), '55');

    // Every encoded output has its row at the profile's default (nvenc.defaults); the clean feed's
    // only while it is on, though it counts even while off.
    const rows = () => page.locator('#encodes > .output').evaluateAll(rows => rows.map(row =>
      [...row.querySelectorAll('b,small')].map(cell => cell.textContent).join(' | ')));
    assert.deepEqual(await rows(), ['Program | H.264 · 60 fps · 13% NVENC', 'Program HLG | HEVC 10-bit · 60 fps · 18% NVENC',
      'Program preview | H.264 · 30 fps · 6.1% NVENC', 'Multiviewer | H.264 · 30 fps · 6.1% NVENC',
      'Extra aux | H.264 · 30 fps · 6.1% NVENC each · max 3']);
    assert.equal(await text('nvenc-note'), 'NVENC 57% of 80% (clean feed counted while off) · 3 more extra aux fit');
    assert.match(await text('engine-split'), /\. NVENC 57% of 80%\.$/, 'the summary shows the NVENC total');
    const preset = output => page.getByLabel(`${output} preset`, {exact: true});
    const bitrate = output => page.getByLabel(`${output} bitrate, Mbit/s`, {exact: true});
    const defaultsButton = page.locator('#output-defaults');
    assert.equal(await defaultsButton.isDisabled(), true, 'nothing to reset');
    assert.equal(await bitrate('Program HLG').inputValue(), '8');
    await preset('Program').selectOption('p1');
    await bitrate('Program').fill('8.5');
    assert.equal(await text('change-list'), 'Program encode: H.264 · p3 · 6 Mbit/s → H.264 · p1 · 8.5 Mbit/s');
    const encode = (preset, mbps, codec = "h264_nvenc") => ({codec, preset, bitrate_kbps: mbps * 1000});
    const defaults = {sdr: encode('p3', 6), hdr: encode('p3', 8, 'hevc_nvenc'), sdr_clean: encode('p3', 6), mv: encode('p1', 4),
      mv2: encode('p1', 4), extra: encode('p1', 4)};
    const edited = await apply();
    assert.deepEqual(edited.encodes, {...defaults, sdr: encode('p1', 8.5)}, 'an encode edit alone must reach the backend');
    assert.equal('bitrate_kbps' in edited, false);
    for (const value of ['25', '.2', '']) {
      await bitrate('Multiviewer').fill(value);
      assert.equal(await text('error'), 'Multiviewer: the bitrate must be from 0.25 to 20 Mbit/s.');
      assert.equal(await page.locator('#apply').isDisabled(), true, `${value || 'no'} Mbit/s cannot be applied`);
    }
    await bitrate('Multiviewer').fill('20');
    assert.equal((await apply()).encodes.mv2.bitrate_kbps, 20000);
    await defaultsButton.click();
    assert.deepEqual((await apply()).encodes, defaults, 'Defaults resets every preset and bitrate');
    assert.equal(await bitrate('Program').inputValue(), '6');
    assert.equal(await defaultsButton.isDisabled(), true);
    await reset(edited);
    assert.equal(await preset('Program').inputValue(), 'p1', 'saved encodes load');
    assert.equal(await bitrate('Program').inputValue(), '8.5');
    const {encodes: _encodes, ...withoutEncodes} = edited;
    await reset(withoutEncodes);
    assert.deepEqual((await apply()).encodes, defaults, 'settings saved before per-output encodes load the defaults');

    // Legacy per-output settings inherit codecs; each own output is independent of shared extras.
    const codec = output => page.getByLabel(`${output} codec`, {exact: true});
    const legacyEncodes = Object.fromEntries(Object.entries(defaults).map(([id, {codec: _, ...e}]) => [id, e]));
    await reset({...edited, encodes: legacyEncodes});
    assert.deepEqual((await apply()).encodes, defaults);
    assert.equal(await codec('Program HLG').isDisabled(), true);
    assert.deepEqual(await codec('Program HLG').locator('option').evaluateAll(options => options.map(o => o.value)), ['hevc_nvenc']);
    await page.locator('#fps').selectOption('25');
    await page.locator('#dsk-pages input[value=lower_third]').check();
    await page.locator('#clean-feed').check();
    await codec('Program').selectOption('hevc_nvenc');
    await codec('Clean feed').selectOption('hevc_nvenc');
    await codec('Program preview').selectOption('hevc_nvenc');
    await extraAux.fill(await extraAux.getAttribute('max'));
    const h264Extras = Number(await extraAux.inputValue());
    await codec('Extra aux').selectOption('hevc_nvenc');
    assert.ok(Number(await extraAux.getAttribute('max')) > h264Extras, 'the extra capacity calculation uses HEVC cost');
    assert.equal(await page.getByLabel('Extra aux codec', {exact: true}).count(), 1, 'one codec controls all managed extras');
    assert.equal(await codec('Multiviewer').inputValue(), 'h264_nvenc');
    await bitrate('Program').fill('0.25');
    const mixed = await apply();
    assert.equal(mixed.encodes.sdr.bitrate_kbps, 250);
    assert.deepEqual(Object.fromEntries(Object.entries(mixed.encodes).map(([id, e]) => [id, e.codec])), {
      sdr: 'hevc_nvenc', hdr: 'hevc_nvenc', sdr_clean: 'hevc_nvenc', mv: 'hevc_nvenc', mv2: 'h264_nvenc', extra: 'hevc_nvenc'});
    await reset(mixed);
    assert.equal(await codec('Clean feed').inputValue(), 'hevc_nvenc');
    assert.ok((await rows()).some(row => row.startsWith('Program | HEVC · 25 fps')), 'SDR HEVC is not labeled 10-bit');
    await defaultsButton.click();
    assert.deepEqual((await apply()).encodes, defaults, 'Defaults resets codecs as well as preset and bitrate');

    await page.locator('#mode').selectOption('8:422');
    assert.match(await text('canvas-format'), /BT.709, 8-bit 4:2:2/);
    const nv16Setup = await apply();
    assert.equal(nv16Setup.bit_depth, 8);
    assert.equal(nv16Setup.chroma, '422');
    assert.equal(nv16Setup.weights[2], 0);
    await reset(nv16Setup);
    assert.equal(await page.locator('#mode').inputValue(), '8:422');

    // The total follows the maximum unless a lower one is typed; that one stays, within the maximum.
    await reset();
    await page.locator('#fps').selectOption('30');
    assert.equal(await sources.inputValue(), '81');
    await page.locator('#mode').selectOption('8:420');
    assert.equal(await sources.inputValue(), '110');
    await page.locator('#dsk-pages input[value=lower_third]').check();
    assert.equal(await sources.inputValue(), '109', 'a key page takes a source');
    await sources.fill('70');
    await page.locator('#fps').selectOption('60');
    assert.equal((await apply()).source_count, 70, 'a lower total stays');
    await page.locator('#mode').selectOption('10:422');
    assert.equal((await apply()).source_count, 54, 'capped at the maximum');
    await page.locator('#fps').selectOption('25');
    assert.equal(await sources.inputValue(), '70', 'and back below it');
    await sources.fill('120');
    assert.equal(await sources.inputValue(), '80', 'above the maximum is the maximum');
    await page.locator('#fps').selectOption('60');
    assert.equal(await sources.inputValue(), '54', 'and follows it again');
    // 59.94 is the exact 60000/1001: the 60 fps limits, its own label, and the exact value applied.
    await page.locator('#fps').selectOption('60000/1001');
    assert.equal(await sources.inputValue(), '54', '59.94 admits what 60 does');
    assert.ok((await rows()).some(row => row.startsWith('Program |') && row.includes('· 59.94 fps ·')), 'the program shows 59.94');
    assert.ok((await rows()).some(row => row.includes('· 29.97 fps ·')), 'the AUX run at half, 29.97');
    assert.equal((await apply()).fps, '60000/1001');
    await page.locator('#fps').selectOption('60');
    await reset({...edited, fps: 30, bit_depth: 8, chroma: '420', source_count: 40, dsk: []});
    assert.equal(await sources.inputValue(), '40', 'a saved lower total loads');
    await reset({...edited, fps: 30, bit_depth: 8, chroma: '420', source_count: 110, dsk: []});
    await page.locator('#fps').selectOption('60');
    assert.equal(await sources.inputValue(), '75', 'a saved maximum follows the maximum');
    await sources.fill('');
    assert.equal(await sources.inputValue(), '', 'clearing leaves an editable blank');
    assert.equal(await page.locator('#apply').isDisabled(), true, 'no total cannot be applied');
    await sources.press('8');
    const eight = await apply();
    assert.deepEqual([eight.source_count, eight.weights.reduce((a, b) => a + b, 0)], [8, 8], 'typing a replacement restores a valid setup');

    // Editing the global total restores Balanced counts, the docs' table with four key pages
    // (cookbook source-limits.html: SDR NVDEC, HLG NVDEC, HLG v210, browser, NV12, P010).
    assert.equal(await page.locator('#source-controls input[type=number]').count(), 10);
    assert.equal(await page.locator('#count-sdr_mxl').isVisible(), false, 'no MXL without a measured limit');
    const balanced = {'8:420': [[40, 0, 0, 36, 30, 0], [36, 0, 0, 36, 34, 0], [22, 0, 0, 36, 20, 0], [18, 0, 0, 36, 17, 0]],
      '10:420': [[16, 19, 0, 31, 10, 10], [15, 18, 0, 30, 12, 11], [10, 12, 0, 34, 7, 6], [8, 10, 0, 28, 6, 5]],
      '10:422': [[14, 13, 3, 27, 10, 10], [13, 13, 3, 25, 12, 11], [11, 11, 3, 24, 7, 6], [9, 9, 2, 20, 6, 5]]};
    await reset({...eight, source_count: 110, dsk: ['lower_third', 'ticker', 'bug_left', 'bug_right']});
    for (const [mode, mixes] of Object.entries(balanced)) {
      await page.locator('#mode').selectOption(mode);
      for (const [i, fps] of [25, 30, 50, 60].entries()) {
        await page.locator('#fps').selectOption(String(fps));
        const {weights: [sdr, hlg, v210, sdr422, browser, nv12, p010], source_count} = await apply();
        assert.deepEqual([sdr, hlg, v210, browser, nv12, p010], mixes[i], `${mode} at ${fps} fps`);
        assert.equal(sdr422 + sdr + hlg + v210 + browser + nv12 + p010, source_count);
        assert.equal(await page.locator('#count-browser').inputValue(), String(browser));
      }
    }
    assert.equal(await page.locator('#count-sdr422').isVisible(), true, 'supported zero-count types remain editable');
    await page.locator('#scenes').fill('193');
    assert.equal((await apply()).scene_count, 192);
    // The browser frames in flight are not a setup control: the show takes the default.
    assert.equal(await page.locator('#browser-frame-queue').count(), 0);
    assert.equal(await page.locator('#browser-ring-size').count(), 0);
    assert.equal('browser_frame_queue' in await apply(), false);
    assert.equal('browser_ring_size' in await apply(), false);

    // Extra aux outputs fill NVENC to the profile's budget beside the program, its HLG copy on a
    // 10-bit canvas, the clean feed and the two own buses, at the defaults (setup_runtime.extra_aux_limit).
    for (const [mode, limits] of [['8:420', [11, 8, 9, 6]], ['10:420', [10, 7, 6, 3]]]) {
      await reset();
      await page.locator('#mode').selectOption(mode);
      await page.locator('#dsk-pages input[value=lower_third]').check();
      await page.locator('#clean-feed').check();
      for (const [i, fps] of [25, 30, 50, 60].entries()) {
        await page.locator('#fps').selectOption(String(fps));
        assert.equal(await extraAux.getAttribute('max'), String(limits[i]), `${mode} at ${fps} fps`);
        await extraAux.fill('99');
        const setup = await apply();
        assert.equal(setup.extra_aux, limits[i], `${mode} at ${fps} fps stops at ${limits[i]}`);
        assert.equal(setup.clean_feed, true);
      }
    }
    assert.deepEqual((await rows()).map(row => row.split(' | ')[0]),
      ['Program', 'Program HLG', 'Clean feed', 'Program preview', 'Multiviewer', 'Extra aux'], 'the clean feed on has its row');
    // A change that lowers the limit lowers the count; one that raises it leaves the count.
    await reset();
    await page.locator('#mode').selectOption('8:420');
    await page.locator('#dsk-pages input[value=lower_third]').check();
    await page.locator('#clean-feed').check();
    await page.locator('#fps').selectOption('25');
    await extraAux.fill('10');
    await page.locator('#fps').selectOption('30');
    assert.equal(await extraAux.inputValue(), '8');
    await page.locator('#mode').selectOption('10:420');
    assert.equal(await extraAux.inputValue(), '7');
    await page.locator('#mode').selectOption('8:420');
    assert.equal(await extraAux.inputValue(), '7');
    await page.locator('#mode').selectOption('10:420');
    // The clean feed counts even while off: the maximum does not move with it.
    await page.locator('#clean-feed').uncheck();
    assert.equal(await extraAux.getAttribute('max'), '7');
    assert.equal((await apply()).extra_aux, 7);
    assert.equal((await rows()).some(row => row.startsWith('Clean feed')), false);
    assert.equal(await text('nvenc-note'), 'NVENC 77% of 80% (clean feed counted while off) · no more extra aux fit');
    await extraAux.fill('2');
    // Over the budget the page names the output to lower and refuses as the server does: the
    // programs and the clean feed at p5 at 60 fps (as tests/test_setup_runtime.py's OVER_BUDGET).
    await page.locator('#clean-feed').check();
    await page.locator('#fps').selectOption('60');
    for (const output of ['Program', 'Clean feed', 'Program HLG']) await preset(output).selectOption('p5');
    assert.equal(await text('nvenc-note'), 'Over budget: NVENC 95% of 80%. Lower Program to p3.');
    assert.equal(await text('error'), 'The encodes need 94.7% of NVENC, above its 80% budget: choose faster presets.');
    assert.equal(await page.locator('#apply').isDisabled(), true, 'encodes above the budget cannot be applied');
    assert.equal(await page.locator('#nvenc-bar.over').count(), 1);
    assert.deepEqual([await extraAux.inputValue(), await extraAux.isDisabled()], ['0', true], 'no room, no extra aux');
    await preset('Program').selectOption('p3');
    assert.equal(await text('error'), '');
    assert.equal(await extraAux.getAttribute('max'), '0');
    await preset('Program HLG').selectOption('p1');
    assert.equal(await extraAux.getAttribute('max'), '2');
    await extraAux.fill('2');
    const fitted = await apply();
    assert.deepEqual([fitted.extra_aux, fitted.encodes.sdr_clean.preset, fitted.encodes.hdr.preset], [2, 'p5', 'p1']);
    await reset(fitted);
    assert.equal(await extraAux.inputValue(), '2', 'the saved count loads');
    const {extra_aux: _, ...older} = fitted;
    await reset(older);
    assert.equal((await apply()).extra_aux, 0, 'settings saved before extra aux outputs load with none');
    auxStatus = {aux_buses: [], janus_api: false};
    await reset(fitted);
    assert.equal(await extraAux.count(), 0);
    assert.match(await text('nvenc-note'), / · extra aux need webui\.py --janus-api$/);
    assert.deepEqual((await rows()).map(row => row.split(' | ')[0]), ['Program', 'Program HLG', 'Clean feed'], 'no own buses, no extra row');
    assert.equal((await apply()).extra_aux, 0, 'without a Janus API there are none');
    // The L4's 10-bit canvases have their own limits (mode_limits): the largest show is the measured
    // mix, NVDEC and the browser windows full, v210 the only upload on 4:2:2 and none on 4:2:0.
    instanceType = 'nvidia_l4';
    await reset();
    await page.locator('#scenes').fill('257');
    assert.equal((await apply()).scene_count,256,'only L4 exposes the validated 256-scene limit');
    assert.match(await text('source-limit'), /^Maximum 88 .* measured on nvidia_l4\.$/);
    assert.deepEqual((await apply()).weights, [22, 22, 4, 0, 40, 0, 0, 0, 0, 0]);
    await page.locator('#mode').selectOption('10:420');
    assert.match(await text('source-limit'), /^Maximum 88 /);
    assert.deepEqual((await apply()).weights, [22, 26, 0, 0, 40, 0, 0, 0, 0, 0]);   // the v210 share folds into the HLG decodes
    await page.locator('#fps').selectOption('30');
    await page.locator('#mode').selectOption('8:420');
    assert.match(await text('source-limit'), /^Maximum 170 /);
    assert.deepEqual((await apply()).weights, [83, 0, 0, 0, 40, 47, 0, 0, 0, 0]);
    // The adopted L4 show has 26 managed AUX, not 28 fixed outputs. HDR60 reduces that tail.
    auxStatus = {aux_buses: ownAux, janus_api: true};
    await reset({...eight, fps: 25, bit_depth: 8, chroma: '420', extra_aux: 26,
      encodes: {...defaults, sdr: encode('p5', 6), mv: encode('p3', 4), mv2: encode('p3', 4), extra: encode('p3', 4)}});
    await page.locator('#fps').selectOption('60');
    await page.locator('#mode').selectOption('10:420');
    assert.equal(await extraAux.inputValue(), '13');
    assert.match(await text('aux-adjustment'), /automatically reduced .* to 13/);
    assert.match(await text('nvenc-note'), /^NVENC 72% of 75%/);
    assert.equal(await text('error'), '');
    assert.equal((await apply()).extra_aux, 13);
    await page.locator('#mode').selectOption('10:422');
    assert.equal(await extraAux.inputValue(), '12');
    assert.match(await text('aux-adjustment'), /automatically reduced .* to 12/);
    assert.match(await text('nvenc-note'), /^NVENC 69% of 70%/);
    assert.ok(await pending.isVisible());
    assert.match(await text('change-list'), /Canvas: SDR · 8-bit · 4:2:0 → HDR · 10-bit · 4:2:2/);
    assert.match(await text('change-list'), /Extra AUX: 26 → 12/);
    await page.locator('#other-changes summary').click();
    assert.ok(await page.locator('#other-changes li').first().isVisible());
    const hdr422=await apply();
    assert.equal(hdr422.extra_aux, 12);
    assert.equal(hdr422.encodes.sdr.preset, 'p5', 'budget changes preserve operator presets');
    await page.locator('#fps').selectOption('30');
    assert.match(await text('nvenc-note'), /^NVENC .* of 80%/);
    await page.locator('#mode').selectOption('8:420');
    await page.locator('#fps').selectOption('25');
    await defaultsButton.click();
    await extraAux.fill('30');
    assert.equal((await apply()).extra_aux, 22, 'program and reserved clean feed plus two fixed buses leave 22 of 26 outputs');
    for(const mode of ['10:420','10:422']){
      await page.locator('#mode').selectOption(mode);
      for(const [fps,maximum] of [[25,15],[30,15],[50,mode==='10:420'?13:12],[60,mode==='10:420'?13:12]]){
        await page.locator('#fps').selectOption(String(fps));
        await extraAux.fill('30');
        const setup=await apply();
        assert.equal(setup.extra_aux,maximum,`${mode} at ${fps} keeps VRAM output margin even with fast presets`);
        assert.ok(setup.weights[1]<=profiles.nvidia_l4.nvdec_hdr_decodes[fps]);
      }
    }
    const v210Error=await page.evaluate(()=>{try{sourceCounts(5,[0,0,0,1,0,0,0,0,0,0]);return '';}catch(error){return error.message;}});
    assert.match(v210Error, /4:2:2 upload is limited to 4/);
    assert.deepEqual(await page.evaluate(()=>sourceCounts(4,[0,0,1,1,0,0,0,0,0,0])), [0,0,2,2,0,0,0,0,0,0]);
    instanceType = 'nvidia_l4_cuarray';
    await reset();
    await page.locator('#mode').selectOption('10:420');
    for (const input of await page.locator('#dsk-pages input').all()) await input.check();
    for (const [fps, count] of [['25',40], ['30',40], ['50',40], ['60',30], ['50',40]]) {
      await page.locator('#fps').selectOption(fps);
      const setup = await apply();
      assert.equal(setup.weights[4] + setup.dsk.length, count, `browser allocation at ${fps} fps`);
      assert.match(await text('browser-max'), new RegExp(`maximum ${count}$`));
      for (const id of ['mv', 'mv2', 'extra']) assert.equal(setup.encodes[id].preset, 'p1');
    }
    // Manual edits change only that type and recalculate the total, including zero.
    await reset();
    await page.locator('#mode').selectOption('8:420');
    await page.locator('#fps').selectOption('30');
    const count = id => page.locator(`#count-${id}`);
    assert.equal(await sources.inputValue(), '192');
    await count('browser').fill('10');
    assert.equal(await sources.inputValue(), '162');
    assert.equal(await count('sdr420').inputValue(), '105');
    assert.equal(await count('sdr420_raw').inputValue(), '47');
    const reducedBrowsers=await apply();
    await reset(reducedBrowsers);
    assert.equal(await count('browser').inputValue(), '10', 'custom counts survive reload');
    await count('sdr420_raw').fill('0');
    assert.equal(await sources.inputValue(), '115');
    await count('browser').fill('0');
    assert.deepEqual((await apply()).weights, [105,0,0,0,0,0,0,0,0,0]);
    assert.equal(await count('browser').isVisible(),true);
    assert.equal(await count('sdr420_raw').isVisible(),true);
    await count('sdr420').fill('999');
    assert.equal(await count('sdr420').inputValue(), '105', 'NVDEC cannot exceed its pool');
    await page.locator('#fps').selectOption('60');
    assert.deepEqual((await apply()).weights,[40,0,0,0,0,0,0,0,0,0], 'rate changes reduce counts without filling disabled types');
    await page.locator('#fps').selectOption('30');
    await sources.fill('192');
    assert.deepEqual((await apply()).weights,[105,0,0,0,40,47,0,0,0,0], 'global total restores the default mix');
    // MXL sources take raw upload units, up to the profile's limit.
    await count('sdr420_raw').fill('31');
    await count('sdr_mxl').fill('99');
    assert.equal(await count('sdr_mxl').inputValue(),'16');
    assert.match(await text('engine-split'), / 16 MXL /);
    assert.deepEqual((await apply()).weights,[105,0,0,0,40,31,0,16,0,0]);
    await count('sdr420_raw').fill('99');
    assert.equal(await count('sdr420_raw').inputValue(),'31', 'the units MXL holds are not free');
    await sources.fill('192');
    await count('browser').fill('999');
    assert.equal(await count('browser').inputValue(),'40');
    for(const input of await page.locator('#dsk-pages input').all())await input.check();
    assert.equal(await count('browser').inputValue(),'36', 'keys reserve browser and total capacity');
    assert.equal(await sources.inputValue(),'188');
    await count('sdr420').fill('');
    assert.equal(await page.locator('#apply').isDisabled(),true);
    await count('sdr420').fill('105');
    assert.equal(await page.locator('#apply').isDisabled(),false);

    // Shared HDR decode and upload budgets apply even with all other types disabled.
    instanceType='tesla_t4';
    await reset();
    await page.locator('#mode').selectOption('10:420');
    await page.locator('#fps').selectOption('25');
    for(const id of ['sdr420','hlg420','browser','sdr420_raw','hlg420_raw'])await count(id).fill('0');
    assert.equal(await sources.inputValue(),'0');
    assert.equal(await page.locator('#apply').isDisabled(),true,'at least one source is required');
    await count('hlg420_raw').fill('999');
    assert.equal(await count('hlg420_raw').inputValue(),'15','P010 costs two upload units');
    await count('sdr420_raw').fill('999');
    assert.equal(await count('sdr420_raw').inputValue(),'0','NV12 shares the upload budget');
    await count('hlg420_raw').fill('5');
    await count('sdr420_raw').fill('999');
    assert.equal(await count('sdr420_raw').inputValue(),'20');
    await count('hlg420').fill('30');
    await count('sdr420').fill('999');
    assert.equal(await count('sdr420').inputValue(),'10','SDR and HDR share NVDEC capacity');
    await count('browser').fill('999');
    assert.equal(await sources.inputValue(),await sources.getAttribute('max'),'total cap binds before the remaining browser capacity');
    const bounded=await apply();
    assert.equal(bounded.weights.reduce((a,b)=>a+b,0),bounded.source_count);

    instanceType='nvidia_l4_cuarray';
    await reset();
    await page.locator('#mode').selectOption('10:420');
    await page.locator('#fps').selectOption('30');
    await count('sdr420').fill('0');
    await count('hlg420').fill('999');
    assert.equal(await count('hlg420').inputValue(),'53','HDR surface budget is separate from total NVDEC');
    // Desktop buttons stage a complete setup without posting. A saved 96-input show keeps its
    // own mix on reload even when the host suggests 192.
    instanceType='geforce';
    const desktopPreset=(source_count,weights)=>({source_count,weights,scene_count:256,
      orientation:'landscape',fps:25,bit_depth:8,chroma:'420',layout:'balanced',extra_aux:0,
      clean_feed:true,dsk:['lower_third','ticker','bug_left','bug_right'],encodes:{}});
    const presets={'96':desktopPreset(92,[60,0,0,0,16,16,0,0,0,0]),'192':desktopPreset(188,[120,0,0,0,36,32,0,0,0,0])};
    auxStatus={aux_buses:ownAux,janus_api:true,desktop:{presets,suggested:'192',fits:{96:true,192:true}}};
    await reset();
    assert.equal(await sources.inputValue(),'188','a fresh desktop starts with the suggested size');
    const before=submissions.length;
    await page.getByRole('button',{name:'96 inputs',exact:true}).click();
    assert.equal(submissions.length,before);
    assert.equal(await page.locator('#source-total').textContent(),'96');
    const low=await apply();
    assert.deepEqual(low.weights,presets[96].weights);
    assert.equal(low.source_count+low.dsk.length,96);
    await reset(low);
    assert.deepEqual((await apply()).weights,low.weights);
    await page.getByRole('button',{name:'192 inputs · suggested'}).click();
    const high=await apply();
    assert.deepEqual(high.weights,presets[192].weights);
    assert.equal(high.source_count+high.dsk.length,192);
    // A key row may key the pages combo again elsewhere (scene:0), offered and kept while the combo is on.
    const combo=[{source:'scene:0',place:'bug_right',on:false},{source:'combo:pages',place:'full',on:true}];
    await reset({...low,dsk:['lower_third','ticker'],dsk_keys:combo});
    const keySource=page.locator('#dsk-rows select[aria-label="Key source"]');
    assert.equal(await keySource.inputValue(),'scene:0');
    assert.equal(await keySource.locator('option:checked').textContent(),'Graphics combo, again');
    assert.deepEqual((await apply()).dsk_keys,combo);
    await page.locator('#dsk-combo').uncheck();
    await page.locator('#dsk-add').click();
    assert.equal(await keySource.nth(1).locator('option[value="scene:0"]').count(),0,'no combo to key again');
    assert.equal(await extraAux.getAttribute('max'),'8');
    await sources.fill('8');
    assert.equal((await apply()).source_count,8);
    // Alpha clips: a count of their own within the profile's limit at the rate (CPU decode), in the chosen
    // format; a saved setup of nine weights, from before them, loads with none.
    const alpha=profiles.geforce.alpha_clips[25];
    assert.equal(await count('alpha').isVisible(),true);
    assert.equal(await page.locator('#alpha-max').textContent(),` · maximum ${alpha}`);
    await count('alpha').fill(String(alpha+3));
    await page.locator('#alpha-format').selectOption('qtrle');
    const keyed=await apply();
    assert.deepEqual([keyed.weights.length,keyed.weights[9],keyed.alpha_format],[10,alpha,'qtrle']);
    assert.equal(keyed.weights.reduce((a,b)=>a+b,0),keyed.source_count);
    await reset({...low,weights:low.weights.slice(0,9)});
    assert.deepEqual((await apply()).weights,low.weights);
    // Shows the planner built (recipe_for, show_counts): loaded with nothing to apply, applied with the same counts.
    const shows = python(
      'import json',
      'from demos.mixer import gpu_spec, setup_runtime as sr',
      'from demos.mixer.instance_profiles import INSTANCE_PROFILES, InstanceType, geforce_profile',
      'big = geforce_profile(gpu_spec.GpuSpec("GPU", "12.0", 16303, 11200, 2, 2, True))',
      'small = geforce_profile(gpu_spec.GpuSpec("GPU", "12.0", 16303, 3000, 2, 2, True))',
      'plain, t4 = INSTANCE_PROFILES[InstanceType.GEFORCE], INSTANCE_PROFILES[InstanceType.TESLA_T4]',
      'user = [40, 0, 0, 0, 16, 8, 0, 0, 0, 8]',
      'keys = [{"source": "alpha:0", "place": "lower_third", "on": False}, {"source": "alpha:1", "place": "bug_right", "on": False}]',
      'test = {"fps": 25, "bit_depth": 8, "chroma": "422", "source_count": 92, "weights": [40, 0, 0, 20, 16, 8, 0, 0, 0, 8],',
      '        "dsk": ["lower_third", "ticker", "bug_left", "bug_right"], "clean_feed": True, "dsk_keys": keys}',
      'pack = {"orientation": "landscape", "bit_depth": 8, "chroma": "420", "fps": 25, "scene_count": 32}',
      'def show(profile, **s):',
      '    recipe = sr.recipe_for(profile, {**sr.desktop_preset(96, profile), "dsk": [], "clean_feed": False, "graphics_pack": "off", "extra_aux": 0, **s})',
      '    return {"profile": profile, "saved": recipe["setup"], "counts": sr.show_counts(recipe)}',
      'print(json.dumps({',
      '  "scaled": show(big, **test),',   // the test show: capped total, weights saved as proportions
      '  "exact": show(plain, **test),',  // weights that sum to source_count, alpha and v210 capped by the planner
      '  "tie": show(plain, fps=25, bit_depth=10, chroma="420", source_count=12, weights=user, dsk_keys=[keys[1]]),',
      '  "t4": show(t4, fps=25, bit_depth=8, chroma="420", source_count=30, weights=user),',
      '  "shrunk": [show(big, fps=25, bit_depth=8, chroma="420", source_count=n, weights=[40, 0, 0, 0, 16, 8, 0, 0, 0, 8])',
      '             for n in (12, 92)],',
      '  "small": small,',
      // With the graphics pack, whose decodes and CPU decoding come out of the show's budgets: a show above the limit
      // (proportions saved), one with its alpha clips at what the pack leaves of the CPUs, keyed, and one without the pack.
      '  "pack": show(big, **pack, source_count=200, weights=user, graphics_pack="gallery"),',
      '  "packKeyed": show(plain, **pack, source_count=12, weights=[9] + [0] * 8 + [3], graphics_pack="on",',
      '                    dsk_keys=[{**keys[0], "source": "alpha:2"}]),',
      '  "unpacked": show(plain, **pack, source_count=12, weights=[8] + [0] * 8 + [4], dsk_keys=[{**keys[0], "source": "alpha:3"}])}))');
    // The form's counts by type index (the fields are in sourceGroups order).
    const formCounts = () => page.evaluate(()=>types.map(t=>Number(document.getElementById(`count-${t.id}`).value)));
    const names = await page.evaluate(()=>types.map(t=>t.name));
    const plainGeforce = profiles.geforce;
    const loadShow = async ({profile, saved, counts}) => {
      profiles.geforce = profile;
      await reset(saved, counts);
      await page.waitForFunction(()=>document.getElementById('change-heading').textContent==='Changes to apply');
    };
    assert.notEqual(shows.scaled.saved.weights.reduce((a,b)=>a+b,0),shows.scaled.saved.source_count,'the fixture saves proportions');
    assert.equal(shows.scaled.counts[9],shows.scaled.profile.alpha_clips[25],'the planner caps the alpha clips at the desktop CPUs');
    assert.deepEqual(shows.exact.counts,[60,0,0,4,24,0,0,0,0,4],'the planner caps v210 and alpha and moves the rest');
    assert.deepEqual(shows.tie.counts,[7,0,0,0,3,0,0,0,0,2],'the planner breaks the .5 tie for the alpha clips');
    assert.deepEqual([shows.t4.counts[0],shows.t4.counts[5]],[18,3]);
    // A built show loads with nothing to apply, its own counts and key rows, and applies the same counts.
    const keepsCounts = async (name, built) => {
      await loadShow(built);
      assert.ok(await pending.isHidden(), `${name}: no change on load: ${await text('change-list')}`);
      assert.deepEqual(await formCounts(), built.counts, `${name}: the form shows the show's counts`);
      assert.ok(await page.locator('#source-removal').isHidden(), `${name}: ${await text('source-removal')}`);
      assert.equal(await text('error'), '', `${name}: the show's key rows are within its counts`);
      const applied = await apply();
      assert.deepEqual([applied.weights, applied.source_count, applied.graphics_pack],
        [built.counts, built.counts.reduce((a,b)=>a+b,0), built.saved.graphics_pack], `${name}: Apply keeps the show's counts`);
    };
    for (const name of ['scaled', 'exact', 'tie', 't4']) await keepsCounts(name, shows[name]);
    // Lowering the clips below a key's flags the row, says what Apply would remove, and blocks it.
    await loadShow(shows.scaled);
    await count('alpha').fill('1');
    assert.equal(await text('source-removal'),`Apply removes sources the running show has: Alpha clip ${shows.scaled.counts[9]} → 1.`);
    assert.equal(await page.locator('#dsk-rows select[aria-invalid="true"]').count(),1);
    assert.equal(await text('error'),'A key uses Alpha clip 2, which this setup does not have: add the source or remove the key.');
    assert.equal(await page.locator('#apply').isDisabled(),true);
    await page.locator('#dsk-rows .dsk-row').nth(1).locator('button').click();
    assert.equal(await text('error'),'');
    assert.deepEqual((await apply()).dsk_keys,[shows.scaled.saved.dsk_keys[0]]);
    // A profile with lower limits than the one that built the show (a backend restarted with less VRAM free):
    // every type the form has fewer of is named with the show's real count, in the review and the removal note.
    for (const built of shows.shrunk) {
      await loadShow({...built, profile: shows.small});
      const form = await formCounts(), lost = built.counts.map((n,i)=>n>form[i]?i:-1).filter(i=>i>=0);
      // 12 sources fit the smaller profile as they are; 92 do not.
      assert.equal(lost.length>0,built.saved.source_count>12,`${built.counts} → ${form}`);
      assert.equal(await text('source-removal'),lost.length?
        `Apply removes sources the running show has: ${lost.map(i=>`${names[i]} ${built.counts[i]} → ${form[i]}`).join(', ')}.`:'');
      const review = await page.locator('#pending-changes li').allTextContents();
      for (const i of lost) assert.ok(review.includes(`${names[i]}: ${built.counts[i]} → ${form[i]}`),`${names[i]} in ${review}`);
    }
    // A backend without show_counts (a show adopted without a recipe) loads the saved weights as the page allocates them.
    await loadShow({...shows.scaled, counts: undefined});
    assert.ok(await pending.isHidden(),`no change on load: ${await text('change-list')}`);
    assert.ok(await page.locator('#source-removal').isHidden());
    profiles.geforce = plainGeforce;
    // The graphics pack and its gallery toggles, refused canvases, the Alpha DSK demo preset; hidden for an older backend.
    assert.equal(await page.locator('#pack-toggles').isHidden(), true);
    const [alphaPreset, packStatus] = python('import json', 'from demos.mixer.setup_runtime import alpha_dsk_preset, pack_status',
                                             'print(json.dumps([alpha_dsk_preset(), pack_status()]))');
    demoStatus = {demos: {alpha_dsk: {label: 'Alpha DSK demo', settings: alphaPreset}}, graphics_pack: packStatus};
    const pack = page.locator('#graphics-pack'), gallery = page.locator('#pack-gallery');
    await reset(high);
    assert.equal(await pack.isChecked(), false);
    assert.equal(await page.locator('#gallery-toggle').isHidden(), true);
    assert.match(await text('pack-note'), /^Adds 11 graphics as sources \(2 NVDEC decodes; the rest decoded on the CPUs, 1 alpha clip unit\), 7 keys and 11 scenes, which the mixer page lists under Graphics/);
    assert.match(await text('preset-memory'), /Counts include four keys and the graphics pack\.$/);
    await pack.check();
    assert.equal(await page.locator('#gallery-toggle').isVisible(), true);
    // The 192-input show at the limit: the pack's 11 come out of the show's own sources, the total stays 192.
    assert.equal(await sources.inputValue(), '177');
    assert.equal(await page.locator('#source-total').textContent(), '192');
    assert.match(await text('source-limit'), /^Maximum 177 unique sources beside the graphics pack's 11 at 25 fps/);
    assert.match(await text('preset-memory'), /With the graphics pack, 11 more are its graphics: 177 of 192 inputs are the show's own\.$/);
    assert.match(await text('engine-split'), / \+ 4 key \+ 11 graphics pack \(2 NVDEC\)\./);
    assert.equal(await page.locator('#scenes').getAttribute('max'), String(profiles.geforce.max_scenes - 11));
    const withPack = await apply();
    assert.equal(withPack.graphics_pack, 'on');
    assert.equal(withPack.source_count + withPack.dsk.length + 11, 192);
    assert.match(await text('change-list'), /Graphics pack: Off → On/);
    await gallery.check();
    assert.equal((await apply()).graphics_pack, 'gallery');
    await reset({...withPack, graphics_pack: 'gallery'});
    assert.deepEqual([await pack.isChecked(), await gallery.isChecked()], [true, true]);
    // A 10-bit or portrait canvas: off, disabled, the reason as its title and in the note.
    for (const [control, value] of [['#mode', '10:422'], ['#orientation', 'portrait']]) {
      await reset({...withPack, graphics_pack: 'on'});
      await page.locator(control).selectOption(value);
      assert.deepEqual([await pack.isChecked(), await pack.isDisabled()], [false, true], value);
      const reason = packStatus.refused[`${await page.locator('#orientation').inputValue()} ${await page.locator('#mode').inputValue()}`];
      assert.ok(reason && await pack.getAttribute('title') === reason, value);
      assert.equal(await text('pack-note'), `${reason}.`);
      assert.equal((await apply()).graphics_pack, 'off');
    }
    // The pack's shows as the planner built them: the page loads their own counts (the pack's share of NVDEC and of
    // the alpha clips taken out as the planner takes it), has nothing to apply and applies the same counts.
    assert.equal(shows.pack.counts[9], plainGeforce.alpha_clips[25] - packStatus.cost['25'].gallery.cpu_units);
    assert.notEqual(shows.pack.saved.weights.reduce((a,b)=>a+b,0), shows.pack.saved.source_count, 'the fixture saves proportions');
    for (const name of ['pack', 'packKeyed']) await keepsCounts(name, shows[name]);
    // Taking the pack off, or its gallery, names its graphics, keys and scenes Apply removes.
    await loadShow(shows.pack);
    await gallery.uncheck();
    assert.equal(await text('source-removal'), 'Apply removes sources the running show has: Graphics pack (27 → 11 graphics, 12 → 11 scenes).');
    await pack.uncheck();
    assert.equal(await text('source-removal'), 'Apply removes sources the running show has: Graphics pack (27 → 0 graphics, 7 → 0 keys, 12 → 0 scenes).');
    // Turning the pack on takes CPU decoding from the alpha clips: a key on a clip the show loses is flagged and blocks Apply.
    await loadShow(shows.unpacked);
    assert.equal(shows.unpacked.counts[9], plainGeforce.alpha_clips[25]);
    await pack.check();
    const clips = plainGeforce.alpha_clips[25] - packStatus.cost['25'].on.cpu_units;
    assert.equal((await formCounts())[9], clips);
    assert.equal(await text('source-removal'), `Apply removes sources the running show has: Alpha clip ${clips + 1} → ${clips}.`);
    assert.equal(await page.locator('#dsk-rows select[aria-invalid="true"]').count(), 1);
    assert.equal(await text('error'), `A key uses Alpha clip ${clips + 1}, which this setup does not have: add the source or remove the key.`);
    assert.equal(await page.locator('#apply').isDisabled(), true);
    // Off again, the clips stay as the pack left them until the operator raises them.
    await pack.uncheck();
    await count('alpha').fill(String(clips + 1));
    assert.equal(await text('error'), '');
    assert.ok(await page.locator('#source-removal').isHidden(), await text('source-removal'));
    profiles.geforce = plainGeforce;
    // The Alpha DSK demo preset: six cameras and the pack with its gallery, every control still editable.
    await reset(low);
    await page.locator('#demo-buttons button', {hasText: 'Alpha DSK demo'}).click();
    assert.equal(await sources.isDisabled(), false);
    assert.equal(await page.locator('#dsk-add').isDisabled(), false);
    assert.equal(await page.locator('#source-total').textContent(), String(6 + 27));
    const demo = await apply();
    assert.deepEqual([demo.graphics_pack, demo.weights[0], demo.source_count, demo.scene_count, demo.clean_feed, demo.orientation, demo.bit_depth],
                     ['gallery', 6, 6, 6, true, 'landscape', 8]);
    const {graphics_pack: omitted, ...former} = {...demo, show: 'alpha_dsk', scene_count: 1};
    await reset(former);   // saved as the former fixed demo show
    assert.deepEqual([await pack.isChecked(), await gallery.isChecked()], [true, true]);
    assert.equal((await apply()).graphics_pack, 'gallery');
    // An instance with one alpha clip unit at 60 fps (the T4): the gallery's two do not fit, as the server says.
    instanceType = 'tesla_t4';
    await reset(alphaPreset);
    await page.locator('#fps').selectOption('60');
    assert.equal(await text('error'), 'The graphics pack with its format gallery needs 2 alpha clip units of CPU decoding at 60 fps; this instance has 1.');
    assert.equal(await page.locator('#apply').isDisabled(), true);
    await gallery.uncheck();
    assert.equal(await text('error'), '');
    assert.equal((await apply()).graphics_pack, 'on');
    instanceType = 'geforce';
    // Room for 20 sources at 25 fps and 10 at 50: the pack refused with the planner's reason, on and off.
    const crowded = python(
      'import json',
      'from demos.mixer import setup_runtime as sr',
      'from demos.mixer.instance_profiles import INSTANCE_PROFILES, InstanceType',
      'plain = INSTANCE_PROFILES[InstanceType.GEFORCE]',
      'def refusal(fps, pack):',
      '    try:',
      '        sr.recipe_for({**plain, "sources": {**plain["sources"], 25: 20, 50: 10}},',
      '                      {**sr.alpha_dsk_preset(plain), "fps": fps, "graphics_pack": pack})',
      '    except ValueError as error:',
      '        return str(error)',
      'print(json.dumps({"gallery": refusal(25, "gallery"), "on": refusal(25, "on"), "none": refusal(50, "on")}))');
    assert.ok(crowded.gallery && crowded.on === null && crowded.none, 'the fixture refuses the gallery at 25 fps and the pack at 50');
    profiles.geforce = {...plainGeforce, sources: {...plainGeforce.sources, 25: 20, 50: 10}};
    await reset({...alphaPreset, fps: 25, graphics_pack: 'on'});
    await gallery.check();
    assert.equal(await text('error'), `${crowded.gallery}.`);
    assert.equal(await text('pack-note'), `${crowded.gallery}.`);
    assert.equal(await page.locator('#apply').isDisabled(), true);
    await gallery.uncheck();
    assert.equal(await text('error'), '');
    await page.locator('#fps').selectOption('50');
    assert.equal(await text('error'), `${crowded.none}.`);
    assert.equal(await pack.isDisabled(), false, 'on, it can be turned off');
    await pack.uncheck();
    assert.equal(await text('error'), '');
    assert.deepEqual([await pack.isDisabled(), await pack.getAttribute('title')], [true, crowded.none]);
    assert.equal(await text('pack-note'), `${crowded.none}.`);
    assert.equal((await apply()).graphics_pack, 'off');
    profiles.geforce = plainGeforce;
    assert.deepEqual(errors, []);
    console.log('PASS: Balanced source counts, the maximum total, per-output encodes, NVENC budget and extra aux outputs');
  } finally {
    await browser.close();
  }
})().catch(error => { console.error(error); process.exitCode = 1; });
