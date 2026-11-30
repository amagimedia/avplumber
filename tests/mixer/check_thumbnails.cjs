// Playwright, mocked mixer: the thumbnail banks as one output with a pager of streams, saved and restored.
const assert = require('node:assert/strict');
const {withBrowser, openPage, bigShow} = require('./page_fixture.cjs');

// bigShow with 96 of its sources in two banks, as the demo's 1920×1080 banks: 64 and 32 cells.
function bankShow() {
  const show = bigShow(), {state} = show, cell = 1920 / 8;
  const banks = [64, 32].map((count, page) => ({id: `thumbnails${page + 1}`, label: `Thumbnails ${page + 1}`,
    layout: {preset: 'source_thumbnails', page, size: [1920, 1080]}, layouts: [{preset: 'source_thumbnails', page, size: [1920, 1080]}],
    cells: Array.from({length: count}, (_, i) => ({role: 'source', id: `bank_${String(page * 64 + i + 1).padStart(3, '0')}`, kind: 'nv12',
      x: (i % 8) * cell, y: Math.floor(i / 8) * cell * 9 / 16, w: cell, h: cell * 9 / 16})),
    canvas: {w: 1920, h: 1080}, fps: 15, running: true, revision: `thumbnails${page + 1}-r1`}));
  state.aux_buses.push(...banks);
  state.settings.aux_buses.push(...banks.map((b) => b.id));
  state.settings.preview_outputs.push(...banks.map((b, page) => ({bus: b.id, label: b.label, layout: 'source_thumbnails',
    rendition: 'monitor', codec: 'h264', color: 'sdr', mountpoint: 5016 + 4 * page, fps: 15, group: 'Thumbnails', width: 1920, height: 1080})));
  return show;
}

// Viewer n of the page: what it shows, its output menu and its pager.
function viewerOf(page, n) {
  const viewer = page.locator('#wall > .viewer').nth(n), picker = viewer.locator('.picker[data-menu="outputs"]');
  const shown = () => viewer.evaluate((v, n) => {
    const frame = v.querySelector('.screen iframe, .screen canvas'), tags = [...v.querySelectorAll('.ovl .tag')];
    return {out: viewers[n].out, picker: v.querySelector('.picker[data-menu="outputs"]').textContent,
            page: v.querySelector('.pager .mono').textContent, title: v.querySelector('.pager .mono').title,
            ends: [...v.querySelectorAll('.pager .pg')].map((b) => b.disabled),
            stream: frame.dataset.feed ?? new URL(frame.src).searchParams.get('mountpoint'),
            tags: tags.length, firstTag: tags[0]?.firstChild.textContent, saved: JSON.parse(localStorage.getItem('avplumber.mixer.viewers'))};
  }, n);
  const pick = async (label) => { await picker.click(); await viewer.locator('[role="option"]', {hasText: label}).first().click(); };
  return {viewer, picker, pager: viewer.locator('.pager'), shown, pick};
}
// The viewers whose pager shows the [ ] keys.
const keyHints = (page) => page.locator('#wall > .viewer').evaluateAll((all) => all.map((v) => v.querySelector('.pager .hint').checkVisibility()));

withBrowser(
  async (browser) => {
    for (const desktop of [false, true]) {
      const show = bankShow(), commands = [];
      const {page, errors, commands: sentCommands} = await openPage(browser, {...show, storage: {viewers: ['program', 'thumbnails2']},
        init: desktop ? () => { globalThis.mixerDesktop = true; } : undefined});
      await page.waitForFunction(() => state && viewers.length === 2);
      const {viewer, pager, shown, pick} = viewerOf(page, 1);
      const stream = (page) => desktop ? `aux_thumbnails${page}` : String(5016 + 4 * (page - 1));

      // A saved "thumbnails2" opens the Thumbnails entry at its second page.
      await page.waitForFunction(() => document.querySelectorAll('#wall > .viewer')[1].querySelectorAll('.ovl .tag').length);
      assert(await pager.isVisible(), 'the Thumbnails viewer has a pager');
      assert.deepEqual(await shown(), {out: 'thumbnails2', picker: 'Thumbnails · 15 fps', page: '2 / 2', title: 'Sources 65–96 of 96',
        ends: [false, true], stream: stream(2), tags: 32, firstTag: 'bank_065', saved: ['program', 'thumbnails2']});
      assert.equal(await pager.getAttribute('aria-label'), 'Thumbnails pages');

      // One menu entry for the banks, with the sources of all of them, among the Monitoring outputs.
      await viewer.locator('.picker[data-menu="outputs"]').click();
      const listbox = viewer.locator('.pick:has(.picker[data-menu="outputs"]) [role="listbox"]');
      const options = await listbox.locator('li').evaluateAll((all) => all.map((li) => li.getAttribute('role') === 'option'
        ? [li.querySelector('b').textContent, li.querySelector('.meta').textContent, li.getAttribute('aria-selected')] : li.textContent));
      assert.deepEqual(options.filter((o) => typeof o === 'string'), ['Program', 'Monitoring'], 'no Thumbnails heading');
      assert.deepEqual(options.at(-1), ['Thumbnails · 15 fps', '96 sources · 2 pages', 'true']);
      assert(!options.some((o) => Array.isArray(o) && /^Thumbnails \d/.test(o[0])), 'no entry per bank');
      // Picking the entry shown again keeps its bank.
      await listbox.locator('[role="option"]', {hasText: 'Thumbnails'}).click();
      assert.equal((await shown()).page, '2 / 2');

      // ‹ and › switch the viewer's stream between the banks, nothing is sent to the mixer, and the bank is kept.
      await pager.locator('button[aria-label="Previous thumbnails page"]').click();
      assert.deepEqual(await shown(), {out: 'thumbnails1', picker: 'Thumbnails · 15 fps', page: '1 / 2', title: 'Sources 1–64 of 96',
        ends: [true, false], stream: stream(1), tags: 64, firstTag: 'bank_001', saved: ['program', 'thumbnails1']});
      await page.evaluate(() => restFocus());
      await page.keyboard.press('[');
      assert.equal((await shown()).page, '1 / 2', '[ on the first bank stays there');
      await page.keyboard.press(']');
      assert.deepEqual(await shown(), {out: 'thumbnails2', picker: 'Thumbnails · 15 fps', page: '2 / 2', title: 'Sources 65–96 of 96',
        ends: [false, true], stream: stream(2), tags: 32, firstTag: 'bank_065', saved: ['program', 'thumbnails2']});
      await pager.locator('button[aria-label="Next thumbnails page"]').click({force: true});
      assert.equal((await shown()).page, '2 / 2', '› on the last bank is disabled');
      assert.deepEqual(sentCommands.filter((c) => c.command.startsWith('aux_')), commands, 'the banks are streams, not mixer pages');

      // The 1 and 2 buttons bring the viewer back on the bank it showed; a reload keeps it too.
      await page.locator('#viewer-count button[data-n="1"]').click();
      await page.locator('#viewer-count button[data-n="2"]').click();
      assert.equal((await shown()).out, 'thumbnails2');
      await page.reload();
      await page.waitForFunction(() => state && viewers.length === 2);
      assert.equal((await shown()).page, '2 / 2');

      // Another output in the viewer hides the pager; the Multiviewer's pager still pages the bus on the mixer.
      await pick('Multiviewer');
      assert.equal(await pager.locator('.mono').textContent(), '1 / 12');
      assert.equal(await pager.getAttribute('aria-label'), 'Multiviewer pages');
      await Promise.all([page.waitForResponse((r) => r.url().endsWith('/api/command')),
                         pager.locator('button[aria-label="Next multiview page"]').click()]);
      assert.deepEqual(sentCommands.at(-1), {command: 'aux_page', bus: 'mv', step: 1});
      await pick('Program clean');
      assert(await pager.isHidden(), 'an output without pages has no pager');
      // Picked anew, the entry starts at its first bank.
      await pick('Thumbnails');
      assert.equal((await shown()).out, 'thumbnails1');
      assert.deepEqual(errors, []);
      await page.context().close();
    }

    // [ ] turn the pager of the viewer last used: at first the Multiviewer's, wherever it is; the keys show on that
    // pager only.
    {
      const {page, errors, commands, sent} = await openPage(browser, {...bankShow(), storage: {viewers: ['thumbnails2', 'mv']}});
      await page.waitForFunction(() => state && viewers.length === 2 && viewers.every((v) => v.paging));
      const thumbs = viewerOf(page, 0), mv = viewerOf(page, 1);
      const bus = () => commands.filter((c) => c.command === 'aux_page');
      assert.deepEqual(await keyHints(page), [false, true], 'the keys start on the Multiviewer');
      await Promise.all([sent(), page.keyboard.press(']')]);
      assert.deepEqual(bus(), [{command: 'aux_page', bus: 'mv', step: 1}]);
      assert.equal((await thumbs.shown()).page, '2 / 2');
      await thumbs.viewer.locator('.screen').click();
      assert.deepEqual(await keyHints(page), [true, false], 'a click in a viewer moves the keys to its pager');
      await page.keyboard.press('[');
      assert.equal((await thumbs.shown()).out, 'thumbnails1');
      assert.equal(bus().length, 1, 'the banks are streams, not mixer pages');
      await mv.viewer.locator('.screen').focus();
      assert.deepEqual(await keyHints(page), [false, true], 'so does the focus');
      await Promise.all([sent(), page.keyboard.press(']')]);   // the mocked mixer keeps the bus on its first page
      assert.equal(bus().length, 2);
      await thumbs.pager.locator('button[aria-label="Next thumbnails page"]').click();
      assert.deepEqual(await keyHints(page), [true, false], 'and a click on its pager');
      assert.equal((await thumbs.shown()).out, 'thumbnails2');
      // A viewer without a pager leaves the keys on the Multiviewer.
      await thumbs.pick('Program clean');
      assert.deepEqual(await keyHints(page), [false, true]);
      assert.deepEqual(errors, []);
      await page.context().close();
    }

    // A saved bank the show no longer has opens the last bank; a fallback output picked is kept.
    {
      const {page, errors} = await openPage(browser, {...bankShow(), storage: {viewers: ['thumbnails3', 'gone']}});
      await page.waitForFunction(() => state && viewers.length === 2);
      await page.waitForFunction(() => document.querySelector('#wall > .viewer .ovl .tag'));
      const thumbs = viewerOf(page, 0), fallback = viewerOf(page, 1);
      assert.deepEqual(await thumbs.shown(), {out: 'thumbnails3', picker: 'Thumbnails · 15 fps', page: '2 / 2', title: 'Sources 65–96 of 96',
        ends: [false, true], stream: '5020', tags: 32, firstTag: 'bank_065', saved: ['thumbnails3', 'gone']});
      await thumbs.pager.locator('button[aria-label="Previous thumbnails page"]').click();
      assert.equal((await thumbs.shown()).out, 'thumbnails1');
      assert.equal((await fallback.shown()).picker, 'Program dirty');
      await fallback.pick('Program dirty');
      assert.deepEqual((await fallback.shown()).saved, ['thumbnails1', 'program']);
      assert.deepEqual(errors, []);
      await page.context().close();
    }
    console.log('PASS: thumbnail banks, their pager, [ ] and saved banks');
  });
