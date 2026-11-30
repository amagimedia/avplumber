// Playwright, mocked mixer: the Keys panel's source picker, rendered tally, 12 keys paging and key-only counts.
const assert = require('node:assert/strict');
const {withBrowser, openPage, dskKey, dskKeys, bigShow} = require('./page_fixture.cjs');

const ALPHA = [
  {id: 'page_lt', kind: 'browser', alpha_label: 'web', label: 'page_lt', width: 1920, height: 1080},
  {id: 'page_bug', kind: 'browser', alpha_label: 'web', label: 'page_bug', width: 304, height: 152},
  {id: 'gfx_ndi', kind: 'ndi', alpha_label: 'ndi', label: 'gfx_ndi', width: 1920, height: 1080},
  {id: 'lower3rd', kind: 'video', alpha_label: 'clip', label: 'lower3rd', width: 1920, height: 1080},
  {id: 'logo', kind: 'video', alpha_label: 'still', label: 'logo', width: 400, height: 200},
  {id: 'graphics', kind: 'scene', alpha_label: 'scene', label: 'Graphics', width: 1920, height: 1028},
  {id: 'not_pooled', kind: 'video', alpha_label: 'clip', label: 'not_pooled', width: 1920, height: 1080},
];
const POOL = ALPHA.slice(0, 6);

function keyShow() {
  const show = bigShow(), {state} = show;
  state.dsk = [
    dskKey('lower_third', 'page_lt', {on: true, phase: 'on', on_air: true}),
    dskKey('bug', 'page_bug', {on: true, phase: 'fading-in', on_air: true, opacity: 0.4}),
    dskKey('ndi', 'gfx_ndi', {on: true, phase: 'off', available: false}),
    dskKey('clip', 'lower3rd', {pending_source: 'logo'}),
    dskKey('combo', 'graphics', {on: true, phase: 'on', on_air: true,
                                 items: [{id: 'ticker', source: 'lower3rd', on: true}, {id: 'bug_right', source: 'logo', on: false}]}),
    ...Array.from({length: 7}, (_, i) => dskKey(`extra_${i}`, 'logo')),
  ];
  Object.assign(state.settings, {alpha_sources: ALPHA, dsk_sources: POOL, dsk_max_keys: 16, dsk_keys: dskKeys(state.dsk),
                                 dsk_only_sources: {browser: 2, ndi: 1, scene: 1},
                                 source_counts: {...state.settings.source_counts, ndi: 3, alpha: ALPHA.length}});
  return show;
}

withBrowser(
  async (browser) => {
    const {page, errors, commands} = await openPage(browser, keyShow());
    await page.waitForFunction(() => document.querySelectorAll('#keys .key').length === 12);
    const boxes = page.locator('#keys .key');

    // Each key shows its source; the picker lists the keyer's sources only.
    const sources = await boxes.evaluateAll((all) => all.map((b) => b.querySelector('.ksrc .picker').textContent));
    assert.deepEqual(sources.slice(0, 5), ['page_lt', 'page_bug', 'gfx_ndi', 'lower3rd', 'Graphics']);
    await boxes.nth(2).locator('.ksrc .picker').click();
    const listed = await boxes.nth(2).locator('[role="option"]').evaluateAll((all) => all.map((li) => li.querySelector('b').textContent));
    assert.deepEqual(listed.sort(), POOL.map((s) => s.label).sort());
    await boxes.nth(2).locator('[role="option"]', {hasText: 'lower3rd'}).click();
    assert.deepEqual(commands.at(-1), {command: 'dsk', key: 'ndi', source: 'lower3rd'});

    // The tally is the rendered state: on air (red), fading (pulse); the take button keeps the target.
    await page.waitForFunction(() => document.querySelectorAll('#keys .key')[2].querySelector('.ksrc .picker').textContent === 'lower3rd');
    const tally = await boxes.evaluateAll((all) => all.slice(0, 5).map((b) => [b.classList.contains('air'), b.classList.contains('fading'),
      b.classList.contains('on'), [...b.querySelectorAll('.kb')].map((k) => k.textContent)]));
    assert.deepEqual(tally, [[true, false, true, []], [true, true, true, []], [false, false, true, ['NO SRC']],
                             [false, false, false, ['SWAP']], [true, false, true, []]]);

    // Twelve keys page within the panel.
    assert.ok(await page.locator('#keys').evaluate((k) => k.scrollWidth <= k.clientWidth + 1), 'the keys scroll sideways');
    assert.ok(await page.evaluate(() => document.documentElement.scrollWidth <= innerWidth + 1), 'the page scrolls sideways');

    // The strip: key-only sources once, not again as browsers or NDI.
    const strip = await page.locator('#counts .txt').textContent();
    assert.match(strip, / · 38 browser · /);
    assert.match(strip, / · 2 NDI · /);
    assert.match(strip, / · 4 key sources · /);
    assert.deepEqual(errors, []);
    console.log('PASS: key sources, tally, key pages and key-only counts');
  });
