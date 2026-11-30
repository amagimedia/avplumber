// Playwright, mocked mixer: alpha source counts, badges and pickAlphaSource.
const assert = require('node:assert/strict');
const {withBrowser, openPage, bigShow} = require('./page_fixture.cjs');

const ALPHA = [
  {id: 'page_news', kind: 'browser', alpha_label: 'web', layout: 'native', label: 'page_news', width: 1920, height: 1080, on_demand: false},
  {id: 'lower_third', kind: 'video', alpha_label: 'clip', layout: 'native', label: 'lower_third', width: 1920, height: 1080, on_demand: false},
  {id: 'bug', kind: 'video', alpha_label: 'still', layout: 'still', label: 'bug', width: 400, height: 200, on_demand: false},
  {id: 'graphics', kind: 'ndi', alpha_label: 'ndi', layout: 'native', label: 'graphics', width: 1920, height: 1080, on_demand: false},
  {id: 'combo', kind: 'scene', alpha_label: 'scene', layout: 'flattened', label: 'Lower third + ticker', width: 1920, height: 320, on_demand: false},
];

// bigShow whose Multiviewer page starts with the alpha sources, then a camera.
function alphaShow() {
  const show = bigShow(), {state} = show;
  const cells = state.aux_buses.find((a) => a.id === 'mv').cells;
  ALPHA.forEach((s, i) => Object.assign(cells[i], {id: s.id, kind: s.kind}));
  state.settings.alpha_sources = ALPHA;
  state.settings.source_counts = {...state.settings.source_counts, ndi: 1, alpha: ALPHA.length};
  return {...show, storage: {viewers: ['program', 'mv']}};
}

withBrowser(
  async (browser) => {
    const {page, errors} = await openPage(browser, alphaShow());
    await page.waitForFunction(() => state && viewers.length === 2);
    await page.waitForFunction(() => document.querySelectorAll('#wall > .viewer')[1].querySelectorAll('.ovl .tag').length);

    // The strip counts the sources with alpha across the kinds.
    // The two files among them are decoded on the CPUs and counted apart from the NVDEC sources.
    const strip = await page.locator('#counts .txt').textContent();
    assert.match(strip, / · 5 with alpha α$/);
    assert.match(strip, / · 103 NVDEC · 2 CPU decode · /);

    // A source cell of an alpha source carries its badge beside its kind tag; a camera's has none.
    const tags = await page.locator('#wall > .viewer').nth(1).locator('.ovl .tag').evaluateAll((all) => all.map((tag) =>
      [tag.firstChild.textContent, tag.querySelector('.alpha-badge')?.textContent ?? null, tag.querySelector('.alpha-badge')?.dataset.alpha ?? null]));
    assert.deepEqual(tags.slice(0, 6), [['page_news', 'WEB α', 'web'], ['lower_third', 'CLIP α', 'clip'], ['bug', 'STILL α', 'still'],
      ['graphics', 'NDI α', 'ndi'], ['combo', 'SCN α', 'scene'], ['sdr420_005', null, null]]);
    assert.equal(await page.evaluate(() => alphaBadge({id: 'kf', kind: 'video', alpha_label: 'k+f'}).textContent), 'K+F α');
    assert.equal(await page.evaluate(() => alphaBadge({id: 's', kind: 'video', alpha_label: 'seq', label: 'Bug loop'}).title),
      'Bug loop: image sequences with alpha');

    // The picker: every alpha source under its kind's heading, the current one selected.
    await page.evaluate(() => {
      const anchor = document.body.appendChild(Object.assign(document.createElement('div'), {id: 'alpha-pick'}));
      Object.assign(anchor.style, {position: 'fixed', left: '20px', top: '20px', zIndex: 99});
      globalThis.picked = [];
      globalThis.alphaPick = pickAlphaSource(anchor, {current: 'bug', onPick: (id) => picked.push(id)});
    });
    const picker = page.locator('#alpha-pick .picker[data-menu="alpha sources"]');
    assert.equal(await picker.textContent(), 'bug');
    assert.equal(await picker.getAttribute('aria-label'), 'Alpha source: bug');
    await picker.click();
    const listed = () => page.locator('#alpha-pick [role="listbox"] li').evaluateAll((all) => all.map((li) => li.getAttribute('role') === 'option'
      ? [li.querySelector('b').textContent, li.querySelector('.meta').textContent, li.getAttribute('aria-selected')] : li.textContent));
    assert.deepEqual(await listed(), ['Browser pages', ['page_news', 'WEB α · 1920×1080', 'false'], 'NDI', ['graphics', 'NDI α · 1920×1080', 'false'],
      'Clips', ['lower_third', 'CLIP α · 1920×1080', 'false'], 'Stills', ['bug', 'STILL α · 400×200', 'true'],
      'Scenes', ['Lower third + ticker', 'SCN α · 1920×320', 'false']]);
    await page.locator('#alpha-pick [role="option"]', {hasText: 'Lower third + ticker'}).click();
    assert.deepEqual(await page.evaluate(() => picked), ['combo']);
    assert.equal(await picker.textContent(), 'Lower third + ticker');

    // A filter narrows the list (a key picker leaves out what cannot be keyed), and the anchor holds one picker.
    await page.evaluate(() => pickAlphaSource(document.getElementById('alpha-pick'),
      {current: 'graphics', filter: (s) => s.kind !== 'browser' && s.kind !== 'scene', onPick: (id) => picked.push(id)}));
    assert.equal(await page.locator('#alpha-pick .picker').count(), 1);
    await picker.click();
    assert.deepEqual((await listed()).filter(Array.isArray).map((o) => o[0]), ['graphics', 'lower_third', 'bug']);
    await page.keyboard.press('Escape');

    // A show without alpha sources: no count, no badge, an empty picker.
    const plain = await openPage(browser, {...bigShow(), storage: {viewers: ['program', 'mv']}});
    await plain.page.waitForFunction(() => state && viewers.length === 2);
    await plain.page.waitForFunction(() => document.querySelectorAll('#wall > .viewer')[1].querySelectorAll('.ovl .tag').length);
    assert.doesNotMatch(await plain.page.locator('#counts .txt').textContent(), /α/);
    assert.equal(await plain.page.locator('.alpha-badge').count(), 0);
    assert.equal(await plain.page.evaluate(() => {
      const anchor = document.body.appendChild(document.createElement('div'));
      pickAlphaSource(anchor, {onPick: () => {}});
      return anchor.querySelectorAll('[role="option"]').length;
    }), 0);
    assert.deepEqual([...errors, ...plain.errors], []);
    console.log('PASS: alpha counts, badges and picker');
  });
