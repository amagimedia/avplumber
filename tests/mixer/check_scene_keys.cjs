// Playwright, mocked mixer: upstream keys: the Keyed group, key icons, the keys popover and AUX key marks.
const assert = require('node:assert/strict');
const {withBrowser, openPage, bigShow} = require('./page_fixture.cjs');

const ALPHA = [
  {id: 'lower_third', kind: 'video', alpha_label: 'clip', layout: 'native', label: 'lower_third', width: 1016, height: 172, on_demand: false},
  {id: 'bug', kind: 'video', alpha_label: 'still', layout: 'still', label: 'bug', width: 152, height: 152, on_demand: false},
  {id: 'page_news', kind: 'browser', alpha_label: 'web', layout: 'native', label: 'page_news', width: 1920, height: 1080, on_demand: false},
];
const key = (id, source, alpha_label, z, extra = {}) => ({id, source, alpha_label, on: true, opacity: 1, z, ...extra});

// bigShow with upstream keys: every alpha_overlay scene keys the lower third and the bug, random_007 a page without
// an id, and Preview and Program both show keyed scenes.
function keyedShow() {
  const show = bigShow(), {state} = show;
  const scene_keys = Object.fromEntries(state.scenes.filter((id) => id.startsWith('alpha_overlay_'))
    .map((id) => [id, [key('lt', 'lower_third', 'clip', 1), key('bug', 'bug', 'still', 2)]]));
  scene_keys.random_007 = [key('', 'page_news', 'web', 1)];
  state.settings.scene_keys = scene_keys;
  state.settings.alpha_sources = ALPHA;
  state.settings.dsk_fade_seconds = 0.4;
  state.status.pgm_scene = 'alpha_overlay_247';
  // The status: alpha_overlay_230's bug is off, alpha_overlay_247's lower third is half way through a fade.
  state.scene_keys = {revision: 0, scenes: JSON.parse(JSON.stringify(scene_keys))};
  Object.assign(state.scene_keys.scenes.alpha_overlay_230[1], {on: false, level: 0});
  Object.assign(state.scene_keys.scenes.alpha_overlay_247[0], {on: false, level: 0.5, opacity: 0.8});
  return {...show, viewport: {width: 1280, height: 720}};
}

withBrowser(
  async (browser) => {
    const {page, errors, commands, sent} = await openPage(browser, keyedShow());
    await page.waitForFunction(() => state && scenes.length && state.scene_keys);
    assert.equal(await page.locator('#skeys-card').count(), 0, 'no Scene keys card');

    // Keyed is the overlay family (check_deck: its chip): random_007 has keys but stays a random scene, with its key mark.
    await page.locator('#chips button', {hasText: 'Keyed'}).click();
    const listed = await page.evaluate(() => shownIds);
    assert.equal(listed.length, 32);
    assert.ok(listed.every((id) => id.startsWith('alpha_overlay_')), 'only the overlay family is Keyed');
    await page.locator('#chips button', {hasText: 'All'}).click();   // random_007 is a random scene's tile
    // The page of the tiles that has a scene; a tile's key icon: [its count, lit, its hover].
    const showTile = (id) => page.evaluate((id) => { scenePage = Math.floor(shownIds.indexOf(id) / pageSize); renderScenes(); }, id);
    const icon = (id) => page.locator(`#scenes .tile[data-scene="${id}"] .tkey`);
    const mark = async (id) => { await showTile(id); return icon(id).evaluate((i) => [i.textContent, i.classList.contains('lit'), i.title]); };
    const HELP = 'Keys of this scene (upstream keys): they leave and return with the scene', HOW = 'Click or U: switch them, set their opacity';
    assert.deepEqual(await mark('random_007'), ['', true, [HELP, '(no id) · page_news · WEB', HOW].join('\n')]);
    assert.deepEqual(await mark('alpha_overlay_230'), ['2', true, [HELP, 'lt · lower_third · CLIP', 'bug · bug · STILL · off', HOW].join('\n')]);
    // The icon at the tile's right edge, after the label, inside the tile.
    const place = await page.locator('#scenes .tile[data-scene="alpha_overlay_230"]').evaluate((t) => {
      const r = t.getBoundingClientRect(), i = t.querySelector('.tkey').getBoundingClientRect(), label = t.children[1].getBoundingClientRect();
      return {inside: i.right <= r.right + 0.5 && i.left >= label.right, width: i.width};
    });
    assert(place.inside && place.width <= 26, `the tile's key icon: ${JSON.stringify(place)}`);
    // Program's and Preview's titles carry their scenes' icons.
    assert.deepEqual(await page.locator('#pgm-keys, #pvw-keys').evaluateAll((all) => all.map((i) => [i.id, i.hidden, i.textContent])),
                     [['pgm-keys', false, '2'], ['pvw-keys', false, '2']]);

    // A click on the icon opens the scene's keys, not a pick: a row per key, its switch, its source's badge, its
    // opacity, the level of its fade.
    const picks = commands.length;
    await showTile('alpha_overlay_247');
    await icon('alpha_overlay_247').click();
    await page.waitForFunction(() => !$('skeys-pop').hidden);
    assert.equal(commands.length, picks, 'the icon picks no scene');
    const rows = () => page.locator('#skeys .skey').evaluateAll((all) => all.map((k) => [k.querySelector('.switch').textContent,
      k.querySelector('input[type=checkbox]').checked, k.querySelector('.alpha-badge').textContent, k.querySelector('input[type=range]').value,
      k.style.getPropertyValue('--lvl')]));
    assert.equal(await page.locator('#skeys-pop-title').textContent(), 'alpha_overlay_247');
    assert.match(await page.locator('#skeys-pop .sid').textContent(), /Keys of this scene \(upstream keys\): they leave and return with the scene/);
    assert.deepEqual(await rows(), [['lt', false, 'CLIP α', '80', '0.5'], ['bug', true, 'STILL α', '100', '1']]);
    assert.equal(await page.locator('#skeys-rate').textContent(), '12f', 'the show\'s key fade, 0.4 s at 30 fps');
    assert.equal(await icon('alpha_overlay_247').getAttribute('aria-expanded'), 'true');

    // A switch fades at the popover's rate, Shift cuts; both name the scene, so a take in between cannot move them to
    // another scene's key of the same name.
    const sw = (n) => page.locator('#skeys .skey').nth(n).locator('.switch');
    await Promise.all([sent(), sw(0).click()]);
    assert.deepEqual(commands.splice(0), [{command: 'item', scene: 'alpha_overlay_247', item: 'lt', on: true, fade_seconds: 0.4, curve: 'linear'}]);
    await page.locator('#skeys-rate').click();   // the next preset: half a second
    assert.equal(await page.locator('#skeys-rate').textContent(), '15f');
    await Promise.all([sent(), sw(1).click({modifiers: ['Shift']})]);
    assert.deepEqual(commands.splice(0), [{command: 'item', scene: 'alpha_overlay_247', item: 'bug', on: false, fade_seconds: 0, curve: 'linear'}]);
    await Promise.all([sent(), sw(1).click()]);
    assert.equal(commands.splice(0)[0].fade_seconds, 0.5);
    // The rate is this browser's: kept over a reload.
    assert.equal(await page.evaluate(() => localStorage.getItem('avplumber.mixer.sceneKeyRate')), '0.5');

    // Opacity: the slider's value goes as the item's opacity.
    const slider = page.locator('#skeys .skey input[type=range]').nth(1);
    await slider.focus();
    await Promise.all([sent(), slider.press('ArrowLeft')]);
    assert.deepEqual(commands.splice(0), [{command: 'item', scene: 'alpha_overlay_247', item: 'bug', opacity: 0.95}]);

    // A press on a slider that leaves its value as it was fires no change; its release still lets the rows follow the
    // mixer, wherever the pointer is let go. The bug is at 100 %, its thumb at the right end.
    const follows = (on) => page.evaluate((on) => {
      state.scene_keys.scenes.alpha_overlay_247[0].on = on; renderSceneKeys();
      return $('skeys').querySelector('input[type=checkbox]').checked;
    }, on);
    await page.evaluate(() => { delete $('skeys').dataset.signature; renderSceneKeys(); });   // the slider back at the mixer's 100 %
    for (const [on, off] of [[false, 0], [true, 200]]) {
      const box = await slider.boundingBox();
      await page.mouse.move(box.x + box.width - 2, box.y + box.height / 2);
      await page.mouse.down();
      await page.mouse.move(box.x + box.width - 2 + off, box.y + box.height / 2 - off);
      await page.mouse.up();
      assert.equal(await follows(on), on, `released ${off}px off the thumb`);
    }
    assert.deepEqual(commands.splice(0), [], 'an unmoved slider sends nothing');

    // Escape closes the keys; so does a press outside them.
    await page.keyboard.press('Escape');
    assert(await page.locator('#skeys-pop').isHidden(), 'Escape leaves the keys open');
    await icon('alpha_overlay_247').click();
    await page.mouse.click(5, 5);
    assert(await page.locator('#skeys-pop').isHidden(), 'a press outside leaves the keys open');

    // U opens the selected scene's keys, at its tile; at Program's or Preview's icon while its tile is on another page.
    await page.locator('#scenes .tile[data-scene="alpha_overlay_247"]').click();
    await page.waitForFunction(() => state.status.pvw_scene === 'alpha_overlay_247');   // picked: on Preview too
    await page.keyboard.press('u');
    await page.waitForFunction(() => !$('skeys-pop').hidden);
    assert.equal(await icon('alpha_overlay_247').getAttribute('aria-expanded'), 'true');
    await page.keyboard.press('Escape');
    await page.evaluate(() => { scenePage = 0; renderScenes(); });
    await page.keyboard.press('u');
    await page.waitForFunction(() => !$('skeys-pop').hidden);
    assert.equal(await page.locator('#pvw-keys').getAttribute('aria-expanded'), 'true', 'U at Preview\'s icon');
    assert.equal(await page.locator('#skeys-pop-title').textContent(), 'alpha_overlay_247');
    await page.keyboard.press('u');
    assert(await page.locator('#skeys-pop').isHidden(), 'U again closes the keys');
    // Program's icon: Program's scene, the same keys as at its tile.
    await page.locator('#pgm-keys').click();
    await page.waitForFunction(() => !$('skeys-pop').hidden);
    assert.equal(await page.locator('#skeys-pop-title').textContent(), 'alpha_overlay_247');
    await page.keyboard.press('Escape');

    // Every key of a scene off: its icons are not lit.
    const {state} = keyedShow();
    state.scene_keys.scenes.alpha_overlay_247.forEach((k) => Object.assign(k, {on: false, level: 0}));
    await page.route('**/api/state', (route) => route.fulfill({json: state}));
    await showTile('alpha_overlay_247');
    await page.waitForFunction(() => !document.querySelector('#scenes .tile[data-scene="alpha_overlay_247"] .tkey').classList.contains('lit'));
    assert(!await page.locator('#pgm-keys').evaluate((i) => i.classList.contains('lit')));
    assert.deepEqual((await mark('alpha_overlay_230')).slice(0, 2), ['2', true]);

    // AUX cells of keyed scenes carry the mark: Program and Preview, and the slots showing keyed scenes.
    await page.waitForFunction(() => document.querySelectorAll('#wall > .viewer')[1]?.querySelectorAll('.ovl .tag').length);
    const marks = await page.locator('#wall > .viewer').nth(1).locator('.ovl .tag').evaluateAll((all) => all
      .map((tag) => [tag.firstChild.textContent, tag.querySelector('.skeys')?.textContent ?? null]).filter(([, m]) => m));
    assert.deepEqual(marks, [['PGM · alpha_overlay_247', 'CLIP α×2'], ['PVW · alpha_overlay_230', 'CLIP α×2'],
      ['M2 · alpha_overlay_247', 'CLIP α×2'], ['M4 · random_007', 'WEB α']]);

    // A key without an id is listed, not switchable.
    await showTile('random_007');
    await icon('random_007').click();
    await page.waitForFunction(() => !$('skeys-pop').hidden);
    const unnamed = page.locator('#skeys .skey');
    assert.equal(await unnamed.locator('.switch').textContent(), 'page_news');
    assert.equal(await unnamed.locator('input[type=checkbox]').isDisabled(), true);
    assert.equal(await unnamed.locator('input[type=range]').isDisabled(), true);

    // A show without upstream keys: no icons, no marks.
    const plain = await openPage(browser, bigShow());
    await plain.page.waitForFunction(() => state && scenes.length);
    assert.equal(await plain.page.locator('.tkey:not([hidden]), .skeys').count(), 0);
    assert.deepEqual([...errors, ...plain.errors], []);
    console.log('PASS: upstream key icons, popover and marks');
  });
