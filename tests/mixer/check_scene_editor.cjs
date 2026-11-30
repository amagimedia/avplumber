// Playwright, mocked mixer: scene tiles and the Scene card, whose edits apply live through /api/scene.
const assert = require('node:assert/strict');
const {withBrowser, openPage, bigShow} = require('./page_fixture.cjs');

const INFO = {
  cam_full: {label: 'Camera 1 full screen (NVDEC video)', description: 'Items: camera 1.', items: [{source: 'cam1'}]},
  studio_wide: {label: 'Studio wide: camera 2 + camera 3 inset', description: 'Items: camera 2, camera 3.', used_by: ['pip_inline'],
                items: [{source: 'cam2'}, {id: 'inset', source: 'cam3'}]},
  pip_inline: {label: 'PiP of "Studio wide" over camera 5 (scene re-entry, inline)', description: 'Items: camera 5; scene studio_wide.',
               uses: [{scene: 'studio_wide', flattened: false}], items: [{source: 'cam5'}, {id: 'pip', source: 'studio_wide'}]},
  gfx_package: {label: 'Graphics package (combo: L3 + 2 bugs + clock, flattened)', description: 'Items: L3, logo, LIVE, clock.',
                flatten: true, keyed_by: ['package'],
                items: [{id: 'l3', source: 'gfx_l3'}, {id: 'page', source: 'gfx_page'}, {id: 'logo', source: 'gfx_logo'}]},
};
const ALPHA = ['gfx_l3', 'gfx_logo', 'gfx_page'];
// What the server says of an edit the page cannot foresee.
const REFUSED = "flattened scene 'gfx_package' is used inside flattened scene 'pip_inline': flattened scenes nest 1 deep at most in this version";
const PADS = "scene 'pip_inline' would draw 'cam2' 2 times; the show has 1 pad for it while it runs";
const CYCLE = 'a scene cannot contain itself: studio_wide -> pip_inline -> studio_wide';

// The mixer's answer to GET /api/scene_options, from the scenes as the mocked show has them now.
function options(scene) {
  const info = INFO[scene], items = info.items.map((i) => ({id: i.id || '', source: i.source, ok: Boolean(i.id) && info.items.length > 1,
                                                            why: i.id ? '' : "an item without an id is the show's own: Setup changes it"}));
  const why = (other) => scene === 'studio_wide' && other === 'pip_inline' ? CYCLE : scene === 'pip_inline' && other === 'studio_wide' ? PADS : '';
  return {scene, busy: false, items,
          flatten: info.keyed_by ? {on: true, ok: false, why: 'locked on: downstream key package draws it', used: true}
                                 : {on: Boolean(info.flatten), ok: true, why: '', used: Boolean(info.used_by)},
          candidates: [...Object.keys(INFO).filter((s) => s !== scene).map((s) => ({source: s, group: 'scene', ok: !why(s), why: why(s)})),
                       ...ALPHA.map((s) => ({source: s, group: 'alpha', ok: true, why: ''}))],
          slots: {total: 3, free: 2}};
}

withBrowser(
  async (browser) => {
    const show = bigShow(), posts = [];
    show.state.scenes = Object.keys(INFO);
    show.state.settings.scene_info = INFO;
    show.state.settings.live_scenes = {revision: 0, slots: 3, free: 2};
    // The package's items by kind: an alpha clip, a browser page; the cameras are video inputs.
    Object.assign(show.state.settings, {
      inputs: [...['cam1', 'cam2', 'cam3', 'cam5', 'gfx_l3', 'gfx_logo'].map((id) => [id, 'video']), ['gfx_page', 'browser']],
      alpha_sources: [{id: 'gfx_l3', kind: 'video', alpha_label: 'clip'}, {id: 'gfx_logo', kind: 'video', alpha_label: 'seq'},
                      {id: 'gfx_page', kind: 'browser', alpha_label: 'web'}],
      dsk_keys: [{id: 'package', source: 'gfx_package', label: 'Graphics package (combo)'}]});
    Object.assign(show.state.status, {pgm_scene: 'cam_full', pvw_scene: 'pip_inline'});
    let hold = null;   // a promise the next edit waits for: the card shows it applying meanwhile
    const api = {
      '/api/setup': (route) => route.fulfill({json: {phase: 'running', message: 'Mixer ready.', scene_edits: {}}}),
      '/api/scene_options': (route) => route.fulfill({json: options(new URL(route.request().url()).searchParams.get('scene'))}),
      '/api/scene': async (route) => {
        const body = route.request().postDataJSON();
        posts.push(body);
        if (hold) await hold;
        if (body.add?.source === 'gfx_package' && body.scene === 'pip_inline') return route.fulfill({status: 409, json: {error: REFUSED}});
        // Applied live: the running show's settings say so at the next poll.
        const info = INFO[body.scene];
        if ('flatten' in body) info.flatten = body.flatten;
        if (body.add) info.items = [...info.items, {id: body.add.id || `key_${body.add.source}`, source: body.add.source}];
        if (body.remove) info.items = info.items.filter((i) => i.id !== body.remove);
        show.state.settings.live_scenes.revision += 1;
        return route.fulfill({json: {scene: body.scene, edits: {}, applied: true, warnings: []}});
      },
    };
    const {page, errors} = await openPage(browser, {...show, api});
    await page.waitForFunction(() => state && document.querySelectorAll('#scenes .tile').length === 4);

    // Tiles: the label, the badges, and a tooltip with the id and what the scene's sources are.
    const tile = (id) => page.locator(`#scenes .tile[data-scene="${id}"]`);
    assert.equal(await tile('pip_inline').locator('.lbl-name').textContent(), INFO.pip_inline.label);
    assert.deepEqual(await tile('pip_inline').locator('.scene-badge').allTextContents(), ['INLINE']);
    assert.deepEqual(await tile('gfx_package').locator('.scene-badge').allTextContents(), ['FLAT', 'KEY']);
    const tip = await tile('pip_inline').locator('.tip').textContent();
    assert.match(tip, /Scene idpip_inline/);
    assert.match(tip, /Items: camera 5; scene studio_wide\./);
    assert.match(tip, /DrawsStudio wide: camera 2 \+ camera 3 inset \(inline\)/);

    // The Scene card follows the scene last picked (Preview at start), at its tile: flatten off, what it contains.
    const card = page.locator('#scene-card'), open = page.locator('#scene-card-open');
    assert.equal(await card.isVisible(), false);
    await open.click();
    await page.waitForFunction(() => document.getElementById('scene-flatten') && document.getElementById('scene-add-source')?.options.length);
    assert.equal(await open.getAttribute('aria-expanded'), 'true');
    assert(await tile('pip_inline').evaluate((t) => t.classList.contains('carded')), 'the card is at the selected tile');
    assert.match(await card.locator('#scene-card-title').textContent(), /^PiP of "Studio wide"/);
    assert.equal(await card.locator('.sid').textContent(), 'scene id pip_inline');
    assert.equal(await page.locator('#scene-flatten').isChecked(), false);
    assert.equal(await page.locator('#scene-flatten').getAttribute('role'), 'switch');
    assert.equal(await page.locator('#scene-flatten-state').textContent(), 'Off');
    const kinds = (locator) => locator.evaluateAll((all) => all.map((li) => [li.querySelector('span').textContent, li.querySelector('small')?.textContent ?? '']));
    assert.deepEqual(await kinds(card.locator('.items li')), [['cam5', ''], ['Studio wide: camera 2 + camera 3 inset', 'inline']]);
    // An item with an id may be taken out; one without is the show's own.
    assert.deepEqual(await card.locator('.items li button').evaluateAll((all) => all.map((b) => b.getAttribute('aria-label'))), ['Remove pip']);
    assert.match(await card.textContent(), /Used byNothing: no key and no other scene uses it\./);
    assert.match(await card.locator('footer').textContent(), /^Edits apply live, nothing on air interrupted, and are kept for a restart\.$/);
    assert.equal(await page.locator('#scene-reload, #scene-pending').count(), 0, 'no Reload: every edit is live');

    // ? explains scene re-entry and the badges and icons.
    await card.locator('button[aria-label^="How scenes inside scenes work"]').click();
    await page.waitForFunction(() => document.getElementById('scene-help'));
    const help = await page.locator('#scene-help').textContent();
    assert.match(help, /^Scene re-entry: a scene can be a source of another scene/);
    for (const word of ['INLINE', 'FLAT', 'KEY', 'browser page', 'flattened scene', 'downstream key', 'upstream key']) assert(help.includes(word), `help: ${word}`);
    await card.locator('button[aria-label^="How scenes inside scenes work"]').click();
    await page.waitForFunction(() => !document.getElementById('scene-help'));

    // Flatten on: applied live, shown applying meanwhile, then On with the note; nothing to reload.
    let release;
    hold = new Promise((r) => { release = r; });
    await page.locator('#scene-flatten').check();
    await page.waitForFunction(() => document.getElementById('scene-applying'));
    assert.match(await page.locator('#scene-flatten-state').textContent(), /applying…$/);
    assert.equal(await page.locator('#scene-add').isDisabled(), true, 'one edit at a time');
    release();
    hold = null;
    await page.waitForFunction(() => document.getElementById('scene-flatten-state')?.textContent === 'On');
    assert.deepEqual(posts.at(-1), {scene: 'pip_inline', flatten: true});
    assert.equal(await page.locator('#scene-note').textContent(), 'Applied live, and kept for a restart.');

    // What it cannot take live is in the list, disabled, with the reason; the groups: scenes, then keys.
    const option = (value) => page.locator(`#scene-add-source option[value="${value}"]`);
    assert.deepEqual(await page.locator('#scene-add-source optgroup').evaluateAll((all) => all.map((g) => g.label)),
                     ['Scenes', 'Keys: sources with alpha']);
    assert.equal(await option('studio_wide').isDisabled(), true);
    assert.equal(await option('studio_wide').getAttribute('title'), PADS);
    assert.match(await option('studio_wide').textContent(), new RegExp(`— ${PADS.replace(/[.*+?^${}()|[\]\\]/g, '\\$&')}$`));
    // One the server refuses: its words, nothing changed.
    await page.locator('#scene-add-source').selectOption('gfx_package');
    await page.locator('#scene-add').click();
    await page.waitForFunction(() => document.getElementById('scene-error'));
    assert.equal(await page.locator('#scene-error').textContent(), REFUSED);
    assert.equal(INFO.pip_inline.items.length, 2);

    // A scene a key uses is flattened by the key: on, and fixed, naming the key; the key is listed as a user. The
    // card stays open and moves to the tile picked. Its items by kind: an alpha clip, a browser page, an alpha sequence.
    await tile('gfx_package').click();
    await page.waitForFunction(() => document.getElementById('scene-flatten-state')?.textContent.startsWith('On · locked'));
    assert(await tile('gfx_package').evaluate((t) => t.classList.contains('carded')));
    assert.equal(await page.locator('#scene-flatten').isChecked(), true);
    assert.equal(await page.locator('#scene-flatten').isDisabled(), true);
    assert.equal(await page.locator('#scene-flatten-state').textContent(), 'On · locked: key “Graphics package” uses it');
    assert.match(await card.locator('.uses').textContent(), /Key “Graphics package”downstream key/);
    assert.deepEqual(await kinds(card.locator('.items li')), [['gfx_l3', 'clip α'], ['gfx_page', 'web α'], ['gfx_logo', 'seq α']]);

    // A scene that would contain this one is disabled with the path.
    await tile('studio_wide').click();
    await page.waitForFunction(() => document.getElementById('scene-card-title').textContent.startsWith('Studio wide') &&
                                     document.querySelector('#scene-add-source option[value="pip_inline"]'));
    assert.equal(await option('pip_inline').isDisabled(), true);
    assert.match(await option('pip_inline').textContent(), /studio_wide -> pip_inline -> studio_wide$/);

    // A key on the scene on Program: offered off, so nothing pops onto air; added live with the place and id chosen,
    // listed among its items, and taken out again.
    await tile('cam_full').click();
    await page.waitForFunction(() => document.getElementById('scene-card-title').textContent.startsWith('Camera 1') &&
                                     document.querySelector('#scene-add-source option[value="gfx_l3"]'));
    assert.equal(await page.locator('#scene-add-on').isChecked(), false, 'a key added to the scene on Program starts off');
    await page.locator('#scene-add-source').selectOption('gfx_l3');
    assert.equal(await page.locator('#scene-add-id').getAttribute('placeholder'), 'key_gfx_l3');
    await page.locator('#scene-add-place').selectOption('lower_third');
    await page.locator('#scene-add').click();
    await page.waitForFunction(() => [...document.querySelectorAll('#scene-card .items li button')].some((b) => b.getAttribute('aria-label') === 'Remove key_gfx_l3'));
    assert.deepEqual(posts.at(-1), {scene: 'cam_full', add: {source: 'gfx_l3', place: 'lower_third', on: false}});
    assert.equal(await page.locator('#scene-error').count(), 0);
    await page.locator('#scene-card .items button[aria-label="Remove key_gfx_l3"]').click();
    await page.waitForFunction(() => !document.querySelector('#scene-card .items button[aria-label="Remove key_gfx_l3"]'));
    assert.deepEqual(posts.at(-1), {scene: 'cam_full', remove: 'key_gfx_l3'});

    // A custom box: four fields in place, sent with the add; an id typed is sent.
    await page.locator('#scene-add-place').selectOption('custom');
    await page.waitForFunction(() => document.querySelectorAll('#scene-add-box input').length === 4);
    for (const [name, value] of [['X', '100'], ['Y', '200'], ['W', '640'], ['H', '360']]) await page.locator(`#scene-add-box input[aria-label="Box ${name}"]`).fill(value);
    await page.locator('#scene-add-source').selectOption('studio_wide');
    await page.locator('#scene-add-id').fill('wide_pip');
    await page.locator('#scene-add-on').check();
    await page.locator('#scene-add').click();
    await page.waitForFunction(() => [...document.querySelectorAll('#scene-card .items li button')].some((b) => b.getAttribute('aria-label') === 'Remove wide_pip'));
    assert.deepEqual(posts.at(-1), {scene: 'cam_full', add: {source: 'studio_wide', place: 'custom', box: {x: 100, y: 200, w: 640, h: 360},
                                                              id: 'wide_pip', on: true}});

    // Escape closes the card and gives the focus to its button; I opens it again; a press outside closes it.
    await page.locator('#scene-card button[aria-label="Close (Escape)"]').focus();
    await page.keyboard.press('Escape');
    await page.waitForFunction(() => document.getElementById('scene-card').hidden);
    assert.equal(await page.evaluate(() => document.activeElement.id), 'scene-card-open');
    await page.keyboard.press('i');
    await page.waitForFunction(() => !document.getElementById('scene-card').hidden);
    await page.mouse.click(5, 5);
    await page.waitForFunction(() => document.getElementById('scene-card').hidden);
    assert.deepEqual(errors, []);

    console.log('PASS: scene tiles and the live edits of the Scene card');
  });
