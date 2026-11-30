// Playwright, mocked mixer: the deck's panels keep their room at every window, deck width, key, wipe and fold count.
const assert = require('node:assert/strict');
const {withBrowser, openPage, settle, alphaDemoShow, packShow} = require('./page_fixture.cjs');

const SIZES = [[1800, 1000], [1920, 1080], [1440, 900], [1440, 830], [1280, 800], [1440, 790], [1200, 1700]];
const DECKS = [null, 780];   // the default deck width, the operator's narrower one
const KEY_MIN = 165;         // a key card's least width (keysPanel)
const STACKED = [1000, 1500];   // the deck over the outputs: the page may scroll down, never sideways
const KEYS = [0, 4, 8, 16, 32];
const FIXED = ['#buses', '#tp', '#scenes-card', '#scenes', '#wall .viewer:nth-of-type(1) .screen', '#wall .viewer:nth-of-type(2) .screen'];

// The rows of `count` keys, as alphaDemoShow makes them.
const keyRows = (count) => alphaDemoShow({keys: count}).state.dsk;

async function measure(page) {
  return page.evaluate((fixed) => {
    const box = (e) => { const r = e.getBoundingClientRect(); return {x: r.x, y: r.y, w: r.width, h: r.height, r: r.right, b: r.bottom}; };
    const shown = (sel) => [...document.querySelectorAll(sel)].filter((e) => e.checkVisibility());
    const inside = (items, panel) => {
      if (!panel.checkVisibility()) return [];
      const p = box(panel);
      return shown(items).map(box).filter((r) => r.x < p.x - 0.5 || r.y < p.y - 0.5 || r.r > p.r + 0.5 || r.b > p.b + 0.5);
    };
    const se = document.scrollingElement;
    return {
      overflow: [se.scrollWidth - se.clientWidth, se.scrollHeight - se.clientHeight],
      fixed: Object.fromEntries(fixed.map((sel) => [sel, document.querySelector(sel) && box(document.querySelector(sel))])),
      escaped: {keys: inside('#keys .key', $('keys-card')), slots: inside('#slots .slotc', $('slots-card')),
                tiles: inside('#scenes .tile', $('scenes')), next: inside('#next', document.querySelector('.bus.pvw'))},
      clipped: {keys: shown('#keys .key').filter((k) => k.scrollHeight > k.clientHeight + 1).length},
      // A name or a source cut short; the widest key card.
      cut: shown('#keys .take > span:last-child, #keys .picker > span, #keys .src').filter((e) => e.scrollWidth > e.clientWidth + 0.5).map((e) => e.textContent),
      widest: Math.max(0, ...shown('#keys .key').map((k) => k.getBoundingClientRect().width)),
      keys: shown('#keys .key').length, pager: $('keys-card').querySelector('.pager').checkVisibility(),
      slots: shown('#slots .slotc').length, slotPager: $('slots-card').querySelector('.pager').checkVisibility(),
      grid: box($('scenes')), tiles: shown('#scenes .tile').length,
    };
  }, FIXED);
}

async function room(browser, [width, height], {upright, scenes, deck}) {
  const show = alphaDemoShow({keys: 0, scenes}), storage = {...show.storage, tbarUpright: upright, ...(deck && {deck})};
  const {page, context, errors} = await openPage(browser, {...show, viewport: {width, height}, storage});
  await page.waitForFunction(() => state && $('scenes').children.length);
  const results = [];
  for (const count of KEYS) {
    show.state.dsk = keyRows(count);
    await page.evaluate(() => refresh());
    await page.waitForFunction((n) => $('keys').children.length === n && (!n || !$('keys-card').hidden), count);
    await settle(page);
    results.push([count, await measure(page)]);
  }
  await context.close();
  assert.deepEqual(errors, []);
  return results;
}

const near = (a, b) => Object.keys(a).every((k) => Math.abs(a[k] - b[k]) <= 2);

withBrowser(
  async (browser) => {
    for (const size of [...SIZES, STACKED]) for (const deck of DECKS) for (const upright of [false, true]) for (const scenes of [12, 256]) {
      const where = `${size.join('x')} deck ${deck || 'default'} ${upright ? 'upright' : 'flat'} ${scenes} scenes`;
      const results = await room(browser, size, {upright, scenes, deck});
      const [, none] = results[0];
      for (const [count, m] of results) {
        const at = `${where}, ${count} keys`;
        assert.equal(m.overflow[0], 0, `${at}: the page scrolls sideways`);
        if (size !== STACKED) assert.equal(m.overflow[1], 0, `${at}: the page scrolls`);
        for (const [sel, rect] of Object.entries(m.fixed))
          assert(rect && near(rect, none.fixed[sel]), `${at}: ${sel} moved: ${JSON.stringify(rect)} with 0 keys ${JSON.stringify(none.fixed[sel])}`);
        for (const [what, out] of Object.entries(m.escaped)) assert.deepEqual(out, [], `${at}: ${what} leave their panel`);
        assert.equal(m.clipped.keys, 0, `${at}: a key card clips its line`);
        assert(m.tiles > 0 && m.grid.y < size[1] && m.grid.b <= size[1] + 0.5, `${at}: the scenes grid is off screen`);
        assert(m.keys === count || m.pager, `${at}: ${m.keys} of ${count} keys shown, no pager`);
        // From 800 px high at least 8 keys on one page; a shorter window has 2 rows of them.
        assert(count === 0 || m.keys >= Math.min(count, size[1] >= 800 ? 8 : 4), `${at}: only ${m.keys} keys on a page`);
        assert(m.widest < 2 * KEY_MIN + 6, `${at}: a key card ${m.widest} px wide, room for another column`);
        if (count <= 8) assert.deepEqual(m.cut, [], `${at}: the demo's key names or sources cut short`);
        assert(m.slots === 8 && !m.slotPager, `${at}: ${m.slots} of 8 slots shown`);
      }
    }

    // The Scene card in the window at every size and deck width, at the first and the last tile of the page and,
    // with the selected scene on another page, at its button; long labels, descriptions and item lists.
    for (const size of [...SIZES, STACKED]) for (const deck of DECKS) {
      const show = alphaDemoShow({keys: 8, scenes: 256}), long = (id) => `${id} ${'very long scene label '.repeat(8)}`;
      const ids = show.state.scenes;
      show.state.settings.scene_info = Object.fromEntries(ids.map((id, i) => [id, {
        label: long(id), description: `${'A description that goes on and on. '.repeat(12)}`,
        items: Array.from({length: 24}, (_, n) => ({id: `item_${n}`, source: n % 3 ? `a_source_with_a_long_name_${n}` : ids[(i + 1) % ids.length]})),
        ...(i % 2 ? {flatten: true, keyed_by: ['package'], used_by: ids.slice(0, 6)} : {uses: [{scene: ids[(i + 1) % ids.length], flattened: false}]}),
      }]));
      // Editable through Setup: the Add row with every scene and key, long reasons on those that cannot be live.
      const api = {
        '/api/setup': (route) => route.fulfill({json: {phase: 'running', message: 'Mixer ready.', scene_edits: {}}}),
        '/api/scene_options': (route) => {
          const scene = new URL(route.request().url()).searchParams.get('scene');
          return route.fulfill({json: {scene, busy: false, flatten: {on: false, ok: false, why: `no free flatten slot: ${'all are taken '.repeat(4)}`},
            items: show.state.settings.scene_info[scene].items.map((item, n) => ({...item, ok: n % 2 === 0, why: n % 2 ? 'a reason' : ''})),
            candidates: ids.filter((id) => id !== scene).slice(0, 60).map((id, n) => ({source: id, group: n % 4 ? 'scene' : 'alpha',
              ok: n % 3 !== 0, why: n % 3 ? '' : `scene '${id}' would draw 'a_source_with_a_long_name' 2 times; the show has 1 pad for it while it runs`}))}});
        },
      };
      const {page, context, errors} = await openPage(browser, {...show, api, viewport: {width: size[0], height: size[1]},
                                                            storage: {...show.storage, ...(deck && {deck})}});
      await page.waitForFunction(() => state && $('scenes').children.length);
      const at = `${size.join('x')} deck ${deck || 'default'}`;
      const check = async (what) => {
        await page.waitForFunction(() => !$('scene-card').hidden && $('scene-card').querySelector('.sc-body') && $('scene-add-source')?.options.length);
        if (what.startsWith('tile 1')) {   // the custom box's four fields too
          await page.locator('#scene-add-place').selectOption('custom');
          await page.waitForFunction(() => $('scene-add-box'));
        }
        await settle(page);
        const m = await page.evaluate(() => {
          const card = $('scene-card'), r = card.getBoundingClientRect(), body = card.querySelector('.sc-body');
          const tile = document.querySelector('#scenes .tile.carded')?.getBoundingClientRect();
          const wide = [...card.querySelectorAll('*')].filter((e) => e.getBoundingClientRect().right > r.right + 0.5 && e.checkVisibility()).map((e) => e.className || e.tagName);
          return {r: {x: r.x, y: r.y, right: r.right, bottom: r.bottom}, vw: document.documentElement.clientWidth, vh: document.documentElement.clientHeight,
                  overflowX: body.scrollWidth - body.clientWidth, wide, room: body.clientHeight,
                  side: card.classList.contains('up') ? 'up' : card.classList.contains('down') ? 'down' : '', tile: tile && {y: tile.y, bottom: tile.bottom}};
        });
        const where = `${at}, ${what}`;
        assert(m.r.x >= 7.5 && m.r.y >= 7.5 && m.r.right <= m.vw - 7.5 && m.r.bottom <= m.vh - 7.5, `${where}: the card leaves the window: ${JSON.stringify(m)}`);
        assert(m.overflowX <= 0 && !m.wide.length, `${where}: the card's content is wider than the card: ${m.wide.slice(0, 5)}`);
        assert(m.room >= 120, `${where}: the card's body ${m.room} px high, too little to scroll through`);
        if (m.side && m.tile) assert(m.side === 'up' ? m.r.bottom <= m.tile.y : m.r.y >= m.tile.bottom, `${where}: the card covers its tile`);
      };
      const tiles = page.locator('#scenes .tile');
      for (const n of [0, await tiles.count() - 1]) {
        // The card may cover the other tiles: closed, a tile is picked, and I opens it at that tile.
        if (await page.locator('#scene-card').isVisible()) await page.keyboard.press('Escape');
        await tiles.nth(n).click();
        await page.keyboard.press('i');
        await check(`tile ${n + 1}`);
      }
      // The selected scene on another page: the card at the Scene button.
      await page.keyboard.press('.');   // the next page: the card may cover the pager
      assert.equal(await page.locator('#scenes .tile.carded').count(), 0, `${at}: a tile of another page marked`);
      await check('the Scene button');
      assert.deepEqual(errors, []);
      await context.close();
    }

    // The graphics pack's keys and the four pages, repeated to 32, in a wider window: the Keys card pages them.
    const show = alphaDemoShow({keys: 32});
    const {page, errors, commands} = await openPage(browser, {...show, viewport: {width: 1800, height: 1000}});
    await page.waitForFunction(() => $('keys').children.length === 32);
    const shownKeys = () => page.locator('#keys .key').evaluateAll((all) => all.filter((k) => !k.hidden).map((k) => k.querySelector('.kn').textContent));
    const pager = page.locator('#keys-card .pager'), [prev, next] = [pager.locator('.pg').first(), pager.locator('.pg').last()];
    const perPage = (await shownKeys()).length;
    assert.deepEqual(await shownKeys(), Array.from({length: perPage}, (_, i) => String(i + 1)));
    assert.equal(await pager.locator('.mono').textContent(), `1 / ${Math.ceil(32 / perPage)}`);
    assert.equal(await pager.locator('.mono').getAttribute('title'), `Keys 1–${perPage} of 32`);
    assert.deepEqual(await page.locator('#next-keys button').allTextContents(), ['BKGD', ...await shownKeys()], 'NEXT lists the page’s keys');

    // The pager turns; the keys on air (1 and 2) mark the arrow back to them; NEXT follows the page.
    await next.click();
    assert.deepEqual(await shownKeys(), Array.from({length: perPage}, (_, i) => String(perPage + i + 1)));
    assert(await prev.evaluate((b) => b.classList.contains('air')), 'the keys on air on page 1 mark ‹');
    assert.match(await prev.getAttribute('title'), /on air there: 1 Graphics package, 2 Ticker/);
    assert(!await next.evaluate((b) => b.classList.contains('air')));
    assert.deepEqual(await page.locator('#next-keys button').allTextContents(), ['BKGD', ...await shownKeys()]);
    // An armed key on another page stays in NEXT.
    await page.locator('#next-keys button').nth(1).click();
    await prev.click();
    await page.waitForFunction((n) => [...$('next-keys').children].some((b) => b.textContent === n), String(perPage + 1));
    assert.deepEqual(await shownKeys(), Array.from({length: perPage}, (_, i) => String(i + 1)));
    await next.focus();
    await page.keyboard.press('Enter');
    assert.deepEqual((await shownKeys())[0], String(perPage + 1), 'the pager works from the keyboard');
    await prev.click();

    // A hover on a key's name shows what the line leaves out.
    const first = page.locator('#keys .key').first();
    assert.equal(await first.locator('.take').textContent(), '1Graphics package');
    await first.locator('.take').hover();
    const tip = first.locator(':scope > .tip');
    assert(await tip.isVisible(), 'the key’s tip shows on a hover');
    const text = await tip.textContent();
    for (const part of ['Graphics package (combo: L3 + 2 bugs + clock, flattened)', 'gfx_package', 'SCN α · 1920×1080', 'on air', 'l3, logo, live, clock (out)'])
      assert(text.includes(part), `the tip has ${part}: ${text}`);
    // A combo's items: their count on the card, their toggles on a hover, which stay open while the pointer slants
    // from the count to one of them.
    const items = first.locator('.kitems');
    assert.equal(await items.locator('> .kit').textContent(), '3/4');
    assert(!await items.locator('.tip').isVisible());
    await items.hover();
    const toggle = items.locator('.tip .kit').first(), to = await toggle.boundingBox();
    await page.mouse.move(to.x + to.width / 2, to.y + to.height / 2, {steps: 15});
    assert(await toggle.isVisible(), 'the item toggles close on the way to them');
    await items.locator('.tip .kit', {hasText: 'clock'}).click();
    assert.deepEqual(commands.at(-1), {command: 'item', scene: 'gfx_package', item: 'clock', on: true});
    await page.waitForFunction(() => $('keys').querySelector('.kitems > .kit').textContent === '4/4');
    assert.deepEqual(errors, []);

    // A deck too narrow for all 8 slots: Shift+7 turns the Slots card to M7.
    {
      const show = alphaDemoShow({keys: 8});
      const {page, errors, commands} = await openPage(browser, {...show, viewport: {width: 1440, height: 790}, storage: {...show.storage, deck: 600}});
      await page.waitForFunction(() => state && $('scenes').children.length);
      const pg = page.locator('#slots-card .pager .mono'), m7 = page.locator('#slots .slotc').nth(6);
      assert.equal(await pg.textContent(), '1 / 2');
      assert(!await m7.isVisible());
      await page.locator('#scenes .tile').nth(3).click();
      await page.keyboard.press('Shift+Digit7');
      await page.waitForFunction(() => $('slots').children[6].checkVisibility());
      assert.equal(await pg.textContent(), '2 / 2');
      assert.equal(commands.at(-1).scenes[6], 'gfx_formats');   // the fourth tile: the pack's scenes in id order
      assert.deepEqual(errors, []);
      await page.context().close();
    }
    // The 192-input show with the graphics pack at the operator's size.
    {
      const show = packShow();
      show.state.settings.canvas = {...show.state.settings.canvas, working_format: 'p210le', transfer: 'hlg'};
      const {page, errors, context} = await openPage(browser, {...show, viewport: {width: 1440, height: 790}, scale: 2.5});
      await page.waitForFunction(() => state && $('scenes').children.length && $('chips').children.length);
      await settle(page);
      const chips = () => page.locator('#chips button').evaluateAll((all) => all.map((b) => [b.dataset.focus, b.textContent, b.title]));
      assert.deepEqual((await chips()).map(([g, text]) => `${g} ${text}`),
                       ['all All 256', 'random Random 48', 'grid Grid 84', 'fullscreen Fullscreen 32', 'pip PiP 48', 'gfx Graphics 12', 'keyed Keyed 32']);
      assert.match((await chips()).find(([g]) => g === 'gfx')[2], /^12 scenes · the graphics pack's/);
      const room = () => page.evaluate(() => {
        const se = document.scrollingElement, f = $('chips');
        return {overflow: [se.scrollWidth - se.clientWidth, se.scrollHeight - se.clientHeight],
                fits: f.scrollWidth <= f.clientWidth + 0.5, cut: f.classList.contains('cut'),
                grid: $('scenes').getBoundingClientRect().bottom, keys: [...$('keys').children].filter((k) => k.checkVisibility()).length,
                pager: $('keys-card').querySelector('.pager').checkVisibility()};
      });
      // The canvas beside PROGRAM, whole, where the counts' ellipsis has long hidden their end.
      const format = await page.evaluate(() => {
        const f = $('pgm-format'), t = f.parentElement;
        return {text: f.textContent, title: f.title, whole: t.scrollWidth <= t.clientWidth + 0.5, shown: f.checkVisibility()};
      });
      assert.deepEqual(format, {text: '1080p30 · 10-bit 4:2:2 HLG', title: 'Canvas 1920×1080p30 · 10-bit 4:2:2 HLG', whole: true, shown: true});
      let m = await room();
      assert.deepEqual(m.overflow, [0, 0], 'the page scrolls with the graphics pack');
      assert(m.fits && !m.cut, `the filter chips overflow their row: ${JSON.stringify(m)}`);
      assert(m.grid <= 790.5, 'the scenes grid is off screen');
      assert(m.keys === 11 || m.pager && m.keys >= 4, `${m.keys} of the 11 keys on a page, no pager`);
      // Graphics: the pack's twelve scenes, its two with upstream keys among them, and none of them under Keyed.
      await page.locator('#chips button[data-focus="gfx"]').click();
      const shown = () => page.evaluate(() => shownIds);
      assert.deepEqual([...await shown()].sort(), Object.keys(show.state.settings.scene_info).sort());
      assert((await shown()).includes('gfx_l3_upstream') && (await shown()).includes('gfx_l3_upstream_live'));
      // Each label before its badges: at least LABEL_MIN px of it (or all of a shorter one), badges as icons or in the
      // hover where there is no room, and nothing out of its tile.
      const labels = await page.evaluate(() => [...$('scenes').children].filter((t) => t.querySelector('.scene-badge')).map((t) => {
        const label = t.children[1], right = t.getBoundingClientRect().right;
        return {id: t.dataset.scene, shown: label.clientWidth, whole: label.scrollWidth, least: LABEL_MIN, badges: t.className,
                inside: [...t.children].every((c) => !c.checkVisibility() || c.getBoundingClientRect().right <= right + 0.5)};
      }));
      assert(labels.length === 5 && labels.some((l) => l.id === 'gfx_l3_upstream_live'), JSON.stringify(labels));
      for (const l of labels) assert(l.shown >= Math.min(l.least, l.whole) && l.inside, `a cut scene label: ${JSON.stringify(l)}`);
      await page.locator('#chips button[data-focus="keyed"]').click();
      assert((await shown()).length === 32 && !(await shown()).some((id) => id.startsWith('gfx_')));
      m = await room();
      assert.deepEqual(m.overflow, [0, 0]);
      assert.deepEqual(errors, []);
      await context.close();
    }
    // Wipes, 2 to 14: buttons of one height, names centred and shortened, the rest scrolled, the panel in place.
    const WIPES = ['Stinger (ProRes 4444 10-bit, 960x544 scaled 2:1)', 'Diagonal sweep', 'Sliding panels', 'Iris (circle, soft edge)', 'Push left',
                   'Venetian blinds (12 slats)', 'Clock wipe', 'Heart', 'Page curl (3D)', 'Zoom burst', 'Ink bleed', 'Barn doors', 'Star', 'Checkerboard'];
    for (const size of [[1440, 790], [1536, 864], [1800, 1000], [1920, 1080]]) for (const upright of [false, true]) {
      const show = alphaDemoShow({keys: 8});
      const {page, context, errors} = await openPage(browser, {...show, viewport: {width: size[0], height: size[1]}, storage: {...show.storage, tbarUpright: upright}});
      let tp;
      for (const count of [2, 3, 4, 6, 14]) {
        const at = `${size.join('x')} ${upright ? 'upright' : 'flat'}, ${count} wipes`;
        show.state.settings.wipes = WIPES.slice(0, count).map((name, i) => ({id: `w${i}`, name, path: `/wipes/w${i}.mov`, duration_seconds: 1}));
        await page.evaluate(() => refresh());
        await page.waitForFunction((n) => $('wipes').children.length === n, count);
        await page.keyboard.press('w');
        await settle(page);   // W's scroll event
        const m = await page.evaluate(() => {
          const list = $('wipes'), l = list.getBoundingClientRect(), mid = (r) => r.top + r.height / 2, se = document.scrollingElement;
          // The buttons whole in the group's view.
          const shown = [...list.children].filter((b) => { const r = b.getBoundingClientRect(); return r.top >= l.top - 0.5 && r.left >= l.left - 0.5 && r.bottom <= l.bottom + 0.5 && r.right <= l.right + 0.5; });
          return {heights: shown.map((b) => b.getBoundingClientRect().height), shown: shown.length,
                  off: shown.map((b) => mid(b.firstChild.getBoundingClientRect()) - mid(b.getBoundingClientRect())),
                  rows: Object.values(Object.groupBy(shown, (b) => Math.round(b.getBoundingClientRect().top))).map((row) => row.map((b) => mid(b.firstChild.getBoundingClientRect()))),
                  first: [list.children[0].textContent, list.children[0].title.split('\n')[0]],
                  list: [l.top, l.bottom], again: $('auto-ctl').getBoundingClientRect().top,
                  below: [...list.children].filter((b) => b.getBoundingClientRect().bottom > l.bottom + 0.5).length,
                  outside: $('wipes-more').hidden ? null : [$('wipes-more').textContent, $('wipes-more').getBoundingClientRect().bottom - l.top,
                                                            $('wipes-more').getBoundingClientRect().left - list.parentElement.querySelector('.grp').getBoundingClientRect().right],
                  more: list.scrollHeight > list.clientHeight + 1 || list.scrollWidth > list.clientWidth + 1, tp: (({x, y, width, height}) => ({x, y, width, height}))($('tp').getBoundingClientRect()),
                  scroll: [se.scrollWidth - se.clientWidth, se.scrollHeight - se.clientHeight]};
        });
        assert(m.shown >= Math.min(count, upright ? 4 : 1), `${at}: ${m.shown} wipes in view`);
        assert(m.shown === count || m.more, `${at}: ${m.shown} of ${count} wipes in view, the rest out of reach`);
        assert(Math.max(...m.heights) - Math.min(...m.heights) <= 1, `${at}: wipe buttons of different heights ${m.heights}`);
        assert(m.off.every((d) => Math.abs(d) <= 1), `${at}: a wipe's name off its button's centre ${m.off}`);
        for (const row of m.rows) assert(Math.max(...row) - Math.min(...row) <= 1, `${at}: names of one row on different lines ${row}`);
        assert.deepEqual(m.first, ['Stinger', WIPES[0]], `${at}: the name shortened to its details, the whole in the title`);
        assert.deepEqual(m.scroll, [0, 0], `${at}: the page scrolls`);
        assert(m.list[1] <= (upright ? m.again : m.tp.y + m.tp.height), `${at}: the wipes run into Halt and Complete or out of the panel`);
        // Upright, the wipes out of view are counted in the divider, clear of its label and the buttons, even when the
        // group ends on a row's edge and no peek shows (1536x864); a click on the count scrolls to them.
        if (upright && m.shown < count) {
          assert.equal(m.outside?.[0], `${m.below ? '▾' : '▴'} ${count - m.shown} more`, `${at}: ${count - m.shown} wipes out of view, counted ${m.outside?.[0]}`);
          assert(m.outside[1] <= 0.5 && m.outside[2] > 0, `${at}: the count of wipes out of view off the divider ${m.outside}`);
          const top = await page.evaluate(() => $('wipes').scrollTop);
          await page.click('#wipes-more');
          await page.waitForFunction((t) => $('wipes').scrollTop !== t, top);
        } else assert.equal(m.outside, null, `${at}: a count of wipes out of view with none out of view`);
        // W steps through them all; the group scrolls to the one chosen.
        await page.evaluate(() => selectTransition('wipe', wipes[0]));
        for (let i = 1; i < count; i++) await page.keyboard.press('w');
        assert(await page.evaluate(() => { const l = $('wipes').getBoundingClientRect(), b = $('wipes').lastElementChild.getBoundingClientRect();
          return $('wipes').lastElementChild.ariaPressed === 'true' && b.top >= l.top - 0.5 && b.bottom <= l.bottom + 0.5 && b.right <= l.right + 0.5; }),
               `${at}: W's last wipe out of view`);
        tp ??= m.tp;
        assert(near(m.tp, tp), `${at}: the transition panel moved: ${JSON.stringify(m.tp)} with 2 wipes ${JSON.stringify(tp)}`);
      }
      await context.close();
      assert.deepEqual(errors, []);
    }
    // Keyed shows at the operator's sizes: no scroll or overlap, the wipe group in its box, the keys popover in the window.
    const KEYED_SIZES = [[1440, 790], [1440, 700], [1536, 864], [1800, 1000], [1920, 1080]];
    const PANELS = {'keys and slots': () => {}, keys: (st) => { st.aux_buses[0].cells = st.aux_buses[0].cells.filter((c) => c.role !== 'slot'); },
                    slots: (st) => { st.dsk = []; }, none: (st) => { st.dsk = []; st.aux_buses[0].cells = st.aux_buses[0].cells.filter((c) => c.role !== 'slot'); }};
    const sceneKeys = (n) => Array.from({length: n}, (_, i) => ({id: `key_${i + 1}`, source: 'gfx_l3_news', alpha_label: 'clip', on: i % 2 === 0, opacity: 1, z: i + 1}));
    const keyedShow = ({panels, pvwKeys, pgmKeys, wipes}) => {
      const show = packShow(), {state} = show, keys = {gfx_cam_full: pvwKeys, gfx_l3_upstream_live: pgmKeys};
      Object.assign(state.status, {pvw_scene: 'gfx_cam_full', pgm_scene: 'gfx_l3_upstream_live'});
      for (const [scene, n] of Object.entries(keys)) {
        if (n) state.settings.scene_keys[scene] = sceneKeys(n); else delete state.settings.scene_keys[scene];
      }
      state.scene_keys = {revision: 0, scenes: JSON.parse(JSON.stringify(state.settings.scene_keys))};
      state.settings.wipes = WIPES.slice(0, wipes).map((name, i) => ({id: `w${i}`, name, path: `/wipes/w${i}.mov`, duration_seconds: 1}));
      PANELS[panels](state);
      return show;
    };
    const overlaps = (a, b) => Math.min(a.r, b.r) - Math.max(a.x, b.x) > 0.5 && Math.min(a.b, b.b) - Math.max(a.y, b.y) > 0.5;
    // The page's upright wipes whole in the group's view (none while it is folded and shut).
    const WIPES_IN_VIEW = `window.wipesInView = () => { const l = $('wipes').getBoundingClientRect();
      return [...$('wipes').children].filter((b) => { const r = b.getBoundingClientRect(); return r.height && r.top >= l.top - 0.5 && r.bottom <= l.bottom + 0.5; }).length; }`;
    // A folded group's count opens the wipes inside the window, rows of them whole; a click on one selects it, folds
    // the group again and the count names it (lit); W names the next; Escape and a click elsewhere fold it.
    const checkFolded = async (page, at, count) => {
      const where = `${at}, folded`, inView = () => page.evaluate(() => wipesInView());
      const opened = async () => {
        await page.click('#wipes-more');
        const r = await page.evaluate(() => { const r = $('wipes').getBoundingClientRect(); return {open: wipeListOpen(), inside: r.top >= 7.5 && r.bottom <= innerHeight - 7.5, expanded: $('wipes-more').ariaExpanded}; });
        assert.deepEqual(r, {open: true, inside: true, expanded: 'true'}, `${where}: the wipes opened from the count`);
        assert(await inView() >= Math.min(count, 4), `${where}: ${await inView()} wipes whole in the opened list`);
      };
      await opened();
      await page.locator('#wipes button').nth(1).click();
      assert.deepEqual(await page.evaluate(() => [wipeListOpen(), $('wipes-more').textContent, $('wipes-more').classList.contains('on'), currentWipe?.id]),
                       [false, `▾ ${WIPES[1]}`, true, 'w1'], `${where}: a wipe picked from the opened list`);
      await page.keyboard.press('w');
      assert.equal(await page.locator('#wipes-more').textContent(), `▾ ${WIPES[2 % count].split(' (')[0]}`, `${where}: W's wipe named in the count`);
      await opened();
      await page.keyboard.press('Escape');
      assert(!await page.evaluate(() => wipeListOpen()), `${where}: Escape leaves the wipes open`);
      await opened();
      await page.mouse.click(4, 4);
      assert(!await page.evaluate(() => wipeListOpen()), `${where}: a click elsewhere leaves the wipes open`);
      await page.evaluate(() => selectTransition('fade'));
    };
    const foldsChecked = new Set();
    for (const size of KEYED_SIZES) for (const upright of [true, false]) {
      const first = keyedShow({panels: 'keys and slots', pvwKeys: 2, pgmKeys: 6, wipes: 2});
      const {page, context, errors} = await openPage(browser, {...first, viewport: {width: size[0], height: size[1]}, storage: {...first.storage, tbarUpright: upright}});
      await page.waitForFunction(() => state && $('scenes').children.length);
      await page.evaluate(WIPES_IN_VIEW);
      // The page's state is the poll's: each case marks it (served), so the check waits for the case it measures.
      let served = 0;
      const serve = async (show, error) => {
        Object.assign(first.state, show.state, {served: ++served});
        await page.evaluate((error) => showError(error ? 'The mixer refused the take: a long reason that runs on and on to the end of the line' : ''), error);
        await page.waitForFunction((n) => { refresh(); return state.served === n; }, served, {polling: 100});
        await settle(page);
      };
      for (const panels of Object.keys(PANELS)) for (const [pvwKeys, pgmKeys] of [[0, 0], [2, 6], [6, 2]]) for (const wipes of [2, 6, 14]) for (const error of [false, true]) {
        const at = `keyed ${size.join('x')} ${upright ? 'upright' : 'flat'}, ${panels}, PVW ${pvwKeys} PGM ${pgmKeys} keys, ${wipes} wipes${error ? ', an error line' : ''}`;
        await serve(keyedShow({panels, pvwKeys, pgmKeys, wipes}), error);
        const m = await page.evaluate(() => {
          const box = (e) => { const r = e.getBoundingClientRect(); return {x: r.x, y: r.y, r: r.right, b: r.bottom}; };
          const se = document.scrollingElement, shown = (sel) => [...document.querySelectorAll(sel)].filter((e) => e.checkVisibility());
          const panels = shown('#buses .bus, #keys-card, #slots-card, #error, #tp, #scenes-card, #wall > .viewer').map((e) => [e.id || e.className, box(e)]);
          return {scroll: [se.scrollWidth - se.clientWidth, se.scrollHeight - se.clientHeight], panels, vh: innerHeight,
                  wipes: box(document.querySelector('#tp .wipes')), types: box(document.querySelector('#tp .types')),
                  controls: ['auto-ctl', 'cut', 'auto'].map((id) => [id, box($(id))]), tp: box($('tp')), track: box(document.querySelector('#tp .track')),
                  keyIcons: [$('pvw-keys').hidden ? 0 : Number($('pvw-keys').textContent || 1), $('pgm-keys').hidden ? 0 : Number($('pgm-keys').textContent || 1)],
                  wipesInView: wipesInView(), folded: $('wipes').parentElement.classList.contains('folded'), count: $('wipes-more').hidden ? null : $('wipes-more').textContent};
        });
        assert.deepEqual(m.scroll, [0, 0], `${at}: the page scrolls`);
        for (let i = 0; i < m.panels.length; i++) for (let j = i + 1; j < m.panels.length; j++)
          assert(!overlaps(m.panels[i][1], m.panels[j][1]), `${at}: ${m.panels[i][0]} and ${m.panels[j][0]} overlap ${JSON.stringify([m.panels[i][1], m.panels[j][1]])}`);
        assert(m.wipes.b <= m.types.b + 0.5 && m.wipes.r <= m.types.r + 0.5, `${at}: the wipe group out of its box ${JSON.stringify([m.wipes, m.types])}`);
        for (const [id, rect] of m.controls) assert(!overlaps(m.wipes, rect), `${at}: the wipe group over ${id} ${JSON.stringify([m.wipes, rect])}`);
        assert(m.track.y >= m.tp.y - 0.5 && m.track.b <= m.tp.b + 0.5 && m.track.x >= m.tp.x - 0.5 && m.track.r <= m.tp.r + 0.5 && m.track.b <= m.vh,
               `${at}: the T-bar's track not whole ${JSON.stringify([m.track, m.tp])}`);
        assert.deepEqual(m.keyIcons, [pvwKeys, pgmKeys], `${at}: the Preview and Program key icons`);
        // Upright, a wipe in view, or no room for a row and the group folded to a count that opens them: never a
        // count of wipes out of view with none in it.
        if (upright) assert(m.wipesInView > 0 ? !m.folded : m.folded && m.count === `▾ ${wipes} wipes`, `${at}: ${m.wipesInView} wipes in view, ${m.folded ? 'folded' : 'not folded'}, counted ${m.count}`);
        if (m.folded && !foldsChecked.has(at.split(',')[0])) { await checkFolded(page, at, wipes); foldsChecked.add(at.split(',')[0]); }
      }
      // The pack's L3 + LIVE scene with 6 keys: its tile's icon counts them, opens them beside the tile in the window,
      // Escape closes them; Program's icon opens the same scene's keys.
      await serve(keyedShow({panels: 'keys and slots', pvwKeys: 2, pgmKeys: 6, wipes: 14}), false);
      await page.locator('#chips button[data-focus="gfx"]').click();
      const inWindow = () => page.evaluate(() => {
        const r = $('skeys-pop').getBoundingClientRect();
        return {inside: r.x >= 7.5 && r.y >= 7.5 && r.right <= innerWidth - 7.5 && r.bottom <= innerHeight - 7.5, rows: $('skeys').children.length,
                title: $('skeys-pop-title').textContent, overflowX: $('skeys').scrollWidth - $('skeys').clientWidth};
      });
      for (const opener of ['#scenes .tile[data-scene="gfx_l3_upstream_live"] .tkey', '#pgm-keys']) {
        const where = `keyed ${size.join('x')} ${upright ? 'upright' : 'flat'}, ${opener}`;
        assert.equal(await page.locator(opener).textContent(), '6', `${where}: the icon's count`);
        await page.locator(opener).click();
        await page.waitForFunction(() => !$('skeys-pop').hidden);
        assert.deepEqual(await inWindow(), {inside: true, rows: 6, title: 'L3 + LIVE over camera 4 (upstream keys: ProRes + key+fill)', overflowX: 0}, where);
        await page.keyboard.press('Escape');
        assert(await page.locator('#skeys-pop').isHidden(), `${where}: Escape leaves the keys open`);
      }
      assert.deepEqual(errors, []);
      await context.close();
    }
    // 1440x700 with an error line leaves no row: the fold is checked there at least.
    assert(foldsChecked.size, 'no keyed case folded the wipe group: the fold went unchecked');
    // Folded panels, alone and mixed: no scroll or overlap, folded to a bar, no fewer tiles or smaller T-bar than all open.
    const FOLDS = {program: '.bus.pgm', preview: '.bus.pvw', keys: '#keys-card', slots: '#slots-card', transition: '#tp',
                   scenes: '#scenes-card', viewer1: '#wall > .viewer:nth-of-type(1)', viewer2: '#wall > .viewer:nth-of-type(2)'};
    const FOLD_KEYS = Object.keys(FOLDS);
    let seed = 7;
    const random = () => (seed = (seed * 1103515245 + 12345) % 2147483648) / 2147483648;
    const COMBOS = [[], ...FOLD_KEYS.map((key) => [key]), FOLD_KEYS, ['keys', 'scenes'], ['transition', 'scenes'], ['slots', 'viewer1'],
                    ['program', 'keys', 'viewer1', 'viewer2'], ['preview', 'slots', 'transition'],
                    ...Array.from({length: 6}, () => FOLD_KEYS.filter(() => random() < 0.4))];
    const fold = (page, keys) => page.evaluate(([folds, keys]) => {
      for (const [key, sel] of Object.entries(folds)) {
        const panel = document.querySelector(sel);
        if (panel && panel.classList.contains('min') !== keys.includes(key)) panel.querySelector('.pmin').click();
      }
    }, [FOLDS, keys]);
    const measureFolds = (page) => page.evaluate((folds) => {
      const box = (e) => { const r = e.getBoundingClientRect(); return {x: r.x, y: r.y, w: r.width, h: r.height, r: r.right, b: r.bottom}; };
      const se = document.scrollingElement, panels = {};
      for (const [key, sel] of Object.entries(folds)) {
        const panel = document.querySelector(sel);
        if (!panel?.checkVisibility()) continue;
        const p = box(panel), button = panel.querySelector('.pmin');
        const line = key === 'transition' ? panel : panel.querySelector('header') || panel.querySelector('.row');
        // A title line's controls inside the panel (the transition panel: its − and turn icon).
        const parts = key === 'transition' ? [button, $('tbar-turn')] : [...line.children];
        const spill = parts.filter((e) => e.checkVisibility()).map(box).filter((r) => r.x < p.x - 0.5 || r.r > p.r + 0.5 || r.y < p.y - 0.5 || r.b > p.b + 0.5);
        panels[key] = {box: p, min: panel.classList.contains('min'), button: button.checkVisibility() && box(button), spill};
      }
      const inside = (items, panel) => {
        const p = box(panel);
        return [...document.querySelectorAll(items)].filter((e) => e.checkVisibility()).map(box)
          .filter((r) => r.x < p.x - 0.5 || r.y < p.y - 0.5 || r.r > p.r + 0.5 || r.b > p.b + 0.5).length;
      };
      return {scroll: [se.scrollWidth - se.clientWidth, se.scrollHeight - se.clientHeight], vw: innerWidth, vh: innerHeight, panels,
              error: $('error').checkVisibility() && box($('error')), deck: box($('deck')),
              track: $('tp').querySelector('.track').checkVisibility() && box($('tp').querySelector('.track')),
              takes: ['cut', 'auto'].map((id) => $(id).checkVisibility() && box($(id))),
              pageSize, tiles: [...$('scenes').children].filter((t) => t.checkVisibility()).length,
              escaped: inside('#keys .key', $('keys-card')) + inside('#slots .slotc', $('slots-card')) + inside('#scenes .tile', $('scenes'))};
    }, FOLDS);
    const contains = (outer, inner) => inner.x >= outer.x - 0.5 && inner.y >= outer.y - 0.5 && inner.r <= outer.r + 0.5 && inner.b <= outer.b + 0.5;
    // A 600 px deck lies flat: upright, its scenes beside the panel would be a single column of tiles.
    const FOLD_ROOMS = [[1440, 790, 2.5], [1440, 790, 2.5, 780], [1440, 790, 2.5, 600], [1920, 1080, 1], [1280, 720, 1]];
    for (const [width, height, scale, deck] of FOLD_ROOMS) for (const upright of deck === 600 ? [false] : [false, true]) {
      const show = alphaDemoShow({keys: 8, scenes: 256});
      const {page, context, errors, commands} = await openPage(browser, {...show, viewport: {width, height}, scale,
                                                                       storage: {...show.storage, tbarUpright: upright, ...(deck && {deck})}});
      await page.waitForFunction(() => state && $('scenes').children.length && $('slots').children.length);
      let base;
      for (const keys of COMBOS) {
        const at = `folded ${width}x${height}${deck ? ` deck ${deck}` : ''} ${upright ? 'upright' : 'flat'}: ${keys.join(', ') || 'none'}`;
        await fold(page, keys);
        await settle(page);
        const m = await measureFolds(page);
        base ??= m;
        assert.deepEqual(m.scroll, [0, 0], `${at}: the page scrolls`);
        const shown = Object.entries(m.panels).map(([key, p]) => [key, p.box]).concat(m.error ? [['error', m.error]] : []);
        for (let i = 0; i < shown.length; i++) for (let j = i + 1; j < shown.length; j++)
          assert(!overlaps(shown[i][1], shown[j][1]), `${at}: ${shown[i][0]} and ${shown[j][0]} overlap ${JSON.stringify([shown[i][1], shown[j][1]])}`);
        for (const [key, p] of Object.entries(m.panels)) {
          assert.equal(p.min, keys.includes(key), `${at}: ${key} ${p.min ? 'folded' : 'open'}`);
          assert(p.box.r <= m.vw + 0.5 && p.box.b <= m.vh + 0.5, `${at}: ${key} leaves the window ${JSON.stringify(p.box)}`);
          assert(p.button && contains(p.box, p.button), `${at}: ${key}'s − not inside it ${JSON.stringify([p.box, p.button])}`);
          assert.deepEqual(p.spill, [], `${at}: ${key}'s title line leaves the panel`);
          // Folded: a bar of one line or a strip, nothing stretched open.
          if (p.min) assert(p.box.h <= 46 || p.box.w <= 40, `${at}: ${key} folded to ${p.box.w}x${p.box.h}`);
        }
        assert.equal(m.escaped, 0, `${at}: keys, slots or tiles leave their panel`);
        if (!keys.includes('transition')) {
          const tp = m.panels.transition.box;
          assert(m.track && contains(tp, m.track), `${at}: the T-bar's track not whole ${JSON.stringify([m.track, tp])}`);
          for (const dim of ['w', 'h'])
            assert(m.track[dim] >= base.track[dim] - 0.5, `${at}: the T-bar's track shrank: ${JSON.stringify(m.track)}, all open ${JSON.stringify(base.track)}`);
          // The panel itself may reflow (a wider deck puts its controls on one row), Cut and Auto keep a key's size.
          for (const take of m.takes) assert(take && contains(tp, take) && !overlaps(take, m.track) && take.w >= 60 && take.h >= 40,
                                             `${at}: Cut or Auto out of the panel, over the T-bar or too small ${JSON.stringify(take)}`);
        }
        if (!keys.includes('scenes')) {
          assert(m.tiles > 0 && m.pageSize >= base.pageSize, `${at}: ${m.pageSize} tiles a page, ${base.pageSize} with every panel open`);
          assert(Math.abs(m.panels.scenes.box.b - m.deck.b) <= 1, `${at}: room left under the scenes`);
        }
      }
      // The shortcuts with the transition panel and the scenes folded: C cuts, Space takes, 2 picks; restored, the
      // T-bar is back as it was.
      await fold(page, ['transition', 'scenes']);
      for (const [key, check] of [['c', (c) => c.command === 'cut'], [' ', (c) => c.command !== 'cut' && c.command !== 'preview'], ['2', (c) => c.command === 'preview']]) {
        const sent = commands.length;
        await page.keyboard.press(key === ' ' ? 'Space' : key);
        await page.waitForTimeout(100);
        assert(commands.length > sent && check(commands.at(-1)), `folded ${width}x${height}: ${key} sent ${JSON.stringify(commands.slice(sent))}`);
      }
      // Kept in this browser: a reload folds what was folded.
      await fold(page, ['keys', 'transition', 'viewer2']);
      await page.reload();
      await page.waitForFunction(() => state && $('scenes').children.length);
      assert.deepEqual(await page.evaluate((folds) => Object.keys(folds).filter((k) => document.querySelector(folds[k])?.classList.contains('min')), FOLDS),
                       ['keys', 'transition', 'viewer2'], `folded ${width}x${height}: the folds after a reload`);
      // A double-click on a title line folds and restores; on its controls it does not.
      await fold(page, []);
      await page.locator('#slots-card > header > .lbl').dblclick();
      assert(await page.locator('#slots-card').evaluate((p) => p.classList.contains('min')), 'a double-click on the Slots title folds it');
      await page.locator('#slots-card > header > .lbl').dblclick();
      assert(!await page.locator('#slots-card').evaluate((p) => p.classList.contains('min')), 'a double-click on the folded Slots title restores it');
      await page.locator('#scenes-card .pager #pg-next').dblclick();
      assert(!await page.locator('#scenes-card').evaluate((p) => p.classList.contains('min')), 'a double-click on the page arrow folds the scenes');
      await settle(page);
      const restored = await measureFolds(page);
      assert(near(restored.track, base.track) && near(restored.panels.transition.box, base.panels.transition.box), `folded ${width}x${height}: the T-bar after the folds`);
      assert.deepEqual(errors, []);
      await context.close();
    }
    console.log('PASS: deck room, keys, slots, scene card, wipes, keyed shows and folds at every size');
  });
