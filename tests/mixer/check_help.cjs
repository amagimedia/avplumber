// Playwright, mocked mixer: the help's callouts cover every part shown, inside the window, and hold back the mixer.
const assert = require('node:assert/strict');
const {withBrowser, openPage, packShow} = require('./page_fixture.cjs');

const CASES = [[[1440, 790], 2.5, false], [[1440, 790], 2.5, true], [[1920, 1080], 1, false], [[1280, 720], 1, true]];
const STRIP = ['#top', '.brand', '#counts', '#counts .txt', '#stats', '.tools', '#viewer-count', '#hint', '.links'];
const FIXED = ['#buses', '#row2', '#tp', '#cut', '#auto', '.track', '#scenes-card', '#scenes', '#wall .viewer:nth-of-type(1) .screen',
               '#wall .viewer:nth-of-type(2) .screen'];
const PARTS = ['Health', 'Monitors · tools', 'Canvas', 'PGM · Program', 'PVW · Preview', 'Next transition', 'DSK · Downstream keys',
               'Multiviewer slots', 'Cut · Auto', 'T-bar', 'Rate · curve', 'Transition', 'Auto again', 'Scene filters · pages',
               'Scene tiles', 'USK · Scene keys', 'Monitor 1 · menus', 'Monitor 1', 'Monitor 2 · menus', 'Monitor 2'];

const layout = (page) => page.evaluate((fixed) => {
  const se = document.scrollingElement;
  return {scroll: [se.scrollWidth - se.clientWidth, se.scrollHeight - se.clientHeight],
          boxes: fixed.map((s) => { const r = document.querySelector(s).getBoundingClientRect(); return [r.x, r.y, r.width, r.height]; })};
}, FIXED);
const callouts = (page) => page.evaluate(() => {
  const vw = document.documentElement.clientWidth, vh = document.documentElement.clientHeight;
  const boxes = [...document.querySelectorAll('#helpmap .call, #helpmap .foot')].map((c) => {
    const r = c.getBoundingClientRect();
    return {name: c.querySelector('b')?.textContent || 'note', x: r.left, y: r.top, r: r.right, b: r.bottom};
  });
  const overlaps = [];
  boxes.forEach((a, i) => boxes.slice(i + 1).forEach((b) => {
    const area = Math.max(0, Math.min(a.r, b.r) - Math.max(a.x, b.x)) * Math.max(0, Math.min(a.b, b.b) - Math.max(a.y, b.y));
    if (area > 100) overlaps.push(`${a.name} / ${b.name}: ${Math.round(area)} px²`);
  }));
  return {names: boxes.map((b) => b.name), outside: boxes.filter((b) => b.x < 0 || b.y < 0 || b.r > vw || b.b > vh).map((b) => b.name), overlaps};
});
const strip = (page) => page.evaluate((parts) => parts.map((s) => {
  const r = document.querySelector(s).getBoundingClientRect();
  return [s, r.x, r.width];
}), STRIP);
const isOpen = (page) => page.evaluate(() => !$('helpmap').hidden);

withBrowser(
  async (browser) => {
    for (const [[width, height], scale, upright] of CASES) {
      const where = `${width}x${height} ${upright ? 'upright' : 'flat'}`;
      const show = packShow();
      const {page, context, errors, commands} = await openPage(browser, {...show, viewport: {width, height}, scale,
                                                                          storage: {...show.storage, tbarUpright: upright}});
      await page.waitForFunction(() => state && $('scenes').children.length);
      await page.waitForTimeout(300);
      const closed = await layout(page);
      assert.deepEqual(closed.scroll, [0, 0], `${where}: the page scrolls`);
      assert.equal(await page.locator('#hint').evaluate((h) => h.firstChild.textContent), '?', `${where}: no ? in the strip`);
      // The strip as it was with ⌨: the help took no room from the counts, the meters or the tools.
      const now = await strip(page);
      await page.evaluate(() => { $('hint').firstChild.textContent = '⌨'; });
      assert.deepEqual(now, await strip(page), `${where}: the ? changes the strip`);
      await page.evaluate(() => { $('hint').firstChild.textContent = '?'; });
      await page.hover('#hint');
      assert.ok(await page.isVisible('#hint-tip'), `${where}: the ?'s hover lists no shortcuts`);
      await page.click('#hint-tip h4');
      assert.ok(!(await isOpen(page)), `${where}: a click in the shortcuts opens the help`);
      await page.mouse.move(width / 2, height / 2);

      const sent = commands.length;
      await page.keyboard.press('?');
      assert.ok(await isOpen(page), `${where}: ? does not open the help`);
      assert.deepEqual(await layout(page), closed, `${where}: the open help moves the page`);
      const open = await callouts(page);
      for (const part of PARTS) assert.ok(open.names.includes(part), `${where}: no callout for ${part}`);
      assert.ok(!open.names.includes('Scene card'), `${where}: a callout for the closed Scene card`);
      assert.deepEqual(open.outside, [], `${where}: callouts outside the window`);
      assert.deepEqual(open.overlaps, [], `${where}: callouts over each other`);
      for (const key of ['c', ' ', '1', 'k']) await page.keyboard.press(key);
      await page.mouse.click(width / 2, height / 2);
      await page.waitForTimeout(200);
      assert.equal(commands.length, sent, `${where}: the mixer took a key or a click under the help`);
      assert.ok(!(await isOpen(page)), `${where}: a click does not close the help`);
      await page.keyboard.press('F1');
      assert.ok(await isOpen(page), `${where}: F1 does not open the help`);
      await page.keyboard.press('Escape');
      assert.ok(!(await isOpen(page)), `${where}: Escape does not close the help`);
      await page.click('#hint');
      assert.ok(await isOpen(page), `${where}: a click on ? does not open the help`);
      await page.setViewportSize({width: width - 160, height: height - 40});
      await page.waitForTimeout(300);
      const resized = await callouts(page);
      assert.deepEqual(resized.outside, [], `${where}: callouts outside the resized window`);
      assert.deepEqual(resized.overlaps, [], `${where}: callouts over each other in the resized window`);
      await page.keyboard.press('?');
      assert.ok(!(await isOpen(page)), `${where}: ? does not close the help`);
      await page.setViewportSize({width, height});
      await page.waitForTimeout(300);
      assert.deepEqual(await layout(page), closed, `${where}: the page moved after the help`);

      // The keys popover (U) and the Scene card (I), open under the help, have their callouts.
      for (const [key, name] of [['u', 'USK · Keys of the scene'], ['i', 'Scene card']]) {
        await page.keyboard.press(key);
        await page.waitForTimeout(200);
        await page.keyboard.press('?');
        const shown = await callouts(page);
        assert.ok(shown.names.includes(name), `${where}: no callout for the open ${name}`);
        assert.deepEqual(shown.outside, [], `${where}: callouts outside the window with ${name}`);
        assert.deepEqual(shown.overlaps, [], `${where}: callouts over each other with ${name}`);
        await page.keyboard.press('Escape');
        await page.keyboard.press('Escape');
      }
      await context.close();
      assert.deepEqual(errors, [], `${where}: page errors`);
    }
    console.log('PASS: the help opens, closes, holds back the mixer and places its callouts at every size');
  });
