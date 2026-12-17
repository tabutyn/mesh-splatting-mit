// Run against the unmodified example and the CLI demo, with no survey inputs.
import assert from 'node:assert/strict';
import {createRequire} from 'node:module';
import {resolve} from 'node:path';

const {MESHSPLAT_THREE, MESHSPLAT_CHROME} = process.env;
const require = createRequire(resolve(MESHSPLAT_THREE, 'three.module.js'));
const {chromium} = require('playwright-core');
const origin = process.argv[2];
assert.equal(new URL(origin).hostname, '127.0.0.1');
assert.ok(MESHSPLAT_CHROME);
const browser = await chromium.launch({
  executablePath: MESHSPLAT_CHROME,
  chromiumSandbox: true,
  args: ['--use-gl=angle','--use-angle=swiftshader','--enable-unsafe-swiftshader'],
});

try {
  const page = await browser.newPage({viewport:{width:1120,height:720}, hasTouch:true});
  const errors = [], ranges = [];
  page.on('pageerror', e => errors.push(e.message));
  page.on('console', msg => { if (msg.type()==='error') errors.push(msg.text()); });
  page.on('response', res => {
    if (!res.url().startsWith(origin)) errors.push(res.url());
    if (!res.ok()) errors.push(res.status() + ' ' + res.url());
    if (res.url().startsWith(origin+'data/')) {
      if (res.status()!==206) errors.push('Expected byte range');
      ranges.push(res.url().slice(origin.length+5));
    }
  });

  const byId = id => page.locator('#'+id);
  async function ready() {
    // Cross a paint first so a freshly dispatched input can start the clock.
    await page.evaluate(() => new Promise(done => requestAnimationFrame(() => requestAnimationFrame(done))));
    await page.waitForFunction(() => {
      const status = document.getElementById('status');
      if (status.hasAttribute('data-error')) throw Error(status.textContent);
      return status.textContent==='Ready';
    }, null, {timeout:60000});
    const text = (await byId('stats').textContent()).replaceAll(',', '');
    const [,total,base,mid,fine] = text.match(/(\d+) triangles\s+Base (\d+)\s+·\s+L1 (\d+)\s+·\s+L2 (\d+)/).map(Number);
    assert.equal(total,base+mid+fine);
    assert.ok(total>0);
    return {total,base,mid,fine};
  }
  async function position(value) {
    await byId('position').fill(String(value));
    assert.equal(await byId('phase').textContent(),value.toFixed(2));
    return ready();
  }

  await page.goto(origin);
  const initial = await ready();
  assert.ok(initial.fine>0);
  const loaded = ranges.length;
  assert.ok(ranges.some(x => x.startsWith('geometry-')) && ranges.some(x => x.startsWith('photo-')));
  if (process.argv[3]==='edits') {
    assert.ok(ranges.some(x=>x.startsWith('topology/')));
    if (process.argv[4]==='paged') {
      assert.ok(ranges.includes('topology/edit-pages.bin'));
      assert.ok(ranges.some(x=>x.startsWith('topology/edits-')));
    }
    assert.ok(await byId('edits').isVisible());
    assert.ok(!await byId('editKey').isVisible());
    await byId('area').check();
    await byId('editColors').check();
    assert.ok(await byId('editKey').isVisible());
    assert.match(await byId('editKey').textContent(), /Cyan.*geometry only.*Green.*sampled color.*Pink.*opening.*Untinted.*unedited/);
    assert.ok(!await byId('area').isChecked() && !await byId('legend').isVisible());
    await byId('levels').check();
    assert.ok(!await byId('editColors').isChecked() && !await byId('editKey').isVisible());
    await byId('editColors').check();
    assert.ok(!await byId('levels').isChecked());
    await byId('wire').check();
    assert.ok(await byId('editKey').isVisible());
    for (const value of ['0','55','100']) {
      await byId('editPhase').fill(value);
      assert.equal(await byId('editPercent').textContent(),value+'%');
      assert.deepEqual(await ready(),initial);
    }
    assert.ok((await position(1)).fine===0);
    assert.deepEqual(await position(2),initial);
    assert.equal(ranges.length,loaded);
    assert.deepEqual(errors,[]);
  } else {
  await byId('wire').check();
  await byId('moved').check();
  await byId('area').check();
  assert.ok(await byId('legend').isVisible());
  await byId('levels').check();
  assert.ok(!await byId('area').isChecked() && !await byId('legend').isVisible());
  assert.deepEqual(await position(1.5),initial);
  const mid = await position(1);
  assert.ok(mid.fine===0 && mid.mid>0 && mid.total<initial.total);
  const base = await position(0);
  assert.ok(base.base===base.total && base.total<mid.total);
  if (process.argv[3]==='hierarchy') {
    assert.ok(await byId('overviewHint').isVisible());
    const capture = () => page.screenshot({clip:{x:396,y:130,width:390,height:460}});
    const before=await capture();
    assert.deepEqual(await position(-.5),base);
    const partial=await capture();
    assert.ok(!before.equals(partial),'The intermediate surface did not move');
    assert.deepEqual(await position(-1),base);
    const parent=await capture();
    assert.ok(!parent.equals(partial),'Intermediate and overview surfaces are identical');
    assert.deepEqual(await position(0),base);
    assert.ok(before.equals(await capture()),'The reverse morph missed its original endpoint');
  }
  assert.deepEqual(await position(2),initial);
  assert.equal(ranges.length,loaded,'A diagnostic control fetched another range');

  const mode = byId('mode');
  assert.equal(await mode.inputValue(),'relit');
  const original = await byId('azimuth').inputValue();
  for (const style of ['original','neutral','relit']) {
    await mode.selectOption(style);
    assert.equal(await byId('angles').isVisible(),style==='relit');
  }
  await byId('azimuth').fill('60');
  assert.equal(await byId('az').textContent(),'60°');
  await byId('reset').click();
  assert.equal(await byId('azimuth').inputValue(),original);
  assert.equal(await byId('notice').textContent(),'');

  // Moving away can free geometry. Returning should still rebuild the view.
  await page.mouse.move(820,325);
  await page.mouse.wheel(0,3900);
  await page.waitForFunction(() => document.getElementById('stats').textContent.endsWith('L2 0'));
  assert.equal((await ready()).fine,0);
  await byId('view').press('Home');
  assert.deepEqual(await ready(),initial);

  // An unusable optional field must not take down the original texture.
  await page.route(origin+'config.json', async route => {
    const response = await route.fetch();
    const config = await response.json();
    config.lighting.profile.elevation = 0;
    await route.fulfill({response,json:config});
  });
  await page.setViewportSize({width:390,height:844});
  await page.reload();
  await ready();
  assert.ok(await mode.isDisabled());
  assert.match(await byId('notice').textContent(),/Invalid lighting elevation/);
  await byId('wire').tap();
  assert.ok(await byId('wire').isChecked());
  assert.equal(await page.evaluate(() => document.documentElement.scrollWidth<=innerWidth),true);
  assert.deepEqual(errors,[]);
  console.log('Verified inspector triangles', [base.total,mid.total,initial.total], 'ranges',loaded);
  }
} finally {
  await browser.close();
}
