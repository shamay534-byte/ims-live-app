// Animated weather-map graphics (rendered to JPEG frame sequences).
// Scene "synoptic": high over Europe, polar air from N. Russia via Turkey, cold low over the E. Med, moisture, snow.
// Scene "depths": zoom on Israel, snow totals pop in.
// Usage: node map.js <scene> <seconds> <outdir>
const { chromium } = require('playwright');
const fs = require('fs');
const path = require('path');
const DEPS = process.env.MAPDEPS || '/tmp/claude-0/s/281426583443/scratchpad/mapdeps/node_modules';
const [scene, secs, out] = [process.argv[2], +process.argv[3], process.argv[4]];
const FPS = 30;
const topo = fs.readFileSync(path.join(DEPS, 'world-atlas/countries-10m.json'), 'utf8');
const lib = ['d3-array/dist/d3-array.min.js', 'd3-geo/dist/d3-geo.min.js', 'topojson-client/dist/topojson-client.min.js']
  .map(f => fs.readFileSync(path.join(DEPS, f), 'utf8')).join('\n');

const page = `<!doctype html><html lang="he"><head><meta charset="utf-8">
<style>@import url('https://fonts.googleapis.com/css2?family=Heebo:wght@500;800;900&display=block');
html,body{direction:ltr;margin:0;width:1080px;height:1920px;background:#06101f;overflow:hidden;font-family:Heebo}
svg{position:absolute;inset:0}
.lbl{font-family:Heebo;font-weight:900;fill:#fff;paint-order:stroke;stroke:#06101f;stroke-width:10px;stroke-linejoin:round}
.sub{font-weight:600;fill:#cfe3ff}
.nm{stroke:none;fill:#fff}
</style></head><body><svg id="s" width="1080" height="1920"></svg>
<script>${lib}
window.TOPO=${topo};window.SCENE=${JSON.stringify(scene)};window.BEATS=${process.env.BEATS||'{}'};
${fs.readFileSync(path.join(__dirname,'map_scene.js'),'utf8').replace(/<\/script/g,'<\\/script')}
</script></body></html>`;

(async () => {
  fs.mkdirSync(out, { recursive: true });
  const b = await chromium.launch();
  const p = await b.newPage({ viewport: { width: 1080, height: 1920 } });
  p.on('pageerror', e => console.error('PAGE ERROR', e.message));
  await p.setContent(page, { waitUntil: 'networkidle' });
  await p.evaluate(() => document.fonts.ready);
  await p.evaluate(() => window.draw(30)); await p.waitForTimeout(800); await p.evaluate(() => document.fonts.ready);
  const n = Math.round(secs * FPS);
  const only = process.env.ONLY ? process.env.ONLY.split(',').map(Number) : null;
  for (let i = 0; i < n; i++) {
    if (only && !only.includes(i)) continue;
    await p.evaluate(t => window.draw(t), i / FPS);
    await p.screenshot({ path: path.join(out, `f${String(i).padStart(4, '0')}.jpg`), type: 'jpeg', quality: 92 });
  }
  await b.close();
  console.log(scene, n, 'frames');
})();
