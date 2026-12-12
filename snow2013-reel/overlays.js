// Renders every distinct text-overlay state (title, caption, credit, stat, end card)
// as a transparent 1080x1920 PNG, plus overlays/list.txt for ffmpeg's concat demuxer.
const { chromium } = require('playwright');
const fs = require('fs');

const tl = JSON.parse(fs.readFileSync('timeline.json', 'utf8'));
const caps = JSON.parse(fs.readFileSync('captions.json', 'utf8'));
const D = tl.duration;
const hasNews = s => fs.existsSync(s.file);

// collect every boundary, then the state in each interval
const cuts = new Set([0, D]);
const add = (a, b) => { cuts.add(+a.toFixed(3)); cuts.add(+b.toFixed(3)); };
caps.forEach(c => add(c.start, c.end));
tl.shots.forEach(s => add(s.start + 0.25, s.end + 0.25));
tl.news10_slots.forEach(s => add(s.start, s.end));
tl.stats.forEach(s => add(s.start, s.end));
add(tl.title.start, tl.title.end); add(tl.endcard.start, tl.endcard.end);
const T = [...cuts].filter(t => t >= 0 && t <= D).sort((a, b) => a - b);

const at = (arr, t) => arr.find(x => t >= x.start && t < x.end);
function stateAt(t) {
  const end = t >= tl.endcard.start;
  const news = tl.news10_slots.find(s => hasNews(s) && t >= s.start && t < s.end);
  const shot = tl.shots.find(s => t >= s.start + 0.25 && t < s.end + 0.25) || tl.shots[0];
  return {
    title: t >= tl.title.start && t < tl.title.end,
    caption: end ? '' : (at(caps, t) || {}).text || '',
    quote: !end && !!(at(caps, t) || {}).quote,
    tv: /seq\/(n10_|b_|c_)/.test(shot.seq || ''),
    sticker: !!tl.sticker && t >= tl.sticker.start && t < tl.sticker.end,
    credit: news ? news.credit : shot.credit,
    stat: end ? null : at(tl.stats, t) || null,
    end,
  };
}

const css = `
@import url('https://fonts.googleapis.com/css2?family=Frank+Ruhl+Libre:wght@500;900&family=Heebo:wght@400;700;900&family=Rubik:wght@700;800;900&display=block');
*{margin:0;padding:0;box-sizing:border-box}
html,body{width:1080px;height:1920px;background:transparent;direction:rtl;font-family:Heebo,sans-serif;color:#fff;overflow:hidden}
.scrim{position:absolute;inset:0;background:linear-gradient(to bottom,rgba(5,12,25,.62) 0,rgba(5,12,25,.3) 520px,rgba(5,12,25,0) 605px,rgba(5,12,25,0) 1425px,rgba(5,12,25,.5) 1480px,rgba(5,12,25,.78) 1920px)}
.dim{position:absolute;inset:0;background:rgba(5,12,25,.6)}
.cap{position:absolute;top:1445px;width:100%;text-align:center;padding:0 115px;text-wrap:balance}
.cap.q span{font:800 62px/1.2 Heebo;color:#fff}
.card{position:absolute;left:95px;top:650px;width:196px;padding:16px 12px 14px;background:#fff;border-radius:30px;text-align:center;color:#111;box-shadow:0 6px 26px rgba(0,0,0,.35)}
.card .ph{width:132px;height:132px;margin:0 auto;border-radius:50%;padding:5px;background:conic-gradient(from 200deg,#f9ce34,#ee2a7b,#6228d7,#ee2a7b,#f9ce34)}
.card .ph div{width:100%;height:100%;border-radius:50%;border:4px solid #fff;background:#cfd8e3 center/cover}
.card .n{font:900 46px/1 Heebo;margin-top:14px;direction:ltr}
.card .f{font:400 30px Heebo;color:#666;margin-top:6px}
.card .b{font:900 32px Heebo;background:#efefef;border-radius:16px;padding:8px 0;margin-top:12px}
.card.big{position:relative;left:auto;top:auto;width:300px;padding:24px 18px 20px;border-radius:44px;margin:56px auto 0}
.card.big .ph{width:200px;height:200px;padding:7px}.card.big .n{font-size:70px}.card.big .f{font-size:44px}.card.big .b{font-size:46px;border-radius:22px;padding:10px 0}
.title{position:absolute;top:262px;width:100%;display:flex;justify-content:center}
.nb{display:flex;flex-direction:column;align-items:center;transform:scale(.8);transform-origin:top center;filter:drop-shadow(0 8px 20px rgba(0,0,0,.6))}
.nb>div{transform:skewX(-9deg);position:relative}
.nb>div>span{display:inline-block;transform:skewX(9deg)}
.nb .b1,.nb .b2{background:linear-gradient(180deg,#f2464a 0,#d71e24 45%,#a90f15 100%);color:#fff;border-top:3px solid rgba(255,255,255,.55);box-shadow:inset 0 -6px 0 rgba(0,0,0,.18)}
.nb .b1{font:900 128px/1 Rubik;padding:6px 54px 10px}
.nb .b2{font:900 82px/1 Rubik;padding:8px 40px 12px;margin-top:8px}
.nb .b3{background:linear-gradient(180deg,#ffffff 0,#e4e8ef 100%);color:#b3121a;font:800 38px/1 Heebo;letter-spacing:3px;padding:10px 34px 12px;margin-top:8px}
.nb .b1 span,.nb .b2 span{text-shadow:0 3px 8px rgba(80,0,0,.5)}
.endcard .nb{transform:scale(.95)}
.endcard .cta{font:700 38px/1.35 Heebo;margin-top:44px;color:#ffe7a3;text-shadow:0 2px 18px rgba(0,0,0,.95)}
.cap span{font:900 68px/1.18 Heebo;text-shadow:0 0 6px rgba(0,0,0,.9),0 4px 26px rgba(0,0,0,.95);-webkit-text-stroke:1.5px rgba(0,0,0,.35)}
.credit{position:absolute;top:565px;right:115px;left:115px;text-align:right;font:400 25px Heebo;color:rgba(255,255,255,.88);text-shadow:0 1px 8px rgba(0,0,0,1)}
.credit b{font-weight:700}
.news{position:absolute;top:566px;right:110px;font:900 28px Heebo;background:#c8102e;padding:5px 16px;border-radius:6px 6px 0 0}
.stat{position:absolute;top:660px;width:100%;text-align:center}
.stat .big{font:900 150px/1 Rubik;-webkit-text-stroke:12px #0a1730;paint-order:stroke fill;text-shadow:0 6px 40px rgba(0,0,0,.85)}
.stat .small{font:700 50px Heebo;margin-top:10px;color:#e3efff;text-shadow:0 2px 18px rgba(0,0,0,.95)}
.endcard{position:absolute;inset:0;display:flex;flex-direction:column;align-items:center;justify-content:center;text-align:center;padding:0 90px}
.endcard .src bdi{white-space:nowrap}
.endcard .src{position:absolute;bottom:250px;left:70px;right:70px;font:400 24px/1.55 Heebo;color:rgba(255,255,255,.85);text-shadow:0 1px 8px #000}
`;

const photo = tl.profile && tl.profile.photo && fs.existsSync(tl.profile.photo) ? 'data:image/jpeg;base64,' + fs.readFileSync(tl.profile.photo).toString('base64') : '';
const prof = (big) => `<div class="card${big ? ' big' : ''}"><div class="ph"><div style="${photo ? `background-image:url(${photo})` : ''}"></div></div><div class="n">${tl.profile.followers}</div><div class="f">עוקבים</div><div class="b">במעקב</div></div>`;
function html(s) {
  let h = s.end ? '<div class="dim"></div>' : '<div class="scrim"></div>';
  if (s.title) h += `<div class="title"><div class="nb"><div class="b1"><span>13 שנה</span></div><div class="b2"><span>לסופת השלג</span></div><div class="b3"><span>ירושלים · דצמבר 2013</span></div></div></div>`;
  if (s.stat) h += `<div class="stat"><div class="big"><bdi dir="auto">${s.stat.big}</bdi></div><div class="small">${s.stat.small}</div></div>`;
  if (s.caption) h += `<div class="cap${s.quote ? ' q' : ''}"><span>${s.caption}</span></div>`;
  if (s.sticker) h += prof(false);
  if (s.end) h += `<div class="endcard"><div class="nb"><div class="b1"><span>13 שנה</span></div><div class="b2"><span>לסופת השלג</span></div><div class="b3"><span>ירושלים · דצמבר 2013</span></div></div><div class="cta">עקבו לעוד מזג אוויר נוסטלגי,<br>תחזיות ועדכונים</div>
    ${prof(true)}</div>`;
  else if (s.credit) h += `<div class="credit${s.title ? ' t' : ''}">${s.credit.split(' · ').map((x, i) => i === 0 ? x.replace(/^(צילום:)\s*(.*)$/, '<b>$1</b> <bdi>$2</bdi>') : `<bdi>${x}</bdi>`).join(' &nbsp;|&nbsp; ')}</div>`;
  return `<!doctype html><html lang="he"><head><meta charset="utf-8"><style>${css}</style></head><body>${h}</body></html>`;
}

(async () => {
  fs.mkdirSync('overlays', { recursive: true });
  const b = await chromium.launch();
  const p = await b.newPage({ viewport: { width: 1080, height: 1920 } });
  const cache = new Map(); let list = '', last = '';
  for (let i = 0; i < T.length - 1; i++) {
    const s = stateAt((T[i] + T[i + 1]) / 2), key = JSON.stringify(s);
    if (!cache.has(key)) {
      const f = `overlays/o${String(cache.size).padStart(3, '0')}.png`;
      await p.setContent(html(s), { waitUntil: 'networkidle' });
      await p.evaluate(() => document.fonts.ready);
      await p.screenshot({ path: f, omitBackground: true });
      cache.set(key, f);
    }
    last = cache.get(key).slice(9);
    list += `file '${last}'\nduration ${(T[i + 1] - T[i]).toFixed(3)}\n`;
  }
  list += `file '${last}'\n`;
  fs.writeFileSync('overlays/list.txt', list);
  await b.close();
  console.log('states', cache.size, 'intervals', T.length - 1);
})();
