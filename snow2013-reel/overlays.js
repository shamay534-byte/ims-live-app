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
.scrim{position:absolute;inset:0;background:linear-gradient(to bottom,rgba(5,12,25,.62) 0,rgba(5,12,25,.25) 28%,rgba(5,12,25,0) 42%,rgba(5,12,25,0) 52%,rgba(5,12,25,.45) 68%,rgba(5,12,25,.78) 100%)}
.dim{position:absolute;inset:0;background:rgba(5,12,25,.6)}
.title{position:absolute;top:200px;width:100%;text-align:center}
.title .kicker{font:800 42px/1.1 Rubik;color:#fff;-webkit-text-stroke:9px #0a1730;paint-order:stroke fill;text-shadow:0 4px 14px rgba(0,0,0,.45)}
.title .main{font:900 136px/1.02 Rubik;color:#e9f6ff;-webkit-text-stroke:14px #0a1730;paint-order:stroke fill;text-shadow:0 8px 24px rgba(0,0,0,.5);margin-top:4px}
.title .year{display:inline-block;margin-top:10px;font:800 40px/1 Rubik;color:#0a1730;background:#bfe6ff;border:4px solid #0a1730;border-radius:16px;padding:8px 24px 10px}
.cap{position:absolute;top:1445px;width:100%;text-align:center;padding:0 115px;text-wrap:balance}
.cap.q span{font:800 62px/1.2 Heebo;color:#ffe7a3}
.card{position:absolute;left:95px;top:650px;width:196px;padding:16px 12px 14px;background:#fff;border-radius:30px;text-align:center;color:#111;box-shadow:0 6px 26px rgba(0,0,0,.35)}
.card .ph{width:132px;height:132px;margin:0 auto;border-radius:50%;padding:5px;background:conic-gradient(from 200deg,#f9ce34,#ee2a7b,#6228d7,#ee2a7b,#f9ce34)}
.card .ph div{width:100%;height:100%;border-radius:50%;border:4px solid #fff;background:#cfd8e3 center/cover}
.card .n{font:900 46px/1 Heebo;margin-top:14px;direction:ltr}
.card .f{font:400 30px Heebo;color:#666;margin-top:6px}
.card .b{font:900 32px Heebo;background:#efefef;border-radius:16px;padding:8px 0;margin-top:12px}
.card.big{position:relative;left:auto;top:auto;width:300px;padding:24px 18px 20px;border-radius:44px;margin:56px auto 0}
.card.big .ph{width:200px;height:200px;padding:7px}.card.big .n{font-size:70px}.card.big .f{font-size:44px}.card.big .b{font-size:46px;border-radius:22px;padding:10px 0}
.endcard .cta{font:700 38px/1.35 Heebo;margin-top:44px;color:#ffe7a3;text-shadow:0 2px 18px rgba(0,0,0,.95)}
.cap span{font:900 68px/1.18 Heebo;text-shadow:0 0 6px rgba(0,0,0,.9),0 4px 26px rgba(0,0,0,.95);-webkit-text-stroke:1.5px rgba(0,0,0,.35)}
.credit{position:absolute;top:565px;right:115px;left:115px;text-align:right;font:400 25px Heebo;color:rgba(255,255,255,.88);text-shadow:0 1px 8px rgba(0,0,0,1)}
.credit b{font-weight:700}
.news{position:absolute;top:566px;right:110px;font:900 28px Heebo;background:#c8102e;padding:5px 16px;border-radius:6px 6px 0 0}
.stat{position:absolute;top:660px;width:100%;text-align:center}
.stat .big{font:900 150px/1 Rubik;-webkit-text-stroke:12px #0a1730;paint-order:stroke fill;text-shadow:0 6px 40px rgba(0,0,0,.85)}
.stat .small{font:700 50px Heebo;margin-top:10px;color:#e3efff;text-shadow:0 2px 18px rgba(0,0,0,.95)}
.endcard{position:absolute;inset:0;display:flex;flex-direction:column;align-items:center;justify-content:center;text-align:center;padding:0 90px}
.endcard .main{font:900 100px/1.08 Rubik;color:#e9f6ff;-webkit-text-stroke:12px #0a1730;paint-order:stroke fill;text-shadow:0 6px 30px rgba(0,0,0,.6)}
.endcard .sub{font:700 44px Heebo;margin-top:26px;letter-spacing:4px;color:#e3efff;text-shadow:0 2px 18px rgba(0,0,0,.95)}
.endcard .src bdi{white-space:nowrap}
.endcard .src{position:absolute;bottom:250px;left:70px;right:70px;font:400 24px/1.55 Heebo;color:rgba(255,255,255,.85);text-shadow:0 1px 8px #000}
`;

const photo = tl.profile && tl.profile.photo && fs.existsSync(tl.profile.photo) ? 'data:image/jpeg;base64,' + fs.readFileSync(tl.profile.photo).toString('base64') : '';
const prof = (big) => `<div class="card${big ? ' big' : ''}"><div class="ph"><div style="${photo ? `background-image:url(${photo})` : ''}"></div></div><div class="n">${tl.profile.followers}</div><div class="f">עוקבים</div><div class="b">במעקב</div></div>`;
function html(s) {
  let h = s.end ? '<div class="dim"></div>' : '<div class="scrim"></div>';
  if (s.title) h += `<div class="title"><div class="kicker">בחזרה לסופת השלג</div><div class="main">ירושלים</div><div class="year">דצמבר 2013</div></div>`;
  if (s.stat) h += `<div class="stat"><div class="big"><bdi dir="auto">${s.stat.big}</bdi></div><div class="small">${s.stat.small}</div></div>`;
  if (s.caption) h += `<div class="cap${s.quote ? ' q' : ''}"><span>${s.caption}</span></div>`;
  if (s.sticker) h += prof(false);
  if (s.end) h += `<div class="endcard"><div class="main">13 שנה<br>לסופת השלג</div><div class="sub">ירושלים · דצמבר 2013</div><div class="cta">עקבו לעוד מזג אוויר נוסטלגי,<br>תחזיות ועדכונים</div>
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
