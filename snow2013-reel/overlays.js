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
    map: /seq\/(depths|synoptic)/.test(shot.seq || ''),
    credit: news ? news.credit : shot.credit,
    news: /seq\/(n10_|b_|c_)/.test(shot.seq || ''),
    stat: end ? null : at(tl.stats, t) || null,
    end,
  };
}

const css = `
@import url('https://fonts.googleapis.com/css2?family=Frank+Ruhl+Libre:wght@500;900&family=Heebo:wght@400;700;900&display=block');
*{margin:0;padding:0;box-sizing:border-box}
html,body{width:1080px;height:1920px;background:transparent;direction:rtl;font-family:Heebo,sans-serif;color:#fff;overflow:hidden}
.scrim{position:absolute;inset:0;background:linear-gradient(to bottom,rgba(5,12,25,.62) 0,rgba(5,12,25,.25) 28%,rgba(5,12,25,0) 42%,rgba(5,12,25,0) 52%,rgba(5,12,25,.45) 68%,rgba(5,12,25,.78) 100%)}
.dim{position:absolute;inset:0;background:rgba(5,12,25,.6)}
.title{position:absolute;top:300px;width:100%;text-align:center}
.title .kicker{font:700 40px Heebo;letter-spacing:10px;color:#cfe3ff;text-shadow:0 2px 18px rgba(0,0,0,.9)}
.title .main{font:900 150px/1.0 'Frank Ruhl Libre',serif;margin-top:18px;text-shadow:0 6px 40px rgba(0,0,0,.85)}
.title .year{display:inline-block;margin-top:26px;font:700 52px Heebo;letter-spacing:6px;padding:8px 34px;border-top:2px solid rgba(255,255,255,.75);border-bottom:2px solid rgba(255,255,255,.75);text-shadow:0 2px 18px rgba(0,0,0,.9)}
.cap{position:absolute;bottom:560px;width:100%;text-align:center;padding:0 70px}
.cap.top{bottom:auto;top:330px;height:270px;display:flex;align-items:flex-end;justify-content:center}
.cap.low{bottom:300px}
.prof{display:flex;flex-direction:row;align-items:center;gap:30px;margin-top:60px;background:rgba(255,255,255,.12);border:2px solid rgba(255,255,255,.35);border-radius:120px;padding:18px 44px 18px 18px;backdrop-filter:blur(8px)}
.prof .ph{width:170px;height:170px;border-radius:50%;background:linear-gradient(135deg,#f9ce34,#ee2a7b,#6228d7);padding:6px}
.prof .ph div{width:100%;height:100%;border-radius:50%;border:5px solid #0b1626;background:#22324a center/cover;display:flex;align-items:center;justify-content:center;font:900 64px Heebo}
.prof .nm{font:900 54px Heebo;text-align:right}
.prof .fl{font:700 40px Heebo;color:#ffe7a3;text-align:right;margin-top:4px}
.prof .bt{display:inline-block;margin-top:12px;background:#0095f6;border-radius:14px;padding:6px 30px;font:800 32px Heebo}
.cap.q span{font:800 64px/1.2 Heebo;color:#ffe7a3}
.endcard .cta{font:700 38px/1.35 Heebo;margin-top:44px;color:#ffe7a3;text-shadow:0 2px 18px rgba(0,0,0,.95)}
.cap span{font:900 74px/1.2 Heebo;text-shadow:0 0 6px rgba(0,0,0,.9),0 4px 26px rgba(0,0,0,.95);-webkit-text-stroke:1.5px rgba(0,0,0,.35)}
.credit{position:absolute;bottom:300px;right:60px;left:60px;text-align:right;font:400 25px Heebo;color:rgba(255,255,255,.88);text-shadow:0 1px 8px rgba(0,0,0,1)}
.credit b{font-weight:700}
.news{position:absolute;top:250px;right:60px;font:900 30px Heebo;background:#c8102e;padding:6px 18px;border-radius:4px}
.stat{position:absolute;top:330px;width:100%;text-align:center}
.stat .big{font:900 170px/1 'Frank Ruhl Libre',serif;text-shadow:0 6px 40px rgba(0,0,0,.85)}
.stat .small{font:700 50px Heebo;margin-top:10px;color:#e3efff;text-shadow:0 2px 18px rgba(0,0,0,.95)}
.endcard{position:absolute;inset:0;display:flex;flex-direction:column;align-items:center;justify-content:center;text-align:center;padding:0 90px}
.endcard .main{font:900 104px/1.1 'Frank Ruhl Libre',serif;text-shadow:0 6px 40px rgba(0,0,0,.9)}
.endcard .sub{font:700 44px Heebo;margin-top:26px;letter-spacing:4px;color:#e3efff;text-shadow:0 2px 18px rgba(0,0,0,.95)}
.endcard .src bdi{white-space:nowrap}
.endcard .src{position:absolute;bottom:250px;left:70px;right:70px;font:400 24px/1.55 Heebo;color:rgba(255,255,255,.85);text-shadow:0 1px 8px #000}
`;

const photo = tl.profile && tl.profile.photo && fs.existsSync(tl.profile.photo) ? 'data:image/jpeg;base64,' + fs.readFileSync(tl.profile.photo).toString('base64') : '';
const prof = () => `<div class="prof"><div class="ph"><div style="${photo ? `background-image:url(${photo})` : ''}">${photo ? '' : 'ט״ש'}</div></div><div><div class="nm">${tl.profile.name}</div><div class="fl"><bdi dir="ltr">${tl.profile.followers}</bdi> עוקבים</div><div class="bt">עקבו</div></div></div>`;
function html(s) {
  let h = s.end ? '<div class="dim"></div>' : '<div class="scrim"></div>';
  if (s.title) h += `<div class="title"><div class="kicker">בחזרה לסופת השלג</div><div class="main">ירושלים</div><div class="year">דצמבר 2013</div></div>`;
  if (s.stat) h += `<div class="stat"><div class="big"><bdi dir="auto">${s.stat.big}</bdi></div><div class="small">${s.stat.small}</div></div>`;
  if (s.caption) h += `<div class="cap${s.tv ? ' top' : s.map ? ' low' : ''}${s.quote ? ' q' : ''}"><span>${s.caption}</span></div>`;
  if (s.news) h += `<div class="news">ארכיון · חדשות 10</div>`;
  if (s.end) h += `<div class="endcard"><div class="main">13 שנה<br>לסופת השלג</div><div class="sub">ירושלים · דצמבר 2013</div><div class="cta">עקבו לעוד מזג אוויר נוסטלגי,<br>תחזיות ועדכונים</div>
    ${prof()}</div>`;
  else if (s.credit) h += `<div class="credit">${s.credit.split(' · ').map((x, i) => i === 0 ? x.replace(/^(צילום:)\s*(.*)$/, '<b>$1</b> <bdi>$2</bdi>') : `<bdi>${x}</bdi>`).join(' &nbsp;|&nbsp; ')}</div>`;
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
