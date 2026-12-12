# Assembles the v5 edit: Tal's own recorded narration (rec/user_narration.m4a) interleaved with
# original-sound Channel 10 bites. Writes voice.wav, timeline.json, captions.json, cuts the bite /
# b-roll frame sequences and (with --maps) re-renders the two map scenes on the new word timings.
import json, os, re, subprocess, sys, wave
import numpy as np

SCR = '/tmp/claude-0/s/281426583443/scratchpad/news'
PART, FULL, REC = f'{SCR}/part.mp4', f'{SCR}/full.mp4', 'rec/user_narration.m4a'
SR = 48000
CH10 = 'חדשות 10 (ערוץ 10) · משדר מיוחד, 13.12.2013'
MAPC = 'גרפיקה: הפקת הסרטון · מפה: Natural Earth · נתונים: ECMWF, ויקיפדיה'

# ---- the edit: narration takes (times in Tal's recording) and archive bites (times in the broadcast)
SEGS = [
    dict(k='bite', src=PART, a=1287.90, b=1296.85, name='b_anchor', credit='חדשות 10 · מבזק, 13.12.2013', words='part'),
    dict(k='nar', a=4.40, b=32.65, gap=0.5),
    dict(k='bite', src=FULL, a=3040.85, b=3052.10, name='b_tal', credit='חדשות 10 · טל שמאי, שידור חי מאריאל · 13.12.2013', words='tal'),
    dict(k='nar', a=34.20, b=39.88),
    dict(k='nar', a=41.85, b=44.10, gap=0.06),
    dict(k='bite', src=PART, a=734.70, b=739.55, name='b_driver', credit=CH10, words='part'),
    dict(k='nar', a=54.15, b=61.55),
    dict(k='bite', src=PART, a=1051.45, b=1055.98, name='b_omri', credit='חדשות 10 · עמרי מניב, ירושלים · 13.12.2013', words='part'),
    dict(k='nar', a=73.85, b=105.45),
    dict(k='nar', a=109.25, b=112.20, gap=0.35),
    dict(k='nar', a=114.60, b=117.85, gap=0.08),
    dict(k='nar', a=119.00, b=121.16, gap=0.6),
    dict(k='bite', src=PART, a=717.95, b=724.10, name='b_woman', credit=CH10, words='part'),
    dict(k='nar', a=151.35, b=155.00, gap=0.6),
]
TAIL = 3.0

t = 0.3
for s in SEGS:
    t += s.get('gap', 0.45) if s is not SEGS[0] else 0
    s['start'] = round(t, 3); t += s['b'] - s['a']; s['end'] = round(t, 3)
D = round(t + TAIL, 2)

def T(r):  # recording time -> timeline time
    for s in SEGS:
        if s['k'] == 'nar' and s['a'] - 0.05 <= r <= s['b'] + 0.05: return s['start'] + r - s['a']
    raise ValueError(r)

stt = json.load(open('rec/user_stt.json'))['words']
recw = [w for w in stt if w['type'] == 'word']
def W(prefix, after):
    for w in recw:
        if w['start'] >= after and w['text'].startswith(prefix): return T(w['start'])
    raise KeyError(prefix)

# ---- audio: each piece extracted, loudness-matched, faded, placed
def piece(src, a, b, target):
    raw = subprocess.run(['ffmpeg', '-nostdin', '-v', 'error', '-ss', str(a), '-t', str(b - a), '-i', src, '-vn', '-ac', '1', '-ar', str(SR),
                          '-af', 'highpass=f=70', '-f', 's16le', '-'], capture_output=True).stdout
    x = np.frombuffer(raw, np.int16).astype(np.float32) / 32768
    m = re.search(r'I:\s+(-?[\d.]+) LUFS', subprocess.run(['ffmpeg', '-nostdin', '-ss', str(a), '-t', str(b - a), '-i', src, '-vn', '-af', 'ebur128', '-f', 'null', '-'],
                                                          capture_output=True, text=True).stderr.split('Summary')[-1])
    x *= 10 ** ((target - float(m.group(1))) / 20)
    f = int(0.03 * SR); r = np.linspace(0, 1, f)
    x[:f] *= r; x[-f:] *= r[::-1]
    return x
voice = np.zeros(int(D * SR), np.float32)
for s in SEGS:
    x = piece(REC if s['k'] == 'nar' else s['src'], s['a'], s['b'], -17 if s['k'] == 'nar' else -18)
    i = int(s['start'] * SR); voice[i:i + len(x)] += x[:len(voice) - i]
voice = np.clip(voice, -1, 1)
with wave.open('voice.wav', 'wb') as w:
    w.setnchannels(1); w.setsampwidth(2); w.setframerate(SR); w.writeframes((voice * 32767).astype(np.int16).tobytes())

# ---- frame sequences for bites (with sound) and muted b-roll
LAYOUT = ("[0:v]fps=30,split[a][b];[a]scale=1080:1920:force_original_aspect_ratio=increase,crop=1080:1920,boxblur=28:2,"
          "eq=brightness=-0.18:saturation=0.8[bg];[b]scale=1080:810:flags=lanczos,unsharp=5:5:0.6[fg];[bg][fg]overlay=0:610")
def cut(name, src, ss, dur, force=False):
    d = f'seq/{name}'
    if os.path.isdir(d) and not force and len(os.listdir(d)) >= int(dur * 30) - 2: return
    subprocess.run(['rm', '-rf', d]); os.makedirs(d)
    subprocess.run(['ffmpeg', '-nostdin', '-v', 'error', '-y', '-ss', str(ss), '-t', str(dur), '-i', src, '-filter_complex', LAYOUT, '-q:v', '3', f'{d}/f%04d.jpg'], check=True)
PRE = 0.25
for s in SEGS:
    if s['k'] == 'bite': cut(s['name'], s['src'], s['a'] - PRE, s['b'] - s['a'] + PRE + 0.8, force='--recut' in sys.argv)
BROLL = dict(n10_highway=1796, n10_stuck=715, n10_police=1810, n10_plow=1090, n10_relief=1330, n10_snowball=31.5)
for n, ss in BROLL.items(): cut(n, PART, ss, 4.5, force='--recut' in sys.argv)

# ---- shots
old = {s['photo']: s for s in json.load(open('timeline.json'))['shots'] if 'photo' in s}
def P(start, name, motion=None):
    s = dict(old[f'photos/{name}.jpg']); s['start'] = round(start, 3)
    if motion: s['motion'] = motion
    return s
def Q(start, name, credit=CH10, offset=0): return dict(seq=f'seq/{name}', start=round(start, 3), credit=credit, offset=offset)
bite = {s['name']: s for s in SEGS if s['k'] == 'bite'}
B = lambda n: Q(bite[n]['start'] - PRE, n, bite[n]['credit'])
L = 0.12  # cut slightly before the word
shots = [
    B('b_anchor'),
    P(T(4.40) - 0.3, 'p04', 'in'),
    P(W('דצמבר', 10) - L, 'q02', 'in'),
    P(W('בתוך', 14) - L, 'p05', 'up'),
    Q(W('בירושלים', 17) - L, 'depths', MAPC),
    B('b_tal'),
    Q(W('כבישים', 34) - L, 'n10_highway'),
    Q(W('אלפי', 35) - L, 'n10_stuck'),
    P(W('ועשרות', 41.5) - L, 'p22', 'left'),
    B('b_driver'),
    Q(W('ואז', 54) - L, 'n10_police'),
    Q(W('שוטרים', 54) - L, 'n10_plow'),
    Q(W('ושכנים', 54) - L, 'n10_relief'),
    B('b_omri'),
    Q(W('אז', 73.8) - L, 'synoptic', MAPC),
    P(W('והתזמון', 92) - L, 'q04', 'up'),
    P(W('וכשהשמיים', 98) - L, 'p11', 'in'),
    P(W('חומות', 99) - L, 'p26', 'left'),
    P(W('הכותל', 99) - L, 'q01', 'in'),
    P(W('השכונות', 99) - L, 'p12', 'up'),
    P(W('הכל', 104) - L, 'p14', 'in'),
    P(W('ברחובות', 109) - L, 'q09', 'in'),
    Q(W('מלחמות', 109) - L, 'n10_snowball'),
    P(W('וילדים', 114) - L, 'p19', 'in'),
    P(W('13', 118.5) - L, 'q00', 'right'),
    B('b_woman'),
    P(W('תעקבו', 151) - 0.4, 'p04', 'out'),
]
for a, b in zip(shots, shots[1:]): a['end'] = b['start']
shots[-1]['end'] = D

# ---- map beats (scene-relative seconds)
dep0, syn0 = shots[4]['start'], shots[14]['start']
depth_beats = dict(jer=W('בירושלים', 17) - dep0, gush=W('בגוש', 17) - dep0, safed=W('בצפת', 17) - dep0, golan=W('וברמת', 17) - dep0,
                   coast=W('החוף', 17) - dep0, samaria=W('השומרון', 28) - dep0, samariaVal='שלג בכמות נדירה', coastVal='גשם עז והצפות')
syn_beats = dict(h=W('רמה', 74) - syn0, arrow=W('מסדרון', 74) - syn0, polar=W('קוטבי', 74) - syn0, russia=W('מצפון', 74) - syn0,
                 turkey=W('טורקיה', 74) - syn0, low=W('שק', 83) - syn0, moist=W('הלחות', 83) - syn0, snow=W('התחיל', 83) - syn0)
if '--maps' in sys.argv:
    for scene, beats, sh in [('depths', depth_beats, shots[4]), ('synoptic', syn_beats, shots[14])]:
        subprocess.run(['rm', '-rf', f'seq/{scene}'])
        subprocess.run(['node', 'map.js', scene, str(round(sh['end'] - sh['start'] + 0.7, 2)), f'seq/{scene}'],
                       env=dict(os.environ, BEATS=json.dumps({k: round(v, 2) if isinstance(v, float) else v for k, v in depth_beats.items()} if scene == 'depths' else {k: round(v, 2) for k, v in beats.items()})), check=True)

# ---- captions: narration from Tal's recording, quotes from the broadcast transcript
MERGE = [('40 עד 70 סנטימטר', '\u206640–70\u2069 ס״מ'), ('וארבע ארבע שלוש', 'ו־443'), ('ארבע עשרה שנה', '14 שנה'), ('ינואר אלפיים', 'ינואר 2000'),
         ('ארבעים סנטימטרים', '40 ס״מ'), ('כאלף חמש מאות', 'כ־1,500'), ('שק הקר', 'שקע קר'), ('בלבן', 'לבן'), ('מספר אחד', 'מספר 1'), ('ומאז לא יודעת', '')]
def merge(ws):
    out, i = [], 0
    while i < len(ws):
        for pat, rp in MERGE:
            p = pat.split(); n = len(p)
            if [re.sub(r'[.,?!]+$', '', w[0]) for w in ws[i:i + n]] == p:
                tail = re.search(r'[.,?!]*$', ws[i + n - 1][0]).group()
                if rp: out.append((rp + tail, ws[i][1], ws[i + n - 1][2]))
                elif out: out[-1] = (out[-1][0] + tail, out[-1][1], out[-1][2])
                i += n; break
        else: out.append(ws[i]); i += 1
    return out
def chunks(words, quote=False):
    words = merge(words)
    phr, cur = [], []
    for w in words:
        cur.append(w)
        if re.search(r'[.,:?!…]$', w[0]) or w[0].endswith('...'): phr.append(cur); cur = []
    if cur: phr.append(cur)
    out = []
    for p in phr:
        n = len(p); k = max(1, round(n / 3.6)) if n > 4 else 1; size = -(-n // k)
        for i in range(0, n, size):
            c = p[i:i + size]
            out.append(dict(text=' '.join(x[0] for x in c), start=c[0][1], end=c[-1][2] + 0.25, quote=quote))
    return out
REP = [('40 עד 70 סנטימטר', '\u206640–70\u2069 ס״מ'), ('וארבע ארבע שלוש', 'ו־443'), ('ארבע עשרה שנה', '14 שנה'), ('ינואר אלפיים', 'ינואר 2000'),
       ('ארבעים סנטימטרים', '40 ס״מ'), ('כאלף חמש מאות', 'כ־1,500'), ('שק הקר', 'שקע קר'), ('בלבן', 'לבן')]
def tidy(c):
    s = c['text']
    for a, b in REP: s = s.replace(a, b)
    s = re.sub(r'(^|\s)(אה|אמממ),?(?=\s|$)', ' ', s)
    s = re.sub(r'[.,:…]+$', '', s).replace('...', '').replace('--', '').strip()
    s = re.sub(r'\s+', ' ', s)
    c['text'] = f'"{s}"' if c['quote'] else s
    return c
caps = []
for s in SEGS:
    if s['k'] == 'nar':
        ws = [(w['text'], T(w['start']), T(min(w['end'], s['b']))) for w in recw if s['a'] <= w['start'] < s['b']]
        caps += chunks(ws)
    else:
        src = json.load(open(f'{SCR}/a_tal.json' if s['words'] == 'tal' else f'{SCR}/a_part.json'))['words']
        off = 2990 if s['words'] == 'tal' else 0
        ws = [(w['text'], s['start'] + w['start'] + off - s['a'], s['start'] + w['end'] + off - s['a']) for w in src
              if w['type'] == 'word' and s['a'] <= w['start'] + off < s['b'] and w['text'] not in ('אה,', 'אה')]
        caps += chunks(ws, quote=True)
# join a dangling 2-number phrase split ("40 עד 70 סנטימטר") before tidying
caps = [tidy(c) for c in caps if c['text'].strip()]
for k in range(len(caps) - 1):
    if caps[k + 1]['start'] - caps[k]['end'] < 0.6: caps[k]['end'] = caps[k + 1]['start']
for c in caps: c['start'], c['end'] = round(c['start'], 2), round(c['end'], 2)
json.dump(caps, open('captions.json', 'w'), ensure_ascii=False, indent=0)

tl = json.load(open('timeline.json'))
tl.update(duration=D, shots=shots, news10_slots=[],
          title=dict(start=round(T(4.4), 2), end=round(W('דצמבר', 10) + 1.6, 2)),
          stats=[dict(start=round(W('ועשרות', 41.5), 2), end=round(SEGS[4]['end'] + 0.3, 2), big='עשרות אלפים', small='בתים ללא חשמל')],
          endcard=dict(start=round(W('תעקבו', 151) - 0.4, 2), end=D),
          bites=[dict(start=s['start'], end=s['end'], name=s['name']) for s in SEGS if s['k'] == 'bite'])
json.dump(tl, open('timeline.json', 'w'), ensure_ascii=False, indent=1)
print('duration', D)
for s in SEGS: print(f"{s['k']:4} {s['start']:7.2f}-{s['end']:7.2f} {s.get('name', '')}")
for c in caps: print(f"{c['start']:7.2f} {c['text']}")
