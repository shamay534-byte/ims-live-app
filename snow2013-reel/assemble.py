# Assembles the edit: Tal's recorded narration (rec/user_narration.m4a, pauses tightened) interleaved with
# original-sound Channel 10 bites, fast b-roll cuts from the 13.12.2013 special broadcast, photos and maps.
# Writes voice.wav, timeline.json, captions.json; cuts frame sequences; --maps re-renders the map scenes.
import json, os, re, subprocess, sys, wave
import numpy as np

SCR = '/tmp/claude-0/s/281426583443/scratchpad/news'
PART, FULL, REC = f'{SCR}/part.mp4', f'{SCR}/full.mp4', 'rec/user_narration.m4a'
TAL_ISO = (f'{SCR}/tal_iso.mp3', 3040.5)   # ElevenLabs voice-isolated audio of the Ariel live shot, starts at 3040.5
SR = 48000
PRE = 0.25

recw = [w for w in json.load(open('rec/user_stt.json'))['words'] if w['type'] == 'word']

# ---------- pieces ----------
def nar(a, b, gap=0.25):
    """A narration take, split at pauses > 0.3 s so the pauses can be tightened."""
    ws = [w for w in recw if a <= w['start'] < b]
    out, pa = [], a
    for w, nx in zip(ws, ws[1:]):
        if nx['start'] - w['end'] > 0.3:
            out.append([pa, w['end'] + 0.06, 0.2 if re.search(r'[.?!]$', w['text']) else 0.1])
            pa = nx['start'] - 0.06
    out.append([pa, b, 0])
    ps, g = [], gap
    for x, y, ng in out:
        ps.append(dict(k='nar', a=x, b=y, gap=g)); g = ng
    return ps
def bite(name, parts, src=PART, gap=0.25, vo=False, audio=None, words='part'):
    return [dict(k='bite', name=f'{name}_{i}', a=x, b=y, src=src, gap=(gap if i == 0 else 0.1), vo=vo, audio=audio, words=words)
            for i, (x, y) in enumerate(parts)]

PIECES = (
    bite('b_talopen', [(10326.15, 10327.10), (10332.70, 10336.45)], src=FULL, words='tal2', gap=0) +
    bite('b_anchor', [(1291.20, 1295.03)], vo=True, gap=0.12) +
    nar(4.44, 13.20, gap=0.05) + nar(14.05, 16.42, gap=0.2) + nar(17.98, 32.65, gap=0.12) +
    bite('b_tal', [(10338.10, 10340.62), (10361.25, 10363.50)], src=FULL, words='tal2', gap=0.15) +
    nar(34.20, 39.88, gap=0.15) + nar(41.85, 44.10, gap=0.06) +
    bite('b_driver', [(734.70, 739.50)], gap=0.15) +
    nar(54.15, 61.50, gap=0.15) +
    bite('b_omri', [(1051.45, 1055.98)], gap=0.15) +
    nar(73.85, 91.75, gap=0.15) + nar(98.90, 105.45, gap=0.3) + nar(109.25, 112.20, gap=0.15) + nar(114.60, 117.85, gap=0.06) +
    bite('b_woman', [(717.95, 719.25), (722.95, 724.08)], gap=0.2) +
    nar(151.35, 155.00, gap=0.3)
)
TAIL = 2.6
t = PRE
for p in PIECES:
    t += p['gap']; p['start'] = round(t, 3); t += p['b'] - p['a']; p['end'] = round(t, 3)
D = round(t + TAIL, 2)

def T(r):  # recording time -> timeline time
    for p in PIECES:
        if p['k'] == 'nar' and p['a'] - 0.07 <= r <= p['b'] + 0.07: return p['start'] + min(max(r, p['a']), p['b']) - p['a']
    raise ValueError(r)
def W(prefix, after):
    for w in recw:
        if w['start'] >= after and w['text'].startswith(prefix): return T(w['start'])
    raise KeyError(prefix)
partw = [w for w in json.load(open(f'{SCR}/a_part.json'))['words'] if w['type'] == 'word']
def BW(prefix, after, piece):  # broadcast word -> timeline time
    for w in partw:
        if w['start'] >= after and w['text'].startswith(prefix): return piece['start'] + w['start'] - piece['a']
    raise KeyError(prefix)

# ---------- audio ----------
def lufs(src, a, d):
    e = subprocess.run(['ffmpeg', '-nostdin', '-ss', str(a), '-t', str(d), '-i', src, '-vn', '-af', 'ebur128', '-f', 'null', '-'], capture_output=True, text=True).stderr
    return float(re.search(r'I:\s+(-?[\d.]+) LUFS', e.split('Summary')[-1]).group(1))
def pcm(src, a, d, af='highpass=f=70'):
    raw = subprocess.run(['ffmpeg', '-nostdin', '-v', 'error', '-ss', str(a), '-t', str(d), '-i', src, '-vn', '-ac', '1', '-ar', str(SR), '-af', af, '-f', 's16le', '-'], capture_output=True).stdout
    return np.frombuffer(raw, np.int16).astype(np.float32) / 32768
def take_key(p): return p['name'].rsplit('_', 1)[0] if p['k'] == 'bite' else 'rec'
gain = {}   # one gain per source take, so jump-cut pieces of one bite match
for p in PIECES:
    k = take_key(p)
    if k in gain: continue
    if k == 'rec': gain[k] = 10 ** ((-17 - lufs(REC, 0, 160)) / 20); continue
    grp = [q for q in PIECES if take_key(q) == k]
    src, off = (p['audio'] if p['audio'] else (p['src'], 0))
    a0, b0 = grp[0]['a'], grp[-1]['b']
    gain[k] = 10 ** ((-16 - lufs(src, a0 - off, b0 - a0)) / 20)
voice = np.zeros(int(D * SR), np.float32)
for p in PIECES:
    if p['k'] == 'nar': x = pcm(REC, p['a'], p['b'] - p['a'])
    else:
        src, off = (p['audio'] if p['audio'] else (p['src'], 0))
        x = pcm(src, p['a'] - off, p['b'] - p['a'], 'highpass=f=90,acompressor=threshold=-24dB:ratio=3:attack=5:release=120' if p['audio'] else 'highpass=f=70')
    x = x * gain[take_key(p)]
    f = int(0.025 * SR); r = np.linspace(0, 1, f); x[:f] *= r; x[-f:] *= r[::-1]
    i = int(p['start'] * SR); voice[i:i + len(x)] += x[:len(voice) - i]
voice = np.clip(voice, -1, 1)
with wave.open('voice.wav', 'wb') as w:
    w.setnchannels(1); w.setsampwidth(2); w.setframerate(SR); w.writeframes((voice * 32767).astype(np.int16).tobytes())

# ---------- frame sequences ----------
LAYOUT = ("[0:v]fps=30,split[a][b];[a]scale=1080:1920:force_original_aspect_ratio=increase,crop=1080:1920,boxblur=28:2,"
          "eq=brightness=-0.18:saturation=0.8[bg];[b]scale=1080:810:flags=lanczos,unsharp=5:5:0.6[fg];[bg][fg]overlay=0:610")
FORCE = '--recut' in sys.argv
def cut(name, src, ss, dur):
    d = f'seq/{name}'
    if os.path.isdir(d) and not FORCE and len(os.listdir(d)) >= int(dur * 30) - 2: return
    subprocess.run(['rm', '-rf', d]); os.makedirs(d)
    subprocess.run(['ffmpeg', '-nostdin', '-v', 'error', '-y', '-ss', str(ss), '-t', str(dur), '-i', src, '-filter_complex', LAYOUT, '-q:v', '3', f'{d}/f%04d.jpg'], check=True)
for p in PIECES:
    if p['k'] == 'bite' and not p['vo']: cut(p['name'], p['src'], p['a'] - PRE, p['b'] - p['a'] + PRE + 0.8)
BROLL = dict(n10_highway=1796, n10_police=1810, n10_snowball=31.5)
for s in [12, 24, 34.8, 48, 54, 84, 96, 162, 240, 264, 306, 744, 924, 1068, 1092, 1292, 1331]: BROLL[f'c_{s}'] = s
for n, ss in BROLL.items(): cut(n, PART, ss, 3.5)

# ---------- shots ----------
old = {s['photo']: s for s in json.load(open('timeline_v4.json'))['shots'] if 'photo' in s}
old['photos/q44.jpg'] = dict(photo='photos/q44.jpg', motion='left', credit='צילום: Avishay · ויקישיתוף / Wikimedia Commons · CC BY-SA 3.0')
def P(start, name, motion=None):
    s = dict(old[f'photos/{name}.jpg']); s['start'] = round(start, 3)
    if motion: s['motion'] = motion
    return s
def Q(start, name, credit='', offset=0): return dict(seq=f'seq/{name}', start=round(start, 3), credit=credit, offset=offset)
L = 0.1
pc = {p['name']: p for p in PIECES if p['k'] == 'bite'}
an = pc['b_anchor_0']
shots = [
    Q(an['start'], 'c_1292'), Q(BW('בכניסות', 1292, an) - L, 'c_48'), Q(BW('ובתוך', 1294, an) - L, 'c_54'),
    P(T(4.44) - 0.1, 'p04', 'in'),
    Q(W('ירושלים', 5) - L, 'c_1068'),
    Q(W('התעוררנו', 5) - L, 'c_12'),
    Q(W('הגדולה', 5) - L, 'c_84'),
    Q(W('דצמבר', 10) - L, 'c_24'),
    P(W('סופת', 12) - L, 'q02', 'in'),
    P(W('בתוך', 14) - L, 'p05', 'up'),
    Q(W('בירושלים', 17) - L, 'depths'),
    P(W('גם', 28.9) - L, 'q44', 'left'),
    Q(W('כבישים', 34) - L, 'n10_highway'),
    Q(W('אלפי', 35) - L, 'c_34.8'),
    Q(W('לאורך', 35) - L, 'c_744'),
    Q(W('בדרך', 38) - L, 'c_306'),
    P(W('ועשרות', 41.5) - L, 'p22', 'left'),
    Q(W('ואז', 54) - L, 'n10_police'),
    Q(W('חיילי', 54) - L, 'c_1092'),
    Q(W('שוטרים', 54) - L, 'c_240'),
    Q(W('יצאו', 54) - L, 'c_264'),
    Q(W('ושכנים', 54) - L, 'c_1331'),
    Q(W('אז', 73.8) - L, 'synoptic'),
    Q(W('שלושה', 89) - L, 'c_924'),
    P(W('וכשהשמיים', 98) - L, 'p11', 'in'),
    P(W('חומות', 99) - L, 'p26', 'left'),
    P(W('הכותל', 99) - L, 'q01', 'in'),
    P(W('השכונות', 99) - L, 'p12', 'up'),
    P(W('הכל', 104) - L, 'p14', 'in'),
    P(W('ברחובות', 109) - L, 'q09', 'in'),
    Q(W('מלחמות', 109) - L, 'n10_snowball'),
    P(W('וילדים', 114) - L, 'p19', 'in'),
    P(W('תעקבו', 151) - 0.3, 'p04', 'out'),
]
# bites with sound: the first piece fades in (PRE early), later jump-cut pieces are hard cuts
for name, p in pc.items():
    if p['vo']: continue
    first = name.endswith('_0')
    s = Q(p['start'] - (PRE if first else 0), name, offset=0 if first else PRE)
    if not first: s['hard'] = True
    shots.append(s)
shots.sort(key=lambda s: s['start'])
for prev, s in zip(shots, shots[1:]):
    if re.search(r'seq/(c_|n10_|b_)', s.get('seq', '')) and re.search(r'seq/(c_|n10_|b_)', prev.get('seq', '')): s['hard'] = True
for a, b in zip(shots, shots[1:]): a['end'] = b['start']
shots[-1]['end'] = D

# ---------- map beats ----------
dep = next(s for s in shots if s.get('seq') == 'seq/depths'); syn = next(s for s in shots if s.get('seq') == 'seq/synoptic')
depth_beats = dict(jer=W('בירושלים', 17) - dep['start'], gush=W('בגוש', 17) - dep['start'], safed=W('בצפת', 17) - dep['start'],
                   golan=W('וברמת', 17) - dep['start'], coast=W('החוף', 17) - dep['start'], samaria=W('בגוש', 17) - dep['start'] + 0.4,
                   samariaVal='שלג בכמות נדירה', coastVal='גשם עז והצפות')
syn_beats = dict(h=W('רמה', 74) - syn['start'], arrow=W('מסדרון', 74) - syn['start'], polar=W('קוטבי', 74) - syn['start'],
                 russia=W('מצפון', 74) - syn['start'], turkey=W('טורקיה', 74) - syn['start'], low=W('שק', 83) - syn['start'],
                 moist=W('הלחות', 83) - syn['start'], snow=W('התחיל', 83) - syn['start'])
if '--maps' in sys.argv:
    for scene, beats, sh in [('depths', depth_beats, dep), ('synoptic', syn_beats, syn)]:
        subprocess.run(['rm', '-rf', f'seq/{scene}'])
        subprocess.run(['node', 'map.js', scene, str(round(sh['end'] - sh['start'] + 0.7, 2)), f'seq/{scene}'],
                       env=dict(os.environ, BEATS=json.dumps({k: (round(v, 2) if isinstance(v, float) else v) for k, v in beats.items()})), check=True)

# ---------- captions ----------
MERGE = [('40 עד 70 סנטימטר', '\u206640–70\u2069\u00a0ס״מ'), ('וארבע ארבע שלוש', 'ו־443'), ('ארבע עשרה', '14'), ('ינואר אלפיים', 'ינואר 2000'),
         ('ארבעים סנטימטרים', '40 ס״מ'), ('כאלף חמש מאות', 'כ־1,500'), ('שק הקר', 'שקע קר'), ('בלבן', 'לבן'), ('מספר אחד', 'מספר 1'),
         ('ומאז לא יודעת', ''), ('לתל אביב', 'לתל אביב'), ('כדורי שלג', 'כדורי שלג,'), ('רם', 'רעם')]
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
    words = merge(words); phr, cur = [], []
    for w in words:
        cur.append(w)
        if re.search(r'[.,:?!…]$', w[0]) or w[0].endswith('...'): phr.append(cur); cur = []
    if cur: phr.append(cur)
    for i in range(len(phr) - 2, -1, -1):  # glue a lone short interjection ("או,") onto the next phrase
        if len(phr[i]) == 1 and len(phr[i][0][0].strip('.,')) <= 2: phr[i:i + 2] = [phr[i] + phr[i + 1]]
    out = []
    for p in phr:
        n = len(p); k = max(1, round(n / 3.6)) if n > 4 else 1; size = -(-n // k)
        for i in range(0, n, size):
            c = p[i:i + size]; out.append(dict(text=' '.join(x[0] for x in c), start=c[0][1], end=c[-1][2] + 0.2, quote=quote))
    return out
def tidy(c):
    s = re.sub(r'(^|\s)(אה|אמממ),?(?=\s|$)', ' ', c['text'])
    s = re.sub(r'[.,:…]+$', '', s).replace('...', '').replace('--', '').strip(); s = re.sub(r'\s+', ' ', s)
    c['text'] = f'"{s}"' if c['quote'] else s
    return c
talw = [w for w in json.load(open(f'{SCR}/a_tal.json'))['words'] if w['type'] == 'word']
talw2 = [w for w in json.load(open(f'{SCR}/tr/a_9400.json'))['words'] if w['type'] == 'word']
# group words by take (consecutive narration pieces form one take) and chunk per take
groups, cur, curk = [], [], None
for p in PIECES:
    k = take_key(p)
    if p['k'] == 'nar' and p['gap'] > 0.3 and cur: groups.append((curk, cur)); cur = []
    if k != curk and cur: groups.append((curk, cur)); cur = []
    if p['k'] == 'nar':
        cur += [(w['text'], T(w['start']), T(min(w['end'], p['b']))) for w in recw if p['a'] <= w['start'] < p['b']]
    else:
        src, off = {'tal': (talw, 2990), 'tal2': (talw2, 9400)}.get(p['words'], (partw, 0))
        cur += [(w['text'], p['start'] + w['start'] + off - p['a'], p['start'] + min(w['end'] + off, p['b']) - p['a']) for w in src
                if p['a'] <= w['start'] + off < p['b'] and w['text'] not in ('אה,', 'אה')]
    curk = k
if cur: groups.append((curk, cur))
caps = []
for k, ws in groups: caps += chunks(ws, quote=k != 'rec')
caps = [tidy(c) for c in caps if c['text'].strip()]
caps = [c for c in caps if c['text'].strip('"')]
caps.sort(key=lambda c: c['start'])
for k in range(len(caps) - 1):
    if caps[k + 1]['start'] - caps[k]['end'] < 0.5: caps[k]['end'] = caps[k + 1]['start']
for c in caps: c['start'], c['end'] = round(c['start'], 2), round(c['end'], 2)
json.dump(caps, open('captions.json', 'w'), ensure_ascii=False, indent=0)

tl = json.load(open('timeline.json'))
tl.update(duration=D, shots=shots, news10_slots=[],
          title=dict(start=0, end=round(W('תעקבו', 151) - 0.3, 2)),
          stats=[dict(start=round(W('ועשרות', 41.5), 2), end=round(W('ועשרות', 41.5) + 2.6, 2), big='עשרות אלפים', small='בתים ללא חשמל')],
          endcard=dict(start=round(W('תעקבו', 151) - 0.3, 2), end=D),
          profile=dict(name='טל שמאי', followers='66.7K', photo='photos/profile.jpg' if os.path.exists('photos/profile.jpg') else ''))
tl.pop('bites', None); tl.pop('sticker', None)
json.dump(tl, open('timeline.json', 'w'), ensure_ascii=False, indent=1)
json.dump([(p['k'], p.get('name', ''), p['start'], p['end']) for p in PIECES], open('pieces.json', 'w'), ensure_ascii=False)
print('duration', D)
for c in caps: print(f"{c['start']:7.2f} {c['text']}")
