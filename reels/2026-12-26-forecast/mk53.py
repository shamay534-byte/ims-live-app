s = open("render49.py").read()
def R(a, b, n=1):
    global s
    assert s.count(a) == n, (a, s.count(a)); s = s.replace(a, b)
R('"r47"', '"r51"', s.count('"r47"'))
R("NFR = 2005", "NFR = 1586")
R("FOLLOW_T0, TAP_T = 61.06, 61.5", "FOLLOW_T0, TAP_T = 47.9, 48.35")
R("TITLE_BACK = 61.0", "TITLE_BACK = 47.85")
R("TITLE_T1 = 15.95 ", "TITLE_T1 = 9.2 ")
R('FIX = {"-30": "30", "ובערים": "ובהרים"}', 'FIX = {"משווי": "משבי"}')
R('''    l0 = TS3.styled("שני, 21.12", 70, stroke=7)
    l1 = fit(TS3.styled("היום הקצר בשנה", 150, fill=(255, 206, 40), stroke=15), 940)
    l2 = fit(TS3.styled("בחמישי שרב קל, בראשון גשם", 84, stroke=9), 920)''',
'''    l0 = TS3.styled("שבת, 26.12", 70, stroke=7)
    def _bb(x):
        ys, xs = np.where(x[..., 3] > 150); return xs.min(), ys.min(), xs.max(), ys.max()
    def _compose(items):
        x0 = min(o[1] for o in items); y0 = min(o[2] for o in items)
        x1 = max(o[1] + o[0].shape[1] for o in items); y1 = max(o[2] + o[0].shape[0] for o in items)
        can = np.zeros((int(y1 - y0) + 1, int(x1 - x0) + 1, 4), np.float32)
        for (p, ox, oy) in items:
            X, Y = int(ox - x0), int(oy - y0); sub = can[Y:Y + p.shape[0], X:X + p.shape[1]]; al = p[..., 3:4] / 255.0
            sub[..., :3] = p[..., :3] * al + sub[..., :3] * (1 - al); sub[..., 3:4] = sub[..., 3:4] + (255 - sub[..., 3:4]) * al
        return can
    def _hcat(parts, gap):
        items = []; xr = 0
        for p in parts:
            bx0, by0, bx1, by1 = _bb(p); items.append((p, xr - bx0, -by1)); xr += (bx1 - bx0) + gap
        return _compose(items)
    def _vstack(rows, gaps):
        items = []; y = 0; W_ = max(_bb(r)[2] - _bb(r)[0] for r in rows)
        for r, g in zip(rows, list(gaps) + [0]):
            bx0, by0, bx1, by1 = _bb(r); items.append((r, (W_ - (bx1 - bx0)) / 2 - bx0, y - by0)); y += (by1 - by0) + g
        return _compose(items)
    O_ = (255, 190, 40)
    l1a = TS3.styled("החורף חוזר", 170, fill=(150, 222, 255), stroke=16)
    l1b = TS3.styled("ובגדול!", 230, fill=(255, 206, 40), stroke=20)
    l2 = TS3.styled("ומה צפוי בליל השנה החדשה?", 96, fill=(255, 255, 255), stroke=10)''')
R('"68.1K"', '"68.5K"')
R("WA_T0 = 62.0", "WA_T0 = 999.0")
R("KW_Y, SUB_Y = 1428, 1585", "KW_Y, SUB_Y = 1338, 1495")
R('text_layer("87K", 50', 'text_layer("88K", 50')
R("sc = min(1.0, 900 / a.shape[1], 430 / a.shape[0])", "sc = 0.635")
R("a = TS3.stack([l0, l1, l2], [-26, -44])", "a = np.load(os.path.join(HERE, \"r51\", \"title_c1.npy\")).astype(np.float32)")
R("return a, 272 + a.shape[0] / 2, 0, 0", "return a, 200 + a.shape[0] / 2, 0, 0")
R("cy = SUB_Y + 16 * clamp(1 - abs(t - 60.35) / 0.6) + ", "cy = SUB_Y + ")
i0 = s.index("# --- explainer screen behind him"); i1 = s.index("def draw_screen48(F, t):")
s = s[:i0] + open("sc54_code.py").read() + "\n" + s[i1:]
old = s[s.index("def draw_screen48(F, t):", s.index("def rain_panel(t):")):]
j = s.index("def draw_screen48(F, t):", s.index("def draw_screen48(F, t):", s.index("def rain_panel(t):")) + 10)
k = s.index("\n\n", j); s = s[:j] + s[k + 2:]
open("render53.py", "w").write(s)
