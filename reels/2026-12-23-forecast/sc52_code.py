# --- Thursday max-temperature map screen behind him: camera flies between regions
import tmap50 as TM
SC_X0, SC_Y0, SC_W, SC_H = 70, 278, 940, 580
SC_T0, SC_T1 = 5.3, 53.3
MAPW = [(5.3, 40.3), (45.4, 53.3)]
import data52
GROUPS = [  # t0, t1, city names
    (5.3, 8.5, []),
    (8.5, 12.2, ["מודיעין", "רחובות", "קריית גת", "ראשון לציון", "תל אביב", "כפר סבא"]),
    (12.2, 14.4, ["אשדוד", "אשקלון", "שדרות", "קריית גת"]),
    (14.4, 20.6, ["צאלים", "אופקים", "באר שבע", "רביבים", "ניר עוז"]),
    (20.6, 29.9, []),
    (29.9, 40.3, ["חיפה", "קצרין", "צפת", "עפולה", "נצרת", "בית שאן"]),
    (45.4, 49.3, ["תל אביב", "ירושלים", "אשקלון", "באר שבע", "צאלים"]),
    (49.3, 53.3, ["חדרה", "נתניה", "כפר סבא", "אשדוד", "רחובות"]),
]
GDAY = ["thu", "thu", "thu", "thu", "thu", "thu", "fri", "fri"]
GCUT = {6}
GWIND = {5}
BANNER = {0: ("חמישי, 24.12", "שרב קל מחר", "עד 31 מעלות בצפון הנגב"),
          4: ("מחר בלילה", "לילה חמים", "עד 20 מעלות בשפלה")}
GCAM = {0: (31.25, 34.95, 3.3, 300), 4: (31.85, 34.85, 1.1, 300)}
DAYHDR = {"thu": "חמישי 24.12", "fri": "שישי 25.12"}
FIT = (200, 740, 140, 330)        # target rect inside the panel (above his head)
@functools.lru_cache(2)
def tm_pyr(day):
    a = np.asarray(Image.open(os.path.join(HERE, "r49", "tmap_%s.png" % day)).convert("RGB"))
    lv = [a]
    for _ in range(4): lv.append(cv2.pyrDown(lv[-1]))
    return lv
CBYD = {d: {c[0]: c for c in v} for d, v in data52.DAYS.items()}
CBY = CBYD["thu"]
def _fit(names, overview=False):
    if overview: return (31.95, 35.3, 3.7, 300)
    pts = [TM.proj(CBY[n][2], CBY[n][1]) for n in names]
    xs = [p[0] for p in pts]; ys = [p[1] for p in pts]
    bw = max(60.0, max(xs) - min(xs)); bh = max(40.0, max(ys) - min(ys))
    s_ = min((FIT[1] - FIT[0]) / bw, (FIT[3] - FIT[2]) / bh, 1.6)
    cx, cy = (max(xs) + min(xs)) / 2, (max(ys) + min(ys)) / 2
    # convert back to lat/lon + span
    lon = TM.LON0 + cx / TM.W * (TM.LON1 - TM.LON0)
    myv = TM.my(TM.LAT1) - cy / TM.H * (TM.my(TM.LAT1) - TM.my(TM.LAT0)); lat = math.degrees(2 * math.atan(math.exp(myv)) - math.pi / 2)
    spanpx = SC_H / s_
    myt = TM.my(TM.LAT1) - (cy - spanpx / 2) / TM.H * (TM.my(TM.LAT1) - TM.my(TM.LAT0)); lat_t = math.degrees(2 * math.atan(math.exp(myt)) - math.pi / 2)
    myb = TM.my(TM.LAT1) - (cy + spanpx / 2) / TM.H * (TM.my(TM.LAT1) - TM.my(TM.LAT0)); lat_b = math.degrees(2 * math.atan(math.exp(myb)) - math.pi / 2)
    return (lat, lon, lat_t - lat_b, (FIT[2] + FIT[3]) / 2)
TR = 1.25                       # transition duration
KEYS = []                       # per group: (t_start_transition, t_settle, t_end, cam)
for gi, (g0, g1, names) in enumerate(GROUPS):
    k = GCAM[gi] if gi in GCAM else _fit(names)
    cut = gi == 0 or gi in GCUT
    ts = g0 if cut else g0 - 0.15
    KEYS.append((ts, ts if cut else ts + TR, g1 - 0.15 if gi < len(GROUPS) - 1 else SC_T1, k))
def gi_at(t):
    return max([i for i, k in enumerate(KEYS) if t >= k[0]] or [0])
def _drift(k, u):                # slow push-in while holding
    return (k[0], k[1], k[2] * (1 - 0.07 * u), k[3])
def smoother(x): x = clamp(x); return x * x * x * (x * (6 * x - 15) + 10)
def tm_cam(t):
    for i, (ts, tset, te, k) in enumerate(KEYS):
        nxt = KEYS[i + 1][0] if i + 1 < len(KEYS) else 1e9
        if t < nxt or i == len(KEYS) - 1:
            if i > 0 and t < tset:
                pts, ptset, pte, pk = KEYS[i - 1]
                a = _drift(pk, clamp((ts - ptset) / max(1e-6, ts - ptset)))
                b = _drift(k, 0.0)
                u = smoother((t - ts) / (tset - ts))
                # arc: zoom out a bit mid-flight relative to travel distance
                dist = math.hypot(b[0] - a[0], (b[1] - a[1]) * 0.85) / max(a[2], b[2])
                arc = min(0.55, 0.6 * dist) * math.sin(math.pi * u)
                ls = math.log(a[2]) + (math.log(b[2]) - math.log(a[2])) * u + arc
                return (a[0] + (b[0] - a[0]) * u, a[1] + (b[1] - a[1]) * u, math.exp(ls), a[3] + (b[3] - a[3]) * u)
            hold_end = nxt if i + 1 < len(KEYS) else SC_T1
            return _drift(k, clamp((t - tset) / max(1e-6, hold_end - tset)))
    return KEYS[-1][3]
def tstr(a, b):
    lo, hi = min(a, b), max(a, b)
    return ("%d-%d°" % (lo, hi)) if lo != hi else ("%d°" % lo)
TILT = 0.20
HS = cv2.getPerspectiveTransform(np.float32([[-TILT * SC_W, -40], [SC_W * (1 + TILT), -40], [SC_W, SC_H], [0, SC_H]]),
                                 np.float32([[0, 0], [SC_W, 0], [SC_W, SC_H], [0, SC_H]]))
def hs_pt(u, v):
    p = HS @ np.array([u, v, 1.0]); return p[0] / p[2], p[1] / p[2]
@functools.lru_cache(None)
def tm_label(name, big, day="thu"):
    _, la, lo, a, b = CBYD[day][name]
    col = TM.tcol((a + b) / 2); lite = tuple(min(255, int(v * 0.45 + 255 * 0.55)) for v in col)
    tv = text_layer(tstr(a, b), 54 if big else 40, 800, fill=lite, gradient=(lite, col), pad=0)
    nm = text_layer(name, 28 if big else 23, 700, fill=(235, 240, 250), pad=0)
    w = max(tv.size[0], nm.size[0]) + 34; h = tv.size[1] + nm.size[1] + 22
    pad = 14
    can = Image.new("RGBA", (w + 2 * pad, h + 2 * pad), (0, 0, 0, 0))
    sh = Image.new("L", can.size, 0); ImageDraw.Draw(sh).rounded_rectangle((pad, pad + 4, pad + w, pad + h + 4), 12, fill=150)
    sh = sh.filter(ImageFilter.GaussianBlur(7))
    can.putalpha(sh)
    can = Image.alpha_composite(Image.new("RGBA", can.size, (0, 0, 0, 0)), Image.merge("RGBA", (*Image.new("RGB", can.size, (0, 0, 0)).split(), sh)))
    card = Image.new("RGBA", (w, h), (0, 0, 0, 0)); d = ImageDraw.Draw(card)
    g = np.linspace(0, 1, h)[:, None]
    bg = np.zeros((h, w, 4), np.float32); bg[..., 0] = 18 - 8 * g; bg[..., 1] = 24 - 10 * g; bg[..., 2] = 42 - 18 * g; bg[..., 3] = 228
    card = Image.fromarray(bg.astype(np.uint8), "RGBA")
    m = Image.new("L", (w, h), 0); ImageDraw.Draw(m).rounded_rectangle((0, 0, w - 1, h - 1), 12, fill=255)
    card.putalpha(Image.fromarray(np.minimum(np.asarray(m), np.asarray(card.getchannel("A")))))
    d = ImageDraw.Draw(card)
    d.rounded_rectangle((0, 0, w - 1, h - 1), 12, outline=col + (255,), width=2)
    d.rectangle((10, h - 5, w - 11, h - 2), fill=col + (255,))
    card.alpha_composite(tv, ((w - tv.size[0]) // 2, 5)); card.alpha_composite(nm, ((w - nm.size[0]) // 2, 9 + tv.size[1]))
    can.alpha_composite(card, (pad, pad))
    return np.asarray(can).astype(np.float32)
@functools.lru_cache(None)
def tm_header(day="thu"):
    W_, H_ = SC_W, 112
    can = Image.new("RGBA", (W_, H_), (0, 0, 0, 0))
    # red slanted tag (right side, RTL first)
    tag = text_layer(DAYHDR[day], 44, 800, fill=(255, 255, 255), pad=0)
    tw, th = tag.size[0] + 60, 66
    tx1 = W_ - 24; tx0 = tx1 - tw; ty0 = 22
    T = Image.new("RGBA", (W_, H_), (0, 0, 0, 0)); dt = ImageDraw.Draw(T)
    dt.polygon([(tx0 + 18, ty0), (tx1, ty0), (tx1 - 18, ty0 + th), (tx0, ty0 + th)], fill=(222, 30, 38, 255))
    dt.polygon([(tx0 + 18, ty0), (tx1, ty0), (tx1 - 3, ty0 + 10), (tx0 + 15, ty0 + 10)], fill=(255, 92, 84, 255))
    dt.polygon([(tx0 + 4, ty0 + th - 6), (tx1 - 16, ty0 + th - 6), (tx1 - 18, ty0 + th), (tx0, ty0 + th)], fill=(130, 10, 20, 255))
    sh = T.getchannel("A").filter(ImageFilter.GaussianBlur(8)).point(lambda v: v * 0.7)
    can.alpha_composite(Image.merge("RGBA", (*Image.new("RGB", (W_, H_), (60, 0, 0)).split(), sh)), (0, 5))
    can.alpha_composite(T)
    can.alpha_composite(tag, (tx0 + (tw - tag.size[0]) // 2, ty0 + (th - tag.size[1]) // 2 - 1))
    # main title with warm gradient + glow
    tt = text_layer("טמפרטורות מקסימום", 58, 800, fill=(255, 255, 255), gradient=((255, 255, 255), (255, 205, 120)), pad=0)
    x1 = tx0 - 22; x0 = x1 - tt.size[0]; y0 = ty0 + (th - tt.size[1]) // 2 - 2
    gl = Image.new("L", (W_, H_), 0); gl.paste(tt.getchannel("A"), (x0, y0)); gl = gl.filter(ImageFilter.GaussianBlur(10)).point(lambda v: v * 0.55)
    can.alpha_composite(Image.merge("RGBA", (*Image.new("RGB", (W_, H_), (255, 120, 30)).split(), gl)))
    can.alpha_composite(tt, (x0, y0))
    # thermometer emoji
    try:
        fe = ImageFont.truetype("/usr/share/fonts/truetype/noto/NotoColorEmoji.ttf", 109)
        e = Image.new("RGBA", (160, 160), (0, 0, 0, 0)); ImageDraw.Draw(e).text((10, 10), "\U0001F321", font=fe, embedded_color=True)
        e = e.crop(e.getbbox()); s_ = 62 / e.size[1]; e = e.resize((max(1, int(e.size[0] * s_)), 62), Image.LANCZOS)
        can.alpha_composite(e, (x0 - e.size[0] - 14, ty0 + 2))
    except Exception: pass
    return np.asarray(can).astype(np.float32)
@functools.lru_cache(None)
def tm_legend():
    w, h = 250, 64
    can = Image.new("RGBA", (w, h), (0, 0, 0, 0)); d = ImageDraw.Draw(can)
    d.rounded_rectangle((0, 0, w - 1, h - 1), 12, fill=(8, 12, 26, 200))
    bar = np.zeros((12, w - 70, 4), np.uint8)
    for i in range(w - 70): bar[:, i, :3] = TM.tcol(17 + 14 * i / (w - 71)); bar[:, i, 3] = 255
    can.alpha_composite(Image.fromarray(bar, "RGBA"), (35, 12))
    a = text_layer("17°", 22, 700, fill=(150, 200, 255), pad=0); b = text_layer("31°", 22, 700, fill=(255, 120, 90), pad=0)
    can.alpha_composite(a, (35, 30)); can.alpha_composite(b, (w - 35 - b.size[0], 30))
    m = text_layer("COSMO · ICON", 16, 700, fill=(160, 175, 200), pad=0); can.alpha_composite(m, ((w - m.size[0]) // 2, 36))
    return np.asarray(can).astype(np.float32)
@functools.lru_cache(None)
def tm_fx():
    yy, xx = np.mgrid[0:SC_H, 0:SC_W].astype(np.float32)
    haze = np.clip(1 - yy / (SC_H * 0.55), 0, 1) ** 1.6 * 0.42
    vig = np.clip(((xx / SC_W - 0.5) ** 2 * 1.6 + (yy / SC_H - 0.55) ** 2 * 1.2), 0, 1)
    return haze, vig
@functools.lru_cache(None)
def tm_glow(col):
    r = 34; yy, xx = np.mgrid[-r:r + 1, -r:r + 1].astype(np.float32); d = np.sqrt(xx * xx + yy * yy)
    a = np.exp(-(d / 11) ** 2) * 0.9; core = np.clip(1 - (d - 5) / 1.5, 0, 1)
    rgb = np.array(col, np.float32)[None, None] * (1 - core[..., None]) + 255 * core[..., None]
    return np.concatenate([rgb, (np.maximum(a, core) * 255)[..., None]], 2).astype(np.float32)
def cam_toP(t):
    la, lo, span, fy = tm_cam(t)
    px, py = TM.proj(lo, la)
    _, y0 = TM.proj(lo, la + span / 2); _, y1 = TM.proj(lo, la - span / 2)
    s = SC_H / (y1 - y0)
    def toP(lon, lat):
        x, y = TM.proj(lon, lat); return hs_pt(SC_W / 2 + s * (x - px), fy + s * (y - py))
    return toP
HEADB = (300, 335, 640, SC_H)
@functools.lru_cache(None)
def tm_place(gi):
    g0, g1, names = GROUPS[gi]; ts, tset, te, _k = KEYS[gi]; day = GDAY[gi]; CBY = CBYD[day]
    toP = cam_toP(tset + 0.3)
    big = len(names) <= 2; offs = {}
    P = {}
    for n in names:
        _, cla, clo, a, b = CBY[n]; x, y = toP(clo, cla)
        spr = tm_label(n, big, day); P[n] = (x, y, spr.shape[1] - 28, spr.shape[0] - 28, clo)
    if not P: return offs
    lons = sorted(v[4] for v in P.values()); mid = lons[len(lons) // 2]
    def rect(n, side, cy):
        x, y, ww, hh, _ = P[n]; cx = x - ww / 2 - 24 if side < 0 else x + ww / 2 + 24
        if cy + hh / 2 > HEADB[1]:
            if side < 0: cx = min(cx, HEADB[0] - ww / 2 - 8)
            else: cx = max(cx, HEADB[2] + ww / 2 + 8)
        cx = min(max(cx, ww / 2 + 8), SC_W - ww / 2 - 8)
        return (cx - ww / 2, cy - hh / 2, cx + ww / 2, cy + hh / 2), cx
    def bad(r):
        if r[0] < 6 or r[2] > SC_W - 6: return True
        return not (r[2] < HEADB[0] or r[0] > HEADB[2] or r[3] < HEADB[1])
    side = {}
    for n, (x, y, ww, hh, lo) in P.items():
        s0 = -1 if (lo < mid or (lo == mid and x < SC_W / 2)) else 1
        if bad(rect(n, s0, y)[0]) and not bad(rect(n, -s0, y)[0]): s0 = -s0
        side[n] = s0
    for s0 in (-1, 1):
        L = sorted([n for n in P if side[n] == s0], key=lambda n: P[n][1])
        ys = [P[n][1] for n in L]; hs = [P[n][3] for n in L]
        for _ in range(60):
            moved = False
            for i in range(len(L) - 1):
                need = (hs[i] + hs[i + 1]) / 2 + 8
                if ys[i + 1] - ys[i] < need:
                    d = (need - (ys[i + 1] - ys[i])) / 2; ys[i] -= d; ys[i + 1] += d; moved = True
            for i in range(len(L)):
                lo_, hi_ = 104 + hs[i] / 2 + 4, SC_H - hs[i] / 2 - 6
                ys[i] = min(max(ys[i], lo_), hi_)
            if not moved: break
        for i, n in enumerate(L):
            r, cx = rect(n, s0, ys[i])
            offs[n] = (cx - P[n][0], ys[i] - P[n][1])
    return offs
@functools.lru_cache(None)
def tm_intro(gi):
    TAG, BIG, SUB = BANNER[gi]
    W_, H_ = 760, 250
    can = Image.new("RGBA", (W_, H_), (0, 0, 0, 0))
    tag = text_layer(TAG, 40, 800, fill=(255, 255, 255), pad=0)
    tw, th = tag.size[0] + 56, 58; tx0 = (W_ - tw) // 2; ty0 = 0
    T = Image.new("RGBA", (W_, H_), (0, 0, 0, 0)); dt = ImageDraw.Draw(T)
    dt.polygon([(tx0 + 16, ty0), (tx0 + tw, ty0), (tx0 + tw - 16, ty0 + th), (tx0, ty0 + th)], fill=(222, 30, 38, 255))
    dt.polygon([(tx0 + 16, ty0), (tx0 + tw, ty0), (tx0 + tw - 3, ty0 + 9), (tx0 + 13, ty0 + 9)], fill=(255, 92, 84, 255))
    can.alpha_composite(T); can.alpha_composite(tag, (tx0 + (tw - tag.size[0]) // 2, ty0 + (th - tag.size[1]) // 2 - 1))
    big = text_layer(BIG, 150, 800, fill=(255, 230, 120), gradient=((255, 240, 150), (255, 90, 30)), pad=0)
    if big.size[0] > W_ - 20:
        k_ = (W_ - 20) / big.size[0]; big = big.resize((int(big.size[0] * k_), int(big.size[1] * k_)), Image.LANCZOS)
    bx = (W_ - big.size[0]) // 2; by = th + 4
    gl = Image.new("L", (W_, H_), 0); gl.paste(big.getchannel("A"), (bx, by)); gl = gl.filter(ImageFilter.GaussianBlur(18)).point(lambda v: v * 0.8)
    can.alpha_composite(Image.merge("RGBA", (*Image.new("RGB", (W_, H_), (255, 90, 20)).split(), gl)))
    st = Image.new("L", (W_, H_), 0); st.paste(big.getchannel("A"), (bx, by)); st = st.filter(ImageFilter.MaxFilter(9))
    can.alpha_composite(Image.merge("RGBA", (*Image.new("RGB", (W_, H_), (70, 10, 0)).split(), st)))
    can.alpha_composite(big, (bx, by))
    return np.asarray(can).astype(np.float32)
@functools.lru_cache(None)
def tm_intro_sub(gi):
    return np.asarray(text_layer(BANNER[gi][2], 46, 800, fill=(255, 255, 255), stroke=5, stroke_fill=(20, 8, 4), pad=0)).astype(np.float32)
@functools.lru_cache(None)
def tm_windpill():
    im = text_layer("רוח מזרחית חזקה", 30, 800, fill=(255, 255, 255), pad=0)
    w, h = im.size[0] + 40, im.size[1] + 20
    can = Image.new("RGBA", (w, h), (0, 0, 0, 0)); d = ImageDraw.Draw(can)
    d.rounded_rectangle((0, 0, w - 1, h - 1), 12, fill=(10, 40, 70, 225), outline=(140, 210, 255, 255), width=2)
    can.alpha_composite(im, (20, 9))
    return np.asarray(can).astype(np.float32)
def sc_panel(t):
    gi_now = gi_at(t); day = GDAY[gi_now]; CBY = CBYD[day]
    la, lo, span, fy = tm_cam(t)
    px, py = TM.proj(lo, la)
    _, y0 = TM.proj(lo, la + span / 2); _, y1 = TM.proj(lo, la - span / 2)
    s = SC_H / (y1 - y0)
    lvf = min(3.999, max(0.0, math.log2(0.75 / s))) if s < 0.75 else 0.0
    l0 = int(lvf); fr = lvf - l0
    def wl(lv):
        k = 2 ** lv; sl = s * k
        A = np.array([[sl, 0, SC_W / 2 - s * px], [0, sl, fy - s * py], [0, 0, 1]], np.float64)
        return cv2.warpPerspective(tm_pyr(day)[lv], HS @ A, (SC_W, SC_H), flags=cv2.INTER_LINEAR, borderMode=cv2.BORDER_CONSTANT, borderValue=(6, 18, 40)).astype(np.float32)
    img = wl(l0)
    if fr > 0.02 and l0 < 4: img = img * (1 - fr) + wl(l0 + 1) * fr
    haze, vig = tm_fx()
    img = img * (1 - haze[..., None]) + np.array((40, 70, 110), np.float32) * haze[..., None]
    img *= (1 - vig * 0.55)[..., None]
    def toP(lon, lat):
        x, y = TM.proj(lon, lat); return hs_pt(SC_W / 2 + s * (x - px), fy + s * (y - py))
    for (n, cla, clo, a, b) in data52.DAYS[day]:
        x, y = toP(clo, cla)
        if -20 < x < SC_W + 20 and 100 < y < SC_H + 20:
            col = TM.tcol((a + b) / 2)
            cv2.circle(img, (int(x), int(y)), 6, (255, 255, 255), -1, cv2.LINE_AA)
            cv2.circle(img, (int(x), int(y)), 4, col, -1, cv2.LINE_AA)
    # east wind streaks over the north
    if gi_now in GWIND:
        ts_, tset_, te_, _ = KEYS[gi_now]
        wa = clamp((t - tset_ + 0.3) / 0.6) * (1 - clamp((t - te_) / 0.35))
        if wa > 0: fx_wind(img, t, 0.55 * wa)
    pins = []
    for gi, (g0, g1, names) in enumerate(GROUPS):
        ts, tset, te, _k = KEYS[gi]
        if not names or GDAY[gi] != day or not (tset - 0.3 <= t < te + 0.35): continue
        out = 1 - clamp((t - te) / 0.35)
        big = len(names) <= 2
        offs = tm_place(gi)
        for j, n in enumerate(names):
            if n not in offs: continue
            pin = clamp((t - tset + 0.25 - 0.13 * j) / 0.45)
            if pin <= 0: continue
            _, cla, clo, a, b = CBY[n]
            x, y = toP(clo, cla)
            spr = tm_label(n, big, day); hh, ww = spr.shape[0] - 28, spr.shape[1] - 28
            dx, dy = offs[n]
            best = (x + dx, y + dy, (x + dx - ww / 2, y + dy - hh / 2, x + dx + ww / 2, y + dy + hh / 2))
            pins.append((x, y, best, spr, TM.tcol((a + b) / 2), ease_out_cubic(pin) * out, (t - tset) * 0.9 + j * 0.27))
    for (x, y, best, spr, col, al, ph) in pins:
        bx, by, r = best
        qx = min(max(x, r[0] + 8), r[2] - 8); qy = min(max(y, r[1] + 4), r[3] - 4)
        ov = img.copy(); cv2.line(ov, (int(x), int(y)), (int(qx), int(qy)), (240, 245, 255), 2, cv2.LINE_AA)
        p = ph % 1.0; cv2.circle(ov, (int(x), int(y)), int(9 + 15 * p), col, 2, cv2.LINE_AA)
        img = img * (1 - al * 0.85) + ov * (al * 0.85)
        paste(img, tm_glow(col), x, y, al)
    for (x, y, best, spr, col, al, ph) in pins:
        paste(img, spr, best[0], best[1] - (1 - al) * 14, al)
    m, rim, band = sc_frame()
    img = img * (1 - band[..., None] * 0.92) + np.array([3, 6, 16], np.float32) * band[..., None] * 0.92
    # banners (intro / night)
    for bg in BANNER:
        B0 = KEYS[bg][0]; B1 = KEYS[bg + 1][0]
        if not (B0 <= t < B1 + 0.4): continue
        ia = ease_out_cubic(clamp((t - B0 - 0.1) / 0.6)) * (1 - clamp((t - B1 + 0.1) / 0.5))
        dim = 0.45 * ia
        night = bg != 0
        tint = np.array((4, 8, 24), np.float32) if night else np.array((20, 6, 2), np.float32)
        img = img * (1 - dim) + tint * dim
        yy, xx = np.mgrid[0:SC_H, 0:SC_W].astype(np.float32)
        gw = np.exp(-(((xx - SC_W / 2) / 360) ** 2 + ((yy - 185) / 130) ** 2)) * ia * 0.55
        img = img + gw[..., None] * np.array((255, 110, 30), np.float32) * 0.6
        sc_ = 0.86 + 0.14 * ease_out_back(clamp((t - B0 - 0.1) / 0.7), 1.4) + 0.025 * clamp((t - B0) / 5.5)
        spr = tm_intro(bg)
        if abs(sc_ - 1) > 0.002: spr = cv2.resize(spr, (int(spr.shape[1] * sc_), int(spr.shape[0] * sc_)), interpolation=cv2.INTER_LINEAR)
        paste(img, spr, SC_W / 2, 168, ia)
        sa = ease_out_cubic(clamp((t - B0 - 0.7) / 0.5)) * (1 - clamp((t - B1 + 0.1) / 0.5))
        paste(img, tm_intro_sub(bg), SC_W / 2, 296 + (1 - sa) * 14, sa)
    # header: lands after the intro, and again when the Friday map starts
    hs0 = KEYS[1][0] if day == "thu" else KEYS[min(GCUT)][0]
    hp = ease_out_cubic(clamp((t - hs0 - 0.1) / 0.5))
    hide = 0.0
    for bg in BANNER:
        if bg == 0: continue
        B0 = KEYS[bg][0]; B1 = KEYS[bg + 1][0]
        hide = max(hide, clamp((t - B0) / 0.4) * (1 - clamp((t - B1 + 0.2) / 0.4)))
    paste(img, tm_header(day), SC_W / 2 + (1 - hp) * 60, 56, hp * (1 - hide))
    sw = (t - hs0 - 0.5) / 0.9
    if 0 < sw < 1:
        xx = np.arange(SC_W, dtype=np.float32); cxs = -200 + sw * (SC_W + 400)
        band_ = np.exp(-((xx - cxs) / 60) ** 2)[None, :, None] * 0.35
        img[:104] = img[:104] * (1 - band_) + 255 * band_
    paste(img, tm_legend(), SC_W - 140, SC_H - 46)
    if gi_now in GWIND:
        ts_, tset_, te_, _ = KEYS[gi_now]
        wa = ease_out_cubic(clamp((t - tset_) / 0.5)) * (1 - clamp((t - te_) / 0.35))
        wp = tm_windpill(); paste(img, wp, 20 + wp.shape[1] / 2, SC_H - 46, wa)
    img = img * (1 - rim[..., None] * 0.9) + np.array([255, 150, 90], np.float32) * rim[..., None] * 0.9
    return np.concatenate([np.clip(img, 0, 255), (m * 255)[..., None]], 2).astype(np.float32)
