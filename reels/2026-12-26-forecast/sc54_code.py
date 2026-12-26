# --- explainer screen behind him (AI photoreal images + animated overlays)
SC_X0, SC_Y0, SC_W, SC_H = 70, 282, 940, 580
SC_T0, SC_T1 = 9.25, 47.85
DSC_T0 = 36.0
SEGS = [(36.0, 40.3, 3, "", "plain", []), (40.3, 42.2, 0, "", "plain", []), (42.2, 47.85, 8, "", "night", [])]
DAYINFO = {0: ("שלישי-רביעי", "29-30.12", "עדיין אווירת חורף", "גשם מדי פעם · הפוגות עם שמש", 9, (150, 222, 255)),
 1: ("חמישי", "31.12", "הגשם מסתיים", "", 5, (255, 214, 90)),
 2: ("ליל השנה החדשה", "", "קר אבל יבש", "אין בעיה לחגוג בחוץ", 10, (255, 214, 90))}
@functools.lru_cache(None)
def day_lines(k):
    import title_sketches3 as TS3
    day, date, c1, c2, ic, col = DAYINFO[k]
    out = [TS3.styled(day, 118 if len(day) < 6 else 96, fill=col, stroke=12)]
    out.append(TS3.styled(date, 66, stroke=8) if date else None)
    def fitw(x, w):
        k_ = min(1.0, w / x.shape[1]); return cv2.resize(x, (int(x.shape[1] * k_), int(x.shape[0] * k_)), interpolation=cv2.INTER_AREA)
    out.append(fitw(TS3.styled(c1, 62, fill=(255, 255, 255), stroke=8), 520))
    out.append(fitw(sc_text(c2, 34, (255, 255, 255)), 560) if c2 else None)
    return out
@functools.lru_cache(None)
def day_lines2(k):
    import title_sketches3 as TS3
    day, date, c1, c2, ic, col = DAYINFO[k]
    def fitw(x, w):
        k_ = min(1.0, w / x.shape[1]); return cv2.resize(x, (int(x.shape[1] * k_), int(x.shape[0] * k_)), interpolation=cv2.INTER_AREA)
    out = [fitw(TS3.styled(day + (" " + date if date else ""), 100, fill=col, stroke=11), 620)]
    out.append(fitw(TS3.styled(c1, 58, fill=(255, 255, 255), stroke=8), 620))
    out.append(fitw(sc_text(c2, 30, (255, 255, 255)), 620) if c2 else None)
    return out
@functools.lru_cache(None)
def sc_dicon(ic, size):
    im = Image.open(os.path.join(HERE, "r44", "ic", "ic%d.png" % ic)).convert("RGBA")
    al = np.asarray(im)[..., 3]; ys, xs = np.where(al > 12); im = im.crop((xs.min(), ys.min(), xs.max() + 1, ys.max() + 1))
    s_ = size / max(im.size); im = im.resize((int(im.size[0] * s_), int(im.size[1] * s_)), Image.LANCZOS)
    return np.asarray(im).astype(np.float32)
def paste_r(dst, spr, xr, cy, a=1.0):
    paste(dst, spr, xr - spr.shape[1] / 2, cy, a)
@functools.lru_cache(None)
def sc_img(k):
    im = Image.open(os.path.join(HERE, "r47", "sc", "s%d.png" % k)).convert("RGB")
    w, h = im.size; ch = int(w * SC_H / SC_W)
    im = im.crop((0, 0, w, ch)) if ch <= h else im
    im = im.resize((int(SC_W * 1.14), int(SC_H * 1.14)), Image.LANCZOS)
    return np.asarray(im).astype(np.float32)
def sc_kb(k, u):
    a = sc_img(k); s = 1.0 + 0.11 * u
    # zoom in slowly toward upper-centre
    h, w = a.shape[:2]; cw, ch = SC_W * 1.14 / s, SC_H * 1.14 / s
    x0 = (w - cw) / 2; y0 = (h - ch) * 0.35
    M = np.float32([[SC_W / cw, 0, -x0 * SC_W / cw], [0, SC_H / ch, -y0 * SC_H / ch]])
    return cv2.warpAffine(a, M, (SC_W, SC_H), flags=cv2.INTER_LINEAR, borderMode=cv2.BORDER_REFLECT)
@functools.lru_cache(None)
def sc_text(txt, size, col, bg=True):
    im = text_layer(txt, size, 800, fill=col, pad=0)
    if not bg: return np.asarray(im).astype(np.float32)
    w, h = im.size; can = Image.new("RGBA", (w + 44, h + 22), (0, 0, 0, 0))
    ImageDraw.Draw(can).rounded_rectangle((0, 0, w + 43, h + 21), (h + 22) // 2, fill=(6, 14, 34, 175), outline=col + (200,), width=3)
    can.alpha_composite(im, (22, 8))
    return np.asarray(can).astype(np.float32)
@functools.lru_cache(None)
def sc_frame():
    m = Image.new("L", (SC_W, SC_H), 0); ImageDraw.Draw(m).rounded_rectangle((0, 0, SC_W - 1, SC_H - 1), 30, fill=255)
    rim = Image.new("L", (SC_W, SC_H), 0); ImageDraw.Draw(rim).rounded_rectangle((0, 0, SC_W - 1, SC_H - 1), 30, outline=255, width=4)
    yy = np.arange(SC_H, dtype=np.float32)[:, None]
    band = np.clip(1 - yy / 150, 0, 1) ** 1.3 * 0.78
    return np.asarray(m).astype(np.float32) / 255, np.asarray(rim).astype(np.float32) / 255, band
def paste(dst, spr, cx, cy, a=1.0):
    h, w = spr.shape[:2]; x0 = int(cx - w / 2); y0 = int(cy - h / 2)
    xa, ya = max(0, x0), max(0, y0); xb, yb = min(dst.shape[1], x0 + w), min(dst.shape[0], y0 + h)
    if xb <= xa or yb <= ya: return
    s = spr[ya - y0:yb - y0, xa - x0:xb - x0]; al = s[..., 3:4] / 255 * a
    dst[ya:yb, xa:xb] = dst[ya:yb, xa:xb] * (1 - al) + s[..., :3] * al
def glow_lines(img, lines, col, width, blur, gain):
    lay = np.zeros(img.shape[:2], np.float32)
    for (p, q, v) in lines:
        cv2.line(lay, (int(p[0]), int(p[1])), (int(q[0]), int(q[1])), float(v), width, cv2.LINE_AA)
    g = cv2.GaussianBlur(lay, (0, 0), blur) * 2.2 + lay
    img += np.clip(g, 0, 1.5)[..., None] * np.array(col, np.float32) * gain
def fx_wind(img, t, strength=1.0):
    lines = []
    for j in range(8):
        y = 150 + j * 52 + 10 * math.sin(j * 1.7)
        for n in range(3):
            ph = ((t * 0.42 + j * 0.37 + n / 3) % 1.0)
            x = 930 - ph * 640
            fade = math.sin(ph * math.pi)
            for s_ in range(10):
                x1 = x + s_ * 9; x2 = x1 + 9
                yy = lambda xx: y + 14 * math.sin(xx / 90 + j)
                lines.append(((x1, yy(x1)), (x2, yy(x2)), fade * (1 - s_ / 10) * strength))
    glow_lines(img, lines, (255, 236, 200), 3, 5, 0.9)
    # arrow heads leading each streak group
def fx_rad(img, t):
    lines = []
    for side in (0, 1):
        for j in range(6):
            x0 = (90 + j * 52) if side == 0 else (560 + j * 58)
            for n in range(2):
                ph = (t * 0.33 + j * 0.21 + n * 0.5) % 1.0
                if side == 0:   # up to the cloud base (~y 250) and back down
                    yb = 470; ytop = 250
                    yh = yb - (yb - ytop) * (ph * 2 if ph < 0.5 else 2 - ph * 2)
                    fade = 1.0 if ph < 0.9 else (1 - ph) * 10
                else:           # escapes up to space
                    yb = 470; yh = yb - ph * 520; fade = 1 - ph
                for s_ in range(14):
                    y1 = yh + s_ * 7 * (1 if (side == 1 or ph < 0.5) else -1); y2 = y1 + 7 * (1 if (side == 1 or ph < 0.5) else -1)
                    xw = lambda yy: x0 + 9 * math.sin(yy / 18 + j)
                    lines.append(((xw(y1), y1), (xw(y2), y2), fade * (1 - s_ / 14)))
    glow_lines(img, lines, (255, 150, 60), 3, 6, 1.0)
def day_panel(t):
    k = max(i for i, s in enumerate(SEGS) if t >= s[0] - 1e-6) if t >= SEGS[0][0] else 0
    t0, t1, im, hdr, kind, labs = SEGS[k]
    # image group start (same image continues the Ken Burns)
    g = k
    while g > 0 and SEGS[g - 1][2] == im: g -= 1
    gt0 = SEGS[g][0]; gt1 = t1; j = k
    while j + 1 < len(SEGS) and SEGS[j + 1][2] == im: j += 1; gt1 = SEGS[j][1]
    img = sc_kb(im, clamp((t - gt0) / max(1, gt1 - gt0)))
    if g > 0 and t - gt0 < 0.45:
        pim = SEGS[g - 1][2]; prev = sc_kb(pim, 1.0); a = ease_in_out((t - gt0) / 0.45)
        img = prev * (1 - a) + img * a
    img = img.copy()
    if kind == "night":
        tw = 0.5 + 0.5 * math.sin(t * 3)
        img = img * (0.95 + 0.05 * tw)
    if kind in ("wind",):
        fx_wind(img, t)
    if kind == "sea":
        fx_wind(img, t, 0.8)
        yy, xx = np.mgrid[0:SC_H, 0:SC_W].astype(np.float32)
        d = ((xx - 150) / 260) ** 2 + ((yy - 330) / 300) ** 2
        warm = np.clip(1 - d, 0, 1) * 0.45 * (1 - 0.7 * clamp((t - 23.0) / 3.0))
        img += warm[..., None] * (np.array([255, 150, 60], np.float32) - img) * 0.9
    if kind == "frost":
        fx_wind(img, t, 0.6)
        yy, xx = np.mgrid[0:SC_H, 0:SC_W].astype(np.float32)
        d = ((xx - 440) / 200) ** 2 + ((yy - 330) / 290) ** 2
        cold = np.clip(1 - d, 0, 1) * 0.55 * ease_in_out((t - 26.4) / 1.6)
        img += cold[..., None] * (np.array([140, 210, 255], np.float32) - img)
    if kind == "rad":
        fx_rad(img, t)
    if False:
        sh = (np.sin(np.arange(SC_H, dtype=np.float32)[:, None] / 7 + t * 9) * 1.6).astype(np.float32)
        mx = (np.arange(SC_W, dtype=np.float32)[None, :] + sh * (np.arange(SC_H)[:, None] > 300)).astype(np.float32)
        my = np.repeat(np.arange(SC_H, dtype=np.float32)[:, None], SC_W, 1)
        img = cv2.remap(img, mx, my, cv2.INTER_LINEAR, borderMode=cv2.BORDER_REFLECT)
    if kind == "rain":
        lay = np.zeros((SC_H, SC_W), np.float32); rng = np.random.RandomState(7)
        for q in range(110):
            x0 = rng.rand() * SC_W; sp = 600 + rng.rand() * 300; y = (rng.rand() * SC_H + t * sp) % SC_H
            cv2.line(lay, (int(x0), int(y)), (int(x0 - 6), int(y + 26)), 0.5 + 0.5 * rng.rand(), 1, cv2.LINE_AA)
        img += lay[..., None] * (255 - img) * 0.45 * clamp((t - 30.35) / 0.6)
    img = np.clip(img, 0, 255)
    m, rim, band = sc_frame()
    img = img * (1 - band[..., None]) + np.array([4, 10, 26], np.float32) * band[..., None]
    # header (crossfade on change)
    ha = ease_out_cubic((t - t0) / 0.35) if k > 0 and SEGS[k - 1][3] != hdr else 1.0
    if ha < 1 and k > 0 and SEGS[k - 1][3]: paste(img, sc_text(SEGS[k - 1][3], 54, (255, 255, 255), False), SC_W / 2, 58, 1 - ha)
    if hdr: paste(img, sc_text(hdr, 54, (255, 255, 255), False), SC_W / 2, 58 + (1 - ha) * 14, ha)
    newlab = k == 0 or SEGS[k - 1][5] != labs
    la = ease_out_cubic((t - t0 - 0.15) / 0.4) if newlab else 1.0
    for (tx, x, y, col) in labs:
        paste(img, sc_text(tx, 34 if kind == "rad" else 40, col), x, y + (1 - la) * 20, la)
    if k in DAYINFO:
        da = ease_out_cubic((t - t0) / 0.4)
        yy = np.arange(SC_H, dtype=np.float32)[:, None]
        band2 = (np.clip(1 - yy / 300, 0, 1) ** 1.1 * 0.62 * da)[..., None]
        img = img * (1 - band2) + np.array([4, 10, 26], np.float32) * band2
        L = day_lines2(k); xr = 905; sl = (1 - da) * 40
        y = 22 + L[0].shape[0] / 2
        paste_r(img, L[0], xr + sl, y, da); y += L[0].shape[0] / 2 - 14
        paste_r(img, L[1], xr + sl, y + L[1].shape[0] / 2, da); y += L[1].shape[0] - 6
        if L[2] is not None: paste_r(img, L[2], xr + sl, y + L[2].shape[0] / 2, da)
        ic = DAYINFO[k][4]; pop = 0.6 + 0.4 * ease_out_back(clamp((t - t0) / 0.5), 1.6)
        spr = sc_dicon(ic, int(210 * pop))
        paste(img, spr, 140, 125 + math.sin(t * 2.0) * 6, da)
    img = img * (1 - rim[..., None] * 0.9) + np.array([140, 205, 255], np.float32) * rim[..., None] * 0.9
    out = np.concatenate([img, (m * 255)[..., None]], 2).astype(np.float32)
    return out
# --- ICON-IL (IMS) rain forecast map behind him: dark relief base, hourly rain re-coloured, tilted camera
import tmap50 as TM
MAP_T0, MAP_T1 = 9.25, 36.0
RUN0 = (2026, 12, 26, 0)                     # ICON-IL 00Z 26.12, local = UTC+2
STEPK = [(9.25, 43.0), (12.4, 48.0), (21.5, 55.0), (26.6, 57.0), (30.1, 61.0), (35.95, 72.0)]
CAMK = [(9.25, (32.88, 35.35, 1.30)), (12.5, (32.88, 35.35, 1.30)), (15.0, (32.52, 35.12, 1.75)), (26.4, (32.40, 35.08, 1.85)),
        (28.4, (31.95, 35.0, 1.80)), (30.3, (31.95, 35.0, 1.80)), (32.6, (31.45, 34.98, 2.75)), (36.0, (31.40, 34.98, 2.85))]
GUST_T = (21.6, 26.55)
RCITIES = [("חיפה", 32.80, 34.99), ("טבריה", 32.79, 35.53), ("קריית שמונה", 33.21, 35.57), ("נתניה", 32.33, 34.86), ("תל אביב", 32.08, 34.78),
           ("ירושלים", 31.77, 35.21), ("אשקלון", 31.67, 34.57), ("באר שבע", 31.25, 34.79), ("דימונה", 31.07, 35.03), ("אילת", 29.56, 34.95)]
DAYN = ["ראשון", "שני", "שלישי", "רביעי", "חמישי", "שישי", "שבת"]
def step_at(t):
    return float(np.interp(t, [a for a, b in STEPK], [b for a, b in STEPK]))
def step_local(s):
    import datetime as _dt
    d = _dt.datetime(*RUN0) + _dt.timedelta(hours=s + 2)
    return d
def smooth5(x): x = clamp(x); return x * x * x * (x * (6 * x - 15) + 10)
def r_cam(t):
    for (a, ka), (b, kb) in zip(CAMK, CAMK[1:]):
        if t <= b:
            u = smooth5((t - a) / max(1e-3, b - a)); return tuple(ka[i] + (kb[i] - ka[i]) * u for i in range(3))
    return CAMK[-1][1]
@functools.lru_cache(1)
def r_pyr():
    a = np.asarray(Image.open(os.path.join(HERE, "r51", "rbase.png")).convert("RGB")).astype(np.float32)
    a = a * 0.80
    lv = [a.astype(np.uint8)]
    for _ in range(4): lv.append(cv2.pyrDown(lv[-1]))
    return lv
RDS = 4                                      # rain layer is built at 1/4 of the base resolution
@functools.lru_cache(1)
def r_grid():
    a = np.fromfile(os.path.join(HERE, "r51", "icon", "tp.bin"), "<i2").reshape(91, 281, 201).astype(np.float32) * 0.01
    w, h = TM.W // RDS, TM.H // RDS
    xs = (np.arange(w, dtype=np.float32) + 0.5) * RDS; ys = (np.arange(h, dtype=np.float32) + 0.5) * RDS
    lon = TM.LON0 + xs / TM.W * (TM.LON1 - TM.LON0)
    myv = TM.my(TM.LAT1) - ys / TM.H * (TM.my(TM.LAT1) - TM.my(TM.LAT0)); lat = np.degrees(2 * np.arctan(np.exp(myv)) - np.pi / 2)
    gx = ((lon - 32.0) / 0.025).astype(np.float32); gy = ((36.0 - lat) / 0.025).astype(np.float32)
    mx, my_ = np.meshgrid(gx, gy)
    inside = ((mx >= 0) & (mx <= 200) & (my_ >= 0) & (my_ <= 280)).astype(np.float32)
    edge = np.minimum.reduce([mx, 200 - mx, my_, 280 - my_]); fade = np.clip(edge / 12, 0, 1) * inside
    return a, mx, my_, fade
@functools.lru_cache(8)
def r_step(s):
    a, mx, my_, fade = r_grid()
    g = cv2.GaussianBlur(a[min(90, max(0, s))], (0, 0), 0.9)
    return cv2.remap(g, mx, my_, cv2.INTER_CUBIC, borderMode=cv2.BORDER_CONSTANT, borderValue=0) * fade
RST = [(0.08, (120, 200, 255), 0.0), (0.25, (110, 195, 255), 0.42), (0.7, (50, 150, 255), 0.62), (1.5, (35, 95, 240), 0.72),
       (3.0, (40, 205, 120), 0.78), (6.0, (250, 225, 40), 0.84), (11.0, (255, 140, 25), 0.88), (20.0, (235, 35, 60), 0.92)]
@functools.lru_cache(1)
def r_lut():
    v = np.linspace(-1.3, 1.4, 512)                   # log10 mm/h
    xs = [math.log10(a) for a, c, al in RST]
    rgb = np.stack([np.interp(v, xs, [c[i] for a, c, al in RST]) for i in range(3)], 1).astype(np.float32)
    al = np.interp(v, xs, [al for a, c, al in RST]).astype(np.float32)
    return rgb, al
def r_field(t):
    s = step_at(t); s0 = int(math.floor(s)); f = s - s0
    return r_step(s0) * (1 - f) + r_step(s0 + 1) * f
TILT = 0.18
RHS = cv2.getPerspectiveTransform(np.float32([[-TILT * SC_W, -30], [SC_W * (1 + TILT), -30], [SC_W, SC_H], [0, SC_H]]),
                                  np.float32([[0, 0], [SC_W, 0], [SC_W, SC_H], [0, SC_H]]))
FOCUS_Y = 300
def r_view(t):
    la, lo, span = r_cam(t)
    px, py = TM.proj(lo, la)
    _, y0 = TM.proj(lo, la + span / 2); _, y1 = TM.proj(lo, la - span / 2)
    s = SC_H / (y1 - y0)
    return px, py, s
def r_toP(t):
    px, py, s = r_view(t)
    def f(lon, lat):
        x, y = TM.proj(lon, lat); p = RHS @ np.array([SC_W / 2 + s * (x - px), FOCUS_Y + s * (y - py), 1.0]); return p[0] / p[2], p[1] / p[2]
    return f
@functools.lru_cache(None)
def r_txt(txt, size, col=(255, 255, 255), weight=800, stroke=5):
    return np.asarray(text_layer(txt, size, weight, fill=col, stroke=stroke, stroke_fill=(6, 10, 24), pad=6)).astype(np.float32)
@functools.lru_cache(None)
def r_header():
    import title_sketches3 as TS3
    a = TS3.styled("צפי הגשם", 66, fill=(255, 255, 255), stroke=7)
    b = r_txt("מודל ICON · השירות המטאורולוגי", 24, (170, 215, 255), 700, 3)
    return a, b
@functools.lru_cache(None)
def r_chip(day, hh):
    w, h = 350, 92
    can = Image.new("RGBA", (w, h), (0, 0, 0, 0)); d = ImageDraw.Draw(can)
    d.polygon([(14, 0), (w, 0), (w - 14, h), (0, h)], fill=(10, 18, 40, 225))
    d.polygon([(14, 0), (w, 0), (w - 3, 10), (11, 10)], fill=(70, 160, 255, 255))
    a = text_layer(day, 34, 800, fill=(150, 215, 255), pad=0); b = text_layer(hh, 44, 800, fill=(255, 255, 255), pad=0)
    can.alpha_composite(b, (30, 28)); can.alpha_composite(a, (w - 30 - a.size[0], 34))
    return np.asarray(can).astype(np.float32)
@functools.lru_cache(1)
def r_legend():
    w, h = 220, 70
    can = Image.new("RGBA", (w, h), (0, 0, 0, 0)); d = ImageDraw.Draw(can)
    d.rounded_rectangle((0, 0, w - 1, h - 1), 12, fill=(8, 12, 26, 205))
    rgb, al = r_lut(); bw = w - 40
    bar = np.zeros((12, bw, 4), np.uint8)
    idx = np.linspace(60, 511, bw).astype(int); bar[..., :3] = rgb[idx][None]; bar[..., 3] = 255
    can.alpha_composite(Image.fromarray(bar, "RGBA"), (20, 12))
    a = text_layer("חלש", 20, 700, fill=(150, 200, 255), pad=0); b = text_layer("חזק", 20, 700, fill=(255, 120, 90), pad=0)
    m = text_layer("מ״מ לשעה", 17, 700, fill=(160, 175, 200), pad=0)
    can.alpha_composite(b, (20, 34)); can.alpha_composite(a, (w - 20 - a.size[0], 34)); can.alpha_composite(m, ((w - m.size[0]) // 2, 40))
    return np.asarray(can).astype(np.float32)
@functools.lru_cache(1)
def r_gust():
    import title_sketches3 as TS3
    a = TS3.styled("משבי רוח עד 90 קמ״ש", 64, fill=(255, 214, 60), stroke=7)
    b = TS3.styled("לקשור חפצים במרפסות", 40, fill=(255, 255, 255), stroke=5)
    ic = sc_dicon(2, 120)
    return a, b, ic
@functools.lru_cache(1)
def r_vig():
    yy, xx = np.mgrid[0:SC_H, 0:SC_W].astype(np.float32)
    haze = np.clip(1 - yy / (SC_H * 0.5), 0, 1) ** 1.7 * 0.35
    vig = np.clip(((xx / SC_W - 0.5) ** 2 * 1.5 + (yy / SC_H - 0.6) ** 2 * 1.1), 0, 1)
    return haze, vig
def r_streaks(img, t, st):
    lines = []
    for j in range(9):
        y = 150 + j * 46 + 10 * math.sin(j * 1.7)
        for n in range(3):
            ph = ((t * 0.55 + j * 0.37 + n / 3) % 1.0); x = 10 + ph * 700; fade = math.sin(ph * math.pi)
            for s_ in range(10):
                x1 = x - s_ * 9; x2 = x1 - 9
                yy = lambda xx: y + 12 * math.sin(xx / 90 + j) - (xx - 10) * 0.10
                lines.append(((x1, yy(x1)), (x2, yy(x2)), fade * (1 - s_ / 10) * st))
    glow_lines(img, lines, (225, 240, 255), 3, 5, 0.8)
def rain_panel(t):
    px, py, s = r_view(t)
    lvf = min(3.999, max(0.0, math.log2(0.75 / s))) if s < 0.75 else 0.0
    l0 = int(lvf); fr = lvf - l0
    def warp(src, k):
        A = np.array([[s * k, 0, SC_W / 2 - s * px], [0, s * k, FOCUS_Y - s * py], [0, 0, 1]], np.float64)
        return cv2.warpPerspective(src, RHS @ A, (SC_W, SC_H), flags=cv2.INTER_LINEAR, borderMode=cv2.BORDER_CONSTANT, borderValue=(5, 14, 32))
    img = warp(r_pyr()[l0], 2 ** l0).astype(np.float32)
    if fr > 0.02 and l0 < 4: img = img * (1 - fr) + warp(r_pyr()[l0 + 1], 2 ** (l0 + 1)).astype(np.float32) * fr
    # rain
    R = warp(r_field(t).astype(np.float32), RDS)
    lv = np.clip((np.log10(np.maximum(R, 1e-3)) + 1.3) / 2.7 * 511, 0, 511).astype(np.int32)
    rgb, al = r_lut(); A_ = al[lv] * (R > 0.06)
    A_ = cv2.GaussianBlur(A_, (0, 0), 1.2)
    C = rgb[lv]
    # subtle inner glow on heavy cells
    hv = cv2.GaussianBlur(np.clip((R - 2.5) / 8, 0, 1), (0, 0), 9)
    img = img * (1 - A_[..., None]) + C * A_[..., None]
    img += hv[..., None] * np.array((80, 60, 30), np.float32) * 0.6
    haze, vig = r_vig()
    img = img * (1 - haze[..., None]) + np.array((30, 55, 95), np.float32) * haze[..., None]
    img *= (1 - vig * 0.5)[..., None]
    # cities
    toP = r_toP(t)
    for (n, la, lo) in RCITIES:
        x, y = toP(lo, la)
        if not (20 < x < SC_W - 20 and 175 < y < SC_H - 10): continue
        cv2.circle(img, (int(x), int(y)), 6, (255, 255, 255), -1, cv2.LINE_AA)
        cv2.circle(img, (int(x), int(y)), 3, (20, 30, 60), -1, cv2.LINE_AA)
        lab = r_txt(n, 28, (255, 255, 255), 800, 5)
        left = lo < 35.1 and n not in ("ירושלים", "דימונה")
        paste(img, lab, x - 10 - lab.shape[1] / 2 if left else x + 10 + lab.shape[1] / 2, y, 1.0)
    # gust overlay
    ga = ease_out_cubic(clamp((t - GUST_T[0]) / 0.5)) * (1 - clamp((t - GUST_T[1]) / 0.4))
    if ga > 0: r_streaks(img, t, 0.75 * ga)
    m, rim, band = sc_frame()
    img = img * (1 - band[..., None] * 0.92) + np.array([3, 6, 16], np.float32) * band[..., None] * 0.92
    # header (right) + time chip (left) + progress bar
    ha = ease_out_cubic(clamp((t - MAP_T0 - 0.15) / 0.5))
    a, b = r_header()
    paste_r(img, a, 912 + (1 - ha) * 50, 20 + a.shape[0] / 2, ha); paste_r(img, b, 908 + (1 - ha) * 50, 18 + a.shape[0] + b.shape[0] / 2 - 6, ha)
    d = step_local(int(round(step_at(t))))
    chip = r_chip("%s %d.12" % (DAYN[(d.weekday() + 1) % 7], d.day), "%02d:00" % d.hour)
    paste(img, chip, 24 + chip.shape[1] / 2, 62, ha)
    # timeline bar: Sun 20:00 .. Tue 02:00
    u = clamp((step_at(t) - 42) / (72 - 42)); bx0, bx1, by = 40, 900, 136
    ov = img.copy()
    cv2.line(ov, (bx0, by), (bx1, by), (90, 110, 150), 4, cv2.LINE_AA)
    cv2.line(ov, (bx1, by), (int(bx1 - (bx1 - bx0) * u), by), (90, 190, 255), 4, cv2.LINE_AA)
    for sstep, nm in ((46, "שני"), (70, "שלישי")):
        xx_ = int(bx1 - (bx1 - bx0) * (sstep - 42) / 30); cv2.line(ov, (xx_, by - 8), (xx_, by + 8), (200, 215, 240), 2, cv2.LINE_AA)
        tl = r_txt(nm, 20, (200, 215, 240), 700, 3); paste(ov, tl, xx_ - 6 - tl.shape[1] / 2, by + 16)
    cv2.circle(ov, (int(bx1 - (bx1 - bx0) * u), by), 8, (255, 255, 255), -1, cv2.LINE_AA)
    img = img * (1 - 0.95 * ha) + ov * (0.95 * ha)
    paste(img, r_legend(), SC_W - 20 - 110, SC_H - 48, ha)
    if ga > 0:
        gA, gB, gI = r_gust(); sc_ = 0.85 + 0.15 * ease_out_back(clamp((t - GUST_T[0]) / 0.6), 1.5)
        gA2 = cv2.resize(gA, (int(gA.shape[1] * sc_), int(gA.shape[0] * sc_)), interpolation=cv2.INTER_LINEAR)
        yy = np.arange(SC_H, dtype=np.float32)[:, None]
        dim = (np.exp(-((yy - 225) / 90) ** 2) * 0.55 * ga)[..., None]
        img = img * (1 - dim) + np.array((4, 8, 22), np.float32) * dim
        paste(img, gA2, SC_W / 2 + 40, 205, ga); paste(img, gB, SC_W / 2 + 40, 272 + (1 - ga) * 12, ga)
        paste(img, gI, SC_W / 2 + 40 - gA2.shape[1] / 2 - 80, 222 + math.sin(t * 2.4) * 5, ga)
    img = img * (1 - rim[..., None] * 0.9) + np.array([140, 205, 255], np.float32) * rim[..., None] * 0.9
    return np.concatenate([np.clip(img, 0, 255), (m * 255)[..., None]], 2).astype(np.float32)

def draw_screen48(F, t):
    if not (SC_T0 - 0.01 <= t <= SC_T1 + 0.35): return
    a = ease_out_cubic(clamp((t - SC_T0) / 0.4)) * (1 - clamp((t - SC_T1) / 0.35))
    if a <= 0.003: return
    sc = 0.93 + 0.07 * ease_out_cubic(clamp((t - SC_T0) / 0.4))
    tt = min(t, SC_T1 - 0.01)
    if tt < DSC_T0: P = rain_panel(tt)
    else:
        P = day_panel(tt)
        if tt < DSC_T0 + 0.5:
            u = ease_in_out((tt - DSC_T0) / 0.5); P = rain_panel(DSC_T0 - 0.01) * (1 - u) + P * u
    F.blit(P, SC_X0 + SC_W / 2, SC_Y0 + SC_H / 2, alpha=a, behind=True, scale=sc)
