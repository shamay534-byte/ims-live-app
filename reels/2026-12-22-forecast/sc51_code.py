# --- Thursday max-temperature map screen behind him: camera flies between regions
import tmap50 as TM
SC_X0, SC_Y0, SC_W, SC_H = 70, 278, 940, 580
SC_T0, SC_T1 = 4.25, 39.85
GROUPS = [  # t0, t1, city names
    (4.6, 9.9, ["צאלים", "החרמון"]),
    (9.95, 12.0, ["צאלים", "רביבים", "אופקים", "באר שבע"]),
    (12.0, 14.3, ["ניר עוז", "כיסופים", "בארי", "שדרות"]),
    (14.3, 16.5, ["אשקלון", "נתיבות", "רהט", "אופקים"]),
    (16.5, 19.3, ["צאלים", "רביבים"]),
    (19.3, 23.7, ["מודיעין", "בית שמש", "קריית גת", "אשדוד", "רחובות"]),
    (23.7, 30.5, ["תל אביב", "ראשון לציון", "כפר סבא", "נתניה", "חדרה"]),
    (30.5, 34.3, ["חיפה", "עכו", "נהריה", "עפולה", "נצרת"]),
    (34.3, 37.9, ["צפת", "טבריה", "קריית שמונה", "קצרין", "החרמון"]),
    (37.9, 39.9, ["צאלים", "החרמון"]),
]
FIT = (190, 750, 200, 330)        # target rect inside the panel (above his head)
@functools.lru_cache(None)
def tm_pyr():
    a = np.asarray(Image.open(os.path.join(HERE, "r48", "tmap2.png")).convert("RGB"))
    lv = [a]
    for _ in range(4): lv.append(cv2.pyrDown(lv[-1]))
    return lv
CBY = {c[0]: c for c in TM.CITIES}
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
CAM = []
for gi, (g0, g1, names) in enumerate(GROUPS):
    ov = gi == 0 or gi == len(GROUPS) - 1
    k = _fit(names, ov)
    t_in = g0 if gi == 0 else g0 + 0.0
    CAM.append((t_in + (0 if gi == 0 else 0.9), ) + k)
    CAM.append((g1 - 0.05, ) + k)
CAM[0] = (SC_T0, ) + CAM[0][1:]
def tm_cam(t):
    if t <= CAM[0][0]: return CAM[0][1:]
    for (a, b) in zip(CAM, CAM[1:]):
        if a[0] <= t <= b[0]:
            u = ease_in_out((t - a[0]) / max(1e-6, b[0] - a[0]))
            span = math.exp(math.log(a[3]) + (math.log(b[3]) - math.log(a[3])) * u)
            return (a[1] + (b[1] - a[1]) * u, a[2] + (b[2] - a[2]) * u, span, a[4] + (b[4] - a[4]) * u)
    if t < CAM[0][0]: return CAM[0][1:]
    # between a group end and next group's settle: handled above since list is monotonic
    return CAM[-1][1:]
def tstr(a, b):
    lo, hi = min(a, b), max(a, b)
    return ("%d-%d°" % (lo, hi)) if lo != hi else ("%d°" % lo)
TILT = 0.20
HS = cv2.getPerspectiveTransform(np.float32([[-TILT * SC_W, -40], [SC_W * (1 + TILT), -40], [SC_W, SC_H], [0, SC_H]]),
                                 np.float32([[0, 0], [SC_W, 0], [SC_W, SC_H], [0, SC_H]]))
def hs_pt(u, v):
    p = HS @ np.array([u, v, 1.0]); return p[0] / p[2], p[1] / p[2]
@functools.lru_cache(None)
def tm_label(name, big):
    _, la, lo, a, b = CBY[name]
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
def tm_header():
    W_, H_ = SC_W, 112
    can = Image.new("RGBA", (W_, H_), (0, 0, 0, 0))
    # red slanted tag (right side, RTL first)
    tag = text_layer("חמישי 24.12", 44, 800, fill=(255, 255, 255), pad=0)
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
def sc_panel(t):
    la, lo, span, fy = tm_cam(t)
    px, py = TM.proj(lo, la)
    _, y0 = TM.proj(lo, la + span / 2); _, y1 = TM.proj(lo, la - span / 2)
    s = SC_H / (y1 - y0)
    lv = 0
    while lv < 4 and s * (2 ** lv) < 0.7: lv += 1
    src = tm_pyr()[lv]; k = 2 ** lv; sl = s * k
    A = np.array([[sl, 0, SC_W / 2 - s * px], [0, sl, fy - s * py], [0, 0, 1]], np.float64)
    img = cv2.warpPerspective(src, HS @ A, (SC_W, SC_H), flags=cv2.INTER_LINEAR, borderMode=cv2.BORDER_CONSTANT, borderValue=(6, 18, 40)).astype(np.float32)
    haze, vig = tm_fx()
    img = img * (1 - haze[..., None]) + np.array((40, 70, 110), np.float32) * haze[..., None]
    img *= (1 - vig * 0.55)[..., None]
    def toP(lon, lat):
        x, y = TM.proj(lon, lat); return hs_pt(SC_W / 2 + s * (x - px), fy + s * (y - py))
    # small dots for all cities
    for (n, cla, clo, a, b) in TM.CITIES:
        x, y = toP(clo, cla)
        if -20 < x < SC_W + 20 and 100 < y < SC_H + 20:
            col = TM.tcol((a + b) / 2)
            cv2.circle(img, (int(x), int(y)), 6, (255, 255, 255), -1, cv2.LINE_AA)
            cv2.circle(img, (int(x), int(y)), 4, col, -1, cv2.LINE_AA)
    placed = [(0, 0, SC_W, 104), (300, 340, 640, SC_H), (SC_W - 270, SC_H - 84, SC_W, SC_H)]; pins = []
    for (g0, g1, names) in GROUPS:
        if not (g0 - 0.01 <= t < g1 + 0.3): continue
        out = 1 - clamp((t - g1) / 0.3)
        big = len(names) <= 2
        for j, n in enumerate(names):
            pin = clamp((t - g0 - 0.5 - 0.14 * j) / 0.4)
            _, cla, clo, a, b = CBY[n]
            x, y = toP(clo, cla)
            spr = tm_label(n, big); h, w = spr.shape[:2]; hh, ww = h - 28, w - 28
            best = None
            for (dx, dy) in ((0, -hh / 2 - 30), (ww / 2 + 22, -12), (-ww / 2 - 22, -12), (ww / 2 + 14, -hh / 2 - 18), (-ww / 2 - 14, -hh / 2 - 18), (0, hh / 2 + 22), (ww / 2 + 14, hh / 2 + 10), (-ww / 2 - 14, hh / 2 + 10), (ww * 1.1 + 24, 0), (-ww * 1.1 - 24, 0)):
                r = (x + dx - ww / 2, y + dy - hh / 2, x + dx + ww / 2, y + dy + hh / 2)
                if r[0] < 6 or r[2] > SC_W - 6 or r[1] < 6 or r[3] > SC_H - 6: continue
                if any(not (r[2] + 4 < q[0] or r[0] - 4 > q[2] or r[3] + 4 < q[1] or r[1] - 4 > q[3]) for q in placed): continue
                best = (x + dx, y + dy, r); break
            if best is None: continue
            placed.append(best[2])
            if pin <= 0: continue
            pins.append((x, y, best, spr, TM.tcol((a + b) / 2), ease_out_cubic(pin) * out, (t - g0) * 0.9 + j * 0.27))
    for (x, y, best, spr, col, al, ph) in pins:
        bx, by, r = best
        # leader line from dot to nearest point of card
        qx = min(max(x, r[0] + 8), r[2] - 8); qy = min(max(y, r[1] + 4), r[3] - 4)
        ov = img.copy(); cv2.line(ov, (int(x), int(y)), (int(qx), int(qy)), (240, 245, 255), 2, cv2.LINE_AA)
        p = ph % 1.0; cv2.circle(ov, (int(x), int(y)), int(9 + 15 * p), col, 2, cv2.LINE_AA)
        img = img * (1 - al * 0.85) + ov * (al * 0.85)
        paste(img, tm_glow(col), x, y, al)
    for (x, y, best, spr, col, al, ph) in pins:
        paste(img, spr, best[0], best[1] - (1 - al) * 14, al)
    m, rim, band = sc_frame()
    img = img * (1 - band[..., None] * 0.92) + np.array([3, 6, 16], np.float32) * band[..., None] * 0.92
    hp = ease_out_cubic(clamp((t - SC_T0 - 0.15) / 0.5))
    paste(img, tm_header(), SC_W / 2 + (1 - hp) * 60, 56, hp)
    # one light sweep across the header at intro
    sw = (t - SC_T0 - 0.6) / 0.9
    if 0 < sw < 1:
        xx = np.arange(SC_W, dtype=np.float32); cxs = -200 + sw * (SC_W + 400)
        band_ = np.exp(-((xx - cxs) / 60) ** 2)[None, :, None] * 0.35
        img[:104] = img[:104] * (1 - band_) + 255 * band_
    paste(img, tm_legend(), SC_W - 140, SC_H - 46)
    img = img * (1 - rim[..., None] * 0.9) + np.array([255, 150, 90], np.float32) * rim[..., None] * 0.9
    return np.concatenate([np.clip(img, 0, 255), (m * 255)[..., None]], 2).astype(np.float32)
