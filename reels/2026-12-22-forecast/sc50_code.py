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
FIT = (170, 770, 175, 320)        # target rect inside the panel (above his head)
@functools.lru_cache(None)
def tm_pyr():
    a = np.asarray(Image.open(os.path.join(HERE, "r48", "tmap.png")).convert("RGB"))
    lv = [a]
    for _ in range(4): lv.append(cv2.pyrDown(lv[-1]))
    return lv
CBY = {c[0]: c for c in TM.CITIES}
def _fit(names, overview=False):
    if overview: return (31.35, 35.05, 4.5, 300)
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
@functools.lru_cache(None)
def tm_label(name, big):
    _, la, lo, a, b = CBY[name]
    col = TM.tcol((a + b) / 2)
    tv = text_layer(tstr(a, b), 50 if big else 34, 800, fill=col, pad=0)
    nm = text_layer(name, 30 if big else 22, 700, fill=(255, 255, 255), pad=0)
    w = max(tv.size[0], nm.size[0]) + 30; h = tv.size[1] + nm.size[1] + 18
    can = Image.new("RGBA", (w, h), (0, 0, 0, 0)); d = ImageDraw.Draw(can)
    d.rounded_rectangle((0, 0, w - 1, h - 1), 18, fill=(6, 12, 28, 205), outline=col + (230,), width=3)
    can.alpha_composite(tv, ((w - tv.size[0]) // 2, 6)); can.alpha_composite(nm, ((w - nm.size[0]) // 2, 10 + tv.size[1]))
    return np.asarray(can).astype(np.float32)
@functools.lru_cache(None)
def tm_header():
    im = text_layer("חמישי 24.12 · טמפרטורות מקסימום", 46, 800, fill=(255, 255, 255), pad=0)
    w, h = im.size; W_, H_ = w + 64, h + 24
    g = np.linspace(0, 1, H_)[:, None, None]
    top = np.array([232, 44, 40], np.float32); bot = np.array([168, 18, 28], np.float32)
    rgb = top * (1 - g) + bot * g
    arr = np.concatenate([np.repeat(rgb, W_, 1), np.full((H_, W_, 1), 248, np.float32)], 2)
    arr[:3, :, :3] = (255, 120, 110)            # thin light top edge
    arr[-4:, :, :3] = (110, 8, 16)              # darker bottom edge
    can = Image.fromarray(arr.astype(np.uint8), "RGBA")
    can.alpha_composite(im, (32, 10))
    return np.asarray(can).astype(np.float32)
@functools.lru_cache(None)
def tm_text(txt, size, col):
    return np.asarray(text_layer(txt, size, 800, fill=col, pad=0)).astype(np.float32)
def sc_panel(t):
    la, lo, span, fy = tm_cam(t)
    px, py = TM.proj(lo, la)
    _, y0 = TM.proj(lo, la + span / 2); _, y1 = TM.proj(lo, la - span / 2)
    s = SC_H / (y1 - y0)
    lv = 0
    while lv < 4 and s * (2 ** lv) < 0.55: lv += 1
    src = tm_pyr()[lv]; k = 2 ** lv; sl = s * k
    M = np.float32([[sl, 0, SC_W / 2 - s * px], [0, sl, fy - s * py]])
    img = cv2.warpAffine(src, M, (SC_W, SC_H), flags=cv2.INTER_LINEAR, borderMode=cv2.BORDER_CONSTANT, borderValue=(8, 26, 54)).astype(np.float32)
    def toP(lon, lat):
        x, y = TM.proj(lon, lat); return SC_W / 2 + s * (x - px), fy + s * (y - py)
    # all city dots
    for (n, cla, clo, a, b) in TM.CITIES:
        x, y = toP(clo, cla)
        if -20 < x < SC_W + 20 and -20 < y < SC_H + 20:
            col = TM.tcol((a + b) / 2)
            cv2.circle(img, (int(x), int(y)), 9, (255, 255, 255), -1, cv2.LINE_AA)
            cv2.circle(img, (int(x), int(y)), 6, col, -1, cv2.LINE_AA)
    # active group labels (greedy placement, avoiding each other, the header and his head)
    placed = [(0, 0, SC_W, 100), (310, 345, 630, SC_H)]; rings_ = []; labs_ = []
    for (g0, g1, names) in GROUPS:
        if not (g0 - 0.01 <= t < g1 + 0.3): continue
        out = 1 - clamp((t - g1) / 0.3)
        big = len(names) <= 2
        for j, n in enumerate(names):
            pin = clamp((t - g0 - 0.5 - 0.14 * j) / 0.35)
            _, cla, clo, a, b = CBY[n]
            x, y = toP(clo, cla)
            spr = tm_label(n, big); h, w = spr.shape[:2]
            best = None
            for (dx, dy) in ((0, -h / 2 - 16), (w / 2 + 16, 0), (-w / 2 - 16, 0), (w / 2 + 10, -h / 2 - 10), (-w / 2 - 10, -h / 2 - 10), (0, h / 2 + 16), (w / 2 + 10, h / 2 + 6), (-w / 2 - 10, h / 2 + 6), (w * 1.1 + 20, 0), (-w * 1.1 - 20, 0), (w + 20, -h / 2), (-w - 20, -h / 2)):
                bx0, by0 = x + dx - w / 2, y + dy - h / 2
                r = (bx0, by0, bx0 + w, by0 + h)
                if r[0] < 6 or r[2] > SC_W - 6 or r[1] < 6 or r[3] > SC_H - 6: continue
                if any(not (r[2] < q[0] or r[0] > q[2] or r[3] < q[1] or r[1] > q[3]) for q in placed): continue
                best = (x + dx, y + dy, r); break
            if best is None: continue
            placed.append(best[2])
            if pin <= 0: continue
            ph = ((t - g0) * 1.2 + j * 0.3) % 1.0
            rings_.append((x, y, ph, TM.tcol((a + b) / 2)))
            labs_.append((spr, best[0], best[1] - (1 - ease_out_cubic(pin)) * 14, ease_out_cubic(pin) * out))
    for (x, y, ph, col) in rings_:
        r_ = int(10 + 14 * ph); al = 1 - ph
        ov = img.copy(); cv2.circle(ov, (int(x), int(y)), r_, col, 2, cv2.LINE_AA)
        img = img * (1 - al) + ov * al
    for (spr, x, y, al) in labs_:
        paste(img, spr, x, y, al)
    m, rim, band = sc_frame()
    img = img * (1 - band[..., None] * 0.9) + np.array([4, 10, 26], np.float32) * band[..., None] * 0.9
    paste(img, tm_header(), SC_W / 2, 54)
    img = img * (1 - rim[..., None] * 0.9) + np.array([140, 205, 255], np.float32) * rim[..., None] * 0.9
    return np.concatenate([np.clip(img, 0, 255), (m * 255)[..., None]], 2).astype(np.float32)
