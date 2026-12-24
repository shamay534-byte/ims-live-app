# --- explainer screen behind him (AI photoreal images + animated overlays)
SC_X0, SC_Y0, SC_W, SC_H = 70, 282, 940, 580
SC_T0, SC_T1 = 8.25, 43.95
SEGS = [
    (8.25, 11.75, 5, "", "plain", []),
    (11.75, 17.2, 4, "", "wind", []),
    (17.2, 24.05, 2, "", "plain", []),
    (24.05, 30.25, 3, "", "plain", []),
    (30.25, 37.4, 6, "", "rain", []),
    (37.4, 43.95, 6, "", "rain", []),
]
DAYINFO = {0: ("היום ומחר", "24-25.12", "שרב חורפי", "כמעט 30 מעלות", 3, (255, 190, 40)),
           1: ("בצפון", "", "רוח מזרחית חזקה", "יובש · לחות נמוכה מאוד", 2, (255, 230, 170)),
           2: ("טיפ", "", "תשקו את העציצים", "ביובש הם מתייבשים מהר יותר מבקיץ", 8, (150, 235, 150)),
           3: ("שבת", "26.12", "לחות מהים, יותר עננים", "אולי טפטוף או גשם מקומי קל", 0, (220, 235, 255)),
           4: ("ראשון-שלישי", "27-29.12", "מערכת גשם", "מראשון בערב · בעיקר שני ושלישי", 7, (150, 222, 255)),
           5: ("החורף חוזר", "", "גשם ברוב הארץ", "מעילים · מטריות · אולי הצפות", 7, (150, 222, 255))}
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
def sc_panel(t):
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
def draw_screen48(F, t):
    if not (SC_T0 - 0.01 <= t <= SC_T1 + 0.35): return
    a = ease_out_cubic(clamp((t - SC_T0) / 0.4)) * (1 - clamp((t - SC_T1) / 0.35))
    if a <= 0.003: return
    sc = 0.93 + 0.07 * ease_out_cubic(clamp((t - SC_T0) / 0.4))
    F.blit(sc_panel(min(t, SC_T1 - 0.01)), SC_X0 + SC_W / 2, SC_Y0 + SC_H / 2, alpha=a, behind=True, scale=sc)
