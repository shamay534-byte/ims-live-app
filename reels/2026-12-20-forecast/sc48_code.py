# --- explainer screen behind him (AI photoreal images + animated overlays)
SC_X0, SC_Y0, SC_W, SC_H = 70, 282, 940, 580
SC_T0, SC_T1 = 8.92, 60.05
SEGS = [  # t0, t1, image, header, kind, labels [(text, x, y, colour)]
    (8.92, 14.12, 0, "למה כל כך קר בלילה ובבוקר?", "night", [("ימים שמשיים", 170, 170, (255, 214, 90)), ("לילות קפואים", 770, 170, (150, 222, 255))]),
    (14.12, 20.58, 1, "הרוח הפכה למזרחית", "wind", [("היבשה", 790, 175, (255, 214, 150)), ("הים התיכון", 150, 175, (150, 222, 255))]),
    (20.58, 26.38, 1, "אוויר יבש · לחות נמוכה", "sea", [("הים עדיין חמים", 160, 175, (255, 190, 120)), ("אוויר יבש", 790, 175, (255, 214, 150))]),
    (26.38, 30.55, 1, "הטמפרטורה צונחת בלילה", "frost", [("חוף ושפלה", 470, 175, (150, 222, 255))]),
    (30.55, 33.75, 2, "עננים מול שמיים בהירים", "rad", [("עננים: החום נשאר", 215, 175, (255, 190, 120)), ("שמיים בהירים: החום בורח", 715, 175, (150, 222, 255))]),
    (33.75, 36.35, 2, "התקררות קרינתית", "rad", [("עננים: החום נשאר", 215, 175, (255, 190, 120)), ("שמיים בהירים: החום בורח", 715, 175, (150, 222, 255))]),
    (36.35, 39.88, 3, "הימים מתחממים · הלילות קרים", "daynight", [("יום חמים", 200, 175, (255, 214, 90)), ("לילה קר", 740, 175, (150, 222, 255))]),
    (39.88, 47.2, 4, "", "heat", []),
    (47.2, 51.5, 1, "צפון והרים: רוח מזרחית מציקה", "wind", [("צפון והרים", 560, 175, (255, 214, 150))]),
    (51.5, 54.35, 4, "", "plain", []),
    (54.35, 57.08, 5, "", "plain", []),
    (57.08, 60.05, 5, "", "rain", []),
]
DAYINFO = {7: ("חמישי", "24.12", "שרב קל", "כמעט 30 מעלות · חוף, שפלה, נגב", 3, (255, 190, 40)),
           9: ("שישי", "25.12", "ירידה קלה", "עדיין יבש", 5, (255, 214, 90)),
           10: ("שבת", "26.12", "תחילת שינוי", "", 0, (255, 230, 160)),
           11: ("בשבוע הבא", "", "חזרת הגשם?", "", 6, (150, 222, 255))}
@functools.lru_cache(None)
def day_lines(k):
    import title_sketches3 as TS3
    day, date, c1, c2, ic, col = DAYINFO[k]
    out = [TS3.styled(day, 118 if len(day) < 6 else 96, fill=col, stroke=12)]
    out.append(TS3.styled(date, 66, stroke=8) if date else None)
    out.append(TS3.styled(c1, 62, fill=(255, 255, 255), stroke=8))
    out.append(sc_text(c2, 34, (255, 255, 255)) if c2 else None)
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
    im = Image.open(os.path.join(HERE, "r46", "sc", "s%d.png" % k)).convert("RGB")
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
        img += lay[..., None] * (255 - img) * 0.45 * clamp((t - 57.1) / 0.6)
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
        band2 = (np.clip(1 - yy / 380, 0, 1) ** 1.1 * 0.6 * da)[..., None]
        img = img * (1 - band2) + np.array([4, 10, 26], np.float32) * band2
        L = day_lines(k); xr = 905; sl = (1 - da) * 40
        paste_r(img, L[0], xr + sl, 88, da)
        y = 88 + L[0].shape[0] / 2 - 8
        if L[1] is not None: paste_r(img, L[1], xr + sl, y + L[1].shape[0] / 2 - 10, da); y += L[1].shape[0] - 22
        paste_r(img, L[2], xr + sl, y + L[2].shape[0] / 2 - 4, da); y += L[2].shape[0] - 4
        if L[3] is not None: paste_r(img, L[3], xr + sl, y + L[3].shape[0] / 2 + 4, da)
        ic = DAYINFO[k][4]; pop = 0.6 + 0.4 * ease_out_back(clamp((t - t0) / 0.5), 1.6)
        spr = sc_dicon(ic, int(340 * pop))
        paste(img, spr, 215, 215 + math.sin(t * 2.0) * 8, da)
    img = img * (1 - rim[..., None] * 0.9) + np.array([140, 205, 255], np.float32) * rim[..., None] * 0.9
    out = np.concatenate([img, (m * 255)[..., None]], 2).astype(np.float32)
    return out
def draw_screen48(F, t):
    if not (SC_T0 - 0.01 <= t <= SC_T1 + 0.35): return
    a = ease_out_cubic(clamp((t - SC_T0) / 0.4)) * (1 - clamp((t - SC_T1) / 0.35))
    if a <= 0.003: return
    sc = 0.93 + 0.07 * ease_out_cubic(clamp((t - SC_T0) / 0.4))
    F.blit(sc_panel(min(t, SC_T1 - 0.01)), SC_X0 + SC_W / 2, SC_Y0 + SC_H / 2, alpha=a, behind=True, scale=sc)
