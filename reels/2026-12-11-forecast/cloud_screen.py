# IMS cloud-cover forecast panel (behind the presenter), own design: night-sky recolour, time chip, crossfades
import os, functools, numpy as np, cv2
from PIL import Image, ImageDraw, ImageFont
HERE = os.path.dirname(os.path.abspath(__file__))
CL = os.path.join(HERE, "r37", "cl")
PX0, PY0, PW, PH = 60, 292, 960, 700
NAVY = np.array((12, 22, 52), np.float32)
# (file, local time, day) — model times +2h
MAPS = [("m0.png", "20:00", "ראשון"), ("m1.png", "23:00", "ראשון"), ("m2.png", "02:00", "שני"), ("m3.png", "05:00", "שני")]
MAP_H = 530
@functools.lru_cache(None)
def font(size, weight=800):
    f = ImageFont.truetype(os.path.join(HERE, "assets", "Assistant.ttf"), size); f.set_variation_by_axes([weight]); return f
CLOUD = np.array((214, 224, 248), np.float32)
@functools.lru_cache(None)
def map_layers(name):
    im = np.asarray(Image.open(os.path.join(CL, name)).convert("RGB")).astype(np.float32)
    s = im.shape[1] / 920
    c = im[int(681 * s):int(1349 * s), int(26 * s):int(894 * s)]
    br = c.mean(2); sat = c.max(2) - c.min(2)
    bgk = (sat < 10) & (br > 226)                                   # clear sky (land 232 / sea 244)
    dark = ((br < 75) & (sat < 34)).astype(np.uint8)
    near_bg = cv2.dilate(bgk.astype(np.uint8), np.ones((7, 7), np.uint8))
    line = (dark & near_bg & (1 - cv2.morphologyEx(dark, cv2.MORPH_OPEN, np.ones((7, 7), np.uint8)))).astype(np.float32)   # coastlines in clear areas only
    a = np.where(bgk | (line > 0), 0.0, np.clip((np.abs(c - 238).max(2) - 6) / 30, 0, 1)).astype(np.float32)
    sea = cv2.medianBlur(((br > 239) & (sat < 10)).astype(np.uint8) * 255, 9).astype(np.float32) / 255
    w = int(c.shape[1] * MAP_H / c.shape[0]); R = lambda x: cv2.resize(x, (w, MAP_H), interpolation=cv2.INTER_AREA)
    a = R(cv2.GaussianBlur(a, (0, 0), 1.2)); sea = R(sea); line = R(cv2.GaussianBlur(line, (0, 0), 0.8)).clip(0, 1)
    return a, sea, line
@functools.lru_cache(None)
def sky_bg(w, h):
    yy = np.linspace(0, 1, h)[:, None, None]
    top, bot = np.array((34, 18, 74), np.float32), np.array((6, 14, 42), np.float32)
    return np.broadcast_to(top * (1 - yy) + bot * yy, (h, w, 3)).copy()
@functools.lru_cache(None)
def stars(w, h, n=420):
    rng = np.random.default_rng(7)
    return rng.uniform(0, w, n), rng.uniform(0, h, n), rng.uniform(0.6, 2.2, n), rng.uniform(0, 6.28, n), rng.uniform(1.5, 4.0, n)
METEORS = [(0.3, 0.70, 0.08, 0.95), (1.9, 0.35, 0.02, 0.8), (3.4, 0.85, 0.20, 1.0), (5.0, 0.55, 0.05, 0.9), (6.6, 0.25, 0.12, 0.85),
           (8.1, 0.95, 0.10, 1.0), (9.7, 0.60, 0.01, 0.9), (11.2, 0.40, 0.18, 0.95), (12.8, 0.80, 0.03, 0.9), (14.3, 0.50, 0.15, 1.0)]
def render_map(a, sea, line, t, w, h):
    sky = sky_bg(w, h).copy()
    sky += (np.array((8, 10, 22), np.float32) * (1 - sea)[..., None])          # land a touch lighter than sea
    # twinkling stars, hidden under clouds
    st = np.zeros((h, w), np.float32)
    xs, ys, sz, ph, fq = stars(w, h)
    for x, y, r, p, f in zip(xs, ys, sz, ph, fq):
        v = 0.55 + 0.45 * np.sin(t * f + p)
        cv2.circle(st, (int(x), int(y)), max(1, int(round(r * 0.7))), float(v), -1, cv2.LINE_AA)
    st = st + cv2.GaussianBlur(st, (0, 0), 3) * 1.4
    st *= (1 - a) * (1 - line)
    sky += st[..., None] * np.array((255, 246, 220), np.float32)
    # meteors (streaks with glowing heads)
    mt = np.zeros((h, w), np.float32)
    for t0, x0, y0, b in METEORS:
        u = (t % 16.0 - t0) / 0.75
        if 0 <= u <= 1:
            hx, hy = (x0 - 0.55 * u) * w, (y0 + 0.45 * u) * h
            L = 260 * min(1, u * 3) ; dx, dy = 0.774, -0.633
            fade = (1 - max(0, (u - 0.7) / 0.3))
            for k in range(40, 0, -1):
                q0, q1 = (k - 1) / 40, k / 40
                cv2.line(mt, (int(hx + dx * L * q0), int(hy + dy * L * q0)), (int(hx + dx * L * q1), int(hy + dy * L * q1)),
                         float(b * (1 - q0) ** 1.6 * fade), max(1, int(round(4 * (1 - q0)))), cv2.LINE_AA)
            cv2.circle(mt, (int(hx), int(hy)), 4, float(b * fade), -1, cv2.LINE_AA)
    mt = mt * 1.3 + cv2.GaussianBlur(mt, (0, 0), 6) * 2.4
    # clouds: one uniform silver tone with a soft glow
    glow = cv2.GaussianBlur(a, (0, 0), 6) * 0.35
    out = sky * (1 - a[..., None]) + CLOUD * a[..., None] * 0.92 + glow[..., None] * np.array((150, 170, 255), np.float32)
    out = out * (1 - line[..., None]) + np.array((120, 190, 255), np.float32) * line[..., None] * 0.9 + out * line[..., None] * 0.1
    out += mt[..., None] * np.array((255, 236, 200), np.float32)
    return np.clip(out, 0, 255)
def rounded_mask(h, w, r):
    m = Image.new("L", (w, h), 0); ImageDraw.Draw(m).rounded_rectangle((0, 0, w - 1, h - 1), r, fill=255)
    return np.asarray(m).astype(np.float32)[..., None] / 255
def txt(d, xy, s, size, fill, anchor="ra", weight=800):
    d.text(xy, s, font=font(size, weight), fill=fill, anchor=anchor, direction="rtl", language="he")
@functools.lru_cache(None)
def base():
    can = Image.new("RGBA", (PW, PH), (0, 0, 0, 0)); d = ImageDraw.Draw(can)
    d.rounded_rectangle((0, 0, PW - 1, PH - 1), 28, fill=(18, 16, 52, 238), outline=(170, 150, 255, 255), width=3)
    txt(d, (PW - 30, 16), "כיסוי עננות", 50, (255, 255, 255, 255))
    # legend (left column)
    lx = 36; ly = 300
    d.rounded_rectangle((lx, ly, lx + 34, ly + 34), 8, fill=(20, 16, 58, 255), outline=(140, 205, 255, 255), width=2)
    for sx, sy in ((9, 10), (22, 20), (14, 26), (26, 8)): d.ellipse((lx + sx - 2, ly + sy - 2, lx + sx + 2, ly + sy + 2), fill=(255, 246, 220, 255))
    txt(d, (lx + 44, ly + 17), "שמיים נקיים", 23, (235, 240, 250, 255), anchor="lm")
    d.rounded_rectangle((lx, ly + 60, lx + 34, ly + 94), 8, fill=(214, 224, 248, 255), outline=(140, 205, 255, 255), width=2)
    txt(d, (lx + 44, ly + 77), "עננים", 23, (235, 240, 250, 255), anchor="lm")
    d.text((30, PH - 62), "מודל", font=font(24, 700), fill=(160, 180, 220, 255), anchor="ls", direction="rtl", language="he")
    d.text((30, PH - 30), "ICON IMS", font=font(28, 800), fill=(200, 215, 245, 255), anchor="ls")
    return np.asarray(can).astype(np.float32)
@functools.lru_cache(None)
def chip(tm, day):
    can = Image.new("RGBA", (380, 90), (0, 0, 0, 0)); d = ImageDraw.Draw(can)
    big = font(74, 800); w = d.textlength(tm, font=big)
    d.text((10, 45), tm, font=big, fill=(255, 214, 70, 255), anchor="lm")
    f = font(30, 800); lw = d.textlength(day, font=f, direction="rtl", language="he") + 28
    x0 = 10 + w + 16
    d.rounded_rectangle((x0, 25, x0 + lw, 67), 21, fill=(30, 60, 110, 255))
    d.text((x0 + lw / 2, 46), day, font=f, fill=(255, 255, 255, 255), anchor="mm", direction="rtl", language="he")
    a = np.asarray(can).astype(np.float32); xs = np.where(a[..., 3].max(0) > 0)[0]
    return a[:, :xs.max() + 1]
HL_W = 0
@functools.lru_cache(None)
def headline():
    global HL_W
    f = font(46, 800); s_ = "ליל שיא הג׳מינידים"
    tw = int(TXTD.textlength(s_, font=f, direction="rtl", language="he"))
    W_, H_ = tw + 40, 80
    m = Image.new("L", (W_, H_), 0); ImageDraw.Draw(m).text((W_ - 20, 40), s_, font=f, fill=255, anchor="rm", direction="rtl", language="he")
    body = np.asarray(m).astype(np.float32) / 255
    yy = np.linspace(0, 1, H_)[:, None, None]
    col = np.array((255, 240, 170), np.float32) * (1 - yy) + np.array((255, 150, 60), np.float32) * yy
    glow = cv2.GaussianBlur(body, (0, 0), 7)
    out = np.zeros((H_, W_, 4), np.float32)
    out[..., :3] = np.array((255, 170, 80), np.float32); out[..., 3] = np.clip(glow * 1.6, 0, 1) * 200
    a = body[..., None]; out[..., :3] = out[..., :3] * (1 - a) + col * a; out[..., 3:] = np.maximum(out[..., 3:], a * 255)
    HL_W = tw; return out
TXTD = ImageDraw.Draw(Image.new("L", (1, 1)))
@functools.lru_cache(None)
def sparkle(r):
    n = 4 * r + 1; c = 2 * r; yy, xx = np.mgrid[0:n, 0:n].astype(np.float32) - c
    star = np.clip(1 - (np.abs(xx) * np.abs(yy)) ** 0.5 / (r * 0.35), 0, 1) * np.clip(1 - np.hypot(xx, yy) / (2 * r), 0, 1)
    star = np.maximum(star, np.exp(-(xx ** 2 + yy ** 2) / (r * 0.5) ** 2))
    out = np.zeros((n, n, 4), np.float32); out[..., :3] = (255, 236, 180); out[..., 3] = np.clip(star, 0, 1) * 255
    return out
@functools.lru_cache(None)
def pin_label():
    can = Image.new("RGBA", (220, 60), (0, 0, 0, 0)); d = ImageDraw.Draw(can)
    d.text((210, 30), "ירושלים", font=font(30, 800), fill=(255, 255, 255, 255), anchor="rm", direction="rtl", language="he",
           stroke_width=5, stroke_fill=(14, 12, 40, 255))
    a = np.asarray(can).astype(np.float32); xs = np.where(a[..., 3].max(0) > 0)[0]
    return a[:, xs.min():]
def over(dst, src, x, y, al=1.0):
    h, w = src.shape[:2]; x, y = int(round(x)), int(round(y))
    X0, Y0, X1, Y1 = max(0, x), max(0, y), min(dst.shape[1], x + w), min(dst.shape[0], y + h)
    if X1 <= X0 or Y1 <= Y0: return
    s = src[Y0 - y:Y1 - y, X0 - x:X1 - x]; a = s[..., 3:] / 255 * al
    dst[Y0:Y1, X0:X1, :3] = dst[Y0:Y1, X0:X1, :3] * (1 - a) + s[..., :3] * a
    dst[Y0:Y1, X0:X1, 3:] = np.maximum(dst[Y0:Y1, X0:X1, 3:], a * 255)
def panel(t, sched):
    """sched: list of (t_start, map_index) in source seconds"""
    spr = base().copy()
    k = 0
    for i, (ts, mi) in enumerate(sched):
        if t >= ts: k = i
    A, S, L = map_layers(MAPS[sched[k][1]][0])
    u = (t - sched[k][0]) / 0.5
    if k > 0 and u < 1:
        pa, ps, pl = map_layers(MAPS[sched[k - 1][1]][0]); w = u * u * (3 - 2 * u)
        A = pa * (1 - w) + A * w; S = ps * (1 - w) + S * w; L = pl * (1 - w) + L * w
    m = render_map(A, S, L, t, A.shape[1], A.shape[0])
    h, w_ = m.shape[:2]; x = PW - 30 - w_; y = 140
    rm = rounded_mask(h, w_, 18)
    mm = np.concatenate([m, np.full((h, w_, 1), 255, np.float32)], 2); mm[..., 3:] *= rm
    over(spr, mm, x, y)
    
    # Jerusalem pin (Israel reference)
    jx, jy = x + (660 - 26) * MAP_H / 668, y + (988 - 681) * MAP_H / 668
    ph = (t * 0.8) % 1
    cv2.circle(spr, (int(jx), int(jy)), int(8 + ph * 26), (255, 214, 70, 255 * (1 - ph)), 2, cv2.LINE_AA)
    cv2.circle(spr, (int(jx), int(jy)), 7, (255, 214, 70, 255), -1, cv2.LINE_AA)
    cv2.circle(spr, (int(jx), int(jy)), 7, (20, 20, 40, 255), 2, cv2.LINE_AA)
    over(spr, pin_label(), jx - pin_label().shape[1] - 12, jy - pin_label().shape[0] / 2)
    c = chip(*MAPS[sched[k][1]][1:]); over(spr, c, 24, 18)
    hd = headline(); tw = 0.75 + 0.25 * np.sin(t * 3.1)
    over(spr, hd, PW - 22 - hd.shape[1], 62)
    for (sx, sy, r, p) in ((PW - 30 - HL_W - 34, 92, 16, 0.0), (PW - 30 - HL_W - 64, 66, 10, 1.7), (PW - 30 - HL_W - 12, 70, 9, 3.1)):
        over(spr, sparkle(r), sx - 2 * r, sy - 2 * r, 0.55 + 0.45 * np.sin(t * 4 + p))
    return spr
if __name__ == "__main__":
    import sys
    p = panel(float(sys.argv[1]), [(0, 0), (2, 1), (4, 2), (6, 3)])
    Image.fromarray(p.clip(0, 255).astype(np.uint8)).save(sys.argv[2])
