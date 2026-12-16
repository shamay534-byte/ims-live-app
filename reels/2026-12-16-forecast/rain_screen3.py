# IMS ICON precipitation-forecast panel (behind the presenter): own dark basemap, re-coloured rain, city pins, local time chip
import os, functools, numpy as np, cv2
from PIL import Image, ImageDraw, ImageFont
HERE = os.path.dirname(os.path.abspath(__file__))
PM = os.path.join(HERE, "r41", "pm")
PX0, PY0, PW, PH = 60, 292, 960, 700
CX0, CY0, CX1, CY1 = 330, 150, 698, 510            # crop of the 800x618 IMS map (east Med + Israel)
MAP_H = 540
FRAMES = [(8, "רביעי 16.12"), (11, "רביעי 16.12"), (14, "רביעי 16.12"), (17, "רביעי 16.12"), (20, "רביעי 16.12"), (23, "רביעי 16.12"),
          (2, "חמישי 17.12"), (5, "חמישי 17.12"), (8, "חמישי 17.12"), (11, "חמישי 17.12"), (14, "חמישי 17.12"), (17, "חמישי 17.12"), (20, "חמישי 17.12"),
          (2, "שישי 18.12")]            # IMS ICON 06Z 16/12 ... 00Z 18/12, +2 h = local time
def frame_info(k):
    h, d = FRAMES[k]; return f"{h:02d}:00", d
NF = 14
SRC_COL = [(2, 232, 230), (2, 156, 240), (3, 2, 241), (3, 248, 2), (1, 198, 2), (3, 141, 3), (250, 246, 2), (229, 188, 1), (240, 120, 0), (230, 20, 20)]
OUT_COL = [(70, 200, 255), (40, 150, 255), (40, 90, 240), (30, 200, 120), (20, 170, 70), (10, 130, 50), (255, 225, 40), (255, 160, 20), (255, 100, 20), (240, 30, 40)]
# lat/lon -> source pixel (fitted on the map's city dots)
def ll2src(lat, lon): return 583 + (lon - 35.21) * 55.6, 285 - (lat - 31.77) * 67.8
CITIES = [("חיפה", 32.79, 34.99, "R"), ("תל אביב", 32.08, 34.78, "R"), ("ירושלים", 31.77, 35.21, "L"), ("באר שבע", 31.25, 34.79, "L"), ("אשקלון", 31.67, 34.57, "R")]
@functools.lru_cache(None)
def font(size, weight=800):
    f = ImageFont.truetype(os.path.join(HERE, "assets", "Assistant.ttf"), size); f.set_variation_by_axes([weight]); return f
SC = MAP_H / (CY1 - CY0); MAP_W = int((CX1 - CX0) * SC)
def src2map(x, y): return (x - CX0) * SC, (y - CY0) * SC
@functools.lru_cache(None)
def layers(k):
    im = np.asarray(Image.open(os.path.join(PM, f"p{k:02d}.png")).convert("RGB")).astype(np.float32)[CY0:CY1, CX0:CX1]
    br = im.mean(2); sat = im.max(2) - im.min(2)
    land = ((np.abs(im - 235).max(2) < 6)).astype(np.float32)
    sea = ((im.min(2) > 248)).astype(np.float32)
    line = ((br < 40) & (sat < 20)).astype(np.float32)
    rain = (sat > 60)
    d = np.stack([np.abs(im - np.array(c, np.float32)).sum(2) for c in SRC_COL], 0)
    lvl = d.argmin(0)
    col = np.array(OUT_COL, np.float32)[lvl] * rain[..., None]
    a = rain.astype(np.float32)
    R = lambda x: cv2.resize(x, (MAP_W, MAP_H), interpolation=cv2.INTER_LINEAR)
    a2 = R(a); col2 = R(col) / np.maximum(a2[..., None], 1e-3)
    a2 = cv2.GaussianBlur(a2, (0, 0), 1.0)
    return a2, np.clip(col2, 0, 255), R(land), R(sea), R(cv2.GaussianBlur(line, (0, 0), 0.6)).clip(0, 1)
@functools.lru_cache(None)
def basemap():
    a, c, land, sea, line = layers(0)
    yy = np.linspace(0, 1, MAP_H)[:, None, None]
    seac = np.array((14, 30, 66), np.float32) * (1 - yy) + np.array((8, 18, 44), np.float32) * yy
    landc = np.array((40, 50, 78), np.float32)
    lm = cv2.GaussianBlur(np.clip(land + line * 0.5, 0, 1), (0, 0), 0.8)[..., None]
    m = seac * (1 - lm) + landc * lm
    m = m * (1 - line[..., None]) + np.array((120, 180, 240), np.float32) * line[..., None]
    return m
def rounded_mask(h, w, r):
    m = Image.new("L", (w, h), 0); ImageDraw.Draw(m).rounded_rectangle((0, 0, w - 1, h - 1), r, fill=255)
    return np.asarray(m).astype(np.float32)[..., None] / 255
def txt(d, xy, s, size, fill, anchor="ra", weight=800, stroke=0, sf=(8, 14, 34, 255)):
    d.text(xy, s, font=font(size, weight), fill=fill, anchor=anchor, direction="rtl", language="he", stroke_width=stroke, stroke_fill=sf)
@functools.lru_cache(None)
def base():
    can = Image.new("RGBA", (PW, PH), (0, 0, 0, 0)); d = ImageDraw.Draw(can)
    d.rounded_rectangle((0, 0, PW - 1, PH - 1), 28, fill=(14, 22, 46, 165), outline=(110, 180, 255, 255), width=3)
    txt(d, (PW - 30, 18), "תחזית גשם", 56, (255, 255, 255, 255))
    txt(d, (PW - 32, 88), "כל 3 שעות", 28, (150, 195, 255, 255), weight=700)
    # legend
    lx, ly, lh = 300, 200, 300
    for i in range(lh):
        q = 1 - i / (lh - 1); k = q * (len(OUT_COL) - 1); k0 = int(k); k1 = min(k0 + 1, len(OUT_COL) - 1); f = k - k0
        c = tuple(int(OUT_COL[k0][j] * (1 - f) + OUT_COL[k1][j] * f) for j in range(3))
        d.line((lx - 28, ly + i, lx, ly + i), fill=c + (255,))
    d.rounded_rectangle((lx - 30, ly - 2, lx + 2, ly + lh + 2), 10, outline=(200, 220, 250, 255), width=2)
    txt(d, (lx - 14, ly - 12), "חזק", 26, (235, 240, 250, 255), anchor="ms")
    txt(d, (lx - 14, ly + lh + 34), "חלש", 26, (235, 240, 250, 255), anchor="ms")
    d.text((30, PH - 62), "מודל", font=font(24, 700), fill=(160, 180, 220, 255), anchor="ls", direction="rtl", language="he")
    d.text((30, PH - 30), "ICON IMS", font=font(28, 800), fill=(200, 215, 245, 255), anchor="ls")
    return np.asarray(can).astype(np.float32)
@functools.lru_cache(None)
def chip(tm, day):
    can = Image.new("RGBA", (560, 96), (0, 0, 0, 0)); d = ImageDraw.Draw(can)
    big = font(80, 800); w = d.textlength(tm, font=big)
    d.text((10, 48), tm, font=big, fill=(255, 214, 70, 255), anchor="lm")
    f = font(32, 800); lw = d.textlength(day, font=f, direction="rtl", language="he") + 30
    x0 = 10 + w + 16
    d.rounded_rectangle((x0, 26, x0 + lw, 70), 22, fill=(30, 90, 190, 255))
    d.text((x0 + lw / 2, 48), day, font=f, fill=(255, 255, 255, 255), anchor="mm", direction="rtl", language="he")
    a = np.asarray(can).astype(np.float32); xs = np.where(a[..., 3].max(0) > 0)[0]
    return a[:, :xs.max() + 1]
@functools.lru_cache(None)
def label(s):
    can = Image.new("RGBA", (260, 60), (0, 0, 0, 0)); d = ImageDraw.Draw(can)
    d.text((130, 30), s, font=font(28, 800), fill=(255, 255, 255, 255), anchor="mm", direction="rtl", language="he", stroke_width=5, stroke_fill=(8, 14, 34, 255))
    a = np.asarray(can).astype(np.float32); xs = np.where(a[..., 3].max(0) > 0)[0]; ys = np.where(a[..., 3].max(1) > 0)[0]
    return a[ys.min():ys.max() + 1, xs.min():xs.max() + 1]
def over(dst, src, x, y, al=1.0):
    h, w = src.shape[:2]; x, y = int(round(x)), int(round(y))
    X0, Y0, X1, Y1 = max(0, x), max(0, y), min(dst.shape[1], x + w), min(dst.shape[0], y + h)
    if X1 <= X0 or Y1 <= Y0: return
    s = src[Y0 - y:Y1 - y, X0 - x:X1 - x]; a = s[..., 3:] / 255 * al
    dst[Y0:Y1, X0:X1, :3] = dst[Y0:Y1, X0:X1, :3] * (1 - a) + s[..., :3] * a
    dst[Y0:Y1, X0:X1, 3:] = np.maximum(dst[Y0:Y1, X0:X1, 3:], a * 255)
def panel(t, sched):
    """sched: list of (t_start, frame_index) in source seconds"""
    spr = base().copy()
    k = 0
    for i, (ts, fi) in enumerate(sched):
        if t >= ts: k = i
    A, C = layers(sched[k][1])[:2]
    u = (t - sched[k][0]) / 0.3
    if k > 0 and u < 1:
        pa, pc = layers(sched[k - 1][1])[:2]; w = u * u * (3 - 2 * u)
        C = (pc * pa[..., None] * (1 - w) + C * A[..., None] * w) / np.maximum((pa * (1 - w) + A * w)[..., None], 1e-3); A = pa * (1 - w) + A * w
    m = basemap().copy()
    glow = cv2.GaussianBlur(C * A[..., None], (0, 0), 5) * 0.35
    m = m * (1 - A[..., None] * 0.95) + C * A[..., None] * 0.95 + glow
    x = PW - 30 - MAP_W; y = 132
    mm = np.concatenate([np.clip(m, 0, 255), (205 + 50 * np.clip(A * 1.3, 0, 1))[..., None].astype(np.float32)], 2); mm[..., 3:] *= rounded_mask(MAP_H, MAP_W, 18)
    over(spr, mm, x, y)
    for nm, la, lo, side in CITIES:
        px, py = src2map(*ll2src(la, lo)); px += x; py += y
        cv2.circle(spr, (int(px), int(py)), 8, (255, 255, 255, 255), -1, cv2.LINE_AA)
        cv2.circle(spr, (int(px), int(py)), 8, (8, 14, 34, 255), 2, cv2.LINE_AA)
        lb = label(nm)
        over(spr, lb, px - lb.shape[1] - 14 if side == "R" else px + 14, py - lb.shape[0] / 2 - 2)
    c = chip(*frame_info(sched[k][1])); over(spr, c, 24, 16)
    return spr
if __name__ == "__main__":
    import sys
    p = panel(float(sys.argv[1]), [(i * 1.0, i) for i in range(NF)])
    Image.fromarray(p.clip(0, 255).astype(np.uint8)).save(sys.argv[2])
