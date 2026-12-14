# Rain-radar screen (behind the presenter): stylised Natural Earth basemap + IMS radar loop (via weather2day), own design
import os, sys, json, math, functools, datetime
import numpy as np, cv2
from PIL import Image, ImageDraw, ImageFont
HERE = os.path.dirname(os.path.abspath(__file__))
RD = os.path.join(HERE, "radar")
sys.path.insert(0, RD)
import basemap as B

PX0, PY0, PW, PH = 60, 292, 960, 700          # panel on screen
MX, MY, MW, MH = 16, 16, 0, 668               # map inside the panel (width from projection)
MW = B.size_for(MH)[0]
RLAT0, RLAT1, RLON0, RLON1 = 29.4, 34.56, 31.92, 37.746
NAMES = open(os.path.join(RD, "want.txt")).read().split()   # refreshed for 05.12
FPS_LOOP, HOLD = 10, 1.4

@functools.lru_cache(None)
def font(size, weight=700):
    f = ImageFont.truetype(os.path.join(HERE, "assets", "Assistant.ttf"), size)
    f.set_variation_by_axes([weight]); return f

def txt(d, xy, s, size, weight=700, fill=(255, 255, 255, 255), anchor="ra", stroke=0, sf=(4, 10, 26, 255)):
    d.text(xy, s, font=font(size, weight), fill=fill, anchor=anchor, direction="rtl", language="he",
           stroke_width=stroke, stroke_fill=sf)

def ll2map(lat, lon):
    x, y = B.proj(lon, lat, MW, MH); return MX + x, MY + y

@functools.lru_cache(None)
def basemap():
    cwd = os.getcwd(); os.chdir(RD)
    try: im, lm = B.draw(MW, MH)
    finally: os.chdir(cwd)
    return np.asarray(im).astype(np.float32)

@functools.lru_cache(None)
def radar_layer(k):
    im = np.asarray(Image.open(os.path.join(RD, "frames", NAMES[k])).convert("RGBA")).astype(np.float32)
    im[..., :3] *= im[..., 3:] / 255                                   # premultiply -> clean bilinear edges
    n, m = im.shape[:2]
    xs = np.linspace(B.LON0, B.LON1, MW, endpoint=False) + (B.LON1 - B.LON0) / MW / 2
    mys = B.my(B.LAT1) - (np.arange(MH) + 0.5) / MH * (B.my(B.LAT1) - B.my(B.LAT0))
    px = ((xs - RLON0) / (RLON1 - RLON0) * m - 0.5).astype(np.float32)
    py = ((B.my(RLAT1) - mys) / (B.my(RLAT1) - B.my(RLAT0)) * n - 0.5).astype(np.float32)
    mx_, my_ = np.meshgrid(px, py)
    out = cv2.remap(im, mx_, my_, cv2.INTER_LINEAR, borderMode=cv2.BORDER_CONSTANT, borderValue=0)
    out = cv2.GaussianBlur(out, (0, 0), 0.9)
    a = out[..., 3:] / 255
    rgb = np.where(a > 1e-3, out[..., :3] / np.maximum(a, 1e-3), 0)
    return rgb, np.clip(a * 1.05, 0, 1)

def frame_time(k):
    t = datetime.datetime.fromtimestamp(int(NAMES[k][:-4]), datetime.timezone.utc) + datetime.timedelta(hours=2)
    return t.strftime("%H:%M")
DAYS_HE = ["שני", "שלישי", "רביעי", "חמישי", "שישי", "שבת", "ראשון"]
def frame_day(k):
    t = datetime.datetime.fromtimestamp(int(NAMES[k][:-4]), datetime.timezone.utc) + datetime.timedelta(hours=2)
    return f"{DAYS_HE[t.weekday()]} {t.day}.{t.month}"

CITIES = [("חיפה", 32.794, 34.989, "R"), ("נתניה", 32.329, 34.857, "R"), ("תל אביב", 32.080, 34.781, "R"),
          ("ירושלים", 31.768, 35.214, "L"), ("אשקלון", 31.669, 34.571, "L"), ("באר שבע", 31.252, 34.791, "R")]
LEG = [(0, 192, 194), (0, 150, 110), (0, 150, 55), (120, 200, 0), (255, 230, 0), (255, 140, 0), (230, 20, 20), (200, 0, 190)]

@functools.lru_cache(None)
def panel_base():
    can = Image.new("RGBA", (PW, PH), (0, 0, 0, 0)); d = ImageDraw.Draw(can)
    d.rounded_rectangle((0, 0, PW - 1, PH - 1), 34, fill=(6, 16, 38, 222), outline=(110, 190, 255, 230), width=4)
    arr = np.asarray(can).astype(np.float32)
    # subtle vertical sheen
    ys = np.linspace(0, 1, PH)[:, None]
    arr[..., :3] += (np.clip(1 - ys * 2.2, 0, 1) * 18)[..., None] * (arr[..., 3:] > 0)
    # right column: header, time label, legend
    can = Image.fromarray(np.clip(arr, 0, 255).astype(np.uint8), "RGBA"); d = ImageDraw.Draw(can)
    R = PW - 34
    txt(d, (R, 8), "מכ״ם הגשם", 62, 800)
    # vertical legend, right edge (clear of the head)
    lx, ly0, ly1 = 868, 290, 520
    g = np.zeros((ly1 - ly0, 24, 4), np.float32)
    cols = np.array(LEG, np.float32); u = np.linspace(0, 1, ly1 - ly0)[::-1] * (len(LEG) - 1)
    i0 = np.floor(u).astype(int).clip(0, len(LEG) - 2); f = (u - i0)[:, None]
    g[..., :3] = (cols[i0] * (1 - f) + cols[i0 + 1] * f)[:, None]; g[..., 3] = 255
    gm = Image.new("L", (24, ly1 - ly0), 0); ImageDraw.Draw(gm).rounded_rectangle((0, 0, 23, ly1 - ly0 - 1), 12, fill=255)
    gi = Image.fromarray(g.astype(np.uint8), "RGBA"); gi.putalpha(gm)
    can.alpha_composite(gi, (lx, ly0))
    txt(d, (lx + 12, ly0 - 36), "חזק", 26, 700, fill=(200, 220, 245, 255), anchor="ma")
    txt(d, (lx + 12, ly1 + 6), "חלש", 26, 700, fill=(200, 220, 245, 255), anchor="ma")
    return np.asarray(can).astype(np.float32)

@functools.lru_cache(None)
def map_mask():
    m = Image.new("L", (MW, MH), 0); ImageDraw.Draw(m).rounded_rectangle((0, 0, MW - 1, MH - 1), 22, fill=255)
    return np.asarray(m).astype(np.float32)[..., None] / 255

@functools.lru_cache(None)
def labels_layer():
    can = Image.new("RGBA", (MW, MH), (0, 0, 0, 0)); d = ImageDraw.Draw(can)
    for nm, la, lo, side in CITIES:
        x, y = B.proj(lo, la, MW, MH)
        d.ellipse((x - 6, y - 6, x + 6, y + 6), fill=(255, 255, 255, 255), outline=(6, 16, 38, 255), width=2)
        if side == "R": txt(d, (x + 12, y - 1), nm, 27, 700, anchor="lm", stroke=3)
        else: txt(d, (x - 12, y - 1), nm, 27, 700, anchor="rm", stroke=3)
    # credit chip (top-left of the map, always clear of the head)
    s = "נתוני מכ״ם: השירות המטאורולוגי"
    f = font(19, 600); w = int(d.textlength(s, font=f, direction="rtl", language="he")) + 20
    d.rounded_rectangle((10, 10, 10 + w, 40), 10, fill=(4, 10, 26, 170))
    txt(d, (10 + w - 10, 15), s, 19, 600, fill=(210, 225, 245, 255))
    return np.asarray(can).astype(np.float32)

def loop_index(t, t0):
    n = len(NAMES); per = n / FPS_LOOP + HOLD
    u = ((t - t0) % per) * FPS_LOOP
    return min(n - 1, int(u))

def chip(text, size, fg, bg, pad=(18, 8), dr="rtl"):
    f = font(size, 800)
    tmp = ImageDraw.Draw(Image.new("L", (1, 1)))
    bb = tmp.textbbox((0, 0), text, font=f, direction=dr, language="he")
    w, h = bb[2] - bb[0] + 2 * pad[0], int(size * 1.35) + 2 * pad[1]
    im = Image.new("RGBA", (w + 8, h + 8), (0, 0, 0, 0)); d = ImageDraw.Draw(im)
    d.rounded_rectangle((4, 4, w + 3, h + 3), h // 2, fill=bg, outline=(255, 255, 255, 230), width=3)
    d.text((4 + w // 2, 4 + h // 2), text, font=f, fill=fg, anchor="mm", direction=dr, language="he")
    return np.asarray(im).astype(np.float32)

def over(dst, src, x, y, alpha=1.0):
    h, w = src.shape[:2]; x, y = int(round(x)), int(round(y))
    X0, Y0, X1, Y1 = max(0, x), max(0, y), min(dst.shape[1], x + w), min(dst.shape[0], y + h)
    if X1 <= X0 or Y1 <= Y0: return
    s = src[Y0 - y:Y1 - y, X0 - x:X1 - x]; a = s[..., 3:] / 255 * alpha
    reg = dst[Y0:Y1, X0:X1]
    reg[..., :3] = reg[..., :3] * (1 - a) + s[..., :3] * a
    reg[..., 3:] = reg[..., 3:] + (255 - reg[..., 3:]) * a

def panel(t, t0, mark=None):
    """mark: (t_on, t_off) for the Ashdod 140 mm callout"""
    spr = panel_base().copy()
    k = loop_index(t, t0)
    m = basemap().copy()
    rgb, a = radar_layer(k)
    glow = cv2.GaussianBlur(rgb * a, (0, 0), 5) * 0.35
    m = m * (1 - a * 0.92) + rgb * a * 0.92 + glow
    # radar sweep from Beit Dagan
    cx, cy = B.proj(34.82, 32.0, MW, MH)
    yy, xx = np.mgrid[0:MH, 0:MW].astype(np.float32)
    ang = (np.arctan2(yy - cy, xx - cx) - (t - t0) * 2.4) % (2 * np.pi)
    sw = np.exp(-ang / 0.5) * 26
    m += sw[..., None] * np.array((0.45, 0.85, 1.0), np.float32)
    lab = labels_layer(); la = lab[..., 3:] / 255
    m = m * (1 - la) + lab[..., :3] * la
    mm = map_mask()
    reg = spr[MY:MY + MH, MX:MX + MW]
    reg[..., :3] = reg[..., :3] * (1 - mm) + np.clip(m, 0, 255) * mm
    reg[..., 3:] = np.maximum(reg[..., 3:], mm * 255)
    # thin rim around the map
    rim = cv2.Canny((mm[..., 0] * 255).astype(np.uint8), 50, 150).astype(np.float32)[..., None] / 255
    reg[..., :3] = reg[..., :3] * (1 - rim * 0.6) + np.array((110, 190, 255), np.float32) * rim * 0.6
    # time readout (ticks with the loop)
    R = PW - 34
    tl = time_chip(frame_time(k), k == len(NAMES) - 1, frame_day(k))
    over(spr, tl, R - tl.shape[1], 70)
    if mark and mark[0] <= t <= mark[1] + 0.3:
        p = min(1, (t - mark[0]) / 0.35) * (1 - min(1, max(0, (t - mark[1]) / 0.3)))
        ax, ay = ll2map(31.80, 34.65)
        for q in (0, 0.5):
            ph = ((t - mark[0]) * 0.9 + q) % 1
            r = 10 + ph * 46
            ring = np.zeros((120, 120, 4), np.float32)
            cv2.circle(ring, (60, 60), int(r), (255, 214, 70, 255 * (1 - ph)), 3, cv2.LINE_AA)
            over(spr, ring, ax - 60, ay - 60, p)
        c = callout()
        over(spr, c, ax + 22, ay + 20, p)
    return spr

@functools.lru_cache(None)
def callout():
    fn, fu = font(46, 800), font(30, 800)
    d0 = ImageDraw.Draw(Image.new("L", (1, 1)))
    wn = d0.textlength("140", font=fn); wu = d0.textlength("מ״מ", font=fu, direction="rtl", language="he")
    w, h = int(wn + wu + 12 + 44), 70
    im = Image.new("RGBA", (w + 8, h + 8), (0, 0, 0, 0)); d = ImageDraw.Draw(im)
    d.rounded_rectangle((4, 4, w + 3, h + 3), h // 2, fill=(255, 206, 60, 255), outline=(255, 255, 255, 235), width=3)
    xr = 4 + w - 22
    d.text((xr, 4 + h // 2), "140", font=fn, fill=(40, 20, 0, 255), anchor="rm")
    d.text((xr - wn - 12, 4 + h // 2 + 3), "מ״מ", font=fu, fill=(40, 20, 0, 255), anchor="rm", direction="rtl", language="he")
    return np.asarray(im).astype(np.float32)

@functools.lru_cache(None)
def time_chip(s, latest, day="רביעי"):
    big = font(84, 800)
    can = Image.new("RGBA", (560, 100), (0, 0, 0, 0)); d = ImageDraw.Draw(can)
    d.text((550, 50), s, font=big, fill=(255, 214, 70, 255), anchor="rm")
    w = d.textlength(s, font=big)
    lab = day
    f = font(30, 800)
    lw = d.textlength(lab, font=f, direction="rtl", language="he") + 28
    x1 = 550 - w - 20
    fill = (230, 30, 45, 255) if latest else (30, 60, 110, 255)
    d.rounded_rectangle((x1 - lw, 30, x1, 72), 21, fill=fill)
    d.text((x1 - lw / 2, 50), lab, font=f, fill=(255, 255, 255, 255), anchor="mm", direction="rtl", language="he")
    a = np.asarray(can).astype(np.float32); xs = np.where(a[..., 3].max(0) > 0)[0]
    return a[:, xs.min():]

if __name__ == "__main__":
    for t in (0.5, 4.0):
        Image.fromarray(np.clip(panel(t, 0, (0, 9)), 0, 255).astype(np.uint8)).save(os.path.join(HERE, f"rs_{t}.png"))
    print(MW, MH)
