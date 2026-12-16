# Outlook strip above the presenter: six day tiles (day, 3D icon, date), active tile lit, caption pill, big floating icon
import os, functools, math, numpy as np
from PIL import Image, ImageDraw, ImageFont, ImageFilter
HERE = os.path.dirname(os.path.abspath(__file__))
SW, SH = 1080, 640
PX0, PY0, PW, PH = 0, 280, SW, SH
ICE, SUN, ORANGE = (150, 222, 255), (255, 206, 40), (255, 160, 40)
TILES = [("הערב והלילה", "16.12", "cloud_with_lightning_and_rain_3d.png", "גשם וברקים", "שיא הגשם", "rain"),
         ("חמישי בבוקר", "17.12", "cloud_with_lightning_and_rain_3d.png", "גשם וברקים", "חורפי וגשום", "rain"),
         ("חמישי אחה״צ", "17.12", "sun_behind_rain_cloud_3d.png", "גשם מקומי", "הגשם יתמעט", "rain"),
         ("שישי", "18.12", "sun_behind_large_cloud_3d.png", "מעונן חלקית", "נעים", "sun"),
         ("שבת", "19.12", "sun_behind_small_cloud_3d.png", "שמש וענני נוצה", "חמים ונוח, שקיעה יפה!", "sun"),
         ("א׳–ד׳", "20-23.12", "sun_3d.png", "שמש", "חמים ויבש", "sun")]
GRAD = {"rain": ((92, 170, 255), (40, 92, 210)), "sun": ((255, 200, 60), (255, 120, 30))}
TW, TH, TG = 136, 176, 8
X0 = (SW - (6 * TW + 5 * TG)) // 2
@functools.lru_cache(None)
def font(size, weight=800):
    f = ImageFont.truetype(os.path.join(HERE, "assets", "Assistant.ttf"), size); f.set_variation_by_axes([weight]); return f
def tl(d, s, size, weight=800):
    return d.textlength(s, font=font(size, weight), direction="rtl", language="he")
def fitsize(d, s, size, w, weight=800):
    while size > 18 and tl(d, s, size, weight) > w: size -= 1
    return size
@functools.lru_cache(None)
def icon(n, s): return Image.open(os.path.join(HERE, "assets", n)).convert("RGBA").resize((s, s), Image.LANCZOS)
def grad_box(w, h, r, c0, c1, alpha=255):
    g = np.linspace(0, 1, h)[:, None, None]
    col = (np.array(c0) * (1 - g) + np.array(c1) * g) * np.ones((1, w, 1))
    m = Image.new("L", (w, h), 0); ImageDraw.Draw(m).rounded_rectangle((0, 0, w - 1, h - 1), r, fill=alpha)
    im = Image.fromarray(np.concatenate([col, np.asarray(m)[..., None]], 2).astype(np.uint8), "RGBA")
    return im
@functools.lru_cache(None)
def tile(i, active):
    name, dt, ic, cond, head, th = TILES[i]
    pad = 16
    can = Image.new("RGBA", (TW + 2 * pad, TH + 2 * pad), (0, 0, 0, 0))
    sh = Image.new("RGBA", can.size, (0, 0, 0, 0)); ImageDraw.Draw(sh).rounded_rectangle((pad, pad + 6, pad + TW, pad + TH + 6), 26, fill=(0, 0, 20, 120))
    can.alpha_composite(sh.filter(ImageFilter.GaussianBlur(7)))
    if active:
        box = grad_box(TW, TH, 26, *GRAD[th])
    else:
        box = grad_box(TW, TH, 26, (34, 52, 96), (14, 24, 52), 215)
    can.alpha_composite(box, (pad, pad))
    d = ImageDraw.Draw(can)
    d.rounded_rectangle((pad, pad, pad + TW - 1, pad + TH - 1), 26, outline=(255, 255, 255, 240) if active else (255, 255, 255, 70), width=4 if active else 2)
    d.rounded_rectangle((pad + 3, pad + 3, pad + TW - 4, pad + 48), 22, fill=(255, 255, 255, 40 if active else 18))
    fs = fitsize(d, name, 32, TW - 16)
    d.text((pad + TW / 2, pad + 27), name, font=font(fs), fill=(255, 255, 255, 255), anchor="mm", direction="rtl", language="he",
           stroke_width=2 if active else 0, stroke_fill=(20, 30, 60, 160))
    can.alpha_composite(icon(ic, 82), (pad + (TW - 82) // 2, pad + 52))
    fs = fitsize(d, dt, 30, TW - 14)
    d.text((pad + TW / 2, pad + TH - 24), dt, font=font(fs), fill=(255, 255, 255, 255), anchor="mm")
    return can
@functools.lru_cache(None)
def caption(i):
    name, dt, ic, cond, head, th = TILES[i]
    col = ICE if th == "rain" else (SUN if i < 5 else ORANGE)
    d = ImageDraw.Draw(Image.new("L", (4, 4)))
    s1 = head; s2 = cond
    w = int(tl(d, s1, 46) + tl(d, s2, 32, 700) + 90)
    can = Image.new("RGBA", (w, 76), (0, 0, 0, 0)); dd = ImageDraw.Draw(can)
    dd.rounded_rectangle((0, 0, w - 1, 75), 38, fill=(10, 18, 42, 215), outline=col + (255,), width=3)
    x = w - 30
    dd.text((x, 38), s1, font=font(46), fill=col + (255,), anchor="rm", direction="rtl", language="he")
    x -= tl(d, s1, 46) + 16
    dd.ellipse((x - 5, 33, x + 5, 43), fill=(200, 215, 240, 255)); x -= 16
    dd.text((x, 40), s2, font=font(32, 700), fill=(225, 232, 248, 255), anchor="rm", direction="rtl", language="he")
    return can
def ease(u): u = min(1, max(0, u)); return 1 - (1 - u) ** 3
def panel(t, t0, active):
    """active: list of (t_start, tile_index)"""
    can = Image.new("RGBA", (SW, SH), (0, 0, 0, 0))
    hi, th0 = -1, t0
    for ts, r in active:
        if t >= ts: hi, th0 = r, ts
    for i in range(6):                                  # RTL: tile 0 on the right
        u = ease((t - t0 - 0.08 * i) / 0.4)
        if u <= 0: continue
        on = i == hi
        tt = tile(i, on)
        sc = (1.08 if on else 1.0) * (0.85 + 0.15 * u)
        if sc != 1: tt = tt.resize((int(tt.size[0] * sc), int(tt.size[1] * sc)), Image.LANCZOS)
        if u < 1:
            a = np.asarray(tt).copy(); a[..., 3] = (a[..., 3] * u).astype(np.uint8); tt = Image.fromarray(a)
        cx = SW - X0 - TW / 2 - i * (TW + TG); cy = 16 + TH / 2 + (1 - u) * -30
        can.alpha_composite(tt, (int(cx - tt.size[0] / 2), int(cy - tt.size[1] / 2)))
    if hi >= 0:
        u = ease((t - th0) / 0.35)
        c = caption(hi)
        if u < 1:
            a = np.asarray(c).copy(); a[..., 3] = (a[..., 3] * u).astype(np.uint8); c = Image.fromarray(a)
        can.alpha_composite(c, (int(SW / 2 - c.size[0] / 2), int(TH + 44 + (1 - u) * 14)))
        s = int(230 * (0.6 + 0.4 * u)); big = icon(TILES[hi][2], 230).resize((s, s), Image.LANCZOS)
        a = np.asarray(big).copy(); a[..., 3] = (a[..., 3] * u).astype(np.uint8); big = Image.fromarray(a)
        bob = 8 * math.sin((t - th0) * 2.2)
        can.alpha_composite(big, (int(820 - s / 2), int(470 - s / 2 + bob)))
    return np.asarray(can).astype(np.float32)
if __name__ == "__main__":
    import sys
    Image.fromarray(panel(float(sys.argv[1]), 0, [(0.5, 4)]).astype(np.uint8)).save(sys.argv[2])
