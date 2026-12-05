# Rain-amounts board (2 x 5 tiles) in the sky above the presenter's head
import os, functools, math
import numpy as np
from PIL import Image, ImageDraw, ImageFont
HERE = os.path.dirname(os.path.abspath(__file__))
AX0, AY0, AW, AH = 60, 282, 960, 266
AMTS = [("ניצן", 185), ("עזריקם", 151), ("אשקלון", 150), ("מודיעין", 128), ("בית דגן", 125),
        ("נס ציונה", 120), ("תל אביב", 108), ("הרצליה", 108), ("חרשים", 97), ("נהריה", 90)]
TW, TH, GAP, TOP = 178, 98, 9, 56

@functools.lru_cache(None)
def font(size, weight=700):
    f = ImageFont.truetype(os.path.join(HERE, "assets", "Assistant.ttf"), size)
    f.set_variation_by_axes([weight]); return f

def tile_xy(k):
    r, c = divmod(k, 5)
    x1 = AW - 12 - c * (TW + GAP)           # RTL: first tile top-right
    return x1 - TW, TOP + r * (TH + GAP)

@functools.lru_cache(None)
def base():
    can = Image.new("RGBA", (AW, AH), (0, 0, 0, 0)); d = ImageDraw.Draw(can)
    d.rounded_rectangle((0, 0, AW - 1, AH - 1), 28, fill=(6, 16, 38, 226), outline=(110, 190, 255, 230), width=4)
    d.text((AW - 22, 12), "כמויות הגשם מתחילת הרצף", font=font(38, 800), fill=(255, 255, 255, 255), anchor="ra",
           direction="rtl", language="he")
    d.text((22, 22), "נתונים: השירות המטאורולוגי", font=font(22, 600), fill=(170, 200, 235, 255), anchor="la",
           direction="rtl", language="he")
    return can

@functools.lru_cache(None)
def tile(k, hl):
    nm, v = AMTS[k]
    im = Image.new("RGBA", (TW, TH), (0, 0, 0, 0)); d = ImageDraw.Draw(im)
    top3 = k < 3
    fill = (255, 206, 60, 255) if hl else ((32, 60, 110, 255) if top3 else (20, 38, 74, 255))
    d.rounded_rectangle((0, 0, TW - 1, TH - 1), 18, fill=fill, outline=(255, 255, 255, 120 if not hl else 255), width=2)
    fg = (40, 20, 0, 255) if hl else (255, 255, 255, 255)
    d.text((TW // 2, 8), nm, font=font(28, 800), fill=fg, anchor="ma", direction="rtl", language="he")
    return np.asarray(im).astype(np.float32)

@functools.lru_cache(None)
def value_img(v, hl):
    fn, fu = font(50, 800), font(24, 800)
    d0 = ImageDraw.Draw(Image.new("L", (1, 1)))
    s = str(v); wn = d0.textlength(s, font=fn); wu = d0.textlength("מ״מ", font=fu, direction="rtl", language="he")
    w = int(wn + wu + 8) + 4
    im = Image.new("RGBA", (w, 60), (0, 0, 0, 0)); d = ImageDraw.Draw(im)
    col = (40, 20, 0, 255) if hl else (255, 214, 70, 255)
    d.text((w - 2, 30), s, font=fn, fill=col, anchor="rm")                       # number on the right (read first)
    d.text((w - 2 - wn - 8, 34), "מ״מ", font=fu, fill=col, anchor="rm", direction="rtl", language="he")
    return np.asarray(im).astype(np.float32)

def over(dst, src, x, y, alpha=1.0):
    h, w = src.shape[:2]; x, y = int(round(x)), int(round(y))
    X0, Y0, X1, Y1 = max(0, x), max(0, y), min(dst.shape[1], x + w), min(dst.shape[0], y + h)
    if X1 <= X0 or Y1 <= Y0: return
    s = src[Y0 - y:Y1 - y, X0 - x:X1 - x]; a = s[..., 3:] / 255 * alpha
    reg = dst[Y0:Y1, X0:X1]
    reg[..., :3] = reg[..., :3] * (1 - a) + s[..., :3] * a
    reg[..., 3:] = reg[..., 3:] + (255 - reg[..., 3:]) * a

def ease(x): x = min(1, max(0, x)); return 1 - (1 - x) ** 3

def panel(t, t0, hl_windows):
    spr = np.asarray(base()).astype(np.float32).copy()
    for k, (nm, v) in enumerate(AMTS):
        p = ease((t - (t0 + 0.35 + k * 0.12)) / 0.4)
        if p <= 0: continue
        hl = any(a <= t <= b and k in ks for a, b, ks in hl_windows)
        x, y = tile_xy(k)
        over(spr, tile(k, hl), x, y + (1 - p) * 18, p)
        cnt = int(round(v * ease((t - (t0 + 0.35 + k * 0.12)) / 1.1)))      # count-up
        vi = value_img(cnt, hl)
        over(spr, vi, x + (TW - vi.shape[1]) / 2, y + 40 + (1 - p) * 18, p)
    return spr

if __name__ == "__main__":
    Image.fromarray(np.clip(panel(3, 0, [(2, 4, (6,))]), 0, 255).astype(np.uint8)).save(os.path.join(HERE, "am_test.png"))
