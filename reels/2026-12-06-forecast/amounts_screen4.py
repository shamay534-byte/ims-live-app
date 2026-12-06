# Rain-amounts "gauge + leaderboard" board (06.12): hero rain gauge for #1, scrolling ranked list with liquid bars
import os, functools, math
import numpy as np, cv2
from PIL import Image, ImageDraw, ImageFont
HERE = os.path.dirname(os.path.abspath(__file__))
AX0, AY0, AW, AH = 60, 276, 960, 214
AMTS = [("ניצן", 224), ("עזריקם", 191), ("אשקלון", 181), ("חפץ חיים", 165), ("נחשון", 161), ("אשדוד", 161),
        ("רבדים", 159), ("נווה שלום", 157), ("ניר ישראל", 148), ("נגבה", 143), ("צובה", 141), ("קבוצת יבנה", 137),
        ("בית גמליאל", 134), ("משען", 134), ("מבוא ביתר", 133), ("נס ציונה", 130), ("כפר חב״ד", 129), ("חולדה", 127),
        ("משואות יצחק", 126), ("הר חרשה", 122), ("בית דגן", 122), ("נתב״ג", 121), ("רחובות", 120), ("הוד השרון", 117),
        ("רמת אפעל", 116), ("תל אביב חוף", 114)]   # duplicate station: keep the higher reading
HERO_W = 300                       # right column (RTL: read first)
LX0, LX1 = 18, AW - HERO_W - 14    # list area
LY0, LY1 = 56, AH - 10
ROW = 49
VMAX = 240.0

@functools.lru_cache(None)
def font(size, weight=800):
    f = ImageFont.truetype(os.path.join(HERE, "assets", "Assistant.ttf"), size)
    f.set_variation_by_axes([weight]); return f
D0 = ImageDraw.Draw(Image.new("L", (1, 1)))
def tl(s, f): return D0.textlength(s, font=f, direction="rtl", language="he")

def ease(x): x = min(1, max(0, x)); return 1 - (1 - x) ** 3

def over(dst, src, x, y, alpha=1.0):
    h, w = src.shape[:2]; x, y = int(round(x)), int(round(y))
    X0, Y0, X1, Y1 = max(0, x), max(0, y), min(dst.shape[1], x + w), min(dst.shape[0], y + h)
    if X1 <= X0 or Y1 <= Y0: return
    s = src[Y0 - y:Y1 - y, X0 - x:X1 - x]; a = s[..., 3:] / 255 * alpha
    reg = dst[Y0:Y1, X0:X1]
    reg[..., :3] = reg[..., :3] * (1 - a) + s[..., :3] * a
    reg[..., 3:] = reg[..., 3:] + (255 - reg[..., 3:]) * a

@functools.lru_cache(None)
def base():
    can = Image.new("RGBA", (AW, AH), (0, 0, 0, 0)); d = ImageDraw.Draw(can)
    d.rounded_rectangle((0, 0, AW - 1, AH - 1), 30, fill=(5, 14, 34, 228), outline=(110, 190, 255, 230), width=4)
    # hero column background: deeper glass with a blue glow
    hx0 = AW - HERO_W
    g = np.zeros((AH - 16, HERO_W - 12, 4), np.float32)
    yy, xx = np.mgrid[0:g.shape[0], 0:g.shape[1]].astype(np.float32)
    r = np.hypot((xx - g.shape[1] * 0.5) / g.shape[1], (yy - g.shape[0] * 0.75) / g.shape[0])
    g[..., :3] = (20, 60, 140); g[..., 3] = np.clip(1 - r * 1.6, 0, 1) * 150
    gi = Image.fromarray(g.astype(np.uint8), "RGBA")
    m = Image.new("L", gi.size, 0); ImageDraw.Draw(m).rounded_rectangle((0, 0, gi.size[0] - 1, gi.size[1] - 1), 24, fill=255)
    gi.putalpha(Image.fromarray(np.minimum(np.asarray(gi)[..., 3], np.asarray(m)).astype(np.uint8)))
    can.alpha_composite(gi, (hx0 + 4, 8))
    d.line((hx0, 20, hx0, AH - 20), fill=(110, 190, 255, 120), width=2)
    d.text((hx0 - 22, 14), "כמויות הגשם מתחילת הרצף", font=font(34), fill=(255, 255, 255, 255), anchor="ra",
           direction="rtl", language="he")
    d.text((LX0 + 4, 24), "נתונים: השירות המטאורולוגי", font=font(19, 600), fill=(150, 185, 230, 255), anchor="la",
           direction="rtl", language="he")
    # hero labels
    cx = hx0 + HERO_W // 2
    d.rounded_rectangle((AW - 150, 16, AW - 18, 50), 17, fill=(230, 30, 45, 255))
    d.text((AW - 84, 33), "מקום 1", font=font(24), fill=(255, 255, 255, 255), anchor="mm", direction="rtl", language="he")
    return np.asarray(can).astype(np.float32)

@functools.lru_cache(None)
def row_text(k, hl):
    nm, v = AMTS[k]
    w = LX1 - LX0; im = Image.new("RGBA", (w, ROW), (0, 0, 0, 0)); d = ImageDraw.Draw(im)
    # rank badge (right), name
    d.ellipse((w - 40, ROW // 2 - 17, w - 6, ROW // 2 + 17), fill=(255, 206, 60, 255) if k < 3 else (40, 70, 120, 255))
    d.text((w - 23, ROW // 2), str(k + 1), font=font(20), fill=(30, 20, 0, 255) if k < 3 else (220, 235, 255, 255), anchor="mm")
    f = font(28)
    d.text((w - 52, ROW // 2), nm, font=f, fill=(255, 255, 255, 255), anchor="rm", direction="rtl", language="he")
    return np.asarray(im).astype(np.float32)

NAME_W = 52 + int(max(tl(n, font(28)) for n, _ in AMTS)) + 18   # badge + longest name + gap, so bars never touch names
@functools.lru_cache(None)
def num_img(v):
    fn, fu = font(30), font(18)
    s = str(v); wn = D0.textlength(s, font=fn); wu = tl("מ״מ", fu)
    w = int(wn + wu + 6) + 4; im = Image.new("RGBA", (w, 36), (0, 0, 0, 0)); d = ImageDraw.Draw(im)
    d.text((w - 2, 18), s, font=fn, fill=(255, 255, 255, 255), anchor="rm")
    d.text((w - 2 - wn - 6, 21), "מ״מ", font=fu, fill=(190, 215, 245, 255), anchor="rm", direction="rtl", language="he")
    return np.asarray(im).astype(np.float32)

def liquid_bar(L, H, t, k):
    """horizontal water bar growing to the LEFT (RTL), cyan->deep blue, moving shimmer + wavy leading edge"""
    bar = np.zeros((H, L, 4), np.float32)
    if L < 6: return bar
    xs = np.arange(L, dtype=np.float32)[None, :]; ys = np.arange(H, dtype=np.float32)[:, None]
    u = xs / max(L, 1)                                         # 0 at left (leading edge) .. 1 at right (start)
    c0 = np.array((120, 235, 255), np.float32); c1 = np.array((30, 110, 255), np.float32); c2 = np.array((120, 60, 240), np.float32)
    col = np.where(u[..., None] > 0.5, c1 + (c0 - c1) * ((u[..., None] - 0.5) * 2), c2 + (c1 - c2) * (u[..., None] * 2))
    col = col * np.ones((H, 1, 1), np.float32)
    shim = np.exp(-((xs - ((t * 260 + k * 37) % (L + 120) - 60)) / 26) ** 2) * 70          # moving highlight
    gloss = np.clip(1 - ys / (H * 0.45), 0, 1) * 45
    col = col + (shim + gloss)[..., None]
    edge = 6 + 3 * np.sin(ys / H * math.pi * 2 + t * 7 + k)    # wavy leading edge
    a = np.clip((xs - (edge - 6)) / 3, 0, 1)
    r = H / 2; cap = np.clip(r - np.hypot(np.maximum(0, (L - r) - (L - 1 - xs)) * 0 + np.maximum(0, xs - (L - r)), ys - r + 0.5) + 0.5, 0, 1)
    a = a * np.where(xs > L - r, cap, 1)
    bar[..., :3] = np.clip(col, 0, 255); bar[..., 3] = a * 255
    return bar

def gauge(t, t0, frac):
    """glass rain gauge, filling up to frac"""
    W, H = 58, 138
    im = np.zeros((H + 10, W + 40, 4), np.float32)
    can = Image.new("RGBA", (W + 40, H + 10), (0, 0, 0, 0)); d = ImageDraw.Draw(can)
    d.rounded_rectangle((20, 4, 20 + W, 4 + H), 22, fill=(180, 220, 255, 40), outline=(220, 240, 255, 230), width=3)
    for q in range(1, 5):
        y = 4 + H - q * H / 5; d.line((20 + W - 18, y, 20 + W - 4, y), fill=(220, 240, 255, 200), width=2)
    arr = np.asarray(can).astype(np.float32)
    lvl = 4 + H - 6 - (H - 14) * frac
    xs = np.arange(W - 8, dtype=np.float32)
    surf = lvl + 4 * np.sin(xs / 9 + t * 6) + 2 * np.sin(xs / 4 - t * 9)
    yy = np.arange(H + 10, dtype=np.float32)[:, None]
    wat = np.clip(yy - surf[None, :], 0, 1) * (yy < 4 + H - 5)
    c = np.array((40, 150, 255), np.float32) + (np.array((15, 70, 210), np.float32) - np.array((40, 150, 255), np.float32)) * np.clip((yy - lvl) / H, 0, 1)[..., None]
    w = np.zeros((H + 10, W - 8, 4), np.float32); w[..., :3] = c; w[..., 3] = wat * 235
    top = np.exp(-((yy - surf[None, :] - 2) / 2.0) ** 2); w[..., :3] += (top * 120)[..., None]; w[..., 3] = np.maximum(w[..., 3], top * wat.max() * 200)
    mask = np.zeros((H + 10, W - 8), np.uint8); cv2.rectangle(mask, (0, 0), (W - 9, H + 9), 1, -1)
    over(arr, w, 24, 0)
    # bubbles
    for b in range(5):
        ph = ((t - t0) * 0.6 + b * 0.21) % 1
        by = 4 + H - 10 - ph * (4 + H - 10 - lvl)
        if by > lvl + 6:
            cv2.circle(arr, (int(30 + (b * 13) % (W - 20)), int(by)), 3, (220, 240, 255, 200), 1, cv2.LINE_AA)
    # falling drops into the gauge
    for b in range(3):
        ph = ((t - t0) * 1.4 + b / 3) % 1
        dy = -30 + ph * (lvl + 20)
        if dy < lvl - 4:
            cv2.ellipse(arr, (int(20 + W / 2 + (b - 1) * 14), int(dy)), (3, 7), 0, 0, 360, (150, 215, 255, 230), -1, cv2.LINE_AA)
    return arr

@functools.lru_cache(None)
def hero_static():
    im = Image.new("RGBA", (190, 110), (0, 0, 0, 0)); d = ImageDraw.Draw(im)
    d.text((186, 6), "ניצן", font=font(40), fill=(255, 255, 255, 255), anchor="ra", direction="rtl", language="he")
    return np.asarray(im).astype(np.float32)

@functools.lru_cache(None)
def hero_num(v):
    fn, fu = font(70), font(26)
    s = str(v); wn = D0.textlength(s, font=fn); wu = tl("מ״מ", fu)
    w = int(max(wn, wu)) + 8; im = Image.new("RGBA", (w, 140), (0, 0, 0, 0)); d = ImageDraw.Draw(im)
    d.text((w - 2, 42), s, font=fn, fill=(255, 214, 70, 255), anchor="rm")
    d.text((w - 4, 94), "מ״מ", font=fu, fill=(255, 214, 70, 255), anchor="rm", direction="rtl", language="he")
    return np.asarray(im).astype(np.float32)

def panel(t, t0, t1, hl_windows=()):
    spr = base().copy()
    # ---- hero: #1 with a filling rain gauge
    hx0 = AW - HERO_W
    p = ease((t - t0 - 0.2) / 1.6)
    g = gauge(t, t0, 224 / VMAX * p)
    over(spr, g, hx0 + 10, 58)
    hs = hero_static(); over(spr, hs, AW - 26 - hs.shape[1], 50)
    hn = hero_num(int(round(224 * p))); over(spr, hn, AW - 28 - hn.shape[1], 92)
    # ---- scrolling leaderboard (rows 2..27)
    n = len(AMTS) - 1
    vis = (LY1 - LY0) / ROW
    dur = (t1 - t0) - 2.2
    s_ = max(0.0, min(1.0, (t - t0 - 1.2) / max(dur, 1)))
    s_ = s_ * s_ * (3 - 2 * s_) * 0.15 + s_ * 0.85
    off = s_ * (n - vis) * ROW
    lst = np.zeros((LY1 - LY0, LX1 - LX0, 4), np.float32)
    for k in range(1, len(AMTS)):
        y = (k - 1) * ROW - off
        if y < -ROW or y > LY1 - LY0: continue
        rp = ease((t - t0 - 0.35 - (k - 1) * 0.07) / 0.5)
        if rp <= 0: continue
        if k % 2 == 0:
            lst[int(max(0, y + 3)):int(max(0, y + ROW - 3)), :, :3] = lst[int(max(0, y + 3)):int(max(0, y + ROW - 3)), :, :3] * 0 + (14, 30, 62)
            lst[int(max(0, y + 3)):int(max(0, y + ROW - 3)), :, 3] = 150
        rt = row_text(k, False); over(lst, rt, 0, y, rp)
        nm, v = AMTS[k]
        gp = ease((t - t0 - 0.6 - min(k, 6) * 0.08 - max(0, y) / ROW * 0.02) / 0.8)
        bw = (LX1 - LX0) - NAME_W - 96
        L = int(bw * (0.12 + 0.88 * (v - 100) / (VMAX - 100)) * gp)      # 100-240 mm scale: differences stay visible
        bar = liquid_bar(L, 22, t, k)
        bx1 = (LX1 - LX0) - NAME_W
        over(lst, bar, bx1 - L, y + (ROW - 22) / 2, rp)
        ni = num_img(int(round(v * gp)))
        over(lst, ni, bx1 - L - 8 - ni.shape[1], y + (ROW - 36) / 2, rp)
    # soft fade at the top/bottom edges of the scrolling list
    fy = np.ones((LY1 - LY0, 1, 1), np.float32)
    e = 18; fy[:e, 0, 0] = np.linspace(0, 1, e); fy[-e:, 0, 0] = np.linspace(1, 0, e)
    lst[..., 3:] *= fy
    over(spr, lst, LX0, LY0)
    return spr

if __name__ == "__main__":
    out = []
    for t in (0.8, 3.0, 9.0, 16.0):
        out.append(np.clip(panel(t, 0, 18), 0, 255).astype(np.uint8))
    c = Image.new("RGBA", (AW, (AH + 8) * len(out)), (120, 160, 210, 255))
    for k, a in enumerate(out): c.alpha_composite(Image.fromarray(a, "RGBA"), (0, k * (AH + 8)))
    c.save(os.path.join(HERE, "am3.png"))
