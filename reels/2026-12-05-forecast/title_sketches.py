# Title sketches for 05.12 (all in code, Assistant ExtraBold)
import functools, numpy as np, cv2
from PIL import Image, ImageDraw, ImageFont, ImageFilter
W = 1080
@functools.lru_cache(None)
def font(size, weight=800):
    f = ImageFont.truetype("assets/Assistant.ttf", size); f.set_variation_by_axes([weight]); return f
D0 = ImageDraw.Draw(Image.new("L", (1, 1)))
def bbox(s, size, sw=0): return D0.textbbox((0, 0), s, font=font(size), direction="rtl", language="he", stroke_width=sw)

def text_mask(s, size, sw=0, pad=40, bsw=None):
    b = bbox(s, size, sw if bsw is None else bsw); w, h = b[2] - b[0] + 2 * pad, b[3] - b[1] + 2 * pad
    m = Image.new("L", (w, h), 0)
    ImageDraw.Draw(m).text((pad - b[0], pad - b[1]), s, font=font(size), fill=255, direction="rtl", language="he",
                           stroke_width=sw, stroke_fill=255)
    return np.asarray(m).astype(np.float32) / 255

def styled(s, size, fill=(255, 255, 255), stroke=0, scol=(10, 14, 32), shadow=0.6, grad=None):
    pad = 40
    body = text_mask(s, size, 0, pad, stroke); st = text_mask(s, size, stroke, pad) if stroke else body
    h, w = body.shape; out = np.zeros((h, w, 4), np.float32)
    if shadow:
        sh = np.roll(cv2.GaussianBlur(st, (0, 0), size * 0.09), int(size * 0.08), 0)
        out[..., 3] = sh * 255 * shadow
    if stroke:
        a = st[..., None]; out[..., :3] = out[..., :3] * (1 - a) + np.array(scol, np.float32) * a
        out[..., 3:] = np.maximum(out[..., 3:], a * 255)
    if grad:
        ys = np.linspace(0, 1, h)[:, None, None]
        col = np.array(grad[0], np.float32) * (1 - ys) + np.array(grad[1], np.float32) * ys
    else:
        col = np.array(fill, np.float32)
    a = body[..., None]; out[..., :3] = out[..., :3] * (1 - a) + col * a; out[..., 3:] = np.maximum(out[..., 3:], a * 255)
    ys, xs = np.where(out[..., 3] > 6); return out[ys.min():ys.max() + 1, xs.min():xs.max() + 1]

def box(s, size, fg, bg, padx=28, pady=10, r=None, shadow=True, skew=0):
    t = text_mask(s, size, 0, 0)
    b = bbox(s, size); asc, desc = font(size).getmetrics()
    tw = b[2] - b[0]; th = asc + desc
    w, h = tw + 2 * padx, int(th * 0.92) + 2 * pady
    can = Image.new("RGBA", (w + 60, h + 60), (0, 0, 0, 0))
    if shadow:
        sm = Image.new("L", can.size, 0); ImageDraw.Draw(sm).rounded_rectangle((30, 36, 30 + w, 36 + h), r or h // 4, fill=150)
        sm = sm.filter(ImageFilter.GaussianBlur(10)); sl = Image.new("RGBA", can.size, (0, 0, 0, 255)); sl.putalpha(sm)
        can = Image.alpha_composite(can, sl)
    d = ImageDraw.Draw(can)
    if isinstance(bg[0], tuple):
        g = Image.new("RGBA", (w, h)); gy = np.linspace(0, 1, h)[:, None, None]
        arr = np.array(bg[0], np.float32) * (1 - gy) + np.array(bg[1], np.float32) * gy
        g = Image.fromarray((arr * np.ones((1, w, 1))).astype(np.uint8)).convert("RGBA")
        m = Image.new("L", (w, h), 0); ImageDraw.Draw(m).rounded_rectangle((0, 0, w - 1, h - 1), r or h // 4, fill=255); g.putalpha(m)
        can.alpha_composite(g, (30, 30))
    else:
        d.rounded_rectangle((30, 30, 30 + w, 30 + h), r or h // 4, fill=bg)
    d.text((30 + w // 2, 30 + h // 2 - int(size * 0.04)), s, font=font(size), fill=fg, anchor="mm", direction="rtl", language="he")
    a = np.asarray(can).astype(np.float32)
    if skew:
        M = np.float32([[1, skew, -skew * a.shape[0] / 2], [0, 1, 0]]); a = cv2.warpAffine(a, M, (a.shape[1], a.shape[0]))
    ys, xs = np.where(a[..., 3] > 6); return a[ys.min():ys.max() + 1, xs.min():xs.max() + 1]

def stack(rows, gaps, align="c"):
    w = max(r.shape[1] for r in rows); h = sum(r.shape[0] for r in rows) + sum(gaps)
    can = np.zeros((h, w, 4), np.float32); y = 0
    for r, g in zip(rows, list(gaps) + [0]):
        x = (w - r.shape[1]) // 2 if align == "c" else w - r.shape[1]
        reg = can[y:y + r.shape[0], x:x + r.shape[1]]; a = r[..., 3:] / 255
        reg[..., :3] = reg[..., :3] * (1 - a) + r[..., :3] * a; reg[..., 3:] = reg[..., 3:] + (255 - reg[..., 3:]) * a
        y += r.shape[0] + g
    return can

NAVY = (10, 14, 32); RED = ((240, 40, 52), (176, 0, 22)); YEL = (255, 206, 40)
def hl_line(size):
    # "מאוד (!)" highlighted in yellow, "לפנינו" plain white — RTL: highlight on the right
    a = box("מאוד (!)", size, (20, 16, 0, 255), YEL + (255,), padx=18, pady=4, r=14)
    b = styled("לפנינו", size, stroke=int(size * 0.08))
    h = max(a.shape[0], b.shape[0]); w = a.shape[1] + b.shape[1] + 6
    can = np.zeros((h, w, 4), np.float32)
    can[(h - a.shape[0]) // 2:(h - a.shape[0]) // 2 + a.shape[0], w - a.shape[1]:] = a
    reg = can[(h - b.shape[0]) // 2:(h - b.shape[0]) // 2 + b.shape[0], :b.shape[1]]; al = b[..., 3:] / 255
    reg[..., :3] = reg[..., :3] * (1 - al) + b[..., :3] * al; reg[..., 3:] = np.maximum(reg[..., 3:], b[..., 3:])
    return can

def variants():
    V = {}
    V[1] = stack([styled("5.12", 44, stroke=5), styled("עוד שבוע חורפי", 108, stroke=10), hl_line(84)], [-6, -4])
    V[2] = stack([box("5.12", 38, (255, 255, 255, 255), NAVY + (235,), padx=18, pady=2, r=12),
                  box("עוד שבוע חורפי", 92, (255, 255, 255, 255), RED, padx=30, pady=6, r=14),
                  box("מאוד (!) לפנינו", 70, (12, 16, 34, 255), (255, 255, 255, 255), padx=26, pady=4, r=14)], [-14, -18])
    V[3] = stack([box("5.12", 40, (0, 0, 0, 255), (255, 255, 255, 255), padx=20, pady=2, r=16),
                  box("עוד שבוע חורפי", 90, (0, 0, 0, 255), (255, 255, 255, 255), padx=30, pady=4, r=26),
                  box("מאוד (!) לפנינו", 90, (0, 0, 0, 255), (255, 255, 255, 255), padx=30, pady=4, r=26)], [-22, -30])
    V[4] = stack([styled("5.12", 44, stroke=5), styled("עוד שבוע חורפי", 112, grad=((255, 255, 255), (205, 228, 255)), stroke=11),
                  styled("מאוד (!) לפנינו", 84, fill=YEL, stroke=9)], [-8, -14])
    V[5] = stack([box("עוד שבוע חורפי", 96, (255, 255, 255, 255), RED, padx=30, pady=6, r=10, skew=-0.12),
                  box("מאוד (!) לפנינו", 74, (255, 255, 255, 255), NAVY + (240,), padx=26, pady=4, r=10, skew=-0.12)], [-20])
    d5 = box("5.12", 36, (12, 16, 34, 255), YEL + (255,), padx=16, pady=2, r=10, skew=-0.12)
    V[5] = stack([d5, V[5]], [-16])
    V[6] = stack([styled("5.12", 44, stroke=5), styled("עוד שבוע", 96, stroke=10),
                  styled("חורפי מאוד (!) לפנינו", 84, stroke=9)], [-10, -12])
    return V

if __name__ == "__main__":
    bg = Image.open("bg27.png").convert("RGBA")
    tiles = []
    for k, v in variants().items():
        im = bg.copy(); a = v
        sc = min(1.0, 820 / a.shape[1]); a = cv2.resize(a, (int(a.shape[1] * sc), int(a.shape[0] * sc)), interpolation=cv2.INTER_AREA)
        lay = Image.fromarray(np.clip(a, 0, 255).astype(np.uint8), "RGBA")
        im.alpha_composite(lay, ((W - lay.size[0]) // 2, 282))
        dr = ImageDraw.Draw(im); dr.rounded_rectangle((30, 1700, 150, 1820), 24, fill=(0, 0, 0, 200))
        dr.text((90, 1760), str(k), font=font(90), fill=(255, 255, 255, 255), anchor="mm")
        print(k, "bottom y", 282 + lay.size[1])
        tiles.append(im.crop((0, 120, 1080, 1100)).resize((540, 490), Image.LANCZOS))
    sheet = Image.new("RGB", (540 * 3, 490 * 2))
    for i, t in enumerate(tiles): sheet.paste(t, ((i % 3) * 540, (i // 3) * 490))
    sheet.save("title_sketches_05-12.png")
