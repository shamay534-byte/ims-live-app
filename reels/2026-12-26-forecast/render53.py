# Reels renderer: 17.12 last rain day, up to 28 on the coast next week — last-hour radar. Prev: 16.12 evening — last rain wave before a long dry spell, radar loop behind him. Prev: 14.12 rain is back, Saturday great for hikes — radar loop behind him. Prev: 13.12 a changeable week, when will it rain — ICON IMS rain maps every 3 h behind him. Prev: 11.12 cloud-cover maps. Prev: 10.12 last day of rain, radar. Prev: 09.12 rain returns today. Prev: 05.12 another very wintry week — rain-amounts board + radar loop behind him. Prev: 04.12 radar loop. Prev: 03.12 non-stop winter into Hanukkah — subtitle-style title + date, rain-amounts screen in the sky BEHIND him, GPT forecast boards at the top. Prev: 30.11 prepare for exceptional rain (drain demo, feet cropped out) - a turnaround next week (alert-style title, side day card, face smoothing)
import sys, json, math, subprocess, random, functools, os
import numpy as np, cv2
from PIL import Image, ImageDraw, ImageFont, ImageFilter

HERE = os.path.dirname(os.path.abspath(__file__))
A = lambda n: os.path.join(HERE, "assets", n)
W, H, FPS = 1080, 1920, 30
VIDEO = os.path.join(HERE, "r51", "video.mp4")
NFR = 1586
KEEP = [tuple(k) for k in json.load(open(os.path.join(HERE, "r51", "keep.json")))]
CUTS = [(a1 / 30, b0 / 30) for (a0, a1), (b0, b1) in zip(KEEP, KEEP[1:])]
DUR = NFR / FPS

PERSON = np.load(os.path.join(HERE, "r51", "person.npy"), mmap_mode="r")
HEAD = np.load(os.path.join(HERE, "r51", "head.npy"), mmap_mode="r")
FACE = np.load(os.path.join(HERE, "r51", "face.npy"), mmap_mode="r")
from smooth13 import smooth_face

# ---------------------------------------------------------------- helpers
def clamp(x, a=0.0, b=1.0): return max(a, min(b, x))
def ease_out_cubic(x): x = clamp(x); return 1 - (1 - x) ** 3
def ease_in_out(x): x = clamp(x); return x * x * (3 - 2 * x)
def ease_out_back(x, s=1.9):
    x = clamp(x); x -= 1; return x * x * ((s + 1) * x + s) + 1

def window(t, t0, t1, fin=0.25, fout=0.2):
    """returns (in_progress 0..1, alpha 0..1) or None if not visible"""
    if t < t0 or t > t1 + fout: return None
    pin = clamp((t - t0) / fin)
    a = ease_out_cubic(pin)
    if t > t1: a *= 1 - clamp((t - t1) / fout)
    return pin, a

@functools.lru_cache(None)
def font(size, weight=700):
    f = ImageFont.truetype(A("Assistant.ttf"), size)
    f.set_variation_by_axes([weight])
    return f

@functools.lru_cache(None)
def icon(name, size):
    im = Image.open(A(name)).convert("RGBA").resize((size, size), Image.LANCZOS)
    return np.asarray(im).astype(np.float32)

@functools.lru_cache(None)
def icon_shadowed(name, size, blur=10, off=10, op=0.45):
    im = Image.open(A(name)).convert("RGBA").resize((size, size), Image.LANCZOS)
    pad = blur * 3 + off
    can = Image.new("RGBA", (size + 2 * pad, size + 2 * pad), (0, 0, 0, 0))
    sh = Image.new("RGBA", can.size, (0, 0, 0, 0))
    a = im.split()[3].point(lambda v: int(v * op))
    blk = Image.new("RGBA", im.size, (10, 20, 40, 255)); blk.putalpha(a)
    sh.paste(blk, (pad + off // 2, pad + off), blk)
    sh = sh.filter(ImageFilter.GaussianBlur(blur))
    can = Image.alpha_composite(can, sh)
    can.alpha_composite(im, (pad, pad))
    return np.asarray(can).astype(np.float32), pad

def scaled(arr, s):
    if abs(s - 1) < 1e-3: return arr
    h, w = arr.shape[:2]
    nw, nh = max(1, int(w * s)), max(1, int(h * s))
    return cv2.resize(arr, (nw, nh), interpolation=cv2.INTER_LINEAR if s > 1 else cv2.INTER_AREA)

def rotated(arr, deg):
    if abs(deg) < 0.1: return arr
    h, w = arr.shape[:2]
    M = cv2.getRotationMatrix2D((w / 2, h / 2), deg, 1.0)
    return cv2.warpAffine(arr, M, (w, h), flags=cv2.INTER_LINEAR, borderValue=(0, 0, 0, 0))

class Frame:
    def __init__(self, img, pm, hm):
        self.img = img          # float32 HxWx3
        self.pm = pm            # person mask float 0..1
        self.hm = hm            # dilated head mask (bool)
        self.head_overlap = 0
        self.dec = None

    def blit(self, spr, cx, cy, alpha=1.0, behind=False, scale=1.0, rot=0.0):
        if alpha <= 0.003: return
        spr = rotated(scaled(spr, scale), rot)
        h, w = spr.shape[:2]
        x0, y0 = int(round(cx - w / 2)), int(round(cy - h / 2))
        X0, Y0, X1, Y1 = max(0, x0), max(0, y0), min(W, x0 + w), min(H, y0 + h)
        if X1 <= X0 or Y1 <= Y0: return
        s = spr[Y0 - y0:Y1 - y0, X0 - x0:X1 - x0]
        a = s[..., 3:4] * (alpha / 255.0)
        if behind:
            a = a * (1.0 - self.pm[Y0:Y1, X0:X1, None])
            if self.dec is not None:   # matting composite: replace the sky share (estimate B) of each edge pixel, keep the hair share
                d = self.img[Y0:Y1, X0:X1]
                d += a * (s[..., :3] - self.dec[Y0:Y1, X0:X1]); np.clip(d, 0, 255, out=d)
                return
        else:
            ov = np.count_nonzero((a[..., 0] > 0.05) & self.hm[Y0:Y1, X0:X1])
            self.head_overlap += ov
        d = self.img[Y0:Y1, X0:X1]
        d *= (1 - a); d += s[..., :3] * a

# ---------------------------------------------------------------- text
def text_layer(text, size, weight=800, fill=(255, 255, 255), stroke=0, stroke_fill=(0, 0, 0),
               extrude=0, extrude_fill=(0, 0, 0), gradient=None, shadow=0, pad=40, fixed_line=False):
    f = font(size, weight)
    tmp = ImageDraw.Draw(Image.new("L", (1, 1)))
    bb = tmp.textbbox((0, 0), text, font=f, stroke_width=stroke, direction="rtl", language="he")
    if fixed_line:  # same vertical box for every word -> shared baseline
        asc, desc = f.getmetrics()
        bb = (bb[0], -stroke, bb[2], asc + desc + stroke)
    tw, th = bb[2] - bb[0], bb[3] - bb[1]
    Wd, Hd = tw + 2 * pad + extrude, th + 2 * pad + extrude
    org = (pad - bb[0], pad - bb[1])
    out = Image.new("RGBA", (Wd, Hd), (0, 0, 0, 0))
    def mask(off=(0, 0), sw=stroke):
        m = Image.new("L", (Wd, Hd), 0)
        ImageDraw.Draw(m).text((org[0] + off[0], org[1] + off[1]), text, font=f, fill=255,
                               stroke_width=sw, stroke_fill=255, direction="rtl", language="he")
        return m
    if shadow:
        sm = mask((extrude + shadow // 2, extrude + shadow), stroke).filter(ImageFilter.GaussianBlur(shadow))
        sl = Image.new("RGBA", (Wd, Hd), (0, 0, 0, 255)); sl.putalpha(sm.point(lambda v: int(v * 0.55)))
        out = Image.alpha_composite(out, sl)
    for k in range(extrude, 0, -1):
        m = mask((k, k), stroke)
        c = tuple(int(v * (0.75 + 0.25 * (1 - k / max(1, extrude)))) for v in extrude_fill)
        l = Image.new("RGBA", (Wd, Hd), c + (255,)); l.putalpha(m)
        out = Image.alpha_composite(out, l)
    if stroke:
        l = Image.new("RGBA", (Wd, Hd), stroke_fill + (255,)); l.putalpha(mask((0, 0), stroke))
        out = Image.alpha_composite(out, l)
    m = mask((0, 0), 0)
    if gradient:
        c0, c1 = np.array(gradient[0], np.float32), np.array(gradient[1], np.float32)
        yy = np.linspace(0, 1, Hd)[:, None, None]
        g = (c0 * (1 - yy) + c1 * yy) * np.ones((1, Wd, 1))
        l = Image.fromarray(g.astype(np.uint8), "RGB").convert("RGBA")
    else:
        l = Image.new("RGBA", (Wd, Hd), tuple(fill) + (255,))
    l.putalpha(m)
    out = Image.alpha_composite(out, l)
    return out

def to_np(im): return np.asarray(im).astype(np.float32)

def rounded(w, h, r, fill, grad=None, border=None, shadow=0):
    pad = shadow * 2 + 4
    can = Image.new("RGBA", (w + 2 * pad, h + 2 * pad), (0, 0, 0, 0))
    if shadow:
        sm = Image.new("L", can.size, 0)
        ImageDraw.Draw(sm).rounded_rectangle((pad, pad + shadow // 2, pad + w, pad + h + shadow // 2), r, fill=120)
        sm = sm.filter(ImageFilter.GaussianBlur(shadow))
        sl = Image.new("RGBA", can.size, (5, 15, 35, 255)); sl.putalpha(sm)
        can = Image.alpha_composite(can, sl)
    m = Image.new("L", can.size, 0)
    ImageDraw.Draw(m).rounded_rectangle((pad, pad, pad + w, pad + h), r, fill=255)
    if grad:
        c0, c1 = np.array(grad[0], np.float32), np.array(grad[1], np.float32)
        xx = np.linspace(0, 1, can.size[1])[:, None, None]
        g = (c0 * (1 - xx) + c1 * xx) * np.ones((1, can.size[0], 1))
        body = Image.fromarray(g.clip(0, 255).astype(np.uint8), "RGB").convert("RGBA")
        if len(grad[0]) == 3: pass
        body.putalpha(m.point(lambda v: int(v * (fill[3] / 255 if len(fill) == 4 else 1))))
    else:
        body = Image.new("RGBA", can.size, fill[:3] + (255,))
        body.putalpha(m.point(lambda v: int(v * (fill[3] / 255 if len(fill) == 4 else 1))))
    can = Image.alpha_composite(can, body)
    if border:
        bl = Image.new("RGBA", can.size, (0, 0, 0, 0))
        ImageDraw.Draw(bl).rounded_rectangle((pad, pad, pad + w, pad + h), r, outline=border[0], width=border[1])
        can = Image.alpha_composite(can, bl)
    # glossy highlight on top half
    gl = Image.new("L", can.size, 0)
    ImageDraw.Draw(gl).rounded_rectangle((pad + 3, pad + 3, pad + w - 3, pad + h // 2), max(1, r - 3), fill=38)
    gl = Image.composite(gl, Image.new("L", can.size, 0), m)
    wl = Image.new("RGBA", can.size, (255, 255, 255, 255)); wl.putalpha(gl)
    can = Image.alpha_composite(can, wl)
    return can

# ---------------------------------------------------------------- content
DAYS = [("להיערך", "לגשם חריג", "warning_3d.png", "storm"),
        ("שלישי בלילה–שבת", "1-5.12", "cloud_with_lightning_and_rain_3d.png", "storm"),
        ("הרבה גשם", "בזמן קצר", "cloud_with_rain_3d.png", "rain"),
        ("סבירות גבוהה", "להצפות", "water_wave_3d.png", "rain"),
        ("גוש דן, ת״א", "ומישור החוף", "round_pushpin_3d.png", "rain"),
        ("ימים עמוסי", "פקקים", "automobile_3d.png", "storm"),
        ("דבר קטן", "הבדל גדול", "light_bulb_3d.png", "sun"),
        ("ניקוז חסום", "= הצפה", "cross_mark_3d.png", "storm"),
        ("לנקות", "פתחי ניקוז", "check_mark_button_3d.png", "rain"),
        ("להוריד", "עדניות", "warning_3d.png", "cloud"),
        ("רוח חזקה", "מרביעי", "wind_face_3d.png", "cloud")]
DAYCARD = []   # no side graphics
THEME = {"sun": ((255, 196, 40), (255, 112, 30)), "rain": ((64, 156, 255), (36, 90, 220)),
         "storm": ((90, 110, 255), (40, 50, 170)), "cloud": ((150, 170, 200), (90, 110, 150))}
SCREEN_WINDOWS = []
TS = 0
BEHIND = []
LIGHTNING = []
CHIPS = []
FOLLOW_T0, TAP_T = 47.9, 48.35
# forecast boards at the top (source seconds) -> r21/gpt/b{k}.png
BOARDS = []
TITLE_BACK = 47.85
TITLE_T1 = 9.2                     # title -> rain-amounts board
RS_T0, RS_T1 = -9.0, -8.5         # radar screen behind him; title returns after
AM_T0, AM_T1 = -7.0, -6.0          # rain-amounts board above his head
AM_HL = []          # "100+ mm in Tel Aviv"
RAIN_AMTS = [("ראשל״צ", 95), ("נגבה", 80), ("אשדוד", 80), ("ניצן", 75), ("נס ציונה", 68), ("אשקלון", 67), ("צובה", 60), ("ירושלים", 50)]
BOARD_W, BOARD_CY = 640, 0
KW_Y, SUB_Y = 1338, 1495
SAFE_W = 720

def draw_screen(F, t):
    return

RS_X0, RS_Y0, RS_W, RS_H = 70, 288, 940, 604
RS_ROW0, RS_ROWH = 404, 60
NAME_R, VAL_R, BAR_R, BAR_L = 975, 790, 668, 118
@functools.lru_cache(None)
def rain_screen_base():
    can = Image.new("RGBA", (RS_W, RS_H), (0, 0, 0, 0))
    d = ImageDraw.Draw(can)
    # TV-style glass screen: dark navy, thin bright rim, faint scanlines
    d.rounded_rectangle((0, 0, RS_W - 1, RS_H - 1), 30, fill=(8, 20, 48, 214), outline=(120, 200, 255, 235), width=4)
    arr = np.asarray(can).astype(np.float32)
    sl = (np.arange(RS_H) % 4 == 0)[:, None] * 10.0
    arr[..., :3] = np.clip(arr[..., :3] + sl[..., None], 0, 255)
    can = Image.fromarray(arr.astype(np.uint8))
    hdr = text_layer("כמויות הגשם ביממה האחרונה", 50, 800, fill=(255, 255, 255), pad=0)
    can.alpha_composite(hdr, ((RS_W - hdr.size[0]) // 2, 22))
    d = ImageDraw.Draw(can)
    d.rounded_rectangle((RS_W // 2 - 150, 90, RS_W // 2 + 150, 96), 3, fill=(255, 210, 60, 255))
    for k, (nm, v) in enumerate(RAIN_AMTS):
        cy = RS_ROW0 - RS_Y0 + k * RS_ROWH + RS_ROWH // 2
        n = text_layer(nm, 40, 800, fill=(255, 255, 255), pad=0)
        can.alpha_composite(n, (NAME_R - RS_X0 - n.size[0], cy - n.size[1] // 2 - 4))
        nt = text_layer(str(v), 42, 800, fill=(255, 214, 70), pad=0)          # number on the right (read first, RTL)
        ut = text_layer("מ״מ", 30, 700, fill=(255, 214, 70), pad=0)            # unit to its left
        xr = VAL_R - RS_X0
        can.alpha_composite(nt, (xr - nt.size[0], cy - nt.size[1] // 2 - 4))
        can.alpha_composite(ut, (xr - nt.size[0] - 8 - ut.size[0], cy - ut.size[1] // 2 - 1))
    return np.asarray(can).astype(np.float32)

import radar_screen4 as RSC
RSC.FPS_LOOP = 5            # last hour only (13 frames) -> slower loop
CL_SCHED = [(6.6, 0), (13.5, 1), (16.6, 2), (19.0, 3), (20.2, 4), (21.4, 5), (22.8, 6), (25.1, 7), (29.5, 8), (31.8, 9), (34.1, 10), (36.0, 11), (37.6, 13), (38.9, 14)]
import amounts_screen4 as AMS
ASHDOD = None
def draw_rain_screen(F, t):
    if AM_T0 - 0.01 <= t <= AM_T1 + 0.01:
        a = ease_out_cubic(clamp((t - AM_T0) / 0.35)) * (1 - clamp((t - (AM_T1 - 0.3)) / 0.3))
        if a > 0.003:
            spr = AMS.panel(t, AM_T0, AM_T1)
            sc = 0.94 + 0.06 * ease_out_cubic(clamp((t - AM_T0) / 0.35))
            F.blit(spr, AMS.AX0 + AMS.AW / 2, AMS.AY0 + AMS.AH / 2, alpha=a, behind=True, scale=sc)
    if not (RS_T0 - 0.01 <= t <= RS_T1 + 0.01): return
    a = ease_out_cubic(clamp((t - RS_T0) / 0.35)) * (1 - clamp((t - (RS_T1 - 0.3)) / 0.3))
    if a <= 0.003: return
    spr = RSC.panel(t, RS_T0 + 0.4, None)
    sc = 0.94 + 0.06 * ease_out_cubic(clamp((t - RS_T0) / 0.35))
    F.blit(spr, RSC.PX0 + RSC.PW / 2, RSC.PY0 + RSC.PH / 2, alpha=a, behind=True, scale=sc)

# --- cinematic realistic weather icons behind him (AI-rendered, r44/ic/ic*.png)
WX = [  # t0, t1, icon, day line, caption, caption colour, side
    (6.66, 13.72, 0, "שישי, 18.12", "התחממות קלה", (255, 214, 90), 1),
    (13.76, 19.02, 1, "שבת, 19.12", "ענני נוצה ושקיעה יפה", (255, 170, 120), -1),
    (19.06, 23.56, 2, "ראשון-שני, 20-21.12", "התחממות ורוח יבשה", (255, 214, 90), 1),
    (23.6, 36.12, 3, "רביעי-חמישי, 23-24.12", "שרב קל · 28-30 מעלות", (255, 150, 60), -1),
    (36.16, 39.78, 4, "רביעי-חמישי, 23-24.12", "רוח מזרחית ואובך", (235, 205, 150), 1),
    (39.82, 41.86, 5, "שישי, 25.12", "עדיין יבש", (255, 214, 90), -1),
    (41.9, 51.95, 6, "מראשון, 27.12", "חוזר הגשם?", (150, 222, 255), 1),
]
WX_GLOW = {0: (255, 226, 150), 1: (255, 150, 90), 2: (255, 210, 110), 3: (255, 170, 70), 4: (230, 190, 130), 5: (255, 220, 120), 6: (120, 160, 220)}
@functools.lru_cache(None)
def wx_icon(k, size):
    im = Image.open(os.path.join(HERE, "r51", "ic", "ic%d.png" % k)).convert("RGBA")
    al = np.asarray(im)[..., 3]; ys, xs = np.where(al > 12); im = im.crop((xs.min(), ys.min(), xs.max() + 1, ys.max() + 1))
    s_ = size / max(im.size); im = im.resize((int(im.size[0] * s_), int(im.size[1] * s_)), Image.LANCZOS)
    return np.asarray(im).astype(np.float32)
@functools.lru_cache(None)
def wx_card(k):
    import title_sketches3 as TS3
    _, _, _, day, cap, col, _ = WX[k]
    l0 = TS3.styled(day, 62, stroke=7)
    l1 = TS3.styled(cap, 96, fill=col, stroke=11)
    a = TS3.stack([l0, l1], [-30])
    sc = min(1.0, 880 / a.shape[1], 300 / a.shape[0])
    return cv2.resize(a, (int(a.shape[1] * sc), int(a.shape[0] * sc)), interpolation=cv2.INTER_AREA)
WX = []
WX_SZ = 590
def draw_wx(F, t):
    for k, (t0, t1, ic, day, cap, col, side) in enumerate(WX):
        if not (t0 - 0.02 <= t <= t1 + 0.45): continue
        pin = clamp((t - t0) / 0.55); pout = clamp((t - t1) / 0.4)
        e = ease_out_cubic(pin)
        a = e * (1 - pout)
        if a <= 0.003: continue
        cx = 540 + side * 255 + side * (1 - e) * 260 - side * ease_out_cubic(pout) * 120
        cy = 650 + math.sin((t - t0) * 1.6 + k) * 10
        sc = (0.82 + 0.18 * ease_out_back(pin, 1.4)) * (1 + 0.035 * clamp((t - t0) / max(1, t1 - t0)))
        F.blit(glow(int(WX_SZ * 2.1), WX_GLOW[ic]), cx, cy, alpha=a * 0.55, behind=True, scale=sc)
        F.blit(wx_icon(ic, WX_SZ), cx, cy, alpha=a, behind=True, scale=sc, rot=math.sin((t - t0) * 1.1) * 2.5)
        # caption card on top (front, well above his head)
        cin = clamp((t - t0 - 0.1) / 0.4); ca = ease_out_cubic(cin) * (1 - clamp((t - t1) / 0.25))
        if ca > 0.003:
            spr = wx_card(k)
            F.blit(spr, 540, 284 + spr.shape[0] / 2 + (1 - ease_out_cubic(cin)) * 40, alpha=ca)

# --- explainer screen behind him (AI photoreal images + animated overlays)
SC_X0, SC_Y0, SC_W, SC_H = 70, 282, 940, 580
SC_T0, SC_T1 = 9.25, 47.85
DSC_T0 = 36.0
SEGS = [(36.0, 40.3, 3, "", "plain", []), (40.3, 42.2, 0, "", "plain", []), (42.2, 47.85, 8, "", "night", [])]
DAYINFO = {0: ("שלישי-רביעי", "29-30.12", "עדיין אווירת חורף", "גשם מדי פעם · הפוגות עם שמש", 9, (150, 222, 255)),
 1: ("חמישי", "31.12", "הגשם מסתיים", "", 5, (255, 214, 90)),
 2: ("ליל השנה החדשה", "", "קר אבל יבש", "אין בעיה לחגוג בחוץ", 10, (255, 214, 90))}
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
def day_panel(t):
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
# --- ICON-IL (IMS) rain forecast map behind him: dark relief base, hourly rain re-coloured, tilted camera
import tmap50 as TM
MAP_T0, MAP_T1 = 9.25, 36.0
RUN0 = (2026, 12, 26, 0)                     # ICON-IL 00Z 26.12, local = UTC+2
STEPK = [(9.25, 43.0), (12.4, 48.0), (21.5, 55.0), (26.6, 57.0), (30.1, 61.0), (35.95, 72.0)]
CAMK = [(9.25, (32.88, 35.35, 1.30)), (12.5, (32.88, 35.35, 1.30)), (15.0, (32.52, 35.12, 1.75)), (26.4, (32.40, 35.08, 1.85)),
        (28.4, (31.95, 35.0, 1.80)), (30.3, (31.95, 35.0, 1.80)), (32.6, (31.45, 34.98, 2.75)), (36.0, (31.40, 34.98, 2.85))]
GUST_T = (21.6, 26.55)
RCITIES = [("חיפה", 32.80, 34.99), ("טבריה", 32.79, 35.53), ("קריית שמונה", 33.21, 35.57), ("נתניה", 32.33, 34.86), ("תל אביב", 32.08, 34.78),
           ("ירושלים", 31.77, 35.21), ("אשקלון", 31.67, 34.57), ("באר שבע", 31.25, 34.79), ("דימונה", 31.07, 35.03), ("אילת", 29.56, 34.95)]
DAYN = ["ראשון", "שני", "שלישי", "רביעי", "חמישי", "שישי", "שבת"]
def step_at(t):
    return float(np.interp(t, [a for a, b in STEPK], [b for a, b in STEPK]))
def step_local(s):
    import datetime as _dt
    d = _dt.datetime(*RUN0) + _dt.timedelta(hours=s + 2)
    return d
def smooth5(x): x = clamp(x); return x * x * x * (x * (6 * x - 15) + 10)
def r_cam(t):
    for (a, ka), (b, kb) in zip(CAMK, CAMK[1:]):
        if t <= b:
            u = smooth5((t - a) / max(1e-3, b - a)); return tuple(ka[i] + (kb[i] - ka[i]) * u for i in range(3))
    return CAMK[-1][1]
@functools.lru_cache(1)
def r_pyr():
    a = np.asarray(Image.open(os.path.join(HERE, "r51", "rbase.png")).convert("RGB")).astype(np.float32)
    a = a * 0.80
    lv = [a.astype(np.uint8)]
    for _ in range(4): lv.append(cv2.pyrDown(lv[-1]))
    return lv
RDS = 4                                      # rain layer is built at 1/4 of the base resolution
@functools.lru_cache(1)
def r_grid():
    a = np.fromfile(os.path.join(HERE, "r51", "icon", "tp.bin"), "<i2").reshape(91, 281, 201).astype(np.float32) * 0.01
    w, h = TM.W // RDS, TM.H // RDS
    xs = (np.arange(w, dtype=np.float32) + 0.5) * RDS; ys = (np.arange(h, dtype=np.float32) + 0.5) * RDS
    lon = TM.LON0 + xs / TM.W * (TM.LON1 - TM.LON0)
    myv = TM.my(TM.LAT1) - ys / TM.H * (TM.my(TM.LAT1) - TM.my(TM.LAT0)); lat = np.degrees(2 * np.arctan(np.exp(myv)) - np.pi / 2)
    gx = ((lon - 32.0) / 0.025).astype(np.float32); gy = ((36.0 - lat) / 0.025).astype(np.float32)
    mx, my_ = np.meshgrid(gx, gy)
    inside = ((mx >= 0) & (mx <= 200) & (my_ >= 0) & (my_ <= 280)).astype(np.float32)
    edge = np.minimum.reduce([mx, 200 - mx, my_, 280 - my_]); fade = np.clip(edge / 12, 0, 1) * inside
    return a, mx, my_, fade
@functools.lru_cache(8)
def r_step(s):
    a, mx, my_, fade = r_grid()
    g = cv2.GaussianBlur(a[min(90, max(0, s))], (0, 0), 0.9)
    return cv2.remap(g, mx, my_, cv2.INTER_CUBIC, borderMode=cv2.BORDER_CONSTANT, borderValue=0) * fade
RST = [(0.08, (120, 200, 255), 0.0), (0.25, (110, 195, 255), 0.42), (0.7, (50, 150, 255), 0.62), (1.5, (35, 95, 240), 0.72),
       (3.0, (40, 205, 120), 0.78), (6.0, (250, 225, 40), 0.84), (11.0, (255, 140, 25), 0.88), (20.0, (235, 35, 60), 0.92)]
@functools.lru_cache(1)
def r_lut():
    v = np.linspace(-1.3, 1.4, 512)                   # log10 mm/h
    xs = [math.log10(a) for a, c, al in RST]
    rgb = np.stack([np.interp(v, xs, [c[i] for a, c, al in RST]) for i in range(3)], 1).astype(np.float32)
    al = np.interp(v, xs, [al for a, c, al in RST]).astype(np.float32)
    return rgb, al
def r_field(t):
    s = step_at(t); s0 = int(math.floor(s)); f = s - s0
    return r_step(s0) * (1 - f) + r_step(s0 + 1) * f
TILT = 0.18
RHS = cv2.getPerspectiveTransform(np.float32([[-TILT * SC_W, -30], [SC_W * (1 + TILT), -30], [SC_W, SC_H], [0, SC_H]]),
                                  np.float32([[0, 0], [SC_W, 0], [SC_W, SC_H], [0, SC_H]]))
FOCUS_Y = 300
def r_view(t):
    la, lo, span = r_cam(t)
    px, py = TM.proj(lo, la)
    _, y0 = TM.proj(lo, la + span / 2); _, y1 = TM.proj(lo, la - span / 2)
    s = SC_H / (y1 - y0)
    return px, py, s
def r_toP(t):
    px, py, s = r_view(t)
    def f(lon, lat):
        x, y = TM.proj(lon, lat); p = RHS @ np.array([SC_W / 2 + s * (x - px), FOCUS_Y + s * (y - py), 1.0]); return p[0] / p[2], p[1] / p[2]
    return f
@functools.lru_cache(None)
def r_txt(txt, size, col=(255, 255, 255), weight=800, stroke=5):
    return np.asarray(text_layer(txt, size, weight, fill=col, stroke=stroke, stroke_fill=(6, 10, 24), pad=6)).astype(np.float32)
@functools.lru_cache(None)
def r_header():
    import title_sketches3 as TS3
    a = TS3.styled("צפי הגשם", 66, fill=(255, 255, 255), stroke=7)
    b = r_txt("מודל ICON · השירות המטאורולוגי", 24, (170, 215, 255), 700, 3)
    return a, b
@functools.lru_cache(None)
def r_chip(day, hh):
    w, h = 350, 92
    can = Image.new("RGBA", (w, h), (0, 0, 0, 0)); d = ImageDraw.Draw(can)
    d.polygon([(14, 0), (w, 0), (w - 14, h), (0, h)], fill=(10, 18, 40, 225))
    d.polygon([(14, 0), (w, 0), (w - 3, 10), (11, 10)], fill=(70, 160, 255, 255))
    a = text_layer(day, 34, 800, fill=(150, 215, 255), pad=0); b = text_layer(hh, 44, 800, fill=(255, 255, 255), pad=0)
    can.alpha_composite(b, (30, 28)); can.alpha_composite(a, (w - 30 - a.size[0], 34))
    return np.asarray(can).astype(np.float32)
@functools.lru_cache(1)
def r_legend():
    w, h = 220, 70
    can = Image.new("RGBA", (w, h), (0, 0, 0, 0)); d = ImageDraw.Draw(can)
    d.rounded_rectangle((0, 0, w - 1, h - 1), 12, fill=(8, 12, 26, 205))
    rgb, al = r_lut(); bw = w - 40
    bar = np.zeros((12, bw, 4), np.uint8)
    idx = np.linspace(60, 511, bw).astype(int); bar[..., :3] = rgb[idx][None]; bar[..., 3] = 255
    can.alpha_composite(Image.fromarray(bar, "RGBA"), (20, 12))
    a = text_layer("חלש", 20, 700, fill=(150, 200, 255), pad=0); b = text_layer("חזק", 20, 700, fill=(255, 120, 90), pad=0)
    m = text_layer("מ״מ לשעה", 17, 700, fill=(160, 175, 200), pad=0)
    can.alpha_composite(b, (20, 34)); can.alpha_composite(a, (w - 20 - a.size[0], 34)); can.alpha_composite(m, ((w - m.size[0]) // 2, 40))
    return np.asarray(can).astype(np.float32)
@functools.lru_cache(1)
def r_gust():
    import title_sketches3 as TS3
    a = TS3.styled("משבי רוח עד 90 קמ״ש", 64, fill=(255, 214, 60), stroke=7)
    b = TS3.styled("לקשור חפצים במרפסות", 40, fill=(255, 255, 255), stroke=5)
    ic = sc_dicon(2, 120)
    return a, b, ic
@functools.lru_cache(1)
def r_vig():
    yy, xx = np.mgrid[0:SC_H, 0:SC_W].astype(np.float32)
    haze = np.clip(1 - yy / (SC_H * 0.5), 0, 1) ** 1.7 * 0.35
    vig = np.clip(((xx / SC_W - 0.5) ** 2 * 1.5 + (yy / SC_H - 0.6) ** 2 * 1.1), 0, 1)
    return haze, vig
def r_streaks(img, t, st):
    lines = []
    for j in range(9):
        y = 150 + j * 46 + 10 * math.sin(j * 1.7)
        for n in range(3):
            ph = ((t * 0.55 + j * 0.37 + n / 3) % 1.0); x = 10 + ph * 700; fade = math.sin(ph * math.pi)
            for s_ in range(10):
                x1 = x - s_ * 9; x2 = x1 - 9
                yy = lambda xx: y + 12 * math.sin(xx / 90 + j) - (xx - 10) * 0.10
                lines.append(((x1, yy(x1)), (x2, yy(x2)), fade * (1 - s_ / 10) * st))
    glow_lines(img, lines, (225, 240, 255), 3, 5, 0.8)
def rain_panel(t):
    px, py, s = r_view(t)
    lvf = min(3.999, max(0.0, math.log2(0.75 / s))) if s < 0.75 else 0.0
    l0 = int(lvf); fr = lvf - l0
    def warp(src, k):
        A = np.array([[s * k, 0, SC_W / 2 - s * px], [0, s * k, FOCUS_Y - s * py], [0, 0, 1]], np.float64)
        return cv2.warpPerspective(src, RHS @ A, (SC_W, SC_H), flags=cv2.INTER_LINEAR, borderMode=cv2.BORDER_CONSTANT, borderValue=(5, 14, 32))
    img = warp(r_pyr()[l0], 2 ** l0).astype(np.float32)
    if fr > 0.02 and l0 < 4: img = img * (1 - fr) + warp(r_pyr()[l0 + 1], 2 ** (l0 + 1)).astype(np.float32) * fr
    # rain
    R = warp(r_field(t).astype(np.float32), RDS)
    lv = np.clip((np.log10(np.maximum(R, 1e-3)) + 1.3) / 2.7 * 511, 0, 511).astype(np.int32)
    rgb, al = r_lut(); A_ = al[lv] * (R > 0.06)
    A_ = cv2.GaussianBlur(A_, (0, 0), 1.2)
    C = rgb[lv]
    # subtle inner glow on heavy cells
    hv = cv2.GaussianBlur(np.clip((R - 2.5) / 8, 0, 1), (0, 0), 9)
    img = img * (1 - A_[..., None]) + C * A_[..., None]
    img += hv[..., None] * np.array((80, 60, 30), np.float32) * 0.6
    haze, vig = r_vig()
    img = img * (1 - haze[..., None]) + np.array((30, 55, 95), np.float32) * haze[..., None]
    img *= (1 - vig * 0.5)[..., None]
    # cities
    toP = r_toP(t)
    for (n, la, lo) in RCITIES:
        x, y = toP(lo, la)
        if not (20 < x < SC_W - 20 and 175 < y < SC_H - 10): continue
        cv2.circle(img, (int(x), int(y)), 6, (255, 255, 255), -1, cv2.LINE_AA)
        cv2.circle(img, (int(x), int(y)), 3, (20, 30, 60), -1, cv2.LINE_AA)
        lab = r_txt(n, 28, (255, 255, 255), 800, 5)
        left = lo < 35.1 and n not in ("ירושלים", "דימונה")
        paste(img, lab, x - 10 - lab.shape[1] / 2 if left else x + 10 + lab.shape[1] / 2, y, 1.0)
    # gust overlay
    ga = ease_out_cubic(clamp((t - GUST_T[0]) / 0.5)) * (1 - clamp((t - GUST_T[1]) / 0.4))
    if ga > 0: r_streaks(img, t, 0.75 * ga)
    m, rim, band = sc_frame()
    img = img * (1 - band[..., None] * 0.92) + np.array([3, 6, 16], np.float32) * band[..., None] * 0.92
    # header (right) + time chip (left) + progress bar
    ha = ease_out_cubic(clamp((t - MAP_T0 - 0.15) / 0.5))
    a, b = r_header()
    paste_r(img, a, 912 + (1 - ha) * 50, 20 + a.shape[0] / 2, ha); paste_r(img, b, 908 + (1 - ha) * 50, 18 + a.shape[0] + b.shape[0] / 2 - 6, ha)
    d = step_local(int(round(step_at(t))))
    chip = r_chip("%s %d.12" % (DAYN[(d.weekday() + 1) % 7], d.day), "%02d:00" % d.hour)
    paste(img, chip, 24 + chip.shape[1] / 2, 62, ha)
    # timeline bar: Sun 20:00 .. Tue 02:00
    u = clamp((step_at(t) - 42) / (72 - 42)); bx0, bx1, by = 40, 900, 136
    ov = img.copy()
    cv2.line(ov, (bx0, by), (bx1, by), (90, 110, 150), 4, cv2.LINE_AA)
    cv2.line(ov, (bx1, by), (int(bx1 - (bx1 - bx0) * u), by), (90, 190, 255), 4, cv2.LINE_AA)
    for sstep, nm in ((46, "שני"), (70, "שלישי")):
        xx_ = int(bx1 - (bx1 - bx0) * (sstep - 42) / 30); cv2.line(ov, (xx_, by - 8), (xx_, by + 8), (200, 215, 240), 2, cv2.LINE_AA)
        tl = r_txt(nm, 20, (200, 215, 240), 700, 3); paste(ov, tl, xx_ - 6 - tl.shape[1] / 2, by + 16)
    cv2.circle(ov, (int(bx1 - (bx1 - bx0) * u), by), 8, (255, 255, 255), -1, cv2.LINE_AA)
    img = img * (1 - 0.95 * ha) + ov * (0.95 * ha)
    paste(img, r_legend(), SC_W - 20 - 110, SC_H - 48, ha)
    if ga > 0:
        gA, gB, gI = r_gust(); sc_ = 0.85 + 0.15 * ease_out_back(clamp((t - GUST_T[0]) / 0.6), 1.5)
        gA2 = cv2.resize(gA, (int(gA.shape[1] * sc_), int(gA.shape[0] * sc_)), interpolation=cv2.INTER_LINEAR)
        yy = np.arange(SC_H, dtype=np.float32)[:, None]
        dim = (np.exp(-((yy - 225) / 90) ** 2) * 0.55 * ga)[..., None]
        img = img * (1 - dim) + np.array((4, 8, 22), np.float32) * dim
        paste(img, gA2, SC_W / 2 + 40, 205, ga); paste(img, gB, SC_W / 2 + 40, 272 + (1 - ga) * 12, ga)
        paste(img, gI, SC_W / 2 + 40 - gA2.shape[1] / 2 - 80, 222 + math.sin(t * 2.4) * 5, ga)
    img = img * (1 - rim[..., None] * 0.9) + np.array([140, 205, 255], np.float32) * rim[..., None] * 0.9
    return np.concatenate([np.clip(img, 0, 255), (m * 255)[..., None]], 2).astype(np.float32)

def draw_screen48(F, t):
    if not (SC_T0 - 0.01 <= t <= SC_T1 + 0.35): return
    a = ease_out_cubic(clamp((t - SC_T0) / 0.4)) * (1 - clamp((t - SC_T1) / 0.35))
    if a <= 0.003: return
    sc = 0.93 + 0.07 * ease_out_cubic(clamp((t - SC_T0) / 0.4))
    tt = min(t, SC_T1 - 0.01)
    if tt < DSC_T0: P = rain_panel(tt)
    else:
        P = day_panel(tt)
        if tt < DSC_T0 + 0.5:
            u = ease_in_out((tt - DSC_T0) / 0.5); P = rain_panel(DSC_T0 - 0.01) * (1 - u) + P * u
    F.blit(P, SC_X0 + SC_W / 2, SC_Y0 + SC_H / 2, alpha=a, behind=True, scale=sc)

WA_T0 = 999.0
@functools.lru_cache(None)
def wa_logo(S):
    k = 4; s = S * k
    im = Image.new("RGBA", (s, s), (0, 0, 0, 0)); d = ImageDraw.Draw(im)
    c = s / 2; R = s * 0.46
    d.ellipse((c - R, c - R, c + R, c + R), fill=(37, 211, 102, 255))
    r = s * 0.30; w = int(s * 0.055)
    d.ellipse((c - r, c - r, c + r, c + r), outline=(255, 255, 255, 255), width=w)
    # bubble tail (bottom-left)
    d.polygon([(c - r * 0.62, c + r * 0.62), (c - r * 1.08, c + r * 1.10), (c - r * 0.30, c + r * 0.93)], fill=(255, 255, 255, 255))
    d.ellipse((c - r + w, c - r + w, c + r - w, c + r - w), fill=(37, 211, 102, 255))
    from PIL import ImageFont
    fe = ImageFont.truetype('/usr/share/fonts/truetype/noto/NotoColorEmoji.ttf', 109)
    em = Image.new('RGBA', (160, 160), (0, 0, 0, 0)); ImageDraw.Draw(em).text((10, 10), '\U0001F4DE', font=fe, embedded_color=True)
    al = em.getchannel('A'); bb = al.getbbox(); al = al.crop(bb)
    hsz = int(r * 1.05); al = al.resize((hsz, int(hsz * al.size[1] / al.size[0])), Image.LANCZOS)
    wh = Image.new('RGBA', al.size, (255, 255, 255, 255)); wh.putalpha(al)
    base = Image.new("RGBA", (s, s), (0, 0, 0, 0)); d2 = ImageDraw.Draw(base)
    d2.ellipse((c - R, c - R, c + R, c + R), fill=(37, 211, 102, 255))
    d2.ellipse((c - r, c - r, c + r, c + r), outline=(255, 255, 255, 255), width=w)
    d2.polygon([(c - r * 0.62, c + r * 0.62), (c - r * 1.08, c + r * 1.10), (c - r * 0.30, c + r * 0.93)], fill=(255, 255, 255, 255))
    d2.ellipse((c - r + w, c - r + w, c + r - w, c + r - w), fill=(37, 211, 102, 255))
    base.alpha_composite(wh, (int(c - wh.size[0] / 2), int(c - wh.size[1] / 2)))
    return base.resize((S, S), Image.LANCZOS)
@functools.lru_cache(None)
def wa_card():
    w, h = 200, 290
    base = rounded(w, h, 32, (255, 255, 255, 248), shadow=14)
    pad = (base.size[0] - w) // 2
    lg = wa_logo(104)
    base.alpha_composite(lg, (pad + (w - 104) // 2, pad + 12))
    t1 = text_layer("ערוץ הוואטסאפ", 30, 800, fill=(18, 24, 38), pad=0)
    t2 = text_layer("88K", 50, 800, fill=(7, 94, 84), pad=0)
    t3 = text_layer("עוקבים", 26, 600, fill=(110, 118, 132), pad=0)
    base.alpha_composite(t1, (pad + (w - t1.size[0]) // 2, pad + 124))
    base.alpha_composite(t2, (pad + (w - t2.size[0]) // 2, pad + 164))
    base.alpha_composite(t3, (pad + (w - t3.size[0]) // 2, pad + 226))
    return to_np(base)
@functools.lru_cache(None)
def wa_label():
    im = text_layer("הקישור בביו", 34, 800, fill=(255, 255, 255), pad=0)
    w, h = im.size; can = Image.new("RGBA", (w + 36, h + 20), (0, 0, 0, 0))
    ImageDraw.Draw(can).rounded_rectangle((0, 0, w + 35, h + 19), (h + 20) // 2, fill=(37, 211, 102, 240))
    can.alpha_composite(im, (18, 7))
    return to_np(can)
def draw_wa(F, t):
    if t < WA_T0 + 0.15: return
    p = clamp((t - WA_T0 - 0.15) / 0.45); e = ease_out_back(p, 1.6)
    cx = 140 - (1 - ease_out_cubic(p)) * 300; cy = 790
    F.blit(wa_card(), cx, cy + math.sin((t - WA_T0) * 2.4) * 4, alpha=ease_out_cubic(p), scale=(0.7 + 0.3 * e) * 0.84)
    q = clamp((t - WA_T0 - 0.6) / 0.35)
    if q > 0:
        F.blit(wa_label(), cx + 10, cy + 152, alpha=ease_out_cubic(q))
        bob = abs(math.sin((t - WA_T0) * 4.0)) * 18
        spr, _ = icon_shadowed("backhand_index_pointing_up_3d_default.png", 84, 8, 8, 0.4)
        F.blit(spr, cx, cy + 226 + bob, alpha=ease_out_cubic(q))

def strip_vis(t):
    return 1.0

MOOD = [(0, 0.0), (99, 0.0)]
RAIN = [(0, 0), (99, 0)]


def kf(t, pts):
    xs, ys = zip(*pts); return float(np.interp(t, xs, ys))
TS = KEEP[0][0] / FPS
ZOOM_CUTS = sorted(set([round(b / 30, 4) for a, b in KEEP[1:]] + [d[0] for d in DAYCARD]))

def zoom_at(t):
    tt = t - TS
    z0 = 1.0 + 0.10 * (1 - ease_out_cubic(tt / 0.55))  # intro punch-out
    if tt < 4.6:
        return z0 if tt < 0.55 else (1.0 + 0.035 * ease_in_out((tt - 0.6) / 3.8))
    prev, cur, tc = 1.035, 1.035, TS + 4.6
    vals = [1.045, 1.0]
    for i, c in enumerate([c for c in ZOOM_CUTS if c > TS + 4.6]):
        if t >= c: prev, cur, tc = cur, vals[i % 2], c
    if any(abs(tc - b) < 0.05 for _, b in CUTS): return cur  # hard cut -> instant punch
    return prev + (cur - prev) * ease_out_cubic((t - tc) / 0.16)

# rain streaks
rng = random.Random(7)
DROPS = [(rng.uniform(-200, W + 100), rng.uniform(0, H), rng.uniform(1500, 2300), rng.uniform(40, 95),
          rng.uniform(0.25, 0.75), rng.uniform(1.5, 3.2)) for _ in range(170)]
FDROPS = [(rng.choice([rng.uniform(40, 270), rng.uniform(800, 1040)]), rng.uniform(0, 1), rng.uniform(380, 560),
           rng.randint(38, 60)) for _ in range(9)]

# subtitles
FIX = {"משווי": "משבי"}
TFIX = {}
def load_words():
    ws = []
    for s in json.load(open(os.path.join(HERE, "r51", "trw.json"))):
        for w in s["words"]:
            txt = w["w"].strip()
            brk = txt.endswith((",", ".", "?", "!"))
            txt = txt.strip(",.?!")
            hit = [(a, b) for a, b in CUTS if a - 0.01 <= w["s"] < b - 0.05]
            if hit:
                if w["e"] > hit[0][1] + 0.12: w = dict(w, s=hit[0][1] + 0.01)   # word spills past the trimmed pause: snap it
                else: continue
            k = round(w["s"], 2)
            if k in TFIX: txt = TFIX[k]
            if FIX.get(txt, txt) == "": continue
            ws.append({"t": FIX.get(txt, txt), "s": w["s"], "e": w["e"], "brk": brk})
    return ws

def chunks():
    ws = load_words(); out = []; cur = []
    for i, w in enumerate(ws):
        cur.append(w)
        nxt_gap = ws[i + 1]["s"] - w["e"] if i + 1 < len(ws) else 9
        L = sum(len(x["t"]) + 1 for x in cur)
        cut_next = i + 1 < len(ws) and any(w["s"] < a <= ws[i + 1]["s"] for a, b in CUTS)
        if cut_next or w["brk"] or len(cur) >= 4 or L >= 17 or nxt_gap > 0.35:
            out.append(cur); cur = []
    if cur: out.append(cur)
    res = []
    for i, c in enumerate(out):
        t0 = c[0]["s"]; t1 = out[i + 1][0]["s"] if i + 1 < len(out) else DUR
        t1 = min(t1, c[-1]["e"] + 0.6)
        for a, b in CUTS:
            if t0 < a < t1: t1 = a
        res.append((t0, t1, c))
    return res
CHUNKS = chunks()

# ---------------------------------------------------------------- cached sprites
@functools.lru_cache(None)
def sub_word(text, active):
    return to_np(text_layer(text, 70, 800, fill=(255, 222, 40) if active else (255, 255, 255),
                            stroke=7, stroke_fill=(0, 0, 0), shadow=8, pad=24, fixed_line=True))

@functools.lru_cache(None)
def sub_word2(text, state):
    f = font(76, 800); pad = 34; st = 6
    asc, desc = f.getmetrics()
    d0 = ImageDraw.Draw(Image.new("L", (1, 1)))
    bb = d0.textbbox((0, 0), text, font=f, direction="rtl", language="he", stroke_width=st)
    w = bb[2] - bb[0] + 2 * pad; h = asc + desc + 2 * st + 2 * pad
    org = (pad - bb[0], pad + st)
    def mask(sw):
        mm = Image.new("L", (w, h), 0)
        ImageDraw.Draw(mm).text(org, text, font=f, fill=255, direction="rtl", language="he", stroke_width=sw, stroke_fill=255)
        return np.asarray(mm, np.float32) / 255
    body = mask(0); stroke = mask(st)
    out = np.zeros((h, w, 4), np.float32)
    out[..., 3] = np.roll(cv2.GaussianBlur(stroke, (0, 0), 7), 6, 0) * 200
    if state == 1:
        gl = cv2.GaussianBlur(stroke, (0, 0), 14); a = (gl * 0.85)[..., None]
        out[..., :3] = out[..., :3] * (1 - a) + np.array((255, 170, 40), np.float32) * a; out[..., 3:] = np.maximum(out[..., 3:], gl[..., None] * 230)
    sc_ = np.array((40, 22, 8) if state == 1 else (12, 14, 30), np.float32)
    a = stroke[..., None]; out[..., :3] = out[..., :3] * (1 - a) + sc_ * a; out[..., 3:] = np.maximum(out[..., 3:], stroke[..., None] * 255)
    ys = np.linspace(0, 1, h)[:, None, None]
    fill = (np.array((255, 246, 170), np.float32) * (1 - ys) + np.array((255, 176, 30), np.float32) * ys) if state == 1 else (np.array((255, 255, 255), np.float32) * (1 - ys) + np.array((226, 228, 255), np.float32) * ys)
    fill = fill * np.ones((1, w, 1), np.float32)
    a = body[..., None]; out[..., :3] = out[..., :3] * (1 - a) + fill * a
    if state == 0: out[..., 3] *= 0.62
    return out, org[1] + asc

@functools.lru_cache(None)
def chip_sprite(text, ic):
    tl = text_layer(text, 46, 800, fill=(20, 32, 62), pad=0)
    tw = tl.size[0]
    w, h = tw + 150, 92
    base = rounded(w, h, 46, (255, 255, 255, 240), border=((255, 255, 255, 255), 2), shadow=12)
    pad = (base.size[0] - w) // 2
    base.alpha_composite(tl, (pad + 32, pad + (h - tl.size[1]) // 2 - 3))
    icn = Image.open(A(ic)).convert("RGBA").resize((112, 112), Image.LANCZOS)
    can = Image.new("RGBA", (base.size[0] + 30, base.size[1] + 30), (0, 0, 0, 0))
    can.alpha_composite(base, (0, 15))
    can.alpha_composite(icn, (pad + w - 112 + 18, 15 + pad + (h - 112) // 2 - 4))
    return to_np(can)

def _ic(n, s): return Image.open(A(n)).convert("RGBA").resize((s, s), Image.LANCZOS)

@functools.lru_cache(None)
def day_icon(ic):
    can = Image.new("RGBA", (96, 96), (0, 0, 0, 0))
    if ic == "ICON_SUNRAINBOLT":   # sun + rain cloud + lightning
        can.alpha_composite(_ic("sun_behind_rain_cloud_3d.png", 92), (0, 0))
        can.alpha_composite(_ic("high_voltage_3d.png", 46), (40, 48))
    elif ic == "ICON_STORMSUN":    # storm cloud with a little sun peeking
        can.alpha_composite(_ic("sun_3d.png", 54), (42, 0))
        can.alpha_composite(_ic("cloud_with_lightning_and_rain_3d.png", 86), (0, 10))
    else:
        can.alpha_composite(_ic(ic, 96), (0, 0))
    return can

@functools.lru_cache(None)
def gpt_card(i):
    im = Image.open(os.path.join(HERE, "r29", "cards", f"cc{i}.png")).convert("RGBA")
    w = 182; h = int(im.size[1] * w / im.size[0])
    return to_np(im.resize((w, h), Image.LANCZOS))

@functools.lru_cache(None)
def day_card(i, active):
    name, date, ic, th = DAYS[i]
    w, h = 140, 178
    if active:
        base = rounded(w, h, 26, (255, 255, 255, 255), grad=THEME[th], border=((255, 255, 255, 235), 4), shadow=7)
    else:
        base = rounded(w, h, 26, (14, 26, 52, 165), border=((255, 255, 255, 70), 2), shadow=8)
    pad = (base.size[0] - w) // 2
    fs = 34
    while True:
        t1 = text_layer(name, fs, 800, fill=(255, 255, 255), pad=0, shadow=0)
        if t1.size[0] <= w - 18 or fs <= 22: break
        fs -= 2
    fs2 = 30
    while True:
        t2 = text_layer(date, fs2, 700, fill=(255, 255, 255) if active else (205, 220, 245), pad=0)
        if t2.size[0] <= w - 14 or fs2 <= 20: break
        fs2 -= 2
    base.alpha_composite(t1, (pad + (w - t1.size[0]) // 2, pad + 10))
    icn = day_icon(ic)
    base.alpha_composite(icn, (pad + (w - 96) // 2, pad + 46))
    base.alpha_composite(t2, (pad + (w - t2.size[0]) // 2, pad + h - 22 - t2.size[1]))
    return to_np(base)

@functools.lru_cache(None)
def title_parts():
    # huge gold headline, thick dark outline + 3D extrusion
    l1 = text_layer("מהפך בשבוע הבא", 104, 800, gradient=((255, 247, 120), (255, 176, 0)),
                    stroke=7, stroke_fill=(20, 12, 40), extrude=11, extrude_fill=(120, 40, 0), shadow=16, pad=80)
    # red banner subline with a white date chip built in at its left end
    t2 = text_layer("גשם ממושך משני בערב", 52, 800, fill=(255, 255, 255), pad=0, shadow=0)
    t3 = text_layer("26.11", 40, 800, fill=(200, 0, 30), pad=0)
    cw, ch = t3.size[0] + 32, 56
    w2, h2 = t2.size[0] + 70 + cw + 16, 78
    ban = rounded(w2, h2, 22, (255, 255, 255, 255), grad=((235, 30, 45), (150, 0, 25)), border=((255, 225, 90, 255), 4), shadow=7)
    bp = (ban.size[0] - w2) // 2
    chip = rounded(cw, ch, 14, (255, 255, 255, 255), grad=((255, 255, 255), (232, 236, 244)), shadow=0)
    cp = (chip.size[0] - cw) // 2
    chip.alpha_composite(t3, (cp + 16, cp + (ch - t3.size[1]) // 2 - 4))
    ban.alpha_composite(chip, (bp + 12 - cp, bp + (h2 - ch) // 2 - cp))
    ban.alpha_composite(t2, (bp + 12 + cw + 16 + 24, bp + (h2 - t2.size[1]) // 2 - 6))
    st = ban
    def fit(im, maxw):
        a = to_np(im); ys, xs = np.where(a[..., 3] > 40)
        vis = xs.max() - xs.min() + 1
        sc = min(1.0, maxw / vis)
        if sc < 1: a = cv2.resize(a, (int(a.shape[1] * sc), int(a.shape[0] * sc)), interpolation=cv2.INTER_AREA)
        return a
    return None, fit(l1, 800), fit(ban, 740)


def l2_left():
    a = title_parts()[2]; xs = np.where(a[..., 3].max(0) > 40)[0]
    return 545 - a.shape[1] / 2 + xs.min()

@functools.lru_cache(None)
def board_img(k):
    im = Image.open(os.path.join(HERE, "r29", "gpt", f"b{k}.png")).convert("RGBA")
    a = np.asarray(im)[..., 3]; ys, xs = np.where(a > 24)
    im = im.crop((xs.min(), ys.min(), xs.max() + 1, ys.max() + 1))
    w = BOARD_W; h = int(im.size[1] * w / im.size[0])
    return to_np(im.resize((w, h), Image.LANCZOS))

@functools.lru_cache(None)
def date_img():
    im = Image.open(A("date_02-12.png")).convert("RGBA")
    a = np.asarray(im)[..., 3]; ys, xs = np.where(a > 24)
    im = im.crop((xs.min(), ys.min(), xs.max() + 1, ys.max() + 1))
    w = 240; h = int(im.size[1] * w / im.size[0])
    return to_np(im.resize((w, h), Image.LANCZOS))

def sub_style(text, size, weight=800, sw=1.0):
    k = size / 76.0
    f = font(size, weight); pad = int(34 * k); st = max(3, int(round(6 * k * sw)))
    asc, desc = f.getmetrics()
    d0 = ImageDraw.Draw(Image.new("L", (1, 1)))
    bb = d0.textbbox((0, 0), text, font=f, direction="rtl", language="he", stroke_width=st)
    w = bb[2] - bb[0] + 2 * pad; h = asc + desc + 2 * st + 2 * pad
    org = (pad - bb[0], pad + st)
    def mask(sw):
        mm = Image.new("L", (w, h), 0)
        ImageDraw.Draw(mm).text(org, text, font=f, fill=255, direction="rtl", language="he", stroke_width=sw, stroke_fill=255)
        return np.asarray(mm, np.float32) / 255
    body = mask(0); stroke = mask(st)
    out = np.zeros((h, w, 4), np.float32)
    out[..., 3] = np.roll(cv2.GaussianBlur(stroke, (0, 0), 7 * k), int(6 * k), 0) * 200
    a = stroke[..., None]; out[..., :3] = out[..., :3] * (1 - a) + np.array((12, 14, 30), np.float32) * a; out[..., 3:] = np.maximum(out[..., 3:], a * 255)
    ys = np.linspace(0, 1, h)[:, None, None]
    fill = (np.array((255, 255, 255), np.float32) * (1 - ys) + np.array((226, 228, 255), np.float32) * ys) * np.ones((1, w, 1), np.float32)
    a = body[..., None]; out[..., :3] = out[..., :3] * (1 - a) + fill * a
    ys_, xs_ = np.where(out[..., 3] > 8)
    return out[ys_.min():ys_.max() + 1, xs_.min():xs_.max() + 1]

WB = np.array([1.0, 1.0, 1.0], np.float32)
TITLE_TOP = 270
RED_TXT = (255, 206, 40)   # yellow (name kept)
ICE = (150, 222, 255)
@functools.lru_cache(None)
def title_img():
    import title_sketches3 as TS3
    def fit(x, w):
        k = min(1.0, w / x.shape[1]); return cv2.resize(x, (int(x.shape[1] * k), int(x.shape[0] * k)), interpolation=cv2.INTER_AREA)
    l0 = TS3.styled("שבת, 26.12", 70, stroke=7)
    def _bb(x):
        ys, xs = np.where(x[..., 3] > 150); return xs.min(), ys.min(), xs.max(), ys.max()
    def _compose(items):
        x0 = min(o[1] for o in items); y0 = min(o[2] for o in items)
        x1 = max(o[1] + o[0].shape[1] for o in items); y1 = max(o[2] + o[0].shape[0] for o in items)
        can = np.zeros((int(y1 - y0) + 1, int(x1 - x0) + 1, 4), np.float32)
        for (p, ox, oy) in items:
            X, Y = int(ox - x0), int(oy - y0); sub = can[Y:Y + p.shape[0], X:X + p.shape[1]]; al = p[..., 3:4] / 255.0
            sub[..., :3] = p[..., :3] * al + sub[..., :3] * (1 - al); sub[..., 3:4] = sub[..., 3:4] + (255 - sub[..., 3:4]) * al
        return can
    def _hcat(parts, gap):
        items = []; xr = 0
        for p in parts:
            bx0, by0, bx1, by1 = _bb(p); items.append((p, xr - bx0, -by1)); xr += (bx1 - bx0) + gap
        return _compose(items)
    def _vstack(rows, gaps):
        items = []; y = 0; W_ = max(_bb(r)[2] - _bb(r)[0] for r in rows)
        for r, g in zip(rows, list(gaps) + [0]):
            bx0, by0, bx1, by1 = _bb(r); items.append((r, (W_ - (bx1 - bx0)) / 2 - bx0, y - by0)); y += (by1 - by0) + g
        return _compose(items)
    O_ = (255, 190, 40)
    l1a = TS3.styled("החורף חוזר", 170, fill=(150, 222, 255), stroke=16)
    l1b = TS3.styled("ובגדול!", 230, fill=(255, 206, 40), stroke=20)
    l2 = TS3.styled("ומה צפוי בליל השנה החדשה?", 96, fill=(255, 255, 255), stroke=10)
    a = np.load(os.path.join(HERE, "r51", "title_c1.npy")).astype(np.float32)
    sc = 0.635
    a = cv2.resize(a, (int(a.shape[1] * sc), int(a.shape[0] * sc)), interpolation=cv2.INTER_AREA)
    return a, 200 + a.shape[0] / 2, 0, 0

@functools.lru_cache(None)
def title_icon(name, size):
    im = Image.open(os.path.join(HERE, "r29", "gpt", name)).convert("RGBA")
    al = np.asarray(im)[..., 3]; ys, xs = np.where(al > 20); im = im.crop((xs.min(), ys.min(), xs.max() + 1, ys.max() + 1))
    s = size / max(im.size); im = im.resize((int(im.size[0] * s), int(im.size[1] * s)), Image.LANCZOS)
    return np.asarray(im).astype(np.float32)

@functools.lru_cache(None)
def RED_HALO():
    h, w = 900, 1080
    yy, xx = np.mgrid[0:h, 0:w].astype(np.float32)
    d = ((xx - w / 2) / (w * 0.75)) ** 2 + ((yy - 380) / 430) ** 2
    a = np.clip(1 - d, 0, 1) ** 1.2
    out = np.zeros((h, w, 4), np.float32); out[..., :3] = (40, 4, 10); out[..., 3] = a * 250
    return out

TITLE_W = 780
@functools.lru_cache(None)
def _old_title_img():
    im = Image.open(A("title_02-12_v3.png")).convert("RGBA")
    a = np.asarray(im)[..., 3]; ys, xs = np.where(a > 24)
    im = im.crop((xs.min(), ys.min(), xs.max() + 1, ys.max() + 1))
    w = TITLE_W; h = int(im.size[1] * w / im.size[0])
    arr = to_np(im.resize((w, h), Image.LANCZOS))
    al = arr[..., 3]; arr[..., 3] = np.clip((al - 40) * 255 / 215, 0, 255)   # drop the faint haze around the edges
    ys = np.where(arr[..., 3].max(1) > 12)[0]; arr = arr[:ys.max() + 1]
    return arr, 284 + arr.shape[0] / 2   # top edge at y=284 (below the IG top bar), date chip tucked above (above the head)

@functools.lru_cache(None)
def kw_sprite(text, theme):
    g0, g1, sf, ef = {"sun": ((255, 240, 120), (255, 140, 30), (90, 35, 0), (150, 65, 0)),
                      "storm": ((215, 225, 255), (110, 120, 255), (16, 18, 70), (30, 34, 120)),
                      "rain": ((200, 235, 255), (70, 150, 255), (8, 24, 70), (14, 42, 120)),
                      "cloud": ((240, 245, 255), (165, 185, 215), (25, 35, 60), (45, 60, 95))}[theme]
    t = to_np(text_layer(text, 74, 800, gradient=(g0, g1), stroke=5, stroke_fill=sf, extrude=7, extrude_fill=ef, shadow=12, pad=60))
    sc = min(1.0, 600 / t.shape[1])
    if sc < 1: t = cv2.resize(t, (int(t.shape[1] * sc), int(t.shape[0] * sc)), interpolation=cv2.INTER_AREA)
    return t

def theme_at(t):
    for (a0, a1, k) in DAYCARD:
        if a0 <= t < a1: return DAYS[k][3]
    return "rain" if t < 9 else "sun"

def draw_kw(F, t, t0, t1, text, ic, side, y=KW_Y):
    w = window(t, t0, t1, 0.22, 0.18)
    if not w: return
    pin, a = w
    th = theme_at(t0 + 0.01)
    spr = kw_sprite(text, th); tw = spr.shape[1]
    sgn = -1 if side == "L" else 1
    cx = (720 if y == 1250 else 540 + sgn * 30) + (1 - ease_out_cubic(clamp(pin * 1.6))) * 260 * sgn
    rot = -4 * sgn * (1 - 0.6 * ease_out_cubic(clamp(pin * 2)))
    col = {"sun": (255, 150, 60), "rain": (80, 160, 255), "cloud": (180, 195, 225), "storm": (120, 130, 255)}[th]
    gs = min(420, max(300, int(tw * 0.9)))
    F.blit(flat_glow(gs, col), cx, y + 24, alpha=a * 0.35)
    F.blit(spr, cx, y, alpha=a, scale=0.55 + 0.45 * ease_out_back(pin, 2.6), rot=rot)
    sw = clamp((t - t0 - 0.25) / 0.45)
    if 0 < sw < 1:
        F.blit(flat_glow(170, (255, 255, 255)), cx - tw / 2 + tw * sw, y + 6, alpha=a * 0.5 * math.sin(math.pi * sw))
    vis = tw / 2 - 60
    ix = cx + vis + 80 if cx + vis + 80 < W - 110 else cx - vis - 80
    if 330 < ix < 750: ix = 330 if ix < 540 else 750   # never under the chin
    if y == 1250: ix = min(cx + vis + 70, 950)       # drain demo: icon always on the right, away from the face
    ix = min(max(ix, 110), W - 110)
    pi_ = clamp((t - t0 - 0.08) / 0.3)
    if pi_ > 0:
        F.blit(icon_shadowed(ic, 140)[0], ix, y - 12 + math.sin(t * 4) * 6, alpha=a * ease_out_cubic(pi_),
               scale=0.3 + 0.7 * ease_out_back(pi_, 3.0), rot=math.sin(t * 3) * 10)

@functools.lru_cache(None)
def follow_card(followed):
    w, h = 178, 300
    base = rounded(w, h, 34, (255, 255, 255, 246), shadow=14)
    pad = (base.size[0] - w) // 2
    av = Image.open(A("avatar.png")).convert("RGB").resize((92, 92), Image.LANCZOS).convert("RGBA")
    m = Image.new("L", (92, 92), 0); ImageDraw.Draw(m).ellipse((0, 0, 91, 91), fill=255); av.putalpha(m)
    yy, xx = np.mgrid[0:106, 0:106] / 105.0; tt = ((xx + (1 - yy)) / 2)[..., None]
    c0, c1, c2 = np.array([254, 218, 117.]), np.array([214, 41, 118.]), np.array([79, 91, 213.])
    g = np.where(tt < 0.5, c0 * (1 - tt * 2) + c1 * tt * 2, c1 * (2 - tt * 2) + c2 * (tt * 2 - 1))
    ring = Image.fromarray(g.astype(np.uint8)).convert("RGBA")
    rm = Image.new("L", (106, 106), 0); d = ImageDraw.Draw(rm); d.ellipse((0, 0, 105, 105), fill=255); d.ellipse((5, 5, 100, 100), fill=0); ring.putalpha(rm)
    wr = Image.new("RGBA", (106, 106), (0, 0, 0, 0)); ImageDraw.Draw(wr).ellipse((4, 4, 101, 101), fill=(255, 255, 255, 255))
    ring = Image.alpha_composite(wr, ring); ring.alpha_composite(av, (7, 7))
    base.alpha_composite(ring, (pad + (w - 106) // 2, pad + 16))
    num = text_layer("68.5K", 40, 800, fill=(18, 24, 38), pad=0)
    lab = text_layer("עוקבים", 26, 600, fill=(110, 118, 132), pad=0)
    base.alpha_composite(num, (pad + (w - num.size[0]) // 2, pad + 132))
    base.alpha_composite(lab, (pad + (w - lab.size[0]) // 2, pad + 180))
    bw, bh = 140, 58
    btn = rounded(bw, bh, 18, (239, 239, 239, 255) if followed else (0, 149, 246, 255), shadow=0)
    bp = (btn.size[0] - bw) // 2
    bt = text_layer("במעקב" if followed else "עקוב", 32, 800, fill=(18, 24, 38) if followed else (255, 255, 255), pad=0)
    btn.alpha_composite(bt, (bp + (bw - bt.size[0]) // 2, bp + (bh - bt.size[1]) // 2 - 3))
    by_ = pad + h - 22 - bh
    base.alpha_composite(btn, (pad + (w - bw) // 2 - bp, by_ - bp))
    return to_np(base), (0.0, by_ + bh / 2 - base.size[1] / 2)

@functools.lru_cache(None)
def glow(size, color):
    yy, xx = np.mgrid[0:size, 0:size].astype(np.float32)
    d = np.hypot(xx - size / 2, yy - size / 2) / (size / 2)
    a = np.clip(1 - d, 0, 1) ** 2.2 * 255
    arr = np.zeros((size, size, 4), np.float32); arr[..., :3] = color; arr[..., 3] = a
    return arr

@functools.lru_cache(None)
def flat_glow(size, color):
    g = glow(size, color)
    return cv2.resize(g, (size, int(size * 0.42)), interpolation=cv2.INTER_AREA)

@functools.lru_cache(None)
def rays(size):
    im = Image.new("L", (size, size), 0); d = ImageDraw.Draw(im); c = size / 2
    for k in range(14):
        a0 = k * 2 * math.pi / 14
        pts = [(c, c), (c + c * math.cos(a0 - 0.07), c + c * math.sin(a0 - 0.07)),
               (c + c * math.cos(a0 + 0.07), c + c * math.sin(a0 + 0.07))]
        d.polygon(pts, fill=255)
    im = im.filter(ImageFilter.GaussianBlur(6))
    yy, xx = np.mgrid[0:size, 0:size].astype(np.float32)
    fade = np.clip(1 - np.hypot(xx - c, yy - c) / c, 0, 1)
    arr = np.zeros((size, size, 4), np.float32); arr[..., :3] = (255, 225, 120)
    arr[..., 3] = np.asarray(im, np.float32) * fade * 0.55
    return arr

# ---------------------------------------------------------------- frame
DY, DY_Y1 = 0, 640   # frame lowered so the big top title clears the head; the sky/umbrella above is stretched smoothly
_yy = np.arange(1920, dtype=np.float32); _g = np.clip(_yy / DY_Y1, 0, 1); _g = _g * _g * (3 - 2 * _g)
_MAPY = np.repeat((_yy - DY * _g)[:, None], 1080, 1).astype(np.float32)
_MAPX = np.repeat(np.arange(1080, dtype=np.float32)[None, :], 1920, 0)
def warp(img, z, interp=cv2.INTER_LINEAR):
    if abs(z - 1) >= 1e-4:
        ax, ay = 540, 560
        M = np.array([[z, 0, ax - z * ax], [0, z, ay - z * ay]], np.float32)
        img = cv2.warpAffine(img, M, (W, H), flags=interp, borderMode=cv2.BORDER_REFLECT)
    return cv2.remap(img, _MAPX, _MAPY, interp, borderMode=cv2.BORDER_REPLICATE)

# snow cutaways (source seconds): photo, then two clips; crossfades between them
ODEM = ("שלגים ראשונים בצפון הגולן", "צילום: רעות טל לוי, אודם")
HERMON = ("20 ס״מ ברכבל התחתון!", "צילום: אתר החרמון")
CUT_ITEMS = [(900.0, 901.0, "photo", "p1.jpg", 0.0, ODEM)]   # no cutaways in this reel
BR0, BR1 = CUT_ITEMS[0][0], CUT_ITEMS[-1][1]
SNOW = os.path.join(HERE, "r51", "snow")
@functools.lru_cache(None)
def clip_frames(name, off, n):
    p = subprocess.run(["ffmpeg", "-v", "error", "-ss", str(off), "-i", os.path.join(SNOW, name), "-frames:v", str(n),
                        "-vf", "fps=30,scale=1024:576", "-f", "rawvideo", "-pix_fmt", "rgb24", "-"], capture_output=True).stdout
    return np.frombuffer(p, np.uint8).reshape(-1, 576, 1024, 3)
@functools.lru_cache(None)
def vclip_frames(name, off, n):
    p = subprocess.run(["ffmpeg", "-v", "error", "-ss", str(off), "-i", os.path.join(SNOW, name), "-frames:v", str(n),
                        "-vf", "fps=30,scale=1080:2364:flags=lanczos,crop=1080:1920", "-f", "rawvideo", "-pix_fmt", "rgb24", "-"], capture_output=True).stdout
    return np.frombuffer(p, np.uint8).reshape(-1, 1920, 1080, 3)
@functools.lru_cache(None)
def photo_big(name):
    im = Image.open(os.path.join(SNOW, name)).convert("RGB")
    s = 1180 / im.size[0]; im = im.resize((1180, int(im.size[1] * s)), Image.LANCZOS)
    return np.asarray(im).astype(np.float32)
@functools.lru_cache(None)
def broll_chrome(texts=ODEM):
    lab = label_chip(texts[0], bg=((120, 200, 255), (40, 120, 220)), size=56)
    cr = label_chip(texts[1], fill=(235, 240, 250), bg=((20, 26, 40), (10, 14, 24)), size=38)
    return lab, cr
def cut_item_at(t):
    for it in CUT_ITEMS:
        if t < it[1]: return it
    return CUT_ITEMS[-1]
@functools.lru_cache(None)
def label_chip(text, fill=(255, 255, 255), bg=((20, 40, 80), (10, 20, 45)), size=40):
    tl = text_layer(text, size, 800, fill=fill, pad=0)
    w, h = tl.size[0] + 40, int(size * 1.55)
    ch = rounded(w, h, h // 2, (255, 255, 255, 255), grad=bg, border=((255, 255, 255, 200), 3), shadow=8)
    p = (ch.size[0] - w) // 2
    ch.alpha_composite(tl, (p + 20, p + (h - tl.size[1]) // 2 - 3))
    return to_np(ch)
def item_image(it, t):
    t0, t1, kind, name, off = it[:5]
    u = clamp((t - t0) / max(t1 - t0, 0.1))
    if kind == "vvideo":
        n = int((t1 - t0 + 0.6) * 30) + 4
        fr = vclip_frames(name, off, n); k = min(len(fr) - 1, int((t - t0 + 0.3) * 30)); f = fr[k].astype(np.float32)
        zz = 1.0 + 0.05 * u
        M = np.float32([[zz, 0, -(f.shape[1] * zz - 1080) / 2], [0, zz, -(f.shape[0] * zz - 1920) / 2]])
        return cv2.warpAffine(f, M, (1080, 1920), flags=cv2.INTER_LINEAR, borderMode=cv2.BORDER_REFLECT)
    if kind == "photo":
        ph = photo_big(name); H_ = ph.shape[0]
        zz = 1.0 + 0.07 * u
        cw, chh = 1080 / zz, 1920 / zz
        cx = 590; cy = H_ * 0.52 + (0.5 - u) * 60
        M = np.float32([[zz, 0, -(cx - cw / 2) * zz], [0, zz, -(cy - chh / 2) * zz]])
        return cv2.warpAffine(ph, M, (1080, 1920), flags=cv2.INTER_CUBIC, borderMode=cv2.BORDER_REFLECT)
    n = int((t1 - t0 + 0.6) * 30) + 4
    fr = clip_frames(name, off, n); k = min(len(fr) - 1, int((t - t0 + 0.3) * 30)); f = fr[k].astype(np.float32)
    bg = cv2.resize(f, (3413, 1920), interpolation=cv2.INTER_LINEAR)[:, 1166:1166 + 1080]
    bg = cv2.GaussianBlur(bg, (0, 0), 28) * 0.45
    zz = 1.0 + 0.06 * u
    fw = int(1350 * zz); fh = int(759 * zz)
    fg = cv2.resize(f, (fw, fh), interpolation=cv2.INTER_CUBIC)
    x0 = (fw - 1000) // 2; y0 = (fh - 700) // 2
    fg = fg[y0:y0 + 700, x0:x0 + 1000]
    out = bg.copy(); X, Y = 40, 580
    sh = np.zeros((1920, 1080), np.float32); sh[Y + 14:Y + 714, X + 8:X + 1008] = 1; sh = cv2.GaussianBlur(sh, (0, 0), 18)
    out *= (1 - 0.55 * sh[..., None])
    out[Y - 5:Y + 705, X - 5:X + 1005] = 245
    out[Y:Y + 700, X:X + 1000] = fg
    return out
def broll_image(t):
    for i, it in enumerate(CUT_ITEMS):
        if it[0] <= t < it[1] or i == len(CUT_ITEMS) - 1:
            img = item_image(it, t)
            if i > 0 and t < it[0] + 0.25:          # crossfade from the previous item
                w = clamp((t - it[0]) / 0.25); img = item_image(CUT_ITEMS[i - 1], t) * (1 - w) + img * w
            return img

DARK_HALO = None
def ss_(x): x = clamp(x); return x * x * (3 - 2 * x)

def _normconv(img, w, sig):
    num = cv2.GaussianBlur(img * w[..., None], (0, 0), sig); den = cv2.GaussianBlur(w, (0, 0), sig)
    return num / np.maximum(den, 1e-4)[..., None]

HAIR_SKY = False
def hair_matte(I, m):
    """Old guided matte everywhere; at the crown (hair over bright sky) a darkness-based alpha with exact
    background recovery, so strands stay fine and no cloud is left between them. Returns (alpha, bg-estimate)."""
    g8 = np.clip(I, 0, 255).astype(np.uint8)
    core = cv2.erode(m, np.ones((9, 9), np.uint8))
    ref = cv2.ximgproc.guidedFilter(g8, np.ascontiguousarray(core), 6, (0.012 * 255) ** 2)
    ref = np.clip((ref - 0.5) * 2.2 + 0.5, 0, 1)
    ref = cv2.GaussianBlur(ref, (0, 0), 0.8)
    dec = I.copy()
    if not HAIR_SKY:                     # background behind the head is city, not sky: plain edge-aware matte, tightened
        ref = np.clip((ref - 0.5) * 1.6 + 0.5, 0, 1)
        ref = cv2.GaussianBlur(ref, (0, 0), 0.7)
        # colour decontamination: edge pixels carry the bright city/sky behind him -> estimate the pure hair colour
        # from the confident interior and the matching background, so the panel replaces ALL of the old backdrop
        w8 = (ref > 0.93).astype(np.float32)
        Fh = _normconv(I, w8, 5)
        Fh = np.where((cv2.GaussianBlur(w8, (0, 0), 5) > 0.01)[..., None], Fh, I)
        a = ref[..., None]
        B = np.clip((I - a * Fh) / np.maximum(1 - a, 0.04), 0, 255)
        edge = ((ref > 0.003) & (ref < 0.995))[..., None]
        dec = np.where(edge, B, I).astype(np.float32)
        return ref, dec
    hard = (m > 0.5)
    cols = np.where(hard.any(0))[0]
    if len(cols) == 0: return ref, dec
    top = np.where(hard.any(0), hard.argmax(0), 10 ** 6)
    crown = top.min()
    yy = np.arange(I.shape[0])[:, None]
    zone = (top[None, :] < crown + 130) & (yy >= top[None, :] - 34) & (yy <= top[None, :] + 46)
    zone = cv2.GaussianBlur(zone.astype(np.float32), (0, 0), 4)            # soft hand-over to the old matte
    ys, xs = np.where(zone > 0.01)
    if len(ys) == 0: return ref, dec
    y0, y1, x0, x1 = ys.min(), ys.max() + 1, xs.min(), xs.max() + 1
    Ic = I[y0:y1, x0:x1]; L = Ic @ np.array([0.299, 0.587, 0.114], np.float32)
    Ls = cv2.dilate(cv2.GaussianBlur(L, (0, 0), 1.5), np.ones((31, 31), np.uint8))        # local sky brightness
    Ls = cv2.GaussianBlur(Ls, (0, 0), 6)
    Lh = np.minimum(cv2.GaussianBlur(cv2.erode(L, np.ones((9, 9), np.uint8)), (0, 0), 4), 115)   # local hair brightness
    a = np.clip((Ls - L) / np.maximum(Ls - Lh, 25), 0, 1)
    a = np.clip((a - 0.18) / 0.64, 0, 1); a = a * a * (3 - 2 * a)
    a = np.where(Ls - Lh < 40, ref[y0:y1, x0:x1], a)                       # no contrast: keep the old matte
    w8 = (a > 0.85).astype(np.float32)
    Fh = _normconv(Ic, w8, 3)                                              # hair colour around each pixel
    Fh = np.where((cv2.GaussianBlur(w8, (0, 0), 3) > 0.02)[..., None], Fh, Ic)
    z = zone[y0:y1, x0:x1]
    a2 = ref[y0:y1, x0:x1] * (1 - z) + a * z
    B = (Ic - a2[..., None] * Fh) / np.maximum(1 - a2, 0.05)[..., None]    # exact background for the chosen alpha
    B = np.clip(B, 0, 255)
    wz = (z * (a2 < 0.97))[..., None]
    ref = ref.copy(); ref[y0:y1, x0:x1] = a2
    dec[y0:y1, x0:x1] = Ic * (1 - wz) + B * wz
    return ref, dec

DARK_HALO = None
def ss_(x): x = clamp(x); return x * x * (3 - 2 * x)

def _normconv(img, w, sig):
    num = cv2.GaussianBlur(img * w[..., None], (0, 0), sig); den = cv2.GaussianBlur(w, (0, 0), sig)
    return num / np.maximum(den, 1e-4)[..., None]

def face_light(img, fm):
    m = (fm > 0.35).astype(np.uint8)
    ys, xs = np.where(m)
    if len(ys) < 50: return img
    y0, y1 = max(0, ys.min() - 30), min(img.shape[0], ys.max() + 30); x0, x1 = max(0, xs.min() - 30), min(img.shape[1], xs.max() + 30)
    c = img[y0:y1, x0:x1]; L = c @ np.array([0.299, 0.587, 0.114], np.float32)
    det = L - cv2.GaussianBlur(L, (0, 0), 9)
    lift = np.where((det < 0) & (det > -28), -det * 0.5 * (1 - np.clip((-det - 14) / 14, 0, 1)), 0).astype(np.float32)
    mm = cv2.GaussianBlur(cv2.erode(m[y0:y1, x0:x1], np.ones((9, 9), np.uint8)).astype(np.float32), (0, 0), 8)
    out = c * 1.10 + 8 + lift[..., None]
    img = img.copy(); img[y0:y1, x0:x1] = np.clip(c + (out - c) * mm[..., None], 0, 255)
    return img

def render(i, raw):
    DEC = None
    global DARK_HALO
    if DARK_HALO is None:
        g = glow(1200, (6, 10, 24)); DARK_HALO = cv2.resize(g, (1200, 430), interpolation=cv2.INTER_AREA)
    t = i / FPS
    z = zoom_at(t)
    dz = 0.0
    def dcrop(a, interp=cv2.INTER_LINEAR):
        if dz <= 0: return a
        s = 1 + 0.32 * ss_(dz); h_, w_ = a.shape[:2]
        cw, ch = w_ / s, h_ / s
        M = np.float32([[s, 0, -(w_ - cw) / 2 * s], [0, s, 0]])
        return cv2.warpAffine(a, M, (w_, h_), flags=interp, borderMode=cv2.BORDER_REPLICATE)
    fm = cv2.resize(np.asarray(FACE[min(i, len(FACE) - 1)]).astype(np.float32) / 255, (W, H), interpolation=cv2.INTER_LINEAR)
    raw = dcrop(raw.astype(np.float32), cv2.INTER_CUBIC)
    img = warp(raw, z).astype(np.float32)
    img *= WB
    fmw = warp(fm, z)
    img = smooth_face(img, fmw, strength=0.45)
    pm = dcrop(cv2.resize(np.asarray(PERSON[min(i, len(PERSON) - 1)]), (W, H), interpolation=cv2.INTER_LINEAR))
    hm = dcrop(cv2.resize(np.asarray(HEAD[min(i, len(HEAD) - 1)]), (W, H), interpolation=cv2.INTER_LINEAR))
    pm = warp(pm, z).astype(np.float32) / 255.0
    if False and AM_T0 - 0.05 <= t <= AM_T1 + 0.05:
        ref, dec = hair_matte(img[:1000], pm[:1000])
        pm = pm.copy(); pm[:1000] = ref
        DEC = (np.concatenate([dec, img[1000:]], 0)) if dec is not None else None
    else:
        pm = cv2.GaussianBlur(pm, (0, 0), 1.6)
    hm = warp(hm, z)
    hm = cv2.dilate((hm > 90).astype(np.uint8), np.ones((25, 25), np.uint8)) > 0
    t_ = i / FPS
    bra = clamp((t_ - BR0) / 0.25) * (1 - clamp((t_ - (BR1 - 0.25)) / 0.25))
    if bra > 0:
        img = img * (1 - bra) + broll_image(min(max(t_, BR0), BR1 - 0.01)) * bra
        pm = pm * (1 - bra); hm = hm & (bra < 0.5)
    F = Frame(img, pm, hm); F.dec = DEC
    bgw = (1 - pm)[..., None]
    if bra > 0:
        lab, cr = broll_chrome(cut_item_at(t_)[5])
        ca = clamp((bra - 0.5) * 2)          # chips only once the cutaway covers him
        if ca > 0:
            F.blit(lab, 540, 330, alpha=ca)
            F.blit(cr, 540, 1400, alpha=ca)

    # --- background mood grade (behind the person only)
    mood = kf(t, MOOD)
    if mood > 0.01:
        lum = img @ np.array([0.299, 0.587, 0.114], np.float32)
        storm = lum[..., None] * np.array([0.70, 0.78, 0.92], np.float32) * 0.82
        k = 0.55 * mood
        img += (storm - img) * (k * bgw)
    elif mood < -0.01:
        warm = img * np.array([1.07, 1.02, 0.92], np.float32) + np.array([8, 4, 0], np.float32)
        img += (warm - img) * ((-mood) * 0.6 * bgw)

    # --- lightning flashes on the sky (behind)
    for lt in LIGHTNING:
        dt = t - lt
        if -0.05 < dt < 0.5:
            fl = max(0, 1 - abs(dt) / 0.08) * 0.55 + max(0, 1 - abs(dt - 0.2) / 0.07) * 0.4
            if fl > 0: img += (255 - img) * (fl * 0.6 * bgw)
            F.blit(icon("high_voltage_3d.png", 230), 175, 735, alpha=clamp(1 - dt / 0.5) * clamp((dt + 0.05) / 0.05),
                   behind=True, scale=0.9 + 0.2 * ease_out_back(clamp((dt + 0.05) / 0.2)), rot=-12)

    # --- rain streaks behind
    ri = kf(t, RAIN)
    if ri > 0.01:
        lay = np.zeros((H, W), np.uint8)
        n = int(len(DROPS) * ri)
        for (x0, y0, sp, ln, op, wd) in DROPS[:n]:
            y = (y0 + sp * t) % (H + 200) - 100
            x = x0 + 0.18 * y
            cv2.line(lay, (int(x), int(y)), (int(x + 0.18 * ln), int(y + ln)), int(255 * op), max(1, int(wd)), cv2.LINE_AA)
        a = (lay.astype(np.float32) / 255.0 * 0.55 * min(1, ri * 1.4))[..., None] * bgw
        img += (np.array([225, 236, 255], np.float32) - img) * a

    # --- behind weather sprites (3D: hidden by the person's body)
    for (t0, t1, ic, cx, cy, sz) in BEHIND:
        w = window(t, t0, t1, 0.45, 0.3)
        if not w: continue
        pin, a = w
        sc = 0.55 + 0.45 * ease_out_back(pin, 1.5)
        bob = math.sin((t - t0) * 2.2) * 10
        if ic == "sun_3d.png":
            gsz = int(sz * 2.0)
            F.blit(glow(gsz, (255, 214, 90)), cx, cy + bob, alpha=a * 0.75, behind=True, scale=sc)
            F.blit(rays(int(sz * 1.9)), cx, cy + bob, alpha=a, behind=True, scale=sc, rot=t * 14)
        if ic == "crescent_moon_3d.png":
            F.blit(glow(int(sz * 1.8), (170, 200, 255)), cx, cy + bob, alpha=a * 0.6, behind=True, scale=sc)
        spr, _ = icon_shadowed(ic, sz, 14, 14, 0.35)
        F.blit(spr, cx + math.sin((t - t0) * 1.3) * 6, cy + bob, alpha=a, behind=True, scale=sc,
               rot=math.sin((t - t0) * 1.7) * 3)
    # extra stars around moon
    if False:
        for k, (sx, sy, ss) in enumerate([(760, 620, 60), (1010, 880, 50), (300, 860, 46), (90, 610, 54)]):
            tw = 0.6 + 0.4 * math.sin(t * 5 + k * 1.7)
            F.blit(icon("star_3d.png", ss), sx, sy, alpha=clamp((t - 83.2 - k * 0.15) / 0.3) * tw, behind=True)

    draw_wx(F, t)
    draw_screen48(F, t)
    draw_rain_screen(F, t)

    # --- front droplets (sides only, never near the head)
    if ri > 0.6:
        for (fx, ph, sp, sz) in FDROPS:
            y = ((ph * 1400 + sp * t) % 1400) + 560
            if y > 1330: continue
            fade = clamp((1330 - y) / 150) * clamp((ri - 0.6) / 0.3)
            F.blit(icon("droplet_3d.png", sz), fx, y, alpha=fade * 0.9)

    # --- keywords (front, chest level): 3D gradient lettering + floating icon
    for (t0, t1, txt, ic, side) in CHIPS:
        draw_kw(F, t, t0, t1, txt, ic, side, y=KW_Y)

    # --- title (GPT Image 2.6 design): drop-in with a bounce + flash, then perfectly steady
    spr, tcy, ymid, hw = title_img()
    tt = t - TS
    p = 1.0   # title fully visible from the first frame
    ta = (1 - clamp((t - TITLE_T1) / 0.3)) + clamp((t - TITLE_BACK) / 0.35) * (t > TITLE_BACK)   # title, radar screen, then title again
    if p > 0 and ta > 0.01:
        if p >= 1:
            F.blit(spr, 540, tcy, alpha=ta)
        else:
            F.blit(spr, 540, tcy - (1 - ease_out_cubic(p)) * 90, alpha=ease_out_cubic(clamp(p * 2)),
                   scale=0.55 + 0.45 * ease_out_back(p, 1.8))

    # --- forecast boards (top): crossfade + slight scale-in, steady while shown
    for (a0, a1, k) in BOARDS:
        if not (a0 - 0.01 <= t < a1 + 0.3): continue
        pin = clamp((t - a0) / 0.3); a = ease_out_cubic(pin) * (1 - clamp((t - a1) / 0.3))
        if k == BOARDS[-1][2]: a = ease_out_cubic(pin) * (1 - clamp((t - a1) / 0.3))
        spr = board_img(k)
        F.blit(spr, 540, 274 + spr.shape[0] / 2, alpha=a, scale=0.94 + 0.06 * ease_out_cubic(pin))

    # --- day card (right side, beside the head) — changes with the day being discussed
    for (a0, a1, k) in DAYCARD:
        w_ = window(t, a0, a1, 0.35, 0.25)
        if not w_: continue
        pin, a = w_
        sc = 0.6 + 0.4 * ease_out_back(pin, 2.0) + 0.012 * math.sin(t * 5)
        F.blit(gpt_card(k), 888 + (1 - ease_out_cubic(pin)) * 120, 770, alpha=a, scale=sc)

    draw_wa(F, t)
    # --- follow card
    if t >= FOLLOW_T0:
        p = clamp((t - FOLLOW_T0) / 0.45)
        followed = t >= TAP_T + 0.12
        spr, (bx, by) = follow_card(followed)
        press = 1 - 0.06 * max(0, 1 - abs(t - TAP_T - 0.05) / 0.12)
        q_ = ease_in_out(clamp((t - WA_T0) / 0.3))
        cy = 780; cx_ = 140 - (1 - ease_out_cubic(p)) * 300 - q_ * 320
        F.blit(spr, cx_, cy, alpha=ease_out_cubic(p) * (1 - q_), scale=press * 0.84)
        # tapping hand
        if TAP_T - 0.9 < t < TAP_T + 0.9:
            hp = clamp((t - (TAP_T - 0.9)) / 0.8)
            hx = cx_ + bx + 50
            hy = cy + by * 0.84 + 70 + (1 - ease_out_cubic(hp)) * 220 + (8 if abs(t - TAP_T) < 0.1 else 0)
            ha = clamp((t - (TAP_T - 0.9)) / 0.2) * (1 - clamp((t - TAP_T - 0.6) / 0.3))
            spr2, _ = icon_shadowed("backhand_index_pointing_up_3d_default.png", 120, 8, 8, 0.4)
            F.blit(spr2, hx, hy, alpha=ha)
        if TAP_T < t < TAP_T + 1.2:
            q = (t - TAP_T) / 1.2
            for k in range(5):
                F.blit(icon("red_heart_3d.png", 56), cx_ + (k - 2) * 24, cy - 170 - q * (60 + k * 16),
                       alpha=(1 - q), scale=0.6 + 0.6 * q, rot=(k - 2) * 12)

    # --- subtitles (styled: active word glowing gold + pop, upcoming words translucent)
    for (t0, t1, ws) in CHUNKS:
        pass
        if t0 <= t < t1:
            p = clamp((t - t0) / 0.12)
            items = []
            for j, w_ in enumerate(ws):
                end = ws[j + 1]["s"] if j + 1 < len(ws) else w_["e"] + 0.2
                st = 1 if w_["s"] <= t < end else (2 if t >= end else 0)
                spr, bl = sub_word2(w_["t"], st)
                pop = 1.0 + (0.10 * ease_out_back(clamp((t - w_["s"]) / 0.14), 2.4) if st == 1 else 0)
                items.append((spr, bl, pop))
            gap = -38; total = sum(q[0].shape[1] for q in items) + gap * (len(items) - 1)
            sc = min(1.0, SAFE_W / total) * (0.9 + 0.1 * ease_out_back(p, 2.8))
            x = 540 + total * sc / 2
            for spr, bl, pop in items:
                ww = spr.shape[1] * sc; s2 = sc * pop
                cy = SUB_Y + (spr.shape[0] / 2 - bl) * s2 + (bl - spr.shape[0] / 2) * sc
                F.blit(spr, x - ww / 2, cy, alpha=ease_out_cubic(p), scale=s2); x -= ww + gap * sc
            break

    np.clip(img, 0, 255, out=img)
    return img.astype(np.uint8), F.head_overlap

# ---------------------------------------------------------------- main
def run(start, end, outpath):
    cmd = ["ffmpeg", "-v", "error", "-ss", f"{start / FPS:.4f}", "-i", VIDEO, "-vf", f"fps={FPS},scale={W}:{H}",
           "-frames:v", str(end - start), "-f", "rawvideo", "-pix_fmt", "rgb24", "-"]
    dec = subprocess.Popen(cmd, stdout=subprocess.PIPE)
    enc = subprocess.Popen(["ffmpeg", "-v", "error", "-y", "-f", "rawvideo", "-pix_fmt", "rgb24", "-s", f"{W}x{H}",
                            "-r", str(FPS), "-i", "-", "-c:v", "libx264", "-preset", "slow", "-crf", "13",
                            "-pix_fmt", "yuv420p", outpath], stdin=subprocess.PIPE)
    log = []
    i = start
    while i < end:
        b = dec.stdout.read(W * H * 3)
        if len(b) < W * H * 3: break
        fr = np.frombuffer(b, np.uint8).reshape(H, W, 3)
        out, ov = render(i, fr)
        if ov: log.append((i, ov))
        enc.stdin.write(out.tobytes())
        i += 1
    enc.stdin.close(); enc.wait()
    print(f"chunk {start}-{end}: frames {i - start}, head-overlap frames {len(log)} {log[:5]}", flush=True)

OUT = [f for a, b in KEEP for f in range(a, b)]

def run_out(o0, o1, outpath):
    src = OUT[o0:o1]; want = set(src)
    cmd = ["ffmpeg", "-v", "error", "-ss", f"{src[0] / FPS:.4f}", "-i", VIDEO, "-vf", f"fps={FPS},scale={W}:{H}",
           "-frames:v", str(src[-1] - src[0] + 1), "-f", "rawvideo", "-pix_fmt", "rgb24", "-"]
    dec = subprocess.Popen(cmd, stdout=subprocess.PIPE)
    enc = subprocess.Popen(["ffmpeg", "-v", "error", "-y", "-f", "rawvideo", "-pix_fmt", "rgb24", "-s", f"{W}x{H}",
                            "-r", str(FPS), "-i", "-", "-c:v", "libx264", "-preset", "slow", "-crf", "13",
                            "-pix_fmt", "yuv420p", outpath], stdin=subprocess.PIPE)
    log = []; n = 0
    for i in range(src[0], src[-1] + 1):
        b = dec.stdout.read(W * H * 3)
        if len(b) < W * H * 3: break
        if i not in want: continue
        out, ov = render(i, np.frombuffer(b, np.uint8).reshape(H, W, 3))
        if ov: log.append((i, ov))
        enc.stdin.write(out.tobytes()); n += 1
    enc.stdin.close(); enc.wait()
    print(f"out {o0}-{o1}: frames {n}/{len(src)}, head-overlap frames {len(log)} {log[:4]}", flush=True)

if __name__ == "__main__":
    if sys.argv[1] == "out":
        run_out(int(sys.argv[2]), int(sys.argv[3]), sys.argv[4]); sys.exit()
    if sys.argv[1] == "still":
        tsec = float(sys.argv[2])
        i = int(tsec * FPS)
        raw = subprocess.run(["ffmpeg", "-v", "error", "-ss", f"{i / FPS:.4f}", "-i", VIDEO, "-vf", f"scale={W}:{H}",
                              "-frames:v", "1", "-f", "rawvideo", "-pix_fmt", "rgb24", "-"], capture_output=True).stdout
        out, ov = render(i, np.frombuffer(raw, np.uint8).reshape(H, W, 3))
        Image.fromarray(out).resize((540, 960), Image.LANCZOS).save(sys.argv[3])
        print("overlap", ov)
    else:
        run(int(sys.argv[2]), int(sys.argv[3]), sys.argv[4])
