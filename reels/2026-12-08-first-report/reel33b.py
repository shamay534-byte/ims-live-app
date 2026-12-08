# 12.01.1998 archive reel: framed 4:3 footage, blurred fill, big title, karaoke subtitles, "first report" chip, camcorder OSD.
import sys, subprocess, numpy as np, cv2, functools
from PIL import Image, ImageDraw, ImageFont
import title_sketches3 as TS3
W, H, FPS = 1080, 1920, 30
SRC = sys.argv[1]; OUT = sys.argv[2]; STILL = float(sys.argv[3]) if len(sys.argv) > 3 else None
VW, VH, VY = 1080, 810, 650
YEL = (150, 222, 255)
@functools.lru_cache(None)
def font(size, weight=800):
    f = ImageFont.truetype("assets/Assistant.ttf", size); f.set_variation_by_axes([weight]); return f
MONO = "/usr/share/fonts/truetype/jetbrains-mono/JetBrainsMono-ExtraBold.ttf"

def over(dst, src, x, y, a=1.0):
    h, w = src.shape[:2]; x, y = int(round(x)), int(round(y))
    X0, Y0, X1, Y1 = max(0, x), max(0, y), min(dst.shape[1], x + w), min(dst.shape[0], y + h)
    if X1 <= X0 or Y1 <= Y0: return
    s = src[Y0 - y:Y1 - y, X0 - x:X1 - x]; al = s[..., 3:] / 255 * a
    dst[Y0:Y1, X0:X1, :3] = dst[Y0:Y1, X0:X1, :3] * (1 - al) + s[..., :3] * al
    if dst.shape[2] == 4: dst[Y0:Y1, X0:X1, 3:] = np.maximum(dst[Y0:Y1, X0:X1, 3:], al * 255)

@functools.lru_cache(None)
def title():
    l1 = TS3.styled("12 בינואר 1998", 84, stroke=8)
    l2 = TS3.styled("הדיווח הראשון שלי", 104, stroke=10)
    l3 = TS3.styled("כחזאי בגיל 8", 104, fill=YEL, stroke=10)
    a = TS3.stack([l1, l2, l3], [-22, -26])
    sc = min(1.0, 880 / a.shape[1], 360 / a.shape[0])
    return cv2.resize(a, (int(a.shape[1] * sc), int(a.shape[0] * sc)), interpolation=cv2.INTER_AREA)

SUBS = [[("שלג", 1.94, 2.46), ("באריאל!", 2.46, 2.98)],
        [("טל,", 5.44, 5.96), ("מה", 6.18, 6.38), ("קורה", 6.38, 6.7), ("טל?", 6.92, 7.2)],
        [("בסדר,", 7.36, 7.78), ("יורד", 8.02, 8.48), ("שלג", 8.48, 8.58), ("בחוץ!", 8.58, 9.1)],
        [("שים,", 9.56, 9.9), ("שים", 9.9, 10.08), ("את", 10.08, 10.18), ("היד,", 10.18, 10.38)],
        [("שים", 10.42, 10.68), ("את", 10.68, 10.74), ("היד,", 10.74, 10.9)],
        [("שייתפס", 10.98, 11.7), ("לך", 11.7, 11.86), ("שלג", 11.86, 12.14), ("ביד.", 12.14, 12.48)],
        [("היי!", 24.0, 24.6)],
        [("בובה", 33.46, 33.98), ("של", 33.98, 34.2), ("שלג!", 34.2, 34.74)],
        [("בובה", 35.02, 35.5), ("של", 35.5, 35.8), ("שלג!", 35.8, 36.3)],
        [("וואו!", 39.0, 39.8)],
        [("אל", 43.62, 43.95), ("תיגע!", 43.95, 44.5)],
        [("אל", 44.55, 44.64), ("תיגע!", 44.64, 45.2)],
        [("דפני", 45.26, 45.68), ("נוגעת!", 45.68, 46.2)],
        [("דפני", 46.28, 46.46), ("נוגעת!", 46.46, 47.0)]]
SUB_Y = 1530
@functools.lru_cache(None)
def word(w, active):
    return TS3.styled(w, 70, fill=YEL if active else (255, 255, 255), stroke=8)
def draw_subs(fr, t):
    for i, ch in enumerate(SUBS):
        t0 = ch[0][1]; t1 = min(SUBS[i + 1][0][1] if i + 1 < len(SUBS) else 99, ch[-1][2] + 0.6)
        if not (t0 <= t < t1): continue
        imgs = [word(w, a <= t < (ch[k + 1][1] if k + 1 < len(ch) else b + 0.3)) for k, (w, a, b) in enumerate(ch)]
        gap = 18; tot = sum(x.shape[1] for x in imgs) + gap * (len(imgs) - 1)
        x = W / 2 + tot / 2                          # RTL: first word on the right
        pop = min(1, (t - t0) / 0.12)
        for im in imgs:
            x -= im.shape[1]; over(fr, im, x, SUB_Y - im.shape[0] / 2 + (1 - pop) * 10, pop); x -= gap

@functools.lru_cache(None)
def chip():
    tl = TS3.styled("הדיווח הראשון", 46, stroke=0, shadow=0)
    w, h = tl.shape[1] + 90, 76
    im = Image.new("RGBA", (w + 20, h + 20), (0, 0, 0, 0)); d = ImageDraw.Draw(im)
    d.rounded_rectangle((10, 10, 10 + w, 10 + h), 38, fill=(220, 20, 40, 240), outline=(255, 255, 255, 230), width=3)
    a = np.asarray(im).astype(np.float32)
    over(a, tl, 10 + 30, 10 + (h - tl.shape[0]) / 2)
    a[..., 3] = np.maximum(a[..., 3], 0)
    return a, w
def draw_chip(fr, t):
    t0, t1 = 7.3, 9.6
    if not (t0 <= t < t1): return
    a = min(1, (t - t0) / 0.2) * min(1, (t1 - t) / 0.25)
    im, w = chip(); over(fr, im, W / 2 - im.shape[1] / 2, VY + 24, a)
    if (t * 2) % 1 < 0.6:                            # blinking "rec" dot on the right of the text
        cv2.circle(fr, (int(W / 2 + w / 2 - 22), int(VY + 24 + 10 + 38)), 11, (255, 255, 255), -1, cv2.LINE_AA)

def osd(fr, t):
    im = Image.new("RGBA", (VW, VH), (0, 0, 0, 0)); d = ImageDraw.Draw(im)
    f = ImageFont.truetype(MONO, 34)
    for dx, dy in ((2, 2),): d.text((VW - 40 + dx, VH - 36 + dy), "JAN.12 1998", font=f, fill=(0, 0, 0, 150), anchor="rs")
    d.text((VW - 40, VH - 36), "JAN.12 1998", font=f, fill=(255, 255, 255, 215), anchor="rs")
    if t < 3.0:
        d.text((44, 50), "▶ PLAY", font=f, fill=(255, 255, 255, 215), anchor="ls")
    a = np.asarray(im).astype(np.float32); over(fr, a, 0, VY)

def frames(path):
    p = subprocess.Popen(["ffmpeg", "-v", "error", "-i", path, "-vf", f"fps={FPS},scale={VW}:{VH}:flags=lanczos", "-f", "rawvideo", "-pix_fmt", "rgb24", "-"], stdout=subprocess.PIPE)
    while True:
        b = p.stdout.read(VW * VH * 3)
        if len(b) < VW * VH * 3: break
        yield np.frombuffer(b, np.uint8).reshape(VH, VW, 3)

MASK = np.zeros((VH, VW), np.float32); cv2.rectangle(MASK, (0, 0), (VW - 1, VH - 1), 1, -1)
def compose(v, t):
    v = v.astype(np.float32)
    bg = cv2.resize(v, (int(H * 4 / 3), H))[:, (int(H * 4 / 3) - W) // 2:][:, :W]
    bg = cv2.GaussianBlur(bg, (0, 0), 30) * 0.42
    fr = bg.copy()
    sh = np.zeros((H, W), np.float32); sh[VY + 16:VY + VH + 16, :] = 1; sh = cv2.GaussianBlur(sh, (0, 0), 22)
    fr *= (1 - 0.6 * sh[..., None])
    fr[VY:VY + VH] = v
    fr[VY - 3:VY] = 235; fr[VY + VH:VY + VH + 3] = 235
    osd(fr, t)
    ti = title(); over(fr, ti, W / 2 - ti.shape[1] / 2, 268)
    draw_subs(fr, t)
    return np.clip(fr, 0, 255).astype(np.uint8)

if STILL is not None:
    for i, v in enumerate(frames(SRC)):
        if i == int(STILL * FPS): Image.fromarray(compose(v, i / FPS)).resize((540, 960)).save(OUT); break
else:
    enc = subprocess.Popen(["ffmpeg", "-y", "-v", "error", "-f", "rawvideo", "-pix_fmt", "rgb24", "-s", f"{W}x{H}", "-r", str(FPS), "-i", "-",
                            "-c:v", "libx264", "-crf", "14", "-preset", "medium", "-pix_fmt", "yuv420p", OUT], stdin=subprocess.PIPE)
    n = 0
    for i, v in enumerate(frames(SRC)):
        enc.stdin.write(compose(v, i / FPS).tobytes()); n += 1
    enc.stdin.close(); enc.wait(); print("frames", n)
