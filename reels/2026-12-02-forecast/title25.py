# Code-designed title for 02.12: icy 3D headline + gold tape subline + red date chip + 3D snowflake / rain cloud
import numpy as np
from PIL import Image, ImageDraw, ImageFilter
import render24 as R
A = R.A; text_layer = R.text_layer; rounded = R.rounded

def crop(im):
    a = np.asarray(im)[..., 3]; ys, xs = np.where(a > 10)
    return im.crop((xs.min(), ys.min(), xs.max() + 1, ys.max() + 1))

def build():
    # line 1: icy 3D lettering
    l1 = crop(text_layer("החורף יימשך", 132, 800, gradient=((255, 255, 255), (168, 218, 255)), stroke=7,
                         stroke_fill=(8, 22, 58), extrude=12, extrude_fill=(30, 78, 170), shadow=14, pad=40))
    # line 2: gold tape with navy text, slight tilt
    t2 = text_layer("לפחות עוד שבוע", 86, 800, fill=(12, 26, 64), pad=0)
    tw, th = t2.size
    bw, bh = tw + 76, 112
    tape = rounded(bw, bh, 20, (255, 255, 255, 255), grad=((255, 226, 74), (255, 168, 0)),
                   border=((255, 248, 210, 255), 4), shadow=10)
    p = (tape.size[0] - bw) // 2
    tape.alpha_composite(t2, (p + (bw - tw) // 2, p + (bh - th) // 2 - 6))
    tape = crop(tape.rotate(-2.2, resample=Image.BICUBIC, expand=True))
    # date chip
    d = text_layer("רביעי  ·  2.12", 40, 800, fill=(255, 255, 255), pad=0)
    cw, ch = d.size[0] + 44, 58
    chip = rounded(cw, ch, 29, (255, 255, 255, 255), grad=((240, 42, 56), (176, 0, 22)),
                   border=((255, 255, 255, 235), 3), shadow=8)
    cp = (chip.size[0] - cw) // 2
    chip.alpha_composite(d, (cp + (cw - d.size[0]) // 2, cp + (ch - d.size[1]) // 2 - 4))
    chip = crop(chip)
    # icons
    snow = Image.open(A("snowflake_3d.png")).convert("RGBA").resize((118, 118), Image.LANCZOS).rotate(14, resample=Image.BICUBIC, expand=True)
    cloud = Image.open(A("cloud_with_rain_3d.png")).convert("RGBA").resize((124, 124), Image.LANCZOS)
    def shadowed(im, blur=8, off=6, op=0.5):
        a = im.split()[3].filter(ImageFilter.GaussianBlur(blur)).point(lambda v: int(v * op))
        s = Image.new("RGBA", (im.size[0] + 40, im.size[1] + 40), (0, 0, 0, 0))
        sh = Image.new("RGBA", im.size, (0, 0, 0, 255)); sh.putalpha(a)
        s.alpha_composite(sh, (20 + off, 20 + off)); s.alpha_composite(im, (20, 20)); return s
    snow, cloud = shadowed(snow), shadowed(cloud)
    # compose (canvas 1000 wide)
    Wc = 1000
    y_chip, y1 = 0, chip.size[1] - 14
    y2 = y1 + l1.size[1] - 34
    Hc = y2 + tape.size[1] + 4
    can = Image.new("RGBA", (Wc, Hc), (0, 0, 0, 0))
    can.alpha_composite(chip, ((Wc - chip.size[0]) // 2, y_chip))
    x1 = (Wc - l1.size[0]) // 2
    can.alpha_composite(cloud, (max(0, x1 - cloud.size[0] + 46), y1 - 10))         # rain cloud at the end (left) of line 1
    can.alpha_composite(l1, (x1, y1))
    can.alpha_composite(tape, ((Wc - tape.size[0]) // 2, y2))
    can.alpha_composite(snow, (min(Wc - snow.size[0], (Wc + tape.size[0]) // 2 - 40), y2 - 30))  # snowflake on the tape's right corner
    return crop(can)

if __name__ == "__main__":
    import sys
    im = build(); im.save(sys.argv[1]); print(im.size)
