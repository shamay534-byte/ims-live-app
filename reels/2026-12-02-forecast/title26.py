# 02.12 title v3: both lines identical style — big yellow 3D letters, thick black outline, deep red-brown extrusion, hard shadow
import sys, numpy as np
sys.argv = ['x']
import render24 as R
from PIL import Image
def crop(im):
    a = np.asarray(im)[..., 3]; ys, xs = np.where(a > 10); return im.crop((xs.min(), ys.min(), xs.max() + 1, ys.max() + 1))
def line(s):
    return crop(R.text_layer(s, 150, 800, gradient=((255, 246, 120), (255, 184, 0)), stroke=10, stroke_fill=(10, 8, 6),
                             extrude=16, extrude_fill=(150, 30, 10), shadow=16, pad=50))
def build():
    l1, l2 = line("החורף יימשך"), line("לפחות עוד שבוע")
    w = max(l1.size[0], l2.size[0]); gap = -40
    c = Image.new("RGBA", (w, l1.size[1] + l2.size[1] + gap), (0, 0, 0, 0))
    c.alpha_composite(l1, ((w - l1.size[0]) // 2, 0)); c.alpha_composite(l2, ((w - l2.size[0]) // 2, l1.size[1] + gap))
    return crop(c)
if __name__ == "__main__":
    im = build(); im.save(sys.argv_out if hasattr(sys, "argv_out") else "assets/title_02-12_v3.png"); print(im.size)
