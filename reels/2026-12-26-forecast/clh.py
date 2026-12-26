exec(open("tsk51h.py").read().split("V = {}")[0])
H = "Heebo[wght].ttf"; BLK = (14, 14, 22)
def lumcut(p, lo=10, hi=90):
    a = np.asarray(Image.open(p).convert("RGB")).astype(np.float32); m = a.max(2)
    al = np.clip((m - lo) / (hi - lo), 0, 1); aa = np.clip(al, 1e-3, 1)[..., None]
    rgb = np.clip(a / aa, 0, 255); out = np.concatenate([rgb, al[..., None] * 255], 2).astype(np.float32)
    ys, xs = np.where(al > 0.15); return out[ys.min():ys.max() + 1, xs.min():xs.max() + 1]
CS = lumcut("r51/gen/clstorm.png", 6, 60); CS[..., :3] = np.clip(CS[..., :3] * 1.7 + 10, 0, 255)
CF = lumcut("r51/gen/clfluffy.png", 15, 120)
CR = lumcut("r51/gen/clrain.png", 8, 50); CR[..., :3] = np.clip(CR[..., :3] * 2.0, 0, 255)
SKY = np.asarray(Image.open("r51/gen/clsky.png").convert("RGB")).astype(np.float32)
def rs(a, w): return cv2.resize(a, (int(w), int(a.shape[0] * w / a.shape[1])), interpolation=cv2.INTER_AREA)
def texfill(txt, tex, stroke_c=(255, 255, 255), sw=6, bright=1.25):
    a = txt[..., 3] / 255; h, w = a.shape; t = cv2.resize(tex, (w, int(tex.shape[0] * w / tex.shape[1])))
    if t.shape[0] < h: t = cv2.resize(tex, (int(tex.shape[1] * h / tex.shape[0]), h))
    t = np.clip(t[:h, :w] * bright, 0, 255)
    pad = sw + 4; A = np.pad(a, pad); st = cv2.dilate(A, cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (2 * sw + 1, 2 * sw + 1)))
    out = np.zeros(A.shape + (4,), np.float32); out[..., :3] = stroke_c; out[..., 3] = st * 255
    inner = np.zeros_like(out); inner[pad:pad + h, pad:pad + w, :3] = t; inner[pad:pad + h, pad:pad + w, 3] = a * 255
    sh = out.copy(); sh[..., :3] = 0; sh[..., 3] = cv2.GaussianBlur(st, (0, 0), 10) * 200
    return compose([(sh, 0, 12), (out, 0, 0), (inner, 0, 0)])
def behind(txt, cl, w_mul=1.25, dy=0.0, a_mul=1.0):
    bx0, by0, bx1, by1 = bb(txt); c = rs(cl, (bx1 - bx0) * w_mul).copy(); c[..., 3] *= a_mul
    cx = (bx0 + bx1) / 2 - c.shape[1] / 2; cy = (by0 + by1) / 2 - c.shape[0] / 2 + dy * (by1 - by0)
    return compose([(c, cx, cy), (txt, 0, 0)])
def front(txt, cl, w_mul=1.1, y_rel=0.75, a_mul=0.9):
    bx0, by0, bx1, by1 = bb(txt); c = rs(cl, (bx1 - bx0) * w_mul).copy(); c[..., 3] *= a_mul
    return compose([(txt, 0, 0), (c, (bx0 + bx1) / 2 - c.shape[1] / 2, by0 + y_rel * (by1 - by0) - c.shape[0] / 2)])
def L1(c=W, st=10, s=175): return T("החורף חוזר", H, s, fill=c, wght=900, stroke=st)
def L2(c=YEL, st=12, s=230): return T("ובגדול!", H, s, fill=c, wght=900, stroke=st)
def S(c=W): return T("ומה צפוי בליל השנה החדשה?", H, 80, fill=c, wght=800, stroke=8)
def sheet(V, out):
    fnt = ImageFont.truetype(F + "Heebo[wght].ttf", 70); tiles = []
    for k, im in V.items():
        im = Image.fromarray(np.clip(im, 0, 255).astype(np.uint8)); d = ImageDraw.Draw(im)
        d.rounded_rectangle((30, 1100, 210, 1200), 24, fill=(0, 0, 0)); d.text((120, 1150), k, font=fnt, fill=W, anchor="mm")
        tiles.append(im.crop((0, 140, 1080, 1240)).resize((420, 428), Image.LANCZOS))
    rows = (len(tiles) + 2) // 3; sh = Image.new("RGB", (1260, 428 * rows))
    for i, t in enumerate(tiles): sh.paste(t, ((i % 3) * 420, (i // 3) * 428))
    sh.save(out)
