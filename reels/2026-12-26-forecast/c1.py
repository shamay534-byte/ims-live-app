exec(open("clh.py").read())
FW = lumcut("r51/gen/fwgold.png", 10, 70); FW[..., :3] = np.clip(FW[..., :3] * 1.3, 0, 255)
blk = vstack([L1(W, 12, 215), L2()], [-22]); s = T("ומה צפוי בליל השנה החדשה?", H, 72, fill=W, wght=800, stroke=8)
h_, w_ = CS.shape[:2]; xr = np.linspace(0, 1, w_); yr = np.linspace(0, 1, h_)
fx = np.clip(np.minimum(xr, 1 - xr) / 0.22, 0, 1) ** 1.5; fy = np.clip(np.minimum(yr, 1 - yr) / 0.18, 0, 1)
CS[..., 3] *= fx[None, :] * fy[:, None]
rows = [date, behind(blk, CS, 1.6, 0.0, 1.0), s]; gaps = [-26, -10]
items = []; y = 0; W_ = max(bb(r)[2] - bb(r)[0] for r in rows)
for r, g in zip(rows, gaps + [0]):
    bx0, by0, bx1, by1 = bb(r); items.append((r, (W_ - (bx1 - bx0)) / 2 - bx0, y - by0)); y += (by1 - by0) + g
sx, sy = items[2][1], items[2][2]; bx0, by0, bx1, by1 = bb(s)
f = ImageFont.truetype(F + H, 72); f.set_variation_by_axes([800])
ww = ImageDraw.Draw(Image.new("L", (1, 1))).textlength("החדשה?", font=f, direction="rtl", language="he")
fw = rs(FW, 250); cx = sx + bx0 + ww * 0.5; cy = sy + (by0 + by1) / 2 - 28
items.insert(2, (fw, cx - fw.shape[1] / 2, cy - fw.shape[0] / 2))
C1 = compose(items); C0 = compose([items[0], items[1], items[3]])
print(C0.shape, C1.shape)
C1[..., 3] = np.clip((C1[..., 3] - 24) * 255 / 231, 0, 255)
np.save("r51/title_c1.npy", C1.astype(np.float16))
