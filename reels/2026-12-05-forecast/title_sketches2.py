from title_sketches import *
S = 92
def mixed(size):
    a = styled("מאוד (!)", size, fill=YEL, stroke=int(size * 0.1))
    b = styled("לפנינו", size, stroke=int(size * 0.1))
    h = max(a.shape[0], b.shape[0]); gap = -int(size * 0.02); w = a.shape[1] + b.shape[1] + gap
    can = np.zeros((h, w, 4), np.float32)
    can[h - a.shape[0]:, w - a.shape[1]:] = a; can[h - b.shape[0]:, :b.shape[1]] = np.maximum(can[h - b.shape[0]:, :b.shape[1]], b)
    return can
def card(rows, gaps):
    st = stack(rows, gaps); h, w = st.shape[:2]; P = 30
    can = Image.new("RGBA", (w + 2 * P + 40, h + 2 * P + 40), (0, 0, 0, 0))
    sm = Image.new("L", can.size, 0); ImageDraw.Draw(sm).rounded_rectangle((20, 28, 20 + w + 2 * P, 28 + h + 2 * P), 34, fill=150)
    sl = Image.new("RGBA", can.size, (0, 0, 0, 255)); sl.putalpha(sm.filter(ImageFilter.GaussianBlur(12))); can = Image.alpha_composite(can, sl)
    ImageDraw.Draw(can).rounded_rectangle((20, 20, 20 + w + 2 * P, 20 + h + 2 * P), 34, fill=(8, 18, 42, 215), outline=(255, 255, 255, 90), width=3)
    a = np.asarray(can).astype(np.float32); reg = a[20 + P:20 + P + h, 20 + P:20 + P + w]; al = st[..., 3:] / 255
    reg[..., :3] = reg[..., :3] * (1 - al) + st[..., :3] * al; return a
def variants2():
    V = {}
    date = styled("5.12", 44, stroke=5)
    V[1] = stack([date, styled("עוד שבוע חורפי", S, stroke=10), styled("מאוד (!) לפנינו", S, stroke=10)], [-6, -16])
    V[2] = stack([date, styled("עוד שבוע חורפי", S, stroke=10), styled("מאוד (!) לפנינו", S, fill=YEL, stroke=10)], [-6, -16])
    V[3] = stack([date, styled("עוד שבוע חורפי", S, stroke=10), mixed(S)], [-6, -16])
    V[4] = stack([date, styled("עוד שבוע חורפי", S, stroke=10),
                  box("מאוד (!) לפנינו", S - 6, (255, 255, 255, 255), RED, padx=30, pady=2, r=48)], [-6, -10])
    V[5] = stack([box("5.12", 36, (12, 16, 34, 255), YEL + (255,), padx=16, pady=2, r=10),
                  box("עוד שבוע חורפי", S - 6, (255, 255, 255, 255), RED, padx=26, pady=2, r=14),
                  box("מאוד (!) לפנינו", S - 6, (255, 255, 255, 255), RED, padx=26, pady=2, r=14)], [-18, -26])
    V[6] = card([styled("5.12", 40, fill=(255, 214, 70), shadow=0), styled("עוד שבוע חורפי", S - 8, shadow=0),
                 styled("מאוד (!) לפנינו", S - 8, shadow=0)], [10, 14])
    return V
if __name__ == "__main__":
    bg = Image.open("bg27.png").convert("RGBA"); tiles = []
    for k, a in variants2().items():
        im = bg.copy(); sc = min(1.0, 860 / a.shape[1], 262 / a.shape[0])
        a = cv2.resize(a, (int(a.shape[1] * sc), int(a.shape[0] * sc)), interpolation=cv2.INTER_AREA)
        lay = Image.fromarray(np.clip(a, 0, 255).astype(np.uint8), "RGBA"); im.alpha_composite(lay, ((W - lay.size[0]) // 2, 280))
        dr = ImageDraw.Draw(im); dr.rounded_rectangle((30, 1700, 150, 1820), 24, fill=(0, 0, 0, 200))
        dr.text((90, 1760), str(k), font=font(90), fill=(255, 255, 255, 255), anchor="mm")
        print(k, round(sc, 2), 280 + lay.size[1]); tiles.append(im.crop((0, 120, 1080, 1100)).resize((540, 490), Image.LANCZOS))
    sheet = Image.new("RGB", (1620, 980))
    for i, t in enumerate(tiles): sheet.paste(t, ((i % 3) * 540, (i // 3) * 490))
    sheet.save("title_sketches2_05-12.png")
