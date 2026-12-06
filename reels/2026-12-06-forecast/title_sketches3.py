from title_sketches import *
from title_sketches2 import card
T = "עוד מלא גשם בדרך"; S = 104
def two_tone(size, yellow_words, col=YEL, T=T):
    white = styled(T, size, stroke=int(size * 0.1)); yel = styled(T, size, fill=col, stroke=int(size * 0.1))
    f = font(size); words = T.split(); tot = D0.textlength(T, font=f, direction="rtl", language="he")
    w = white.shape[1]; sc = w / (tot + 2 * int(size * 0.1))
    out = white.copy(); x_r = w - int(size * 0.1) * sc
    for k, wd in enumerate(words):
        wl = D0.textlength(wd, font=f, direction="rtl", language="he") * sc
        if wd in yellow_words: out[:, int(x_r - wl) - 2:int(x_r) + 2] = yel[:, int(x_r - wl) - 2:int(x_r) + 2]
        x_r -= wl + D0.textlength(" ", font=f) * sc
    return out
def V3():
    V = {}
    date = styled("5.12", 46, stroke=5)
    V[1] = stack([date, styled(T, S, stroke=11)], [-6])
    V[2] = stack([date, two_tone(S, {"מלא", "גשם"})], [-6])
    V[3] = stack([date, styled(T, S, fill=YEL, stroke=11)], [-6])
    V[4] = stack([date, box(T, S - 8, (255, 255, 255, 255), RED, padx=34, pady=4, r=52)], [-4])
    V[5] = stack([box("5.12", 38, (12, 16, 34, 255), YEL + (255,), padx=16, pady=2, r=10),
                  box(T, S - 8, (255, 255, 255, 255), RED, padx=30, pady=4, r=14)], [-18])
    V[6] = card([styled("5.12", 42, fill=(255, 214, 70), shadow=0), styled(T, S - 12, shadow=0)], [10])
    return V
if __name__ == "__main__":
    bg = Image.open("bg27.png").convert("RGBA"); tiles = []
    for k, a in V3().items():
        im = bg.copy(); sc = min(1.0, 880 / a.shape[1], 262 / a.shape[0])
        a = cv2.resize(a, (int(a.shape[1] * sc), int(a.shape[0] * sc)), interpolation=cv2.INTER_AREA)
        lay = Image.fromarray(np.clip(a, 0, 255).astype(np.uint8), "RGBA"); im.alpha_composite(lay, ((W - lay.size[0]) // 2, 290))
        dr = ImageDraw.Draw(im); dr.rounded_rectangle((30, 1700, 150, 1820), 24, fill=(0, 0, 0, 200))
        dr.text((90, 1760), str(k), font=font(90), fill=(255, 255, 255, 255), anchor="mm")
        print(k, round(sc, 2), lay.size); tiles.append(im.crop((0, 120, 1080, 1100)).resize((540, 490), Image.LANCZOS))
    sheet = Image.new("RGB", (1620, 980))
    for i, t in enumerate(tiles): sheet.paste(t, ((i % 3) * 540, (i // 3) * 490))
    sheet.save("title_sketches3_05-12.png")
