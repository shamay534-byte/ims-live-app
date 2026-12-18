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
    im = Image.open(os.path.join(HERE, "r44", "ic", "ic%d.png" % k)).convert("RGBA")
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
