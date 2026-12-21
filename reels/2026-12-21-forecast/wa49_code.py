WA_T0 = 62.0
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
    t2 = text_layer("87K", 50, 800, fill=(7, 94, 84), pad=0)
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
