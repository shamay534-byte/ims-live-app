s = open("render49.py").read()
def R(a, b, n=1):
    global s
    assert s.count(a) == n, (a, s.count(a)); s = s.replace(a, b)
R('"r47"', '"r49"', s.count('"r47"'))
R("NFR = 2005", "NFR = 2149")
R("FOLLOW_T0, TAP_T = 61.06, 61.5", "FOLLOW_T0, TAP_T = 68.7, 69.15")
R("TITLE_BACK = 61.0", "TITLE_BACK = 68.65")
R("TITLE_T1 = 15.95 ", "TITLE_T1 = 5.25 ")
R('FIX = {"-30": "30", "ובערים": "ובהרים"}', 'FIX = {"-31": "31", "-28": "28", "-29": "29", "לחוט": "לחות", "ייכנס": "תיכנס", "שיתגעגע": "שהתגעגע"}')
R('''    l0 = TS3.styled("שני, 21.12", 70, stroke=7)
    l1 = fit(TS3.styled("היום הקצר בשנה", 150, fill=(255, 206, 40), stroke=15), 940)
    l2 = fit(TS3.styled("בחמישי שרב קל, בראשון גשם", 84, stroke=9), 920)
    a = TS3.stack([l0, l1, l2], [-26, -44])''',
'''    l0 = TS3.styled("רביעי, 23.12", 70, stroke=7)
    l1 = fit(TS3.styled("שרב קל מחר ובשישי", 126, fill=(255, 190, 40), stroke=13), 940)
    l2 = fit(TS3.styled("הגשם חוזר בשבוע הבא", 108, fill=(150, 222, 255), stroke=12), 920)
    a = TS3.stack([l0, l1, l2], [-26, -46])''')
R('"68.1K"', '"68.3K"')
R("WA_T0 = 62.0", "WA_T0 = 999.0")
i0 = s.index("# --- explainer screen behind him"); i1 = s.index("def draw_screen48(F, t):")
s = s[:i0] + "# --- explainer screen behind him\n" + open("sc52_full.py").read() + "\n" + s[i1:]
s = s.replace("def draw_screen48(F, t):", open("days52_code.py").read() + "\ndef draw_screen48(F, t):", 1)
R('''def draw_screen48(F, t):
    if not (SC_T0 - 0.01 <= t <= SC_T1 + 0.35): return
    a = ease_out_cubic(clamp((t - SC_T0) / 0.4)) * (1 - clamp((t - SC_T1) / 0.35))
    if a <= 0.003: return
    sc = 0.93 + 0.07 * ease_out_cubic(clamp((t - SC_T0) / 0.4))
    F.blit(sc_panel(min(t, SC_T1 - 0.01)), SC_X0 + SC_W / 2, SC_Y0 + SC_H / 2, alpha=a, behind=True, scale=sc)''',
'''def draw_screen48(F, t):
    if not (SC_T0 - 0.01 <= t <= DSC_T1 + 0.35): return
    a = ease_out_cubic(clamp((t - SC_T0) / 0.4)) * (1 - clamp((t - DSC_T1) / 0.35))
    if a <= 0.003: return
    sc = 0.93 + 0.07 * ease_out_cubic(clamp((t - SC_T0) / 0.4))
    def src(tt):
        for (a_, b_) in MAPW:
            if a_ <= tt < b_: return "map"
        return "day"
    def ev(kind, tt): return sc_panel(tt) if kind == "map" else day_panel(min(tt, DSC_T1 - 0.01))
    k_ = src(t); P = ev(k_, t)
    for sw_ in [b_ for (a_, b_) in MAPW] + [a_ for (a_, b_) in MAPW[1:]]:
        if sw_ <= t < sw_ + 0.5:
            u = ease_in_out((t - sw_) / 0.5)
            P = ev(src(sw_ - 0.01), sw_ - 0.01) * (1 - u) + P * u
    F.blit(P, SC_X0 + SC_W / 2, SC_Y0 + SC_H / 2, alpha=a, behind=True, scale=sc)''')
R("cy = SUB_Y + 16 * clamp(1 - abs(t - 60.35) / 0.6) + ", "cy = SUB_Y + ")
open("render51.py", "w").write(s)
