s = open("render49.py").read()
def R(a, b, n=1):
    global s
    assert s.count(a) == n, (a, s.count(a)); s = s.replace(a, b)
R('"r47"', '"r50"', s.count('"r47"'))
R("NFR = 2005", "NFR = 1676")
R("FOLLOW_T0, TAP_T = 61.06, 61.5", "FOLLOW_T0, TAP_T = 44.0, 44.45")
R("TITLE_BACK = 61.0", "TITLE_BACK = 43.95")
R("TITLE_T1 = 15.95 ", "TITLE_T1 = 8.2 ")
R('FIX = {"-30": "30", "ובערים": "ובהרים"}', 'FIX = {"להלוות": "ללוות"}')
R('''    l0 = TS3.styled("שני, 21.12", 70, stroke=7)
    l1 = fit(TS3.styled("היום הקצר בשנה", 150, fill=(255, 206, 40), stroke=15), 940)
    l2 = fit(TS3.styled("בחמישי שרב קל, בראשון גשם", 84, stroke=9), 920)''',
'''    l0 = TS3.styled("חמישי, 24.12", 58, stroke=6)
    l1 = fit(TS3.styled("כמעט 30 מעלות", 176, fill=(255, 190, 40), stroke=16), 960)
    l2 = fit(TS3.styled("מתי חוזר הגשם?", 78, fill=(150, 222, 255), stroke=9), 920)''')
R('"68.1K"', '"68.4K"')
R("WA_T0 = 62.0", "WA_T0 = 46.0")
R('text_layer("87K", 50', 'text_layer("88K", 50')
R("sc = min(1.0, 900 / a.shape[1], 430 / a.shape[0])", "sc = min(1.0, 960 / a.shape[1], 222 / a.shape[0])")
R("cy = SUB_Y + 16 * clamp(1 - abs(t - 60.35) / 0.6) + ", "cy = SUB_Y + ")
i0 = s.index("# --- explainer screen behind him"); i1 = s.index("def draw_screen48(F, t):")
s = s[:i0] + open("sc53_code.py").read() + "\n" + s[i1:]
open("render52.py", "w").write(s)
