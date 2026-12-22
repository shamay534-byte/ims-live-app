s = open("render49.py").read()
def R(a, b, n=1):
    global s
    assert s.count(a) == n, (a, s.count(a)); s = s.replace(a, b)
R('"r47"', '"r48"', s.count('"r47"'))
R("NFR = 2005", "NFR = 1836")
R("FOLLOW_T0, TAP_T = 61.06, 61.5", "FOLLOW_T0, TAP_T = 59.1, 59.55")
R("TITLE_BACK = 61.0", "TITLE_BACK = 39.85")
R("TITLE_T1 = 15.95 ", "TITLE_T1 = 4.2 ")
R('FIX = {"-30": "30", "ובערים": "ובהרים"}', 'FIX = {"-27": "27", "-28": "28", "קרילה": "קרירה"}')
R('''    l0 = TS3.styled("שני, 21.12", 70, stroke=7)
    l1 = fit(TS3.styled("היום הקצר בשנה", 150, fill=(255, 206, 40), stroke=15), 940)
    l2 = fit(TS3.styled("בחמישי שרב קל, בראשון גשם", 84, stroke=9), 920)
    a = TS3.stack([l0, l1, l2], [-26, -44])''',
'''    l0 = TS3.styled("שלישי, 22.12", 70, stroke=7)
    l1 = fit(TS3.styled("לקראת שרב בחמישי", 130, fill=(255, 190, 40), stroke=13), 940)
    l2 = fit(TS3.styled("הגשם יחזור בראשון", 116, fill=(150, 222, 255), stroke=12), 920)
    a = TS3.stack([l0, l1, l2], [-26, -46])''')
R('"68.1K"', '"68.2K"')
R("WA_T0 = 62.0", "WA_T0 = 999.0")
i0 = s.index("# --- explainer screen behind him"); i1 = s.index("def draw_screen48(F, t):")
s = s[:i0] + "# --- explainer screen behind him\n" + open("sc50_full.py").read() + "\n" + s[i1:]
R("cy = SUB_Y + 16 * clamp(1 - abs(t - 60.35) / 0.6) + ", "cy = SUB_Y + ")
open("render50.py", "w").write(s)
