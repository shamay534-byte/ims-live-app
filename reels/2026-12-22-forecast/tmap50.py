# Thursday 24.12 max-temperature map (Natural Earth 10m, public domain) + IDW heat layer from COSMO/ICON point values
import numpy as np, shapefile, math, cv2, os
from PIL import Image, ImageDraw
HERE = os.path.dirname(os.path.abspath(__file__)); RD = os.path.join(HERE, "radar")
LAT0, LAT1, LON0, LON1 = 29.35, 33.55, 33.9, 36.25
def my(lat): return math.log(math.tan(math.pi / 4 + math.radians(lat) / 2))
H = 4200; W = int(round(H * math.radians(LON1 - LON0) / (my(LAT1) - my(LAT0))))
def proj(lon, lat):
    return (lon - LON0) / (LON1 - LON0) * W, (my(LAT1) - my(lat)) / (my(LAT1) - my(LAT0)) * H
CITIES = [("צאלים", 31.208, 34.531, 30, 31), ("רביבים", 31.045, 34.722, 29, 28), ("אופקים", 31.314, 34.620, 28, 28),
 ("ניר עוז", 31.310, 34.401, 28, 28), ("באר שבע", 31.252, 34.791, 27, 27), ("רהט", 31.393, 34.754, 27, 27),
 ("כיסופים", 31.375, 34.398, 27, 27), ("אילת", 29.557, 34.951, 27, 24), ("ראשון לציון", 31.964, 34.804, 25, 27),
 ("כפר סבא", 32.178, 34.907, 26, 27), ("מודיעין", 31.898, 35.010, 29, 29), ("בית שמש", 31.747, 34.988, 29, 29), ("נתיבות", 31.421, 34.588, 26, 26),
 ("בארי", 31.424, 34.491, 26, 26), ("תל אביב", 32.080, 34.781, 27, 27), ("אשקלון", 31.668, 34.571, 25, 26),
 ("נתניה", 32.321, 34.853, 25, 25), ("רחובות", 31.894, 34.811, 25, 25), ("אשדוד", 31.804, 34.655, 25, 25),
 ("קריית גת", 31.610, 34.764, 25, 25), ("עכו", 32.928, 35.076, 25, 24), ("ירוחם", 30.988, 34.929, 25, 25),
 ("חדרה", 32.434, 34.919, 24, 25), ("נהריה", 33.006, 35.095, 24, 25), ("שדרות", 31.525, 34.596, 24, 25),
 ("ערד", 31.259, 35.213, 24, 24), ("דימונה", 31.069, 35.033, 24, 24), ("מצפה רמון", 30.610, 34.801, 24, 23),
 ("טבריה", 32.795, 35.531, 23, 24), ("עפולה", 32.607, 35.289, 23, 24), ("קצרין", 32.990, 35.690, 23, 24),
 ("קריית שמונה", 33.208, 35.570, 22, 24), ("חיפה", 32.794, 34.990, 23, 22), ("אריאל", 32.105, 35.174, 23, 22),
 ("שדה בוקר", 30.874, 34.795, 23, 23), ("בית שאן", 32.497, 35.497, 21, 23), ("ים המלח", 31.200, 35.362, 21, 22),
 ("ירושלים", 31.778, 35.221, 22, 21), ("נצרת", 32.700, 35.297, 21, 21), ("צפת", 32.965, 35.496, 20, 20),
 ("החרמון", 33.305, 35.775, 17, 17)]
def tcol(v):
    stops = [(17, (90, 170, 255)), (21, (110, 220, 200)), (24, (255, 225, 90)), (27, (255, 150, 40)), (30, (240, 60, 30)), (31, (200, 20, 40))]
    for (a, ca), (b, cb) in zip(stops, stops[1:]):
        if v <= b:
            u = max(0, min(1, (v - a) / (b - a))); return tuple(int(ca[i] + (cb[i] - ca[i]) * u) for i in range(3))
    return stops[-1][1]
def build():
    ss = 1
    sea = (8, 26, 54); land = (30, 40, 54)
    im = Image.new("RGB", (W, H), sea); d = ImageDraw.Draw(im)
    def rings(path, recs=None):
        r = shapefile.Reader(path)
        for k, sh in enumerate(r.shapes()):
            if recs is not None and k not in recs: continue
            pts = sh.points; parts = list(sh.parts) + [len(pts)]
            for a, b in zip(parts, parts[1:]):
                ring = pts[a:b]
                if not any(LON0 - 2 < x < LON1 + 2 and LAT0 - 2 < y < LAT1 + 2 for x, y in ring): continue
                yield [proj(x, y) for x, y in ring]
    for rg in rings(os.path.join(RD, "ne_10m_land/ne_10m_land.shp")): d.polygon(rg, fill=land)
    for rg in rings(os.path.join(RD, "ne_10m_lakes/ne_10m_lakes.shp")): d.polygon(rg, fill=sea)
    lm = (np.abs(np.asarray(im).astype(int) - np.array(land)).sum(2) < 20).astype(np.uint8)
    # Israel + Palestine (+ Golan box) mask for the heat layer
    m = Image.new("L", (W, H), 0); dm = ImageDraw.Draw(m)
    for rg in rings(os.path.join(RD, "ne_c/ne_10m_admin_0_countries.shp"), {10, 11}): dm.polygon(rg, fill=255)
    for rg in rings(os.path.join(RD, "ne_c/ne_10m_admin_0_countries.shp"), {19}):
        dm.polygon(rg, fill=128)
    m = np.asarray(m).copy()
    gx0, gy1 = proj(35.6, 32.62); gx1, gy0 = proj(35.92, 33.36)
    sy = (m == 128); box = np.zeros_like(sy); box[int(gy0):int(gy1), int(gx0):int(gx1)] = True
    hm = ((m == 255) | (sy & box)).astype(np.float32) * lm
    hm = cv2.GaussianBlur(hm, (0, 0), 6)
    # IDW heat on a coarse grid
    gs = 8; gh, gw = H // gs, W // gs
    yy, xx = np.mgrid[0:gh, 0:gw].astype(np.float32) * gs
    num = np.zeros((gh, gw), np.float32); den = np.zeros((gh, gw), np.float32)
    for (n, la, lo, a, b) in CITIES:
        px, py = proj(lo, la); dd = (xx - px) ** 2 + (yy - py) ** 2 + 400.0
        w = 1 / dd ** 1.3; num += w * (a + b) / 2; den += w
    T = cv2.resize(num / den, (W, H), interpolation=cv2.INTER_CUBIC)
    lut = np.array([tcol(16 + i * 0.01) for i in range(1600)], np.float32)
    C = lut[np.clip(((T - 16) / 0.01).astype(int), 0, 1599)]
    base = np.asarray(im).astype(np.float32)
    # subtle land texture
    rng = np.random.RandomState(3); nz = cv2.GaussianBlur(rng.rand(H // 4, W // 4).astype(np.float32), (0, 0), 2)
    nz = cv2.resize(nz, (W, H)); base += ((nz - 0.5) * 14 * lm)[..., None]
    a = (hm * 0.62)[..., None]
    out = base * (1 - a) + C * a
    # coastline glow
    edge = cv2.Canny(lm * 255, 50, 150).astype(np.float32) / 255
    edge = cv2.GaussianBlur(edge, (0, 0), 1.4) * 2.0
    e = np.clip(edge, 0, 1)[..., None]
    out = out * (1 - e * 0.6) + np.array((120, 200, 255), np.float32) * e * 0.6
    # borders (faint dashed white)
    bl = Image.new("L", (W, H), 0); db = ImageDraw.Draw(bl)
    for rg in rings(os.path.join(RD, "ne_bl/ne_10m_admin_0_boundary_lines_land.shp")):
        db.line(rg, fill=255, width=3)
    b = cv2.GaussianBlur(np.asarray(bl).astype(np.float32) / 255, (0, 0), 0.8)[..., None]
    out = out * (1 - b * 0.35) + 230 * b * 0.35
    return np.clip(out, 0, 255).astype(np.uint8)
if __name__ == "__main__":
    a = build(); Image.fromarray(a).save(os.path.join(HERE, "r48", "tmap.png")); print(W, H)
    Image.fromarray(a).resize((W // 6, H // 6)).save(os.path.join(HERE, "tmap_small.png"))
