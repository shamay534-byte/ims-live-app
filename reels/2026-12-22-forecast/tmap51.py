# Premium relief map: Terrarium DEM (AWS open data) hillshade + heat colouring + bathymetry, Web Mercator
import numpy as np, math, cv2, os
from PIL import Image
import tmap50 as T0
from tmap50 import LAT0, LAT1, LON0, LON1, W, H, my, proj, CITIES, tcol
HERE = os.path.dirname(os.path.abspath(__file__))
Z = 10
def _tx(lon): return (lon + 180) / 360 * 2 ** Z
def _ty(lat): r = math.radians(lat); return (1 - math.log(math.tan(r) + 1 / math.cos(r)) / math.pi) / 2 * 2 ** Z
X0, X1, Y0, Y1 = int(_tx(LON0)), int(_tx(LON1)), int(_ty(LAT1)), int(_ty(LAT0))
def dem():
    m = np.zeros(((Y1 - Y0 + 1) * 256, (X1 - X0 + 1) * 256), np.float32)
    for x in range(X0, X1 + 1):
        for y in range(Y0, Y1 + 1):
            a = np.asarray(Image.open(os.path.join(HERE, f"dem/z{Z}_{x}_{y}.png")).convert("RGB")).astype(np.float32)
            m[(y - Y0) * 256:(y - Y0 + 1) * 256, (x - X0) * 256:(x - X0 + 1) * 256] = a[..., 0] * 256 + a[..., 1] + a[..., 2] / 256 - 32768
    # resample to our W x H (both Web Mercator)
    n = 2 ** Z
    def gx(lon): return ((lon + 180) / 360 * n - X0) * 256
    def gy(lat): r = math.radians(lat); return ((1 - math.log(math.tan(r) + 1 / math.cos(r)) / math.pi) / 2 * n - Y0) * 256
    xs = np.linspace(gx(LON0), gx(LON1), W).astype(np.float32)
    ys = np.linspace(gy(LAT1), gy(LAT0), H).astype(np.float32)
    mx, myy = np.meshgrid(xs, ys)
    return cv2.remap(m, mx, myy, cv2.INTER_CUBIC)
def build():
    E = dem()
    base_flat = T0.build  # reuse masks via a light re-run of the pieces we need
    import shapefile
    from PIL import ImageDraw
    RD = T0.RD
    def rings(path, recs=None):
        r = shapefile.Reader(path)
        for k, sh in enumerate(r.shapes()):
            if recs is not None and k not in recs: continue
            pts = sh.points; parts = list(sh.parts) + [len(pts)]
            for a, b in zip(parts, parts[1:]):
                ring = pts[a:b]
                if not any(LON0 - 2 < x < LON1 + 2 and LAT0 - 2 < y < LAT1 + 2 for x, y in ring): continue
                yield [proj(x, y) for x, y in ring]
    L = Image.new("L", (W, H), 0); d = ImageDraw.Draw(L)
    for rg in rings(os.path.join(RD, "ne_10m_land/ne_10m_land.shp")): d.polygon(rg, fill=255)
    for rg in rings(os.path.join(RD, "ne_10m_lakes/ne_10m_lakes.shp")): d.polygon(rg, fill=0)
    lm = np.asarray(L).astype(np.float32) / 255
    m = Image.new("L", (W, H), 0); dm = ImageDraw.Draw(m)
    for rg in rings(os.path.join(RD, "ne_c/ne_10m_admin_0_countries.shp"), {10, 11}): dm.polygon(rg, fill=255)
    for rg in rings(os.path.join(RD, "ne_c/ne_10m_admin_0_countries.shp"), {19}): dm.polygon(rg, fill=128)
    m = np.asarray(m).copy()
    GOLAN = [(35.60, 32.66), (35.70, 32.68), (35.78, 32.72), (35.84, 32.80), (35.87, 32.88), (35.89, 32.96), (35.87, 33.04),
             (35.86, 33.12), (35.88, 33.19), (35.85, 33.27), (35.81, 33.33), (35.74, 33.35), (35.62, 33.27), (35.55, 33.0), (35.56, 32.70)]
    gm = Image.new("L", (W, H), 0); ImageDraw.Draw(gm).polygon([proj(x, y) for x, y in GOLAN], fill=255)
    isr = ((m == 255) | ((np.asarray(gm) > 0) & (m != 0) | (np.asarray(gm) > 0))).astype(np.float32) * lm
    isr = cv2.GaussianBlur(isr, (0, 0), 3)
    # hillshade (multi-directional) — ~111 m per px, exaggerate
    Ez = cv2.GaussianBlur(np.maximum(E, -50), (0, 0), 1.0)
    gy_, gx_ = np.gradient(Ez * 3.2 / 111.0)
    def hs(az, alt):
        az, alt = math.radians(az), math.radians(alt)
        sl = np.arctan(np.hypot(gx_, gy_)); asp = np.arctan2(-gx_, gy_)
        return np.clip(np.sin(alt) * np.cos(sl) + np.cos(alt) * np.sin(sl) * np.cos(az - asp), 0, 1)
    sh = hs(315, 40) * 0.6 + hs(270, 50) * 0.25 + hs(0, 60) * 0.15
    sh = sh / max(1e-3, np.percentile(sh[lm > 0.5], 70))
    # temperature field (IDW)
    gs = 8; gh, gw = H // gs, W // gs
    yy, xx = np.mgrid[0:gh, 0:gw].astype(np.float32) * gs
    num = np.zeros((gh, gw), np.float32); den = np.zeros((gh, gw), np.float32)
    for (n, la, lo, a, b) in CITIES:
        px, py = proj(lo, la); dd = (xx - px) ** 2 + (yy - py) ** 2 + 6000.0
        w = 1 / dd ** 1.15; num += w * (a + b) / 2; den += w
    Tm = cv2.GaussianBlur(cv2.resize(num / den, (W, H), interpolation=cv2.INTER_CUBIC), (0, 0), 14)
    def mcol(v):
        st = [(17, (60, 130, 255)), (21, (60, 200, 210)), (23.5, (235, 225, 90)), (25.5, (255, 165, 40)), (27.5, (245, 90, 30)), (30, (200, 20, 30))]
        for (a, ca), (b, cb) in zip(st, st[1:]):
            if v <= b:
                u = max(0, min(1, (v - a) / (b - a))); return tuple(ca[i] + (cb[i] - ca[i]) * u for i in range(3))
        return st[-1][1]
    lut = np.array([mcol(16 + i * 0.01) for i in range(1600)], np.float32)
    C = lut[np.clip(((Tm - 16) / 0.01).astype(int), 0, 1599)]
    # land outside Israel: dark desaturated sand-grey relief
    other = np.array((62, 64, 70), np.float32)
    landc = other * (1 - isr[..., None]) + (C * 0.78) * isr[..., None]
    shade = (0.22 + 0.95 * sh)[..., None]
    landrgb = landc * shade
    # highlights on ridges in Israel
    landrgb += (np.clip(sh - 1.0, 0, 1) * 60 * isr)[..., None]
    # sea: bathymetry
    dep = np.clip(-E, 0, 2500) / 2500.0
    shallow = np.array((24, 92, 140), np.float32); deep = np.array((4, 14, 36), np.float32)
    dd_ = np.sqrt(dep)[..., None]
    sea = shallow * (1 - dd_) + deep * dd_
    sea *= (0.85 + 0.25 * np.clip(sh, 0, 1.4) / 1.4)[..., None]
    out = sea * (1 - lm[..., None]) + landrgb * lm[..., None]
    # bloom from hot zones
    hot = np.clip((Tm - 26) / 4, 0, 1) * isr
    bl = cv2.GaussianBlur(hot, (0, 0), 40)
    out += bl[..., None] * np.array((120, 40, 10), np.float32)
    # coastline glow + Israel outline
    ce = cv2.Canny((lm > 0.5).astype(np.uint8) * 255, 50, 150).astype(np.float32) / 255
    g1 = cv2.GaussianBlur(ce, (0, 0), 1.2) * 2.2; g2 = cv2.GaussianBlur(ce, (0, 0), 7) * 3.0
    out += (np.clip(g1, 0, 1) * 0.8)[..., None] * np.array((150, 220, 255), np.float32)
    out += (np.clip(g2, 0, 1) * 0.35)[..., None] * np.array((60, 150, 255), np.float32)
    ie = cv2.Canny((isr > 0.5).astype(np.uint8) * 255, 50, 150).astype(np.float32) / 255
    ie = np.clip(cv2.GaussianBlur(ie, (0, 0), 1.3) * 2, 0, 1) * (1 - np.clip(g1, 0, 1))
    out = out * (1 - ie[..., None] * 0.5) + 255 * ie[..., None] * 0.5
    # fine geo grid
    gl = np.zeros((H, W), np.float32)
    for lo in np.arange(31.0, 39.1, 0.5):
        x = int(proj(lo, 31)[0]); gl[:, max(0, x - 1):x + 1] = 1
    for la in np.arange(28.5, 34.6, 0.5):
        y = int(proj(35, la)[1]); gl[max(0, y - 1):y + 1, :] = 1
    out = out * (1 - gl[..., None] * 0.12) + 200 * gl[..., None] * 0.12
    return np.clip(out, 0, 255).astype(np.uint8)
if __name__ == "__main__":
    a = build(); Image.fromarray(a).save(os.path.join(HERE, "r48", "tmap2.png"))
    Image.fromarray(a).crop((300, 1700, 1300, 2700)).resize((500, 500)).save(os.path.join(HERE, "tmap2_crop.png"))
    Image.fromarray(a).resize((W // 6, H // 6)).save(os.path.join(HERE, "tmap2_small.png"))
