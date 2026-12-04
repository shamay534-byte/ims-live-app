# Stylised basemap (Natural Earth 10m land + lakes, public domain) in Web Mercator, matching the IMS radar overlay
import numpy as np, shapefile, math, json, sys
from PIL import Image, ImageDraw, ImageFilter
LAT0, LAT1, LON0, LON1 = 31.12, 33.36, 34.12, 35.98          # crop (centre + north + southern coastal plain)
def my(lat): return math.log(math.tan(math.pi / 4 + math.radians(lat) / 2))
def proj(lon, lat, W, H):
    x = (lon - LON0) / (LON1 - LON0) * W
    y = (my(LAT1) - my(lat)) / (my(LAT1) - my(LAT0)) * H
    return x, y
def size_for(height):
    w = height * (math.radians(LON1 - LON0)) / (my(LAT1) - my(LAT0)); return int(round(w)), height
def draw(W, H, ss=3):
    Ws, Hs = W * ss, H * ss
    sea = (10, 32, 66); land = (34, 46, 62)
    im = Image.new("RGB", (Ws, Hs), sea); d = ImageDraw.Draw(im)
    def polys(path):
        for sh in shapefile.Reader(path).shapes():
            pts = sh.points; parts = list(sh.parts) + [len(pts)]
            for a, b in zip(parts, parts[1:]):
                ring = pts[a:b]
                if not any(LON0 - 3 < x < LON1 + 3 and LAT0 - 3 < y < LAT1 + 3 for x, y in ring): continue
                yield [proj(x, y, Ws, Hs) for x, y in ring]
    for r in polys("ne_10m_land/ne_10m_land.shp"): d.polygon(r, fill=land)
    for r in polys("ne_10m_lakes/ne_10m_lakes.shp"): d.polygon(r, fill=sea)
    im = im.resize((W, H), Image.LANCZOS)
    # coastline glow
    a = np.asarray(im).astype(np.float32)
    lm = (np.abs(a - np.array(land)).sum(2) < 30).astype(np.uint8) * 255
    edge = np.asarray(Image.fromarray(lm).filter(ImageFilter.FIND_EDGES)).astype(np.float32) / 255
    import cv2
    edge = cv2.GaussianBlur(edge, (0, 0), 1.0) * 1.6
    a = a * (1 - np.clip(edge, 0, 1)[..., None] * 0.7) + np.array((120, 200, 255), np.float32) * np.clip(edge, 0, 1)[..., None] * 0.7
    return Image.fromarray(np.clip(a, 0, 255).astype(np.uint8)), lm
if __name__ == "__main__":
    W, H = size_for(int(sys.argv[1]))
    im, lm = draw(W, H); im.save("basemap.png"); Image.fromarray(lm).save("landmask.png"); print(W, H)
