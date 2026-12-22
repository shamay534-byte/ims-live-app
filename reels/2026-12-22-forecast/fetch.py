import math, os, subprocess
from concurrent.futures import ThreadPoolExecutor
Z = 10
def tx(lon): return (lon + 180) / 360 * 2 ** Z
def ty(lat): r = math.radians(lat); return (1 - math.log(math.tan(r) + 1 / math.cos(r)) / math.pi) / 2 * 2 ** Z
x0, x1 = int(tx(30.8)), int(tx(39.2)); y0, y1 = int(ty(34.6)), int(ty(28.6))
print(x0, x1, y0, y1)
jobs = [(x, y) for x in range(x0, x1 + 1) for y in range(y0, y1 + 1)]
def get(j):
    x, y = j; f = f"dem/z{Z}_{x}_{y}.png"
    if not os.path.exists(f): subprocess.run(["curl", "-sf", "-o", f, f"https://s3.amazonaws.com/elevation-tiles-prod/terrarium/{Z}/{x}/{y}.png"])
with ThreadPoolExecutor(12) as ex: list(ex.map(get, jobs))
print(len(jobs))
