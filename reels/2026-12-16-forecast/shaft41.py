import numpy as np, cv2, sys
def shaft_line(img):
    """returns (a, b, y0, y1): x = a*y + b for the umbrella shaft, or None"""
    H, W = img.shape[:2]
    L = img.mean(2); sat = img.max(2) - img.min(2)
    d = ((L < 70) & (sat < 50)).astype(np.uint8); d[:int(H * 0.08)] = 0; d[int(H * 0.8):] = 0; d[:, :int(W * 0.55)] = 0
    v = cv2.morphologyEx(d, cv2.MORPH_OPEN, cv2.getStructuringElement(cv2.MORPH_RECT, (1, 41)))
    ys, xs = np.where(v > 0)
    if len(ys) < 200: return None
    best = None
    rng = np.random.default_rng(0)
    for _ in range(200):
        i, j = rng.choice(len(ys), 2, replace=False)
        if abs(ys[i] - ys[j]) < 150: continue
        a = (xs[j] - xs[i]) / (ys[j] - ys[i]); b = xs[i] - a * ys[i]
        if abs(a) > 0.35: continue
        inl = np.abs(xs - (a * ys + b)) < 8
        sc = inl.sum()
        if best is None or sc > best[0]: best = (sc, inl)
    if best is None: return None
    inl = best[1]; a, b = np.polyfit(ys[inl], xs[inl], 1)
    return a, b, ys[inl].min(), ys[inl].max()
if __name__ == "__main__":
    cap = cv2.VideoCapture(sys.argv[1])
    for k in map(int, sys.argv[2].split(",")):
        cap.set(cv2.CAP_PROP_POS_FRAMES, k); ok, f = cap.read(); f = cv2.resize(f, (1080, 1920)).astype(np.float32)
        r = shaft_line(f); print(k, r)
        if r:
            a, b, y0, y1 = r; v = f * 0.5
            cv2.line(v, (int(a * 0 + b), 0), (int(a * 1650 + b), 1650), (0, 0, 255), 6)
            cv2.imwrite(f"r41/sh{k}.png", cv2.resize(np.clip(v, 0, 255).astype(np.uint8), (270, 480)))
