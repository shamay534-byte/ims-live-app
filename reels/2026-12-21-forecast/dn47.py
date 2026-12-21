import sys, subprocess, numpy as np, cv2
D = sys.argv[1]; a, b = int(sys.argv[2]), int(sys.argv[3]); out = sys.argv[4]
W, H = 1080, 1920; R = 3
PERSON = np.load(f"{D}/person.npy", mmap_mode="r"); HEAD = np.load(f"{D}/head.npy", mmap_mode="r")
s0 = max(0, a - R)
rd = subprocess.Popen(["ffmpeg", "-loglevel", "error", "-ss", "%.4f" % (s0 / 30), "-i", f"{D}/video.mp4", "-f", "rawvideo", "-pix_fmt", "bgr24", "-"], stdout=subprocess.PIPE)
wr = subprocess.Popen(["ffmpeg", "-y", "-loglevel", "error", "-f", "rawvideo", "-pix_fmt", "bgr24", "-s", f"{W}x{H}", "-r", "30", "-i", "-",
                       "-c:v", "libx264", "-crf", "10", "-preset", "fast", "-pix_fmt", "yuv420p", out], stdin=subprocess.PIPE)
dis = cv2.DISOpticalFlow_create(cv2.DISOPTICAL_FLOW_PRESET_MEDIUM)
def read():
    buf = rd.stdout.read(W * H * 3)
    return None if len(buf) < W * H * 3 else np.frombuffer(buf, np.uint8).reshape(H, W, 3)
win = {}; i = s0
while i <= min(b + R, s0 + 10**6):
    f = read()
    if f is None: break
    win[i] = f; i += 1
    if len(win) > 2 * R + 1: win.pop(min(win))
    c = i - 1 - R
    if c < a: continue
    if c >= b: break
    cur = win[c].astype(np.float32)
    pm = cv2.resize(np.asarray(PERSON[min(c, len(PERSON) - 1)]), (W, H)).astype(np.float32) / 255
    hm = cv2.resize(np.asarray(HEAD[min(c, len(HEAD) - 1)]), (W, H))
    hm = cv2.dilate((hm > 90).astype(np.uint8), np.ones((61, 61), np.uint8))
    mask = np.clip(pm * 1.0, 0, 1) * (1 - hm)
    mask = cv2.GaussianBlur(mask, (0, 0), 6)
    g0 = cv2.cvtColor(cv2.resize(win[c], (540, 960)), cv2.COLOR_BGR2GRAY)
    acc = cur.copy(); wsum = np.ones((H, W), np.float32)
    for n in range(c - R, c + R + 1):
        if n == c or n not in win: continue
        g1 = cv2.cvtColor(cv2.resize(win[n], (540, 960)), cv2.COLOR_BGR2GRAY)
        fl = dis.calc(g0, g1, None)
        fl = cv2.resize(fl, (W, H)) * 2
        gx, gy = np.meshgrid(np.arange(W, dtype=np.float32), np.arange(H, dtype=np.float32))
        wp = cv2.remap(win[n], gx + fl[..., 0], gy + fl[..., 1], cv2.INTER_LINEAR, borderMode=cv2.BORDER_REPLICATE).astype(np.float32)
        d = np.abs(cv2.GaussianBlur(wp - cur, (0, 0), 2)).max(2)
        w = np.clip(1 - (d - 8) / 14, 0, 1) * (1.0 if abs(n - c) == 1 else (0.8 if abs(n - c) == 2 else 0.6))
        acc += wp * w[..., None]; wsum += w
    den = acc / wsum[..., None]
    o = cur + (den - cur) * mask[..., None]
    wr.stdin.write(np.clip(o + 0.5, 0, 255).astype(np.uint8).tobytes())
wr.stdin.close(); wr.wait(); rd.kill()
print("done", a, b)
