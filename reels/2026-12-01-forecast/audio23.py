import numpy as np, wave, json, bisect
from scipy.signal import lfilter
SR = 48000; D = "r21"
KEEP = [tuple(k) for k in json.load(open(f"{D}/keep.json")) if k[1] - k[0] > 5]
OUT = [f for a, b in KEEP for f in range(a, b)]
w = wave.open(f"{D}/a48.wav"); x = np.frombuffer(w.readframes(w.getnframes()), np.int16).astype(np.float32) / 32768
f = int(0.012 * SR); parts = []
for a, b in KEEP:
    seg = x[int(a / 30 * SR):int(b / 30 * SR)].copy(); seg[:f] *= np.linspace(0, 1, f); seg[-f:] *= np.linspace(1, 0, f); parts.append(seg)
v = np.concatenate(parts); v = v / np.abs(v).max() * 0.89
o = wave.open(f"{D}/voice_cut.wav", "wb"); o.setnchannels(1); o.setsampwidth(2); o.setframerate(SR); o.writeframes((v * 32767).astype(np.int16).tobytes()); o.close()
def s2o(ts): return bisect.bisect_left(OUT, int(round(ts * 30))) / 30
print("voice", len(v)/SR, "frames", len(OUT)/30)
