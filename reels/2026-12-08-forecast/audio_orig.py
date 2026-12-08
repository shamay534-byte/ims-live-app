# Original camera audio (default stereo track), only the pause trims with 25 ms fades; no other processing.
import numpy as np, wave, json, sys, subprocess
D = sys.argv[1]; SR = 48000
subprocess.run(["ffmpeg", "-y", "-v", "error", "-i", f"{D}/dl/src.mov", "-map", "0:a:0", "-ac", "2", "-ar", "48000", f"{D}/a48st.wav"], check=True)
K = json.load(open(f"{D}/keep.json"))
w = wave.open(f"{D}/a48st.wav"); x = np.frombuffer(w.readframes(w.getnframes()), np.int16).reshape(-1, 2).astype(np.float32)
f = int(0.025 * SR); parts = []
for a, b in K:
    s = x[int(a / 30 * SR):int(b / 30 * SR)].copy(); s[:f] *= np.linspace(0, 1, f)[:, None]; s[-f:] *= np.linspace(1, 0, f)[:, None]; parts.append(s)
v = np.concatenate(parts)
o = wave.open(f"{D}/voice_orig.wav", "wb"); o.setnchannels(2); o.setsampwidth(2); o.setframerate(SR); o.writeframes(np.clip(v, -32768, 32767).astype(np.int16).tobytes()); o.close()
print("seconds", len(v) / SR)
