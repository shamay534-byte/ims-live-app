# Gentle spectral-gate denoise: noise profile from the trimmed pauses (pure background), decision-directed Wiener gain with a floor.
import numpy as np, wave, json, sys
from scipy.signal import stft, istft
from scipy.ndimage import uniform_filter
D, FLOOR_DB = sys.argv[1], float(sys.argv[2]) if len(sys.argv) > 2 else -12
SR = 48000
def rd(p):
    w = wave.open(p); return np.frombuffer(w.readframes(w.getnframes()), np.int16).astype(np.float64) / 32768
src = rd(f"{D}/a48.wav"); K = json.load(open(f"{D}/keep.json"))
noise = np.concatenate([src[int(a1 / 30 * SR) + 2400:int(b0 / 30 * SR) - 2400] for (a0, a1), (b0, b1) in zip(K, K[1:])] + [src[:int(0.9 * SR)]])
nps = 2048
_, _, N = stft(noise, SR, nperseg=nps, noverlap=nps * 3 // 4)
nprof = np.mean(np.abs(N) ** 2, axis=1, keepdims=True)
x = rd(f"{D}/voice_cut.wav")
_, _, X = stft(x, SR, nperseg=nps, noverlap=nps * 3 // 4)
P = np.abs(X) ** 2
snr = np.maximum(P / (nprof * 1.3) - 1, 0)
snr = uniform_filter(snr, size=(3, 5))                       # smooth over freq/time -> less musical noise
g = snr / (snr + 1)
floor = 10 ** (FLOOR_DB / 20)
g = np.maximum(g, floor)
_, y = istft(X * g, SR, nperseg=nps, noverlap=nps * 3 // 4)
y = y[:len(x)]; y = y / np.abs(y).max() * 0.89
o = wave.open(f"{D}/voice_dn.wav", "wb"); o.setnchannels(1); o.setsampwidth(2); o.setframerate(SR)
o.writeframes((y * 32767).astype(np.int16).tobytes()); o.close()
def rms(v): return 20 * np.log10(np.sqrt(np.mean(v ** 2)) + 1e-9)
print("noise profile s", round(len(noise) / SR, 2), "in rms", round(rms(x), 1), "out", round(rms(y), 1))
