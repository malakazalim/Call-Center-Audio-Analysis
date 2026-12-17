import wave, numpy as np, os, glob

def read_wav(path):
    with wave.open(path) as w:
        ch, sr, n, sw = w.getnchannels(), w.getframerate(), w.getnframes(), w.getsampwidth()
        data = w.readframes(n)
    if sw == 2:
        a = np.frombuffer(data, dtype=np.int16).astype(np.float32) / 32768.0
    else:
        a = np.frombuffer(data, dtype=np.int32).astype(np.float32) / 2147483648.0
    if ch > 1: a = a.reshape(-1, ch).T
    else: a = a[None, :]
    return a, sr

# archive 1
for p in sorted(glob.glob(r"D:/Bureau/CompVis/archive (1)/Sample - 01/*.wav")):
    a,sr = read_wav(p); print(os.path.basename(p), a.shape, sr, f"{a.shape[1]/sr:.1f}s", "rms", float(np.sqrt((a**2).mean())))

# archive 2
p = r"D:/Bureau/CompVis/archive (2)/Customer Call Center Dataset + Analysis/calls_audio/call_recording_01.wav"
a,sr = read_wav(p); print(os.path.basename(p), a.shape, sr, f"{a.shape[1]/sr:.1f}s", "rms", float(np.sqrt((a**2).mean())))
