import os, wave, glob

def wav_info(path):
    with wave.open(path) as w:
        return w.getnchannels(), w.getframerate(), w.getnframes()/w.getframerate()

print("=== archive(1) Sample-01 (dual/speaker tracks) ===")
for p in sorted(glob.glob(r"D:/Bureau/CompVis/archive (1)/Sample - 01/*.wav")):
    ch,sr,dur = wav_info(p)
    print(os.path.basename(p), f"ch={ch} sr={sr} dur={dur:.1f}s")

print("\n=== archive(2) call recordings (mono) ===")
for p in sorted(glob.glob(r"D:/Bureau/CompVis/archive (2)/Customer Call Center Dataset + Analysis/calls_audio/*.wav"))[:5]:
    ch,sr,dur = wav_info(p)
    print(os.path.basename(p), f"ch={ch} sr={sr} dur={dur:.1f}s")
