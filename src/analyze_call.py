import argparse
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from pathlib import Path


def read_wav(path, target_sr=None, mono=True):
    """Load audio. Uses librosa if available (per cahier), else wave fallback."""
    try:
        import librosa
        x, sr = librosa.load(str(path), sr=target_sr, mono=mono)
        return np.asarray(x, dtype=np.float32), sr
    except Exception:
        import wave
        with wave.open(str(path)) as w:
            ch, sr, n, sw = w.getnchannels(), w.getframerate(), w.getnframes(), w.getsampwidth()
            data = w.readframes(n)
        if sw == 2:
            a = np.frombuffer(data, dtype=np.int16).astype(np.float32) / 32768.0
        elif sw == 1:
            a = np.frombuffer(data, dtype=np.uint8).astype(np.float32)
            a = (a - 128.0) / 128.0
        else:
            a = np.frombuffer(data, dtype="<i4").astype(np.float32) / 2147483648.0
        if ch > 1:
            a = a.reshape(-1, ch).T  # (channels, samples)
        else:
            a = a[None, :]
        # guard against bogus nframes headers
        if n > 0 and a.shape[1] > n * 2:
            a = a[:, :n]
        if target_sr is not None and sr != target_sr:
            idx = np.linspace(0, a.shape[1] - 1, int(a.shape[1] * target_sr / sr))
            a = np.stack([np.interp(idx, np.arange(a.shape[1]), c) for c in a]).astype(np.float32)
            sr = target_sr
        if mono:
            return a.mean(axis=0).astype(np.float32), sr
        return a.astype(np.float32), sr

def frame_signal(x, frame_len, hop):
    n = 1 + max(0, (len(x) - frame_len) // hop)
    if n <= 0: return np.zeros((0, frame_len))
    idx = np.arange(frame_len)[None, :] + hop * np.arange(n)[:, None]
    return x[idx]

def normalize_gain(x):
    peak = np.max(np.abs(x)) if len(x) else 0.0
    return x / peak if peak > 0 else x

def vad_ste_zcr(x, sr, frame_ms=20, k_speech=3.0, k_silence=1.5):
    frame_len = int(sr * frame_ms / 1000)
    hop = frame_len
    frames = frame_signal(x, frame_len, hop)
    if len(frames) == 0:
        return np.array([], dtype=bool), np.array([]), np.array([]), np.array([]), 0, 0, frame_len
    ste = (frames ** 2).mean(axis=1)
    # ZCR
    signs = np.sign(frames)
    zcr = (np.abs(np.diff(signs, axis=1)) > 0).mean(axis=1)
    # adaptive double threshold calibrated on ambient noise
    nonzero = ste[ste > 1e-10]
    if len(nonzero) == 0:
        noise_level = 1e-10
    else:
        noise_level = np.percentile(nonzero, 15)
        noise_level = max(noise_level, 1e-9)
    thr_speech = noise_level * k_speech
    thr_silence = noise_level * k_silence
    # ZCR adaptive threshold (voiced speech tends to have lower ZCR than fricative/noise; used as combined criterion)
    zcr_ref = np.median(zcr[ste <= np.percentile(ste, 30)]) if len(ste) else 0.1
    zcr_max = max(0.25, zcr_ref * 2.5)
    # hysteresis-like double threshold (combined STE + ZCR)
    labels = np.zeros(len(ste), dtype=bool)  # False=silence, True=speech
    state = False
    for i in range(len(ste)):
        voiced_energy = ste[i] >= (thr_silence if state else thr_speech)
        speech_like = zcr[i] <= zcr_max
        if state:
            state = voiced_energy  # keep speech while energy holds
        else:
            state = voiced_energy and speech_like
        labels[i] = state
    times = (np.arange(len(ste)) * hop + frame_len/2) / sr
    return labels, ste, zcr, times, thr_speech, thr_silence, frame_len

def segments_from_labels(labels, times, frame_dur):
    segs = []
    if len(labels) == 0: return segs
    cur = labels[0]; start = 0
    for i in range(1, len(labels)):
        if labels[i] != cur:
            segs.append((cur, times[start]-frame_dur/2, times[i-1]+frame_dur/2))
            cur = labels[i]; start = i
    segs.append((cur, times[start]-frame_dur/2, times[-1]+frame_dur/2))
    return segs

def stats(labels, sr, frame_ms=20):
    frame_dur = frame_ms/1000
    total = len(labels)*frame_dur
    speech = int(labels.sum())*frame_dur
    silence = total - speech
    # silence segments
    sil_durs = []
    cur = 0.0
    for v in labels:
        if not v: cur += frame_dur
        else:
            if cur>0: sil_durs.append(cur); cur=0.0
    if cur>0: sil_durs.append(cur)
    longest = max(sil_durs) if sil_durs else 0.0
    return {"total_s": total, "speech_s": speech, "silence_s": silence,
            "speech_pct": 100*speech/total if total else 0,
            "silence_pct": 100*silence/total if total else 0,
            "num_silences": len(sil_durs), "longest_silence_s": longest}

def load_two_channels(path_a, path_b=None, target_sr=None, offset_s=0, max_seconds=120):
    """Phase 1: separation des canaux (stereo->mono/agent-client) ou deux fichiers mono."""
    if path_b:
        xa, sr = read_wav(path_a, target_sr=target_sr, mono=True)
        xb, sr2 = read_wav(path_b, target_sr=target_sr, mono=True)
        if sr != sr2:
            idx = np.linspace(0, len(xb) - 1, int(len(xb) * sr / sr2))
            xb = np.interp(idx, np.arange(len(xb)), xb).astype(np.float32)
        mode = "deux fichiers mono (agent/client)"
    else:
        x, sr = read_wav(path_a, target_sr=target_sr, mono=False)
        if x.ndim == 1:
            raise ValueError("Un seul fichier fourni mais il est mono. Fournir --client ou un WAV stereo.")
        if x.shape[0] < 2:
            raise ValueError("Fichier audio sans canal separable.")
        xa, xb = x[0], x[1]
        mode = "separation stereo -> canal 1 (agent) / canal 2 (client)"
    start = int(offset_s * sr)
    end = start + int(max_seconds * sr) if max_seconds else None
    xa, xb = xa[start:end], xb[start:end]
    n = min(len(xa), len(xb))
    return normalize_gain(xa[:n]), normalize_gain(xb[:n]), sr, mode


def analyze_pair(agent_path, client_path, out_dir, max_seconds=120, label_a="Agent", label_b="Client", offset_s=0):
    out = Path(out_dir); out.mkdir(parents=True, exist_ok=True)
    xa, xb, sr, mode = load_two_channels(agent_path, client_path, offset_s=offset_s, max_seconds=max_seconds)
    nmax = len(xa)
    res = {"meta": {"mode": mode, "sr": sr, "duration_s": nmax / sr, "offset_s": offset_s, "frame_ms": 20}}
    plot_data = {}
    for name, x in [(label_a, xa), (label_b, xb)]:
        labels, ste, zcr, times, th_sp, th_si, fl = vad_ste_zcr(x, sr)
        st = stats(labels, sr)
        res[name] = st | {"thr_speech": float(th_sp), "thr_silence": float(th_si)}
        plot_data[name] = (x, sr, labels, ste, times)
    total_speech = res[label_a]["speech_s"] + res[label_b]["speech_s"]
    res["talk_ratio"] = {
        label_a: 100*res[label_a]["speech_s"]/total_speech if total_speech else 0,
        label_b: 100*res[label_b]["speech_s"]/total_speech if total_speech else 0,
    }
    fig, axes = plt.subplots(3, 1, figsize=(12, 7), sharex=False)
    t = np.arange(len(xa))/sr
    axes[0].plot(t, xa, color='steelblue', lw=0.4, label=label_a)
    axes[0].plot(t, xb, color='orange', lw=0.4, alpha=0.7, label=label_b)
    axes[0].set_title("Forme d'onde (canaux separes)")
    axes[0].legend(loc='upper right')
    for ax, name, color in [(axes[1], label_a, 'steelblue'), (axes[2], label_b, 'orange')]:
        x, sr, labels, ste, times = plot_data[name]
        ax.plot(times, ste, color=color, lw=0.8, label=f"Energie moyenne (STE) - {name}")
        frame_dur = 0.02
        in_seg=False; s0=0
        for i,v in enumerate(labels):
            if v and not in_seg: in_seg=True; s0=times[i]-frame_dur/2
            if (not v) and in_seg: in_seg=False; ax.axvspan(s0, times[i-1]+frame_dur/2, color=color, alpha=0.15)
        if in_seg: ax.axvspan(s0, times[-1]+frame_dur/2, color=color, alpha=0.15)
        ax.set_ylabel("STE"); ax.legend(loc='upper right')
    axes[2].set_xlabel("Temps (s)")
    plt.tight_layout()
    fig.savefig(out/"analyse_appel.png", dpi=140)
    plt.close(fig)
    lines = []
    lines.append(f"Source: {mode}")
    lines.append(f"Analyse sur extrait de {nmax/sr:.1f}s (sr={sr}Hz, fenetre=20ms)")
    for name in [label_a, label_b]:
        s = res[name]
        lines.append(f"[{name}] parole={s['speech_pct']:.1f}% silence={s['silence_pct']:.1f}% nb_silences={s['num_silences']} silence_max={s['longest_silence_s']:.2f}s temps_parole={s['speech_s']:.1f}s")
    lines.append(f"[Ratio temps de parole] {label_a}={res['talk_ratio'][label_a]:.1f}% {label_b}={res['talk_ratio'][label_b]:.1f}%")
    total = res[label_a]["total_s"]
    global_speech_pct = 100*(res[label_a]["speech_s"]+res[label_b]["speech_s"])/(2*total) if total else 0
    global_silence_pct = 100-global_speech_pct
    longest = max(res[label_a]["longest_silence_s"], res[label_b]["longest_silence_s"])
    lines.append(f"[Resume global] parole {global_speech_pct:.0f} %, silence {global_silence_pct:.0f} %, silence le plus long {longest:.1f} s, {label_a} {res['talk_ratio'][label_a]:.0f}% du temps de parole")
    summary = "\n".join(lines)
    (out/"resume.txt").write_text(summary, encoding="utf-8")
    return res, summary

if __name__ == "__main__":
    p = argparse.ArgumentParser(description="Analyse call center (sujet 28): VAD + energie + indicateurs.")
    p.add_argument("agent", nargs="?", default=r"D:/Bureau/CompVis/archive (1)/Sample - 01/SPEAKER_00.wav", help="WAV agent, ou WAV stereo si --client absent")
    p.add_argument("client", nargs="?", default=None, help="WAV client (optionnel si stereo)")
    p.add_argument("--out", default=r"D:/Bureau/CompVis/Projet/outputs", help="Dossier de sortie")
    p.add_argument("--max-seconds", type=float, default=120)
    p.add_argument("--offset", type=float, default=0)
    p.add_argument("--label-a", default="Agent")
    p.add_argument("--label-b", default="Client")
    args = p.parse_args()
    client = None if args.client in (None, "", "-") else args.client
    res, summary = analyze_pair(args.agent, client, args.out, max_seconds=args.max_seconds,
                                label_a=args.label_a, label_b=args.label_b, offset_s=args.offset)
    print(summary)
