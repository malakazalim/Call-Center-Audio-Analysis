import argparse
from pathlib import Path
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from analyze_call import read_wav, normalize_gain, vad_ste_zcr, stats


def analyze_mono(path, out_dir, max_seconds=60, label="Appel", offset_s=0):
    out = Path(out_dir); out.mkdir(parents=True, exist_ok=True)
    x, sr = read_wav(path, mono=True)
    start = int(offset_s * sr)
    end = start + int(max_seconds * sr) if max_seconds else None
    x = normalize_gain(x[start:end])
    labels, ste, zcr, times, th_sp, th_si, fl = vad_ste_zcr(x, sr)
    s = stats(labels, sr)
    fig, axes = plt.subplots(2, 1, figsize=(12, 5), sharex=False)
    t = np.arange(len(x)) / sr
    axes[0].plot(t, x, color="steelblue", lw=0.4); axes[0].set_title("Forme d'onde (mono)")
    frame_dur = 0.02; in_seg = False; s0 = 0
    axes[1].plot(times, ste, color="steelblue", lw=0.8, label="Energie moyenne (STE)")
    for i, v in enumerate(labels):
        if v and not in_seg:
            in_seg = True; s0 = times[i] - frame_dur / 2
        if (not v) and in_seg:
            in_seg = False; axes[1].axvspan(s0, times[i - 1] + frame_dur / 2, color="steelblue", alpha=0.15)
    if in_seg:
        axes[1].axvspan(s0, times[-1] + frame_dur / 2, color="steelblue", alpha=0.15)
    axes[1].set_ylabel("STE"); axes[1].set_xlabel("Temps (s)"); axes[1].legend(loc="upper right")
    plt.tight_layout(); fig.savefig(out / "analyse_mono.png", dpi=140); plt.close(fig)
    lines = [
        f"Source: fichier mono (1 canal) - VAD STE+ZCR double seuil adaptatif",
        f"Analyse mono sur extrait de {len(x)/sr:.1f}s (sr={sr}Hz, fenetre=20ms)",
        f"[{label}] parole={s['speech_pct']:.1f}% silence={s['silence_pct']:.1f}% nb_silences={s['num_silences']} silence_max={s['longest_silence_s']:.2f}s temps_parole={s['speech_s']:.1f}s",
        f"[Resume] parole {s['speech_pct']:.0f} %, silence {s['silence_pct']:.0f} %, silence le plus long {s['longest_silence_s']:.1f} s",
    ]
    summary = "\n".join(lines)
    (out / "resume_mono.txt").write_text(summary, encoding="utf-8")
    print(summary)
    return s, summary


if __name__ == "__main__":
    p = argparse.ArgumentParser(description="Analyse mono (sujet 28): VAD + energie + indicateurs.")
    p.add_argument("audio")
    p.add_argument("--out", default="Projet/outputs_mono")
    p.add_argument("--max-seconds", type=float, default=60)
    p.add_argument("--offset", type=float, default=0)
    p.add_argument("--label", default="Appel")
    a = p.parse_args()
    analyze_mono(a.audio, a.out, max_seconds=a.max_seconds, label=a.label, offset_s=a.offset)
