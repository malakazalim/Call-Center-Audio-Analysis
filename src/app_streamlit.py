import streamlit as st
from pathlib import Path
import tempfile, os, sys

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
from analyze_call import analyze_pair, load_two_channels, read_wav, vad_ste_zcr, stats, normalize_gain
from analyze_mono import analyze_mono

st.set_page_config(page_title="Sujet 28 - Call Center Audio", layout="wide")
st.title("Sujet 28 - Call Center Audio Analysis")
st.caption("VAD (STE+ZCR, double seuil adaptatif, fenetre 20 ms) + energie + indicateurs metier. CPU.")

mode = st.sidebar.radio("Mode", ["Deux pistes / stereo (agent vs client)", "Mono (1 canal)"])
max_s = st.sidebar.number_input("Duree max analysee (s)", min_value=5, max_value=3600, value=120, step=5)
offset = st.sidebar.number_input("Offset debut (s)", min_value=0, max_value=3600, value=0, step=5)

def save_upload(up):
    if up is None: return None
    suf = Path(up.name).suffix or ".wav"
    fd, p = tempfile.mkstemp(suffix=suf)
    with os.fdopen(fd, "wb") as f: f.write(up.getbuffer())
    return p

out_dir = ROOT / "outputs_ui"
out_dir.mkdir(exist_ok=True)

if mode.startswith("Deux"):
    st.subheader("Deux canaux : agent vs client")
    col1, col2 = st.columns(2)
    up_a = col1.file_uploader("Audio Agent (ou stereo)", type=["wav","mp3","flac","ogg"])
    up_b = col2.file_uploader("Audio Client (laisser vide si stereo)", type=["wav","mp3","flac","ogg"])
    la = col1.text_input("Label A", "Agent")
    lb = col2.text_input("Label B", "Client")
    if st.button("Analyser", type="primary") and up_a:
        pa = save_upload(up_a); pb = save_upload(up_b)
        try:
            res, summary = analyze_pair(pa, pb, out_dir, max_seconds=float(max_s), label_a=la, label_b=lb, offset_s=float(offset))
            st.text(summary)
            img = out_dir/"analyse_appel.png"
            if img.exists(): st.image(str(img), use_column_width=True)
            st.download_button("Telecharger le resume", summary, file_name="resume.txt")
        except Exception as e:
            st.error(str(e))
        finally:
            for p in (pa,pb):
                if p and os.path.exists(p): os.remove(p)
else:
    st.subheader("Mono : un seul canal")
    up = st.file_uploader("Audio mono", type=["wav","mp3","flac","ogg"])
    label = st.text_input("Label", "Appel")
    if st.button("Analyser", type="primary") and up:
        p = save_upload(up)
        try:
            s, summary = analyze_mono(p, out_dir, max_seconds=float(max_s), label=label, offset_s=float(offset))
            st.text(summary)
            img = out_dir/"analyse_mono.png"
            if img.exists(): st.image(str(img), use_column_width=True)
            st.download_button("Telecharger le resume", summary, file_name="resume_mono.txt")
        except Exception as e:
            st.error(str(e))
        finally:
            if p and os.path.exists(p): os.remove(p)

st.divider()
st.markdown("**CLI:** `python Projet/src/analyze_call.py ...` | `python Projet/src/analyze_mono.py ...`")
