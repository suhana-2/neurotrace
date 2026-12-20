import json, os, tempfile, datetime as dt
import numpy as np, pandas as pd, joblib, shap, streamlit as st
import plotly.graph_objects as go, matplotlib.pyplot as plt
from PIL import Image, ImageOps
from features import extract, FEATURES

st.set_page_config(page_title="NeuroTrace", page_icon="🧠", layout="wide")
HIST, W_VOICE, W_SPIRAL = "history.json", 0.6, 0.4
TEAL, AMBER = "#3fd0c0", "#f2a93b"

st.markdown("""
<style>
@import url('https://fonts.googleapis.com/css2?family=Bricolage+Grotesque:wght@600;700&display=swap');
h1,h2,h3{font-family:'Bricolage Grotesque',sans-serif!important;letter-spacing:-.02em}
.block-container{max-width:1100px;padding-top:2rem}
.hero{padding:34px 0 10px}
.hero h1{font-size:3.4rem;line-height:1.05;margin:0}
.hero p{color:#93a0b3;font-size:1.1rem;max-width:620px;margin-top:10px}
.verdict{border-radius:8px;padding:18px 22px;margin:6px 0 18px;border-left:6px solid var(--c);background:#141d2c}
.verdict b{font-size:1.5rem;font-family:'Bricolage Grotesque',sans-serif}
.verdict span{color:#93a0b3;display:block;margin-top:4px}
.stButton>button{border-radius:6px;font-weight:600;padding:.6rem 1.6rem}
div[data-testid="stVerticalBlockBorderWrapper"]{border-radius:8px}
</style>
<div class="hero"><h1>Two signals.<br>One tremor score.</h1>
<p>Record your voice and upload a spiral drawing. NeuroTrace combines both and shows what drove the result.</p></div>
""", unsafe_allow_html=True)

@st.cache_resource
def load_models():
    voice = joblib.load("models/voice_rf.joblib")
    spiral = None
    if os.path.exists("models/spiral_mobilenetv2.keras"):
        import tensorflow as tf
        spiral = tf.keras.models.load_model("models/spiral_mobilenetv2.keras")
    return voice, spiral, shap.TreeExplainer(voice)
voice_model, spiral_model, explainer = load_models()

NICE = {'MDVP:Fo(Hz)':'Avg pitch','MDVP:Fhi(Hz)':'Max pitch','MDVP:Flo(Hz)':'Min pitch','MDVP:Jitter(%)':'Jitter',
 'MDVP:Jitter(Abs)':'Jitter (abs)','MDVP:RAP':'Jitter RAP','MDVP:PPQ':'Jitter PPQ','Jitter:DDP':'Jitter DDP',
 'MDVP:Shimmer':'Shimmer','MDVP:Shimmer(dB)':'Shimmer (dB)','Shimmer:APQ3':'Shimmer APQ3','Shimmer:APQ5':'Shimmer APQ5',
 'MDVP:APQ':'Shimmer APQ','Shimmer:DDA':'Shimmer DDA','NHR':'Noise ratio','HNR':'Harmonics-to-noise'}

def prep_spiral(im):
    """Crop to the drawing, make it dark line on white, pad to square, resize."""
    g = ImageOps.autocontrast(ImageOps.grayscale(im)); a = np.array(g)
    mask = a < a.mean() - a.std()
    if mask.sum() > 50:
        ys, xs = np.where(mask); p = 12
        g = g.crop((max(xs.min()-p,0), max(ys.min()-p,0), min(xs.max()+p,a.shape[1]), min(ys.max()+p,a.shape[0])))
    b = np.array(g); b = np.where(b < b.mean() - b.std(), 0, 255).astype("uint8")
    side = max(b.shape); c = np.full((side, side), 255, "uint8")
    y0, x0 = (side-b.shape[0])//2, (side-b.shape[1])//2
    c[y0:y0+b.shape[0], x0:x0+b.shape[1]] = b
    return Image.fromarray(c).resize((224, 224)).convert("RGB")

def gauge(title, value, color):
    f = go.Figure(go.Indicator(mode="gauge+number", value=value*100, title={"text": title},
        number={"suffix": "%"}, gauge={"axis": {"range": [0,100]}, "bar": {"color": color}, "bgcolor": "#263349"}))
    f.update_layout(height=250, margin=dict(t=60,b=10,l=25,r=25), paper_bgcolor="rgba(0,0,0,0)", font={"color": "#e8edf3"})
    return f

def verdict(score):
    if score < 0.35: return "Low", "#3fd0c0", "No strong tremor signal in this session."
    if score < 0.65: return "Inconclusive", "#f2a93b", "The signals are mixed. Repeat with a clearer recording or drawing."
    return "Elevated", "#e0605a", "Tremor-like patterns detected. This is not a diagnosis. Consider speaking with a doctor."

def load_hist(): return json.load(open(HIST)) if os.path.exists(HIST) else []

tab1, tab2, tab3 = st.tabs(["Screening", "Progress", "About"])

with tab1:
    c1, c2 = st.columns(2, gap="large")
    with c1:
        with st.container(border=True):
            st.subheader("Voice")
            st.caption("Say a steady “aaah” for 4–6 seconds, close to the microphone, in a quiet room.")
            audio = st.audio_input("Record voice")
    with c2:
        with st.container(border=True):
            st.subheader("Spiral")
            st.caption("Draw a spiral on plain paper with a dark pen, then upload a straight, well-lit photo or scan. Mouse-drawn spirals lower accuracy.")
            img = st.file_uploader("Upload spiral image", type=["png","jpg","jpeg"])
            if img: st.image(Image.open(img), width=160, caption="Uploaded")

    if st.button("Run screening", type="primary"):
        v = s = sv = None
        with st.spinner("Analysing..."):
            if audio:
                with tempfile.NamedTemporaryFile(suffix=".wav", delete=False) as f:
                    f.write(audio.getvalue()); path = f.name
                try:
                    X = pd.DataFrame([extract(path)])[FEATURES]
                    v = float(voice_model.predict_proba(X)[0, 1])
                    sv = explainer.shap_values(X)
                    sv = sv[1][0] if isinstance(sv, list) else (sv[0,:,1] if sv.ndim == 3 else sv[0])
                except Exception as e:
                    st.error(f"Voice analysis failed: {e}")
            if img and spiral_model is not None:
                clean = prep_spiral(Image.open(img).convert("RGB"))
                s = float(spiral_model.predict(np.array(clean)[None].astype("float32"), verbose=0)[0, 0])
        parts = [(w, p) for w, p in [(W_VOICE, v), (W_SPIRAL, s)] if p is not None]
        if not parts:
            st.info("Add a voice recording, a spiral image, or both, then run again.")
        else:
            combined = sum(w*p for w, p in parts) / sum(w for w, _ in parts)
            label, color, msg = verdict(combined)
            st.markdown(f'<div class="verdict" style="--c:{color}"><b style="color:{color}">{label}</b><span>{msg}</span></div>', unsafe_allow_html=True)
            g = st.columns(3)
            if v is not None: g[0].plotly_chart(gauge("Voice", v, TEAL), use_container_width=True)
            if s is not None: g[1].plotly_chart(gauge("Spiral", s, AMBER), use_container_width=True)
            g[2].plotly_chart(gauge("Combined", combined, color), use_container_width=True)
            e1, e2 = st.columns(2, gap="large")
            if sv is not None:
                with e1:
                    st.subheader("What drove the voice score")
                    order = np.argsort(np.abs(sv))[-7:]
                    fig, ax = plt.subplots(figsize=(6, 3.4)); fig.patch.set_alpha(0)
                    ax.set_facecolor("none")
                    ax.barh([NICE[FEATURES[i]] for i in order], sv[order], color=["#e0605a" if sv[i] > 0 else TEAL for i in order])
                    ax.axvline(0, color="#93a0b3", lw=.8); ax.tick_params(colors="#e8edf3")
                    ax.set_xlabel("Pushes risk down  ←   →  pushes risk up", color="#93a0b3")
                    for sp in ax.spines.values(): sp.set_visible(False)
                    st.pyplot(fig, transparent=True)
            if s is not None:
                with e2:
                    st.subheader("What the spiral model saw")
                    st.image(clean, width=224, caption="Cleaned image sent to the model. If this looks wrong, retake the photo.")
            h = load_hist()
            h.append({"timestamp": dt.datetime.now().isoformat(timespec="seconds"), "voice": v, "spiral": s, "combined": combined})
            json.dump(h, open(HIST, "w"), indent=2)
            st.success("Session saved to Progress.")

with tab2:
    h = load_hist()
    if not h: st.info("No sessions yet. Run a screening to start your trend.")
    else:
        d = pd.DataFrame(h); d["timestamp"] = pd.to_datetime(d["timestamp"])
        st.line_chart(d.set_index("timestamp")[["voice","spiral","combined"]], color=[TEAL, AMBER, "#e8edf3"])
        st.dataframe(d, use_container_width=True)

with tab3:
    st.subheader("How it works")
    st.write("**Voice:** Praat extracts jitter, shimmer, pitch and harmonics-to-noise ratio; a RandomForest scores them and SHAP explains the score. **Spiral:** a MobileNetV2 network (transfer learning) scores the drawing. The combined score weights voice 60% and spiral 40%.")
    st.subheader("Limitations")
    st.write("Both models were trained on small public datasets (195 voice recordings from 31 people; 72 training spirals). Spiral accuracy was measured on about 30 images and drops on phone photos of paper drawings. Voice accuracy is 72% with subject-wise validation. This is a student screening prototype, not a medical device, and it cannot diagnose Parkinson’s disease.")
