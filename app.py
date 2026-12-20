import json, os, tempfile, datetime as dt
import numpy as np, pandas as pd, joblib, shap, streamlit as st
import plotly.graph_objects as go, matplotlib.pyplot as plt
from PIL import Image
from features import extract, FEATURES

st.set_page_config(page_title="NeuroTrace", page_icon="🧠", layout="wide")
HIST = "history.json"
W_VOICE, W_SPIRAL = 0.6, 0.4          # fusion weights, state these in your report

@st.cache_resource
def load_models():
    voice = joblib.load("models/voice_rf.joblib")
    spiral = None
    if os.path.exists("models/spiral_mobilenetv2.keras"):
        import tensorflow as tf
        spiral = tf.keras.models.load_model("models/spiral_mobilenetv2.keras")
    return voice, spiral, shap.TreeExplainer(voice)
voice_model, spiral_model, explainer = load_models()

def gauge(title, value, color):
    f = go.Figure(go.Indicator(mode="gauge+number", value=value * 100, title={"text": title},
        number={"suffix": "%"}, gauge={"axis": {"range": [0, 100]}, "bar": {"color": color}}))
    f.update_layout(height=260, margin=dict(t=60, b=10, l=20, r=20)); return f

def load_hist():
    return json.load(open(HIST)) if os.path.exists(HIST) else []

st.title("🧠 NeuroTrace")
st.caption("Student screening prototype, not a medical device. It cannot diagnose Parkinson’s disease.")
tab1, tab2 = st.tabs(["Screening", "Progress"])

with tab1:
    c1, c2 = st.columns(2)
    with c1:
        st.subheader("1. Voice")
        st.write("Record a steady “aaah” for 4–6 seconds.")
        audio = st.audio_input("Record voice")
    with c2:
        st.subheader("2. Spiral")
        st.write("Draw an Archimedes spiral on paper or a tablet, then upload a clear photo or scan. Mouse-drawn spirals differ from the training data and lower accuracy.")
        img = st.file_uploader("Upload spiral image", type=["png", "jpg", "jpeg"])

    if st.button("Run screening", type="primary"):
        v = s = None
        if audio:
            with tempfile.NamedTemporaryFile(suffix=".wav", delete=False) as f:
                f.write(audio.getvalue()); path = f.name
            try:
                feats = extract(path)
                X = pd.DataFrame([feats])[FEATURES]
                v = float(voice_model.predict_proba(X)[0, 1])
                sv = explainer.shap_values(X)
                sv = sv[1][0] if isinstance(sv, list) else (sv[0, :, 1] if sv.ndim == 3 else sv[0])
            except Exception as e:
                st.error(f"Voice analysis failed: {e}")
        if img and spiral_model is not None:
            im = Image.open(img).convert("RGB").resize((224, 224))
            s = float(spiral_model.predict(np.array(im)[None].astype("float32"), verbose=0)[0, 0])
        elif img:
            st.warning("Spiral model file not found. Run train_spiral.py first.")

        parts = [(W_VOICE, v), (W_SPIRAL, s)]
        parts = [(w, p) for w, p in parts if p is not None]
        if not parts:
            st.info("Add a voice recording, a spiral image, or both.")
        else:
            combined = sum(w * p for w, p in parts) / sum(w for w, _ in parts)
            g1, g2, g3 = st.columns(3)
            if v is not None: g1.plotly_chart(gauge("Voice", v, "#3fd0c0"), use_container_width=True)
            if s is not None: g2.plotly_chart(gauge("Spiral", s, "#f2a93b"), use_container_width=True)
            g3.plotly_chart(gauge("Combined risk", combined, "#444"), use_container_width=True)
            if v is not None:
                st.subheader("Why the voice score looks like this")
                order = np.argsort(np.abs(sv))[-8:]
                fig, ax = plt.subplots(figsize=(7, 3.5))
                ax.barh([FEATURES[i] for i in order], sv[order],
                        color=["#e0605a" if sv[i] > 0 else "#3fd0c0" for i in order])
                ax.axvline(0, color="k", lw=.8); ax.set_xlabel("Push toward higher risk →")
                st.pyplot(fig)
            h = load_hist()
            h.append({"timestamp": dt.datetime.now().isoformat(timespec="seconds"),
                      "voice": v, "spiral": s, "combined": combined})
            json.dump(h, open(HIST, "w"), indent=2)
            st.success("Session saved to your progress history.")

with tab2:
    h = load_hist()
    if not h:
        st.info("No sessions yet. Run a screening to start your trend.")
    else:
        d = pd.DataFrame(h); d["timestamp"] = pd.to_datetime(d["timestamp"])
        st.line_chart(d.set_index("timestamp")[["voice", "spiral", "combined"]])
        st.dataframe(d, use_container_width=True)
