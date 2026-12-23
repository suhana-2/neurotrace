import json, os, tempfile, datetime as dt
import numpy as np, pandas as pd, joblib, shap, streamlit as st, parselmouth
import plotly.graph_objects as go, matplotlib.pyplot as plt
from PIL import Image, ImageOps
from features import extract, FEATURES
from preprocessing import preprocess_light
from fusion import fuse
from baseline import drift

st.set_page_config(page_title="NeuroTrace", page_icon="🧠", layout="wide")
HIST, W_VOICE, W_SPIRAL = "history.json", 0.6, 0.4
TEAL, AMBER, RED, MUTE = "#3fd0c0", "#f2a93b", "#e0605a", "#93a0b3"
def _is_dark():
    try: return st.context.theme.type == "dark"
    except Exception: return st.get_option("theme.base") == "dark"
DARK = _is_dark()
TXT, GRID = ("#e8edf3", "#263349") if DARK else ("#1f2733", "#d5dbe5")   # chart text and grid adapt to the page theme
st.sidebar.header("Profile")
profile = st.sidebar.text_input("Profile name", "guest").strip().lower() or "guest"
st.sidebar.caption("Each profile keeps its own session history and personal baseline.")

st.markdown("""
<style>
@import url('https://fonts.googleapis.com/css2?family=Bricolage+Grotesque:wght@600;700&display=swap');
h1,h2,h3{font-family:'Bricolage Grotesque',sans-serif!important;letter-spacing:-.02em}
.block-container{max-width:1120px;padding-top:1.6rem}
.hero h1{font-size:3.6rem;line-height:1.04;margin:0}
.hero p{color:#93a0b3;font-size:1.12rem;max-width:640px;margin:12px 0 4px}
.stat{background:#141d2c;border-radius:8px;padding:18px 20px;border-top:3px solid var(--c)}
.stat b{display:block;font:700 2.2rem/1.1 'Bricolage Grotesque',sans-serif;color:var(--c)}
.stat span{color:#93a0b3;font-size:.92rem}
.verdict{border-radius:8px;padding:18px 22px;margin:6px 0 18px;border-left:6px solid var(--c);background:#141d2c}
.verdict b{font-size:1.6rem;font-family:'Bricolage Grotesque',sans-serif}
.verdict span{color:#93a0b3;display:block;margin-top:4px}
.stButton>button,.stDownloadButton>button{border-radius:6px;font-weight:600;padding:.55rem 1.5rem}
</style>
<div class="hero"><h1>Two signals.<br>One tremor score.</h1>
<p>Record your voice and upload a spiral drawing. NeuroTrace fuses both into one score and shows what drove it.</p></div>
""", unsafe_allow_html=True)

@st.cache_resource
def load_models():
    voice = joblib.load("models/voice_rf.joblib"); spiral = None
    mode = "raw"
    for pth, md in (("models/spiral_light_mobilenetv2.keras", "light"), ("models/spiral_mobilenetv2.keras", "raw")):
        if os.path.exists(pth):
            import tensorflow as tf
            spiral = tf.keras.models.load_model(pth); mode = md; break
    return voice, spiral, shap.TreeExplainer(voice), mode
voice_model, spiral_model, explainer, spiral_mode = load_models()

def prepare_spiral(im):
    """Input pipeline must match the one the loaded spiral model was trained with."""
    if spiral_mode == "light": return preprocess_light(im)
    return im.resize((224, 224)), {"ok": True, "reason": ""}

NICE = {'MDVP:Fo(Hz)':'Avg pitch','MDVP:Fhi(Hz)':'Max pitch','MDVP:Flo(Hz)':'Min pitch','MDVP:Jitter(%)':'Jitter',
 'MDVP:Jitter(Abs)':'Jitter (abs)','MDVP:RAP':'Jitter RAP','MDVP:PPQ':'Jitter PPQ','Jitter:DDP':'Jitter DDP',
 'MDVP:Shimmer':'Shimmer','MDVP:Shimmer(dB)':'Shimmer (dB)','Shimmer:APQ3':'Shimmer APQ3','Shimmer:APQ5':'Shimmer APQ5',
 'MDVP:APQ':'Shimmer APQ','Shimmer:DDA':'Shimmer DDA','NHR':'Noise ratio','HNR':'Harmonics-to-noise'}

def style(f, title, h=240):
    f.update_layout(title=title, height=h, margin=dict(t=50,b=30,l=40,r=20), paper_bgcolor="rgba(0,0,0,0)",
                    plot_bgcolor="rgba(0,0,0,0)", font={"color": TXT}, showlegend=False)
    f.update_xaxes(gridcolor=GRID, tickfont={"color": TXT}); f.update_yaxes(gridcolor=GRID, tickfont={"color": TXT}); return f

def gauge(title, value, color):
    f = go.Figure(go.Indicator(mode="gauge+number", value=value*100, title={"text": title}, number={"suffix": "%"},
        gauge={"axis": {"range": [0,100]}, "bar": {"color": color}, "bgcolor": GRID}))
    f.update_layout(height=240, margin=dict(t=60,b=10,l=25,r=25), paper_bgcolor="rgba(0,0,0,0)", font={"color": TXT})
    return f

def signal_plots(path):
    snd = parselmouth.Sound(path); x, y = snd.xs(), snd.values[0]; k = max(len(x)//4000, 1)
    f1 = style(go.Figure(go.Scatter(x=x[::k], y=y[::k], line=dict(color=TEAL, width=1))), "Waveform")
    p = snd.to_pitch(pitch_floor=75, pitch_ceiling=500); f0 = p.selected_array['frequency'].astype(float); f0[f0 == 0] = np.nan
    f2 = style(go.Figure(go.Scatter(x=p.xs(), y=f0, mode="lines+markers", line=dict(color=AMBER), marker=dict(size=4))), "Pitch contour (Hz)")
    return f1, f2

def verdict(s):
    if s < 0.35: return "Low", TEAL, "No strong tremor signal in this session."
    if s < 0.65: return "Inconclusive", AMBER, "Signals are mixed. Repeat with a clearer recording or drawing."
    return "Elevated", RED, "Tremor-like patterns detected. This is not a diagnosis. Consider speaking with a doctor."

def load_all(): return json.load(open(HIST)) if os.path.exists(HIST) else []
def load_hist(): return [h for h in load_all() if h.get("user", "guest") == profile]

def report(v, s, c, label):
    f = lambda x: "not provided" if x is None else f"{x*100:.0f}%"
    return (f"NeuroTrace session report\n{dt.datetime.now():%d %b %Y, %H:%M}\n\nVoice score: {f(v)}\nSpiral score: {f(s)}\n"
            f"Combined score: {f(c)}  ({label})\n\nThis is a student screening prototype, not a medical device. It cannot diagnose Parkinson's disease.")

def show_drift(hh):
    st.subheader("Change from your own baseline")
    for col, (k, lab) in zip(st.columns(3), [("voice", "Voice"), ("spiral", "Spiral"), ("combined", "Combined")]):
        d = drift(hh, k)
        if d["state"] == "building": col.info(f"**{lab}**: building your baseline ({d['n']}/{d['need']} sessions)")
        elif d["state"] == "rise": col.error(f"**{lab}**: {d['delta']*100:+.0f} pts above your baseline (z = {d['z']:.1f})")
        elif d["state"] == "fall": col.success(f"**{lab}**: {abs(d['delta'])*100:.0f} pts below your baseline")
        else: col.success(f"**{lab}**: stable, within your usual range")
    st.caption("This compares you with yourself, independent of the population bands. Keep recording conditions consistent, because room noise and lighting also move scores. A flag is a prompt to repeat the test, not a diagnosis.")

tabs = st.tabs(["Home", "Screening", "Progress", "Model performance", "About", "Draw spiral"])

with tabs[0]:
    n = len(load_hist()); a, b, c, d = st.columns(4)
    for col, num, lab, clr in [(a, "72%", "Voice accuracy, tested on unseen people", TEAL), (b, "76%", "Spiral accuracy, transfer learning, fixed training", AMBER),
                               (c, "50%", "Spiral from scratch: chance level", MUTE), (d, str(n), "Sessions saved", TXT)]:
        col.markdown(f'<div class="stat" style="--c:{clr}"><b>{num}</b><span>{lab}</span></div>', unsafe_allow_html=True)
    st.write("")
    h1, h2, h3 = st.columns(3, gap="large")
    h1.subheader("1. Record"); h1.write("Say a steady “aaah” for 4–6 seconds. Praat measures jitter, shimmer, pitch and noise.")
    h2.subheader("2. Draw"); h2.write("Upload a photo of a spiral drawn on plain paper. A neural network looks for tremor in the line.")
    h3.subheader("3. Understand"); h3.write("Get one combined score, a plain-language band, and a chart of the features that drove it.")
    st.info("Open the **Screening** tab to start.")

with tabs[1]:
    st.caption(f"Screening as **{profile}**. Use the sidebar profile name so each person gets their own baseline.")
    c1, c2 = st.columns(2, gap="large")
    with c1, st.container(border=True):
        st.subheader("Voice"); st.caption("Quiet room, microphone close, steady “aaah” for 4–6 seconds.")
        audio = st.audio_input("Record voice")
    with c2, st.container(border=True):
        st.subheader("Spiral"); st.caption("Dark pen on plain paper, photographed straight on in even light. Straight-on, even light, dark line.")
        img = st.file_uploader("Upload spiral image", type=["png","jpg","jpeg"])
    if st.button("Run screening", type="primary"):
        v = s = sv = clean = plots = None
        with st.spinner("Analysing..."):
            if audio:
                with tempfile.NamedTemporaryFile(suffix=".wav", delete=False) as f:
                    f.write(audio.getvalue()); path = f.name
                try:
                    X = pd.DataFrame([extract(path)])[FEATURES]
                    v = float(voice_model.predict_proba(X)[0, 1]); sv = explainer.shap_values(X)
                    sv = sv[1][0] if isinstance(sv, list) else (sv[0,:,1] if sv.ndim == 3 else sv[0])
                    plots = signal_plots(path)
                except Exception as e: st.error(f"Voice analysis failed: {e}")
            if img and spiral_model is not None:
                clean, info = prepare_spiral(Image.open(img).convert("RGB"))
                if info["ok"]: s = float(spiral_model.predict(np.array(clean)[None].astype("float32"), verbose=0)[0, 0])
                else: st.warning("Spiral not scored. " + info["reason"])
        r = fuse(v, s)
        if r["status"] == "no_input": st.info("Add a voice recording, a usable spiral image, or both, then run again.")
        else:
            st.markdown(f'<div class="verdict" style="--c:{r["color"]}"><b style="color:{r["color"]}">{r["label"]}</b><span>{r["message"]}</span></div>', unsafe_allow_html=True)
            g = st.columns(3)
            if v is not None: g[0].plotly_chart(gauge("Voice", v, TEAL), use_container_width=True)
            if s is not None: g[1].plotly_chart(gauge("Spiral", s, AMBER), use_container_width=True)
            if r["score"] is not None: g[2].plotly_chart(gauge("Combined", r["score"], r["color"]), use_container_width=True)
            else: g[2].markdown(f'<div class="stat" style="--c:{AMBER}"><b>Not blended</b><span>Signals range {r["range"][0]*100:.0f}% to {r["range"][1]*100:.0f}%</span></div>', unsafe_allow_html=True)
            e1, e2 = st.columns(2, gap="large")
            if plots:
                with e1: st.plotly_chart(plots[0], use_container_width=True); st.plotly_chart(plots[1], use_container_width=True)
            with e2:
                if sv is not None:
                    st.subheader("What drove the voice score")
                    o = np.argsort(np.abs(sv))[-7:]; fig, ax = plt.subplots(figsize=(6, 3.2)); fig.patch.set_alpha(0); ax.set_facecolor("none")
                    ax.barh([NICE[FEATURES[i]] for i in o], sv[o], color=[RED if sv[i] > 0 else TEAL for i in o])
                    ax.axvline(0, color=MUTE, lw=.8); ax.tick_params(colors=TXT)
                    ax.set_xlabel("Lowers risk  ←   →  raises risk", color=MUTE)
                    for sp in ax.spines.values(): sp.set_visible(False)
                    st.pyplot(fig, transparent=True)
                if clean is not None:
                    st.subheader("What the spiral model saw"); st.image(clean, width=200, caption="Image sent to the model.")
            st.download_button("Download session report", report(v, s, r["score"], r["label"]) + "\n\n" + r["message"], file_name="neurotrace_report.txt")
            allh = load_all(); allh.append({"user": profile, "timestamp": dt.datetime.now().isoformat(timespec="seconds"), "voice": v, "spiral": s, "combined": r["score"], "status": r["status"]})
            json.dump(allh, open(HIST, "w"), indent=2); st.success("Session saved to Progress.")
            show_drift([h for h in allh if h.get("user", "guest") == profile])

with tabs[2]:
    hh = load_hist()
    if not hh: st.info(f"No sessions yet for “{profile}”. Run a screening to start your baseline.")
    else:
        d = pd.DataFrame(hh); d["timestamp"] = pd.to_datetime(d["timestamp"])
        show_drift(hh)
        f = go.Figure()
        for k, col, name in [("voice", TEAL, "Voice"), ("spiral", AMBER, "Spiral"), ("combined", TXT, "Combined")]:
            dk = d.dropna(subset=[k])
            if dk.empty: continue
            f.add_trace(go.Scatter(x=dk["timestamp"], y=dk[k]*100, name=name, mode="lines+markers", line=dict(color=col)))
            prior = dk[k].iloc[:-1].tail(10)
            if len(prior) >= 3: f.add_hline(y=prior.median()*100, line_dash="dot", line_color=col, opacity=.5)
        st.plotly_chart(style(f, "Your sessions (%) with personal baseline (dotted)", 360).update_layout(showlegend=True), use_container_width=True)
        st.dataframe(d.drop(columns=["user"], errors="ignore"), use_container_width=True)
        x1, x2 = st.columns(2)
        x1.download_button("Download history (CSV)", d.to_csv(index=False), file_name="neurotrace_history.csv")
        if x2.button("Clear my history"):
            json.dump([h for h in load_all() if h.get("user", "guest") != profile], open(HIST, "w")); st.rerun()

with tabs[3]:
    st.subheader("Model results")
    r1, r2 = st.columns(2, gap="large")
    with r1:
        f = go.Figure(go.Bar(x=["CNN from scratch", "MobileNetV2 transfer"], y=[50, 75.6], marker_color=[MUTE, AMBER], text=["50%", "75.6%"], textposition="outside"))
        st.plotly_chart(style(f, "Spiral model: held-out accuracy (%)", 320).update_yaxes(range=[0, 100]), use_container_width=True)
    with r2:
        f = go.Figure(go.Bar(x=["SVM", "RandomForest"], y=[57.5, 71.9], marker_color=[MUTE, TEAL], text=["57.5%", "71.9%"], textposition="outside"))
        st.plotly_chart(style(f, "Voice model: subject-wise cross-validation (%)", 320).update_yaxes(range=[0, 100]), use_container_width=True)
    st.write("Voice test split: accuracy 72.1%, F1 0.838. Voice results use subject-wise validation, so no person appears in both training and test data. A random split on this dataset gives about 92%, because recordings from the same person leak across the split.")
    st.caption("The spiral test set has about 45 images, so one image changes accuracy by about 2 points and differences of a few points are within noise.")
    st.subheader("Input-device preprocessing: with vs without")
    if os.path.exists("results_domain_gap.json"): st.dataframe(pd.DataFrame(json.load(open("results_domain_gap.json"))), use_container_width=True, hide_index=True)
    else: st.info("Run domain_gap_experiment.py and add results_domain_gap.json to show this table.")
    st.write("Three input pipelines were compared with fixed training and no test-set peeking: raw resize, a light pipeline (even lighting, crop, centre) and a full skeleton pipeline. The app uses the pipeline that matches the loaded model. Scores are only produced when a usable drawing is found. Fusion refuses to blend voice and spiral scores that differ by 40 points or more.")

with tabs[4]:
    st.subheader("How it works")
    st.write("**Voice:** Praat extracts 16 acoustic features; a RandomForest scores them and SHAP explains each prediction. **Spiral:** a MobileNetV2 network pretrained on ImageNet, with a trained classifier head. **Fusion:** combined score = 60% voice + 40% spiral, using whichever inputs you provide.")
    st.subheader("Datasets")
    st.write("Voice: UCI Parkinson’s dataset (Little et al., 2007), 195 recordings from 31 people. Spirals: Kaggle “Parkinson’s Drawings”, tablet-digitized spirals.")
    st.subheader("Limitations")
    st.write("Small public datasets. Spiral accuracy drops on phone photos of paper drawings because of the device domain gap. Session history is stored in a local file and resets when the hosted app restarts. This is a student screening prototype, not a medical device, and it cannot diagnose Parkinson’s disease.")

with tabs[5]:   # self-contained: if anything fails here, the rest of the app is unaffected
    try:
        import canvas_tab; canvas_tab.render(profile)
    except Exception as e:
        st.warning(f"The drawing canvas is unavailable: {e}")
