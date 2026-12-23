import json, os, datetime as dt, numpy as np, pandas as pd, streamlit as st
import streamlit.components.v1 as components, plotly.graph_objects as go
from dynamic import analyse
_comp = components.declare_component("spiral_canvas", path=os.path.join(os.path.dirname(os.path.abspath(__file__)), "spiral_canvas"))
HIST = "dynamic_history.json"
def _load(): return json.load(open(HIST)) if os.path.exists(HIST) else []

def render(profile):
    st.subheader("Draw a spiral")
    st.caption("Draw one continuous spiral, slowly, from the centre outwards, for at least 4 seconds. Tracing the grey guide gives the most comparable results. Works with a mouse, finger or stylus.")
    guide = st.toggle("Show guide spiral", True)
    val = _comp(guide=guide, key="spiral_canvas", default=None)
    if not val: st.info("Draw on the canvas, then press Done."); return
    r = analyse(val["points"], val["w"], val["h"])
    if not r["ok"]: st.warning(r["reason"]); return
    st.caption(f"Input device detected: **{val.get('device') or 'unknown'}**. Results from different devices are not directly comparable.")
    c = st.columns(4)
    c[0].metric("Duration", f"{r['duration_s']:.1f} s"); c[1].metric("Turns", f"{r['turns']:.1f}")
    c[2].metric("Speed variability", f"{r['speed_cv']:.2f}"); c[3].metric("Pauses", f"{r['pause_frac']*100:.0f}% of time")
    c = st.columns(4)
    c[0].metric("Tremor-band power (4–8 Hz)", f"{r['tremor_ratio']*100:.1f}%"); c[1].metric("Dominant tremor freq.", f"{r['tremor_peak_hz']:.1f} Hz")
    c[2].metric("Jerkiness (log)", f"{r['log_jerk']:.1f}"); c[3].metric("Deviation from ideal spiral", f"{r['spiral_dev']*100:.1f}%")
    a, b = st.columns(2)
    sp = go.Figure(go.Scatter(x=r["_t"], y=r["_speed"], mode="lines", line=dict(color="#3fd0c0"))); sp.update_layout(title="Pen speed over time", height=280, xaxis_title="seconds", yaxis_title="speed")
    a.plotly_chart(sp, use_container_width=True)
    ps = go.Figure(go.Scatter(x=r["_f"], y=r["_P"], mode="lines", line=dict(color="#f2a93b"))); ps.add_vrect(x0=4, x1=8, opacity=.15, fillcolor="red")
    ps.update_layout(title="Movement frequency spectrum (red band = typical tremor range)", height=280, xaxis_title="Hz", yaxis_title="power", xaxis_range=[0, 15]); b.plotly_chart(ps, use_container_width=True)
    st.info("These are descriptive measurements of how the spiral was drawn. They are not a diagnosis and are not yet part of the risk score: no classifier has been trained on drawing dynamics. Compare your own sessions over time rather than against a fixed cut-off.")
    if st.session_state.get("_dyn_last") != val["id"]:
        st.session_state["_dyn_last"] = val["id"]; h = _load()
        h.append({"user": profile, "timestamp": dt.datetime.now().isoformat(timespec="seconds"), "device": val.get("device"), **{k: v for k, v in r.items() if not k.startswith("_") and k != "ok"}})
        json.dump(h, open(HIST, "w"), indent=2)
    mine = pd.DataFrame([x for x in _load() if x.get("user") == profile])
    if len(mine) > 1: st.subheader("Your sessions"); st.line_chart(mine.set_index("timestamp")[["tremor_ratio", "spiral_dev", "speed_cv"]])
