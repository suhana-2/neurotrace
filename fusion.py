"""Confidence-aware fusion: refuses to blend modalities that strongly disagree."""
TEAL, AMBER, RED = "#3fd0c0", "#f2a93b", "#e0605a"
LOW, HIGH, DISAGREE = 0.35, 0.65, 0.40       # heuristic thresholds: validate before any claim

def _band(x):
    return ("Low", TEAL) if x < LOW else (("Elevated", RED) if x >= HIGH else ("Inconclusive", AMBER))

def fuse(v, s):
    pct = lambda x: f"{x*100:.0f}%"
    if v is None and s is None:
        return {"status": "no_input", "label": "", "color": AMBER, "score": None, "range": None, "message": ""}
    if v is None or s is None:
        x, name = (v, "voice") if s is None else (s, "spiral")
        lab, col = _band(x)
        return {"status": "single", "label": lab, "color": col, "score": x, "range": None,
                "message": f"Based on the {name} signal only ({pct(x)}), so confidence is lower. Add the other signal for a fuller picture."}
    gap = abs(v - s)
    if gap >= DISAGREE:
        return {"status": "conflict", "label": "Inconclusive", "color": AMBER, "score": None, "range": (min(v, s), max(v, s)),
                "message": f"Voice ({pct(v)}) and spiral ({pct(s)}) disagree strongly, so no blended score is given. "
                           "Repeat both tests in quiet, even-light conditions. If you have symptoms, consider clinical follow-up."}
    wv = 0.6 * max(abs(v - .5) * 2, .2); ws = 0.4 * max(abs(s - .5) * 2, .2)   # weight by each signal's own certainty
    x = (wv * v + ws * s) / (wv + ws); lab, col = _band(x)
    msg = {"Low": "Both signals agree on a low tremor pattern.", "Elevated": "Both signals agree on a tremor-like pattern. This is not a diagnosis. Consider speaking with a doctor.",
           "Inconclusive": "The signals sit in the middle range. Repeat with a clearer recording or drawing."}[lab]
    return {"status": "fused", "label": lab, "color": col, "score": x, "range": (min(v, s), max(v, s)), "message": msg}
