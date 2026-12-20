"""Personal-baseline drift: compare the latest session with the person's own earlier sessions (robust z-score)."""
import numpy as np

def drift(hist, key, min_prior=3, window=10, z_thr=2.0, min_delta=0.10):
    vals = [h[key] for h in hist if h.get(key) is not None]
    if len(vals) < min_prior + 1:
        return {"state": "building", "n": len(vals), "need": min_prior + 1}
    *prior, latest = vals; prior = np.array(prior[-window:])
    med = float(np.median(prior)); scale = max(float(np.median(np.abs(prior - med))) * 1.4826, 0.05)   # floor stops tiny spreads exploding z
    z, delta = (latest - med) / scale, latest - med
    state = "rise" if (z >= z_thr and delta >= min_delta) else ("fall" if (z <= -z_thr and delta <= -min_delta) else "stable")
    return {"state": state, "z": float(z), "delta": float(delta), "baseline": med}
