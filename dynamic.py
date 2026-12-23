"""Kinematic analysis of a drawn spiral from (x, y, time) samples. Interpretable metrics only: no disease classifier."""
import numpy as np
from scipy.signal import welch, savgol_filter
FS = 100.0

def _resample(pts):
    a = np.array([[p["t"], p["x"], p["y"]] for p in pts], float)
    a = a[np.argsort(a[:, 0])]; _, i = np.unique(a[:, 0], return_index=True); a = a[i]
    t = (a[:, 0] - a[0, 0]) / 1000.0; tt = np.arange(0, t[-1], 1 / FS)
    return tt, np.interp(tt, t, a[:, 1]), np.interp(tt, t, a[:, 2])

def _spiral_dev(x, y):
    """RMS deviation from a best-fit Archimedean spiral r = a + b*theta (centre searched on a small grid), relative to mean radius."""
    s = max(np.ptp(x), np.ptp(y)); best = None
    for dx in np.linspace(-.1, .1, 9) * s:
        for dy in np.linspace(-.1, .1, 9) * s:
            cx, cy = x.mean() + dx, y.mean() + dy
            th = np.unwrap(np.arctan2(y - cy, x - cx)); r = np.hypot(x - cx, y - cy)
            A = np.c_[np.ones_like(th), th]; c = np.linalg.lstsq(A, r, rcond=None)[0]
            rms = np.sqrt(np.mean((r - A @ c) ** 2))
            if best is None or rms < best[0]: best = (rms, th, r)
    rms, th, r = best
    return rms / (r.mean() + 1e-9), abs(th[-1] - th[0]) / (2 * np.pi)

def analyse(points, w, h):
    if len(points) < 100: return {"ok": False, "reason": "Too few points. Draw a larger, slower spiral."}
    t, x, y = _resample(points)
    if len(t) < 300: return {"ok": False, "reason": "Drawing was too short. Take at least 4 seconds."}
    sc = max(w, h); x, y = x / sc, y / sc
    xs, ys = savgol_filter(x, 11, 3), savgol_filter(y, 11, 3)
    vx, vy = np.gradient(xs, 1 / FS), np.gradient(ys, 1 / FS); sp = np.hypot(vx, vy)
    jx, jy = np.gradient(np.gradient(vx, 1 / FS), 1 / FS), np.gradient(np.gradient(vy, 1 / FS), 1 / FS)
    jerk = np.hypot(jx, jy); T = t[-1]; L = np.sum(sp) / FS
    dj = np.log10(np.sum(jerk ** 2) / FS * T ** 5 / (L ** 2 + 1e-12) + 1e-12)       # log dimensionless jerk: higher = less smooth
    f, Pxx = welch(vx - vx.mean(), fs=FS, nperseg=min(256, len(vx))); _, Pyy = welch(vy - vy.mean(), fs=FS, nperseg=min(256, len(vy)))
    P = Pxx + Pyy; band = (f >= 4) & (f <= 8); tot = (f >= .5) & (f <= 15)
    dev, turns = _spiral_dev(xs, ys)
    if turns < 1.5: return {"ok": False, "reason": f"Only {turns:.1f} turns. Draw at least 2 full turns."}
    return {"ok": True, "duration_s": T, "turns": turns, "mean_speed": float(sp.mean()), "speed_cv": float(sp.std() / sp.mean()),
            "log_jerk": float(dj), "tremor_ratio": float(P[band].sum() / P[tot].sum()), "tremor_peak_hz": float(f[band][np.argmax(P[band])]),
            "spiral_dev": float(dev), "pause_frac": float(np.mean(sp < 0.1 * np.median(sp))),
            "_t": t, "_speed": sp, "_x": xs, "_y": ys, "_f": f, "_P": P}
