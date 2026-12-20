"""Spiral preprocessing pipelines (light and full) plus a simulated acquisition shift."""
import io, numpy as np
from PIL import Image, ImageOps, ImageFilter
from skimage.filters import threshold_otsu, apply_hysteresis_threshold
from skimage.morphology import skeletonize, remove_small_objects, dilation, disk
from skimage.measure import label

SIZE = 224
FAIL = {"ok": False, "reason": "No clear line found. Use a dark pen on plain paper in even light."}

def _prep(im):
    """Flatten illumination; find ink with an adaptive (Otsu) threshold + hysteresis so faint pencil survives."""
    g = ImageOps.grayscale(im)
    if max(g.size) > 900: g.thumbnail((900, 900))
    a = np.array(g).astype("float32")
    if a.mean() < 110: a = 255 - a
    bg = np.array(Image.fromarray(a.astype("uint8")).filter(ImageFilter.GaussianBlur(max(g.size)//20))).astype("float32") + 1
    r = np.clip(a / bg, 0, 1.2)
    t = min(threshold_otsu(r), 0.95)
    ink = remove_small_objects(apply_hysteresis_threshold(1 - r, 1 - t, 1 - t + 0.06), 40)
    return r, ink

def _square(arr, ink, fill, size, pad=10):
    ys, xs = np.where(ink)
    crop = arr[max(ys.min()-pad,0):ys.max()+pad, max(xs.min()-pad,0):xs.max()+pad]
    s = max(crop.shape); sq = np.full((s, s), fill, arr.dtype)
    y0, x0 = (s-crop.shape[0])//2, (s-crop.shape[1])//2; sq[y0:y0+crop.shape[0], x0:x0+crop.shape[1]] = crop
    return sq

def preprocess_light(im, size=SIZE):
    """Even lighting, contrast stretch, crop, centre. Keeps grey levels and line thickness."""
    r, ink = _prep(im)
    if ink.sum() < 150: return Image.new("RGB", (size, size), "white"), dict(FAIL)
    flat = np.clip(r * 255, 0, 255); lo = np.percentile(flat[ink], 20)
    flat = np.clip((flat - lo) / (255 - lo) * 255, 0, 255) if lo < 200 else flat
    sq = _square(flat.astype("float32"), ink, 255, size)
    return Image.fromarray(sq.astype("uint8")).resize((size, size), Image.LANCZOS).convert("RGB"), {"ok": True, "reason": ""}

def preprocess_spiral(im, size=SIZE):
    """Full pipeline: skeletonize the stroke and redraw it at one fixed width on a square grid."""
    r, ink = _prep(im)
    if ink.sum() < 150: return Image.new("RGB", (size, size), "white"), dict(FAIL)
    sq = _square(ink.astype("uint8") * 255, ink, 0, size)
    sm = np.array(Image.fromarray(sq).resize((size, size), Image.BILINEAR)) > 90
    skel = skeletonize(sm); n = int(skel.sum())
    out = dilation(skel, disk(2))
    img = Image.fromarray(np.where(out, 0, 255).astype("uint8")).convert("RGB")
    return img, {"ok": n >= 150, "skeleton_px": n, "components": int(label(skel).max()),
                 "reason": "" if n >= 150 else "The drawing is too small or faint. Draw a larger spiral."}

def simulate_shift(im, rng):
    """Simulated acquisition shift: stroke width, blur, uneven light, sensor noise, JPEG, rotation. Adds no tremor."""
    g = ImageOps.grayscale(im).resize((300, 300)).rotate(rng.uniform(-10, 10), fillcolor=255)
    q = rng.random()
    if q < .4: g = g.filter(ImageFilter.MinFilter(3))
    elif q < .6: g = g.filter(ImageFilter.MaxFilter(3))
    g = g.filter(ImageFilter.GaussianBlur(rng.uniform(.4, 1.6)))
    a = np.array(g).astype("float32")
    ramp = np.linspace(rng.uniform(.6, 1), 1, 300)[None, :] if rng.random() < .5 else np.linspace(1, rng.uniform(.6, 1), 300)[:, None]
    g = Image.fromarray(np.clip(a * ramp + rng.normal(0, 9, a.shape), 0, 255).astype("uint8"))
    buf = io.BytesIO(); g.save(buf, "JPEG", quality=int(rng.integers(25, 60))); buf.seek(0)
    return Image.open(buf).convert("RGB")
