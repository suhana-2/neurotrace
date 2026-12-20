"""Run on Colab:  !python domain_gap_experiment.py
Compares three input pipelines (raw / light / skeleton) on: original test set, simulated device shift, and optional
real mouse-drawn healthy spirals in data/mouse_spirals/. Fixed epochs, no test-set peeking.
Writes results_domain_gap.json and pipeline_examples.png (look at it!)."""
import glob, json, os, numpy as np, tensorflow as tf
from PIL import Image
from tensorflow.keras import layers, models
from sklearn.utils.class_weight import compute_class_weight
from preprocessing import preprocess_spiral, preprocess_light, simulate_shift

CLS, SEEDS = {"healthy": 0, "parkinson": 1}, [0, 1, 2]
def load(split):
    X, y = [], []
    for c, l in CLS.items():
        for p in sorted(glob.glob(f"data/spiral/{split}/{c}/*")): X.append(Image.open(p).convert("RGB")); y.append(l)
    return X, np.array(y, "float32")
PIPES = {"raw": (lambda im: (im.convert("RGB").resize((224, 224)), {"ok": True}), "Raw image (resize only)"),
         "light": (preprocess_light, "Light: even light + crop + centre"),
         "skeleton": (preprocess_spiral, "Full: skeleton + fixed stroke width")}
arr = lambda ims, f: np.stack([np.array(f(i)[0]) for i in ims]).astype("float32")
def shifted(ims): rng = np.random.default_rng(123); return [simulate_shift(i, rng) for i in ims]

def train(X, y, seed):
    tf.keras.utils.set_random_seed(seed)
    base = tf.keras.applications.MobileNetV2(include_top=False, weights="imagenet", input_shape=(224, 224, 3)); base.trainable = False
    aug = models.Sequential([layers.RandomFlip("horizontal_and_vertical"), layers.RandomRotation(.15), layers.RandomZoom(.1), layers.RandomContrast(.2)])
    i = layers.Input((224, 224, 3)); x = base(tf.keras.applications.mobilenet_v2.preprocess_input(aug(i)), training=False)
    x = layers.Dropout(.4)(layers.Dense(64, activation="relu")(layers.GlobalAveragePooling2D()(x)))
    m = models.Model(i, layers.Dense(1, activation="sigmoid")(x)); m.compile("adam", "binary_crossentropy")
    cw = dict(enumerate(compute_class_weight("balanced", classes=np.array([0., 1.]), y=y)))
    m.fit(X, y, epochs=20, batch_size=16, class_weight=cw, verbose=0); return m
acc = lambda m, X, y: float(((m.predict(X, verbose=0).ravel() > .5) == y).mean())

tr, ytr = load("training"); te, yte = load("testing"); te_s = shifted(te)
mouse = [Image.open(p).convert("RGB") for p in glob.glob("data/mouse_spirals/*.*")]
print("train images:", len(tr), "test images:", len(te), "mouse images:", len(mouse))

# visual check: row per pipeline, 4 healthy + 4 parkinson test images
pick = [i for i in range(len(te)) if yte[i] == 0][:4] + [i for i in range(len(te)) if yte[i] == 1][:4]
sheet = Image.new("RGB", (8*224, 3*224), "white")
for r, k in enumerate(PIPES):
    for c, i in enumerate(pick): sheet.paste(PIPES[k][0](te[i])[0], (c*224, r*224))
sheet.save("pipeline_examples.png")

R = {k: {"in": [], "shift": [], "mouse": []} for k in PIPES}
Xtr = {k: arr(tr, f) for k, (f, _) in PIPES.items()}
for seed in SEEDS:
    for k, (f, _) in PIPES.items():
        m = train(Xtr[k], ytr, seed)
        R[k]["in"].append(acc(m, arr(te, f), yte)); R[k]["shift"].append(acc(m, arr(te_s, f), yte))
        if mouse: R[k]["mouse"].append(acc(m, arr(mouse, f), np.zeros(len(mouse), "float32")))
        if seed == 0 and k != "raw": os.makedirs("models", exist_ok=True); m.save(f"models/spiral_{k}_mobilenetv2.keras")
fmt = lambda v: "n/a" if not v else f"{np.mean(v)*100:.1f} ± {np.std(v)*100:.1f}%"
rej = lambda f: f"{np.mean([not f(i)[1]['ok'] for i in te])*100:.0f}%"
rows = [{"Pipeline": n, "Accuracy: original test set": fmt(R[k]["in"]), "Accuracy: simulated device shift": fmt(R[k]["shift"]),
         "Real mouse-drawn healthy spirals correct": fmt(R[k]["mouse"]), "Test images rejected": rej(PIPES[k][0])} for k, (_, n) in PIPES.items()]
json.dump(rows, open("results_domain_gap.json", "w"), indent=2); print(json.dumps(rows, indent=2))
