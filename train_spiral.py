"""Kaggle 'Parkinson's Drawings' (kmader/parkinsons-drawings). Put spiral images in:
data/spiral/{training,testing}/{healthy,parkinson}/   then run: python train_spiral.py
Set SCRATCH=1 to train the from-scratch CNN baseline for your before/after comparison."""
import os, numpy as np, tensorflow as tf
from tensorflow.keras import layers, models
from sklearn.utils.class_weight import compute_class_weight

SCRATCH = os.environ.get("SCRATCH") == "1"
load = lambda d, sh: tf.keras.utils.image_dataset_from_directory(
    f"data/spiral/{d}", image_size=(224, 224), batch_size=16, shuffle=sh, label_mode="binary", seed=1)
train, test = load("training", True), load("testing", False)      # classes: healthy=0, parkinson=1
labels = np.concatenate([y.numpy().ravel() for _, y in train])
cw = dict(enumerate(compute_class_weight("balanced", classes=np.array([0., 1.]), y=labels)))

aug = models.Sequential([layers.RandomFlip("horizontal_and_vertical"), layers.RandomRotation(0.15),
                         layers.RandomZoom(0.1), layers.RandomContrast(0.2)])
inp = layers.Input((224, 224, 3)); x = aug(inp)
if SCRATCH:
    x = layers.Rescaling(1/255)(x)
    for f in (32, 64, 128): x = layers.MaxPooling2D()(layers.Conv2D(f, 3, activation="relu")(x))
    x = layers.Flatten()(x)
else:
    base = tf.keras.applications.MobileNetV2(include_top=False, weights="imagenet", input_shape=(224, 224, 3))
    base.trainable = False                                         # frozen base
    x = base(tf.keras.applications.mobilenet_v2.preprocess_input(x), training=False)
    x = layers.GlobalAveragePooling2D()(x)
x = layers.Dropout(0.4)(layers.Dense(64, activation="relu")(x))
model = models.Model(inp, layers.Dense(1, activation="sigmoid")(x))
model.compile("adam", "binary_crossentropy", metrics=["accuracy"])
model.fit(train, epochs=25, class_weight=cw, validation_data=test,
          callbacks=[tf.keras.callbacks.EarlyStopping(patience=5, restore_best_weights=True)])
print("Held-out test:", model.evaluate(test))
if not SCRATCH: model.save("models/spiral_mobilenetv2.keras")
