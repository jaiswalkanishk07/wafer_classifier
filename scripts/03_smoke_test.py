import sys
sys.path.append(".")

import os
import numpy as np
from sklearn.metrics import f1_score
from tensorflow import keras
from wafer_utils import CLASS_NAMES, to_model_input
from wafer_model import build_model, make_class_weights, augment_maps

os.makedirs("models", exist_ok=True)

data = np.load("data/processed/wafer_data.npz")
x_train = data["x_train"]
y_train = data["y_train"]
x_val = data["x_val"]
y_val = data["y_val"]

# tiny subset: 40 maps per class from train, 300 random from val
picked = []
for c in range(len(CLASS_NAMES)):
    picked.append(np.where(y_train == c)[0][:40])
picked = np.concatenate(picked)
x_small = x_train[picked]
y_small = y_train[picked]

np.random.seed(42)
val_picked = np.random.choice(len(x_val), 300, replace=False)
x_val_small = x_val[val_picked]
y_val_small = y_val[val_picked]

print("Train subset:", x_small.shape, "Val subset:", x_val_small.shape)

weights = make_class_weights(y_train)
print("Class weights from full train set:")
for c in range(len(CLASS_NAMES)):
    print(CLASS_NAMES[c], round(weights[c], 2))

x_aug = augment_maps(x_small)
print("Augmentation keeps shape:", x_aug.shape)

model = build_model()
model.summary()

history = model.fit(to_model_input(x_aug), y_small,
                    validation_data=(to_model_input(x_val_small), y_val_small),
                    epochs=2, batch_size=32, class_weight=weights, verbose=2)

probs = model.predict(to_model_input(x_val_small), verbose=0)
pred = probs.argmax(axis=1)
print("Probabilities shape:", probs.shape)
print("Probabilities sum to 1:", np.allclose(probs.sum(axis=1), 1.0, atol=0.001))
print("Macro-F1 on tiny val (meaningless, only checks the code runs):",
      f1_score(y_val_small, pred, average="macro", zero_division=0))

# save, reload, and check predictions are identical (the app will do this)
model.save("models/smoke.keras")
loaded = keras.models.load_model("models/smoke.keras")
probs2 = loaded.predict(to_model_input(x_val_small), verbose=0)
print("Reloaded model gives same predictions:", np.allclose(probs, probs2, atol=0.0001))

# the global-average-pooling variant used in the ablation must run too
gap_model = build_model(use_gap=True)
gap_probs = gap_model.predict(to_model_input(x_val_small[:4]), verbose=0)
print("GAP model output shape:", gap_probs.shape)
