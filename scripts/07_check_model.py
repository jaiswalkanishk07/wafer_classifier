import sys
sys.path.append(".")

import os
import json
import numpy as np
from PIL import Image
from sklearn.metrics import f1_score
from tensorflow import keras
from wafer_utils import CLASS_NAMES, to_model_input, image_to_map

NONE_ID = CLASS_NAMES.index("none")
DEFECT_IDS = [0, 1, 2, 3, 4, 5, 6, 7]

# 1. load the trained model and the none shift chosen during training
with open("results/metrics.json") as f:
    metrics = json.load(f)
shift = metrics["none_shift"]
print("none shift from training:", shift)

with open("data/processed/class_names.json") as f:
    print("Class names match:", json.load(f) == CLASS_NAMES)

model = keras.models.load_model("models/wafer_cnn.keras")
print("Model loaded. Input shape:", model.input_shape, "Output shape:", model.output_shape)


def predict_maps(maps):
    # maps has shape (n, 64, 64) with values 0, 1, 2
    probs = model.predict(to_model_input(maps), batch_size=256, verbose=0)
    logp = np.log(probs + 0.000000001)
    logp[:, NONE_ID] = logp[:, NONE_ID] + shift
    return probs, logp.argmax(axis=1)


# 2. does the local model reproduce the Kaggle test score?
data = np.load("data/processed/wafer_data.npz")
x_test = data["x_test"]
y_test = data["y_test"]
pred_all = []
for start in range(0, len(x_test), 2000):
    probs, pred = predict_maps(x_test[start:start + 2000])
    pred_all.append(pred)
pred_all = np.concatenate(pred_all)
local_f1 = f1_score(y_test, pred_all, labels=DEFECT_IDS, average="macro", zero_division=0)
print("Local test macro-F1 (defect classes):", round(local_f1, 4))
print("Kaggle test macro-F1 (with shift):   ", round(metrics["test_f1_defect_with_shift"], 4))
if abs(local_f1 - metrics["test_f1_defect_with_shift"]) < 0.005:
    print("OK: local model matches the Kaggle result")
else:
    print("WARNING: local result differs from Kaggle, check package versions")

# 3. the saved test maps and pictures (true class is the start of the file name)
print("")
print("file".ljust(28), "true".ljust(10), "map".ljust(10), "picture".ljust(10), "confidence")
right_map = 0
right_picture = 0
total = 0
for file_name in sorted(os.listdir("test_images")):
    if not file_name.endswith(".npy"):
        continue
    base = file_name[:-4]
    true_name = base.replace("web_", "")
    if "_" in true_name:
        true_name = true_name.rsplit("_", 1)[0]
    wafer_map = np.load("test_images/" + file_name)
    probs, pred = predict_maps(wafer_map[None, :, :])
    map_name = CLASS_NAMES[pred[0]]

    picture_name = "-"
    png_path = "test_images/" + base + ".png"
    if os.path.exists(png_path):
        converted, style, error = image_to_map(Image.open(png_path))
        if converted is None:
            picture_name = "refused"
        else:
            picture_name = CLASS_NAMES[predict_maps(converted[None, :, :])[1][0]]

    total = total + 1
    if map_name == true_name:
        right_map = right_map + 1
    if picture_name == true_name:
        right_picture = right_picture + 1
    print(base.ljust(28), true_name.ljust(10), map_name.ljust(10), picture_name.ljust(10),
          round(float(probs[0].max()), 2))

print("")
print("Correct from the .npy map:", right_map, "of", total)
print("Correct from the picture:", right_picture, "of", total, "(web maps have no picture file)")
