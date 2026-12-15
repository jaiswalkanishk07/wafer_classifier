import sys
sys.path.append(".")

import os
import json
import numpy as np
import matplotlib.pyplot as plt
from wafer_utils import CLASS_NAMES, to_model_input

os.makedirs("results", exist_ok=True)

data = np.load("data/processed/wafer_data.npz")
x_train = data["x_train"]
y_train = data["y_train"]
x_val = data["x_val"]
y_val = data["y_val"]
x_test = data["x_test"]
y_test = data["y_test"]

print("Shapes:", x_train.shape, x_val.shape, x_test.shape)
print("Pixel values in train (should be 0 1 2):", np.unique(x_train))

with open("data/processed/class_names.json") as f:
    saved_names = json.load(f)
print("Class names match:", saved_names == CLASS_NAMES)

for c in range(len(CLASS_NAMES)):
    print(CLASS_NAMES[c], "train:", (y_train == c).sum(),
          "val:", (y_val == c).sum(), "test:", (y_test == c).sum())

x_in = to_model_input(x_train[:5])
print("Model input shape:", x_in.shape, "dtype:", x_in.dtype)

plt.figure(figsize=(16, 4))
for c in range(len(CLASS_NAMES)):
    i = np.where(y_train == c)[0][0]
    plt.subplot(1, len(CLASS_NAMES), c + 1)
    plt.imshow(x_train[i], vmin=0, vmax=2)
    plt.title(CLASS_NAMES[c])
    plt.axis("off")
plt.savefig("results/samples.png")
print("Saved results/samples.png")
