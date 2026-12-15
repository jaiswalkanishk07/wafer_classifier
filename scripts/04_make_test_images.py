import sys
sys.path.append(".")

import os
import numpy as np
import matplotlib.pyplot as plt
from PIL import Image
from wafer_utils import CLASS_NAMES, image_to_map

data = np.load("data/processed/wafer_data.npz")
x_test = data["x_test"]
y_test = data["y_test"]

os.makedirs("test_images", exist_ok=True)
np.random.seed(1)

same = 0
total = 0
for c in range(len(CLASS_NAMES)):
    ids = np.where(y_test == c)[0]
    picked = np.random.choice(ids, 3, replace=False)
    for k in range(3):
        grid = x_test[picked[k]]
        name = "test_images/" + CLASS_NAMES[c] + "_" + str(k + 1)
        np.save(name + ".npy", grid)
        big = grid.repeat(4, axis=0).repeat(4, axis=1)
        plt.imsave(name + ".png", big, vmin=0, vmax=2, cmap="viridis")

        # check: picture -> map gives back the same map?
        back, style, error = image_to_map(Image.open(name + ".png"))
        total = total + 1
        if back is not None and (back == grid).all():
            same = same + 1
        else:
            print("Picture changed after conversion:", name)

print("Saved 3 maps per class in test_images/ (.npy and .png)")
print("Maps identical after picture -> map conversion:", same, "of", total)
print("(a few can differ when a map has empty margins that the converter trims)")
