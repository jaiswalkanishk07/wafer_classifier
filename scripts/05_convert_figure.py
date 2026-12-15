import sys
sys.path.append(".")

import os
import numpy as np
from PIL import Image
from scipy import ndimage
import matplotlib.pyplot as plt
from wafer_utils import resize_map

IMAGE_PATH = "test_images/web_figure.png"
os.makedirs("results", exist_ok=True)

# from the labels printed in the figure, in the order a to h: (rows, columns)
NAMES = ["Edge-Ring", "Center", "Edge-Loc", "Loc", "Random", "Scratch", "Donut", "Near-full"]
GRID_SIZES = [(46, 46), (34, 34), (58, 80), (27, 25), (38, 38), (26, 26), (41, 42), (33, 29)]

# colours used in this figure: no die (white), good die (salmon), failed die (dark red)
PALETTE = np.array([[255, 255, 255], [251, 146, 131], [177, 0, 16]])

image = np.array(Image.open(IMAGE_PATH).convert("RGB")).astype(int)
red = image[:, :, 0]
green = image[:, :, 1]
blue = image[:, :, 2]

# 1. find the coloured wafer areas
mask = (red > 150) & (green < 170) & (blue < 170)
mask = ndimage.binary_closing(mask, iterations=2)
labels, count = ndimage.label(mask)
sizes = ndimage.sum(mask, labels, range(1, count + 1))
biggest = np.argsort(-sizes)[:8] + 1

boxes = []
for number in biggest:
    ys, xs = np.where(labels == number)
    boxes.append((ys.min(), ys.max() + 1, xs.min(), xs.max() + 1))


def reading_order(box):
    # top row first, then left to right
    if box[0] < image.shape[0] / 2:
        row = 0
    else:
        row = 1
    return (row, box[2])


boxes.sort(key=reading_order)


def nearest_colour(pixel):
    distances = ((PALETTE - pixel) ** 2).sum(axis=1)
    return int(distances.argmin())


# 2. read one value per die, using the grid size from the label
plt.figure(figsize=(16, 4))
for k in range(8):
    y0, y1, x0, x1 = boxes[k]
    rows, cols = GRID_SIZES[k]
    grid = np.zeros((rows, cols), dtype=np.uint8)
    for i in range(rows):
        for j in range(cols):
            y = int(y0 + (i + 0.5) * (y1 - y0) / rows)
            x = int(x0 + (j + 0.5) * (x1 - x0) / cols)
            grid[i, j] = nearest_colour(image[y, x])

    small = resize_map(grid)
    np.save("test_images/web_" + NAMES[k] + ".npy", small)
    print(NAMES[k], "grid", grid.shape, "none/good/failed:",
          (grid == 0).sum(), (grid == 1).sum(), (grid == 2).sum())

    plt.subplot(1, 8, k + 1)
    plt.imshow(small, vmin=0, vmax=2)
    plt.title(NAMES[k])
    plt.axis("off")

plt.savefig("results/web_figure_maps.png")
print("Saved 8 maps in test_images/ and results/web_figure_maps.png")
