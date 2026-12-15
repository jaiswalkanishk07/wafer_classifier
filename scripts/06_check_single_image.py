import sys
sys.path.append(".")

import os
from PIL import Image
import matplotlib.pyplot as plt
from wafer_utils import image_to_map

os.makedirs("results", exist_ok=True)

# usage: python scripts/06_check_single_image.py test_images/my_picture.png
if len(sys.argv) > 1:
    path = sys.argv[1]
else:
    path = "test_images/single_center.png"

img = Image.open(path)
wafer_map, style, error = image_to_map(img)
print("Colour style:", style, "| colour error:", round(float(error), 1))

if wafer_map is None:
    print("No wafer map found. The colours are not recognised.")
else:
    plt.figure(figsize=(8, 4))
    plt.subplot(1, 2, 1)
    plt.imshow(img)
    plt.title("uploaded picture")
    plt.axis("off")
    plt.subplot(1, 2, 2)
    plt.imshow(wafer_map, vmin=0, vmax=2)
    plt.title("what the model sees")
    plt.axis("off")
    plt.savefig("results/single_image_check.png")
    print("Saved results/single_image_check.png")
