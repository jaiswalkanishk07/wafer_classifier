import numpy as np
from PIL import Image
from scipy import ndimage

IMG_SIZE = 64
CLASS_NAMES = ["Center", "Donut", "Edge-Loc", "Edge-Ring", "Loc",
               "Near-full", "Random", "Scratch", "none"]

# colour styles the app understands: [no die, good die, failed die]
PALETTES = [
    ["paper style (white, salmon, dark red)", [[255, 255, 255], [251, 146, 131], [177, 0, 16]]],
    ["paper style grey (white, light grey, dark red)", [[255, 255, 255], [220, 220, 220], [177, 0, 16]]],
    ["project plots (purple, teal, yellow)", [[68, 1, 84], [33, 145, 140], [253, 231, 37]]],
]
MAX_COLOUR_ERROR = 45.0


def resize_map(m, size=IMG_SIZE):
    # nearest-neighbour resize keeps the values 0, 1, 2 unchanged
    img = Image.fromarray(np.array(m).astype(np.uint8))
    img = img.resize((size, size), Image.NEAREST)
    return np.array(img)


def to_model_input(maps):
    # maps has shape (n, 64, 64) with values 0, 1, 2
    # result has shape (n, 64, 64, 3): one channel each for no die, good die, failed die
    return np.eye(3, dtype=np.float32)[maps]


def classify_pixels(rgb, palette):
    # gives every pixel the class of the nearest palette colour
    colours = np.array(palette, dtype=np.float32)
    flat = rgb.reshape(-1, 3)
    distances = np.sqrt(((flat[:, None, :] - colours[None, :, :]) ** 2).sum(axis=2))
    classes = distances.argmin(axis=1).reshape(rgb.shape[0], rgb.shape[1])
    error = distances.min(axis=1).mean()
    return classes, error


def to_white_background(image):
    # transparent pixels would turn black, so paint them white first
    if image.mode in ("RGBA", "LA") or "transparency" in image.info:
        image = image.convert("RGBA")
        background = Image.new("RGBA", image.size, (255, 255, 255, 255))
        image = Image.alpha_composite(background, image)
    return image.convert("RGB")


def image_to_map(image, custom_palette=None, palette_name="custom"):
    # picture of one wafer map -> 64x64 map with values 0, 1, 2
    # returns (map, style name, colour error); map is None if no wafer was found
    image = to_white_background(image)
    image.thumbnail((800, 800))
    rgb = np.array(image).astype(np.float32)

    if custom_palette is not None:
        best_classes, best_error = classify_pixels(rgb, custom_palette)
        best_name = palette_name
    else:
        best_error = 1000000.0
        best_classes = None
        best_name = ""
        for item in PALETTES:
            classes, error = classify_pixels(rgb, item[1])
            if error < best_error:
                best_error = error
                best_classes = classes
                best_name = item[0]

        if best_error > MAX_COLOUR_ERROR:
            return None, best_name, best_error

    # keep the biggest connected wafer area (ignores text and borders)
    wafer = ndimage.binary_closing(best_classes != 0, iterations=1)
    labels, count = ndimage.label(wafer)
    if count == 0:
        return None, best_name, best_error
    sizes = ndimage.sum(wafer, labels, range(1, count + 1))
    biggest = int(np.argmax(sizes)) + 1
    ys, xs = np.where(labels == biggest)
    crop = best_classes[ys.min():ys.max() + 1, xs.min():xs.max() + 1]

    # shrink to 64x64: every output cell takes the most common class in its block
    scores = []
    for c in range(3):
        layer = Image.fromarray(((crop == c) * 255).astype(np.uint8))
        layer = layer.resize((IMG_SIZE, IMG_SIZE), Image.BOX)
        scores.append(np.array(layer))
    result = np.argmax(np.stack(scores, axis=0), axis=0).astype(np.uint8)
    return result, best_name, best_error
