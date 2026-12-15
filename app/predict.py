import base64
import io
import json
from pathlib import Path

import numpy as np
from PIL import Image
from tensorflow import keras

from wafer_utils import (
    CLASS_NAMES,
    IMG_SIZE,
    MAX_COLOUR_ERROR,
    PALETTES,
    image_to_map,
    resize_map,
    to_model_input,
)

BASE_DIR = Path(__file__).resolve().parent.parent
MODEL_PATH = BASE_DIR / "models" / "wafer_cnn.keras"
CLASS_NAMES_PATH = BASE_DIR / "models" / "class_names.json"
METRICS_PATH = BASE_DIR / "results" / "metrics.json"
DEFAULT_NONE_SHIFT = 4.5

# Viridis-like palette for rendering the 64x64 grid back to a crisp PNG preview:
# 0 = no die (#440154), 1 = good die (#21918c), 2 = failed die (#fde725)
PREVIEW_PALETTE = np.array(
    [
        [68, 1, 84],
        [33, 145, 140],
        [253, 231, 37],
    ],
    dtype=np.uint8,
)


def _rgb_to_hex(rgb: list[int]) -> str:
    return f"#{rgb[0]:02x}{rgb[1]:02x}{rgb[2]:02x}"


def _hex_to_rgb(hex_color: str | None, label: str) -> list[int]:
    if not hex_color:
        raise ValueError(f"Missing {label} colour for custom palette.")
    s = hex_color.strip().lstrip("#")
    if len(s) != 6:
        raise ValueError(f"Invalid hex colour for {label}: {hex_color}")
    try:
        return [int(s[0:2], 16), int(s[2:4], 16), int(s[4:6], 16)]
    except ValueError as exc:
        raise ValueError(f"Invalid hex colour for {label}: {hex_color}") from exc


def get_palettes_info() -> list[dict]:
    return [
        {
            "id": f"preset:{idx}",
            "name": name,
            "colors": [_rgb_to_hex(c) for c in colors],
        }
        for idx, (name, colors) in enumerate(PALETTES)
    ]


def resolve_palette(
    palette_mode: str = "auto",
    no_die_color: str | None = None,
    good_die_color: str | None = None,
    failed_die_color: str | None = None,
) -> tuple[list[list[int]] | None, str]:
    mode = (palette_mode or "auto").strip()
    if mode == "auto":
        return None, "auto"
    if mode.startswith("preset:"):
        try:
            idx = int(mode.split(":", 1)[1])
            name, colors = PALETTES[idx]
        except (ValueError, IndexError) as exc:
            raise ValueError(f"Unknown preset palette: {palette_mode}") from exc
        return colors, name
    if mode == "custom":
        colors = [
            _hex_to_rgb(no_die_color, "no die"),
            _hex_to_rgb(good_die_color, "good die"),
            _hex_to_rgb(failed_die_color, "failed die"),
        ]
        return colors, "custom palette"
    raise ValueError(f"Unsupported palette mode: {palette_mode}")


def _map_to_data_url(wafer_map: np.ndarray) -> str:
    rgb = PREVIEW_PALETTE[wafer_map]
    img = Image.fromarray(rgb, mode="RGB").resize((256, 256), Image.NEAREST)
    buf = io.BytesIO()
    img.save(buf, format="PNG")
    encoded = base64.b64encode(buf.getvalue()).decode("ascii")
    return f"data:image/png;base64,{encoded}"


class WaferClassifier:
    """Loads the trained Keras CNN and runs calibrated wafer-map predictions."""

    def __init__(
        self,
        model_path: Path = MODEL_PATH,
        class_names_path: Path = CLASS_NAMES_PATH,
        metrics_path: Path = METRICS_PATH,
    ) -> None:
        if not model_path.exists():
            raise FileNotFoundError(f"Model file not found: {model_path}")

        self.model = keras.models.load_model(model_path)

        if class_names_path.exists():
            with open(class_names_path, encoding="utf-8") as f:
                self.class_names = json.load(f)
        else:
            self.class_names = list(CLASS_NAMES)

        self.none_id = self.class_names.index("none")

        self.none_shift = DEFAULT_NONE_SHIFT
        if metrics_path.exists():
            with open(metrics_path, encoding="utf-8") as f:
                metrics = json.load(f)
                self.none_shift = float(metrics.get("none_shift", DEFAULT_NONE_SHIFT))

    def predict_map(
        self,
        wafer_map: np.ndarray,
        style: str = "raw grid (.npy)",
        colour_error: float | None = None,
        palette_colors: list[str] | None = None,
    ) -> dict:
        if wafer_map.shape != (IMG_SIZE, IMG_SIZE):
            wafer_map = resize_map(wafer_map, IMG_SIZE)
        wafer_map = wafer_map.astype(np.uint8)

        x_in = to_model_input(wafer_map[None, :, :])
        probs = self.model(x_in, training=False).numpy()[0]

        logp = np.log(probs + 1e-9)
        logp[self.none_id] = logp[self.none_id] + self.none_shift

        pred_idx = int(np.argmax(logp))
        raw_idx = int(np.argmax(probs))

        total_dies = int((wafer_map > 0).sum())
        good_dies = int((wafer_map == 1).sum())
        failed_dies = int((wafer_map == 2).sum())
        fail_rate = round(failed_dies / total_dies, 4) if total_dies > 0 else 0.0

        ranked_probs = sorted(
            [
                {
                    "class_name": self.class_names[i],
                    "probability": round(float(probs[i]), 4),
                }
                for i in range(len(self.class_names))
            ],
            key=lambda item: item["probability"],
            reverse=True,
        )

        return {
            "predicted_class": self.class_names[pred_idx],
            "raw_predicted_class": self.class_names[raw_idx],
            "shift_applied": pred_idx != raw_idx,
            "none_shift": self.none_shift,
            "confidence": round(float(probs[pred_idx]), 4),
            "raw_confidence": round(float(probs[raw_idx]), 4),
            "probabilities": ranked_probs,
            "die_stats": {
                "total_dies": total_dies,
                "good_dies": good_dies,
                "failed_dies": failed_dies,
                "fail_rate": fail_rate,
            },
            "source": {
                "style": style,
                "colour_error": round(float(colour_error), 2)
                if colour_error is not None
                else None,
                "colors": palette_colors,
            },
            "preview_image": _map_to_data_url(wafer_map),
        }

    def predict_bytes(
        self,
        filename: str,
        content: bytes,
        custom_palette: list[list[int]] | None = None,
        palette_name: str = "custom",
    ) -> dict:
        if filename.lower().endswith(".npy"):
            try:
                arr = np.load(io.BytesIO(content), allow_pickle=False)
            except Exception as exc:
                raise ValueError(f"Could not read .npy file: {exc}") from exc

            if arr.ndim != 2:
                raise ValueError(f"Expected a 2D wafer map array, got shape {arr.shape}.")
            unique_vals = set(np.unique(arr).tolist())
            if not unique_vals.issubset({0, 1, 2}):
                raise ValueError(
                    f"Wafer grid values must be in {{0, 1, 2}}, found {sorted(unique_vals)}."
                )
            return self.predict_map(arr.astype(np.uint8))

        try:
            image = Image.open(io.BytesIO(content))
        except Exception as exc:
            raise ValueError(f"Could not open image file: {exc}") from exc

        wafer_map, style, error = image_to_map(
            image, custom_palette=custom_palette, palette_name=palette_name
        )
        if wafer_map is None:
            raise ValueError(
                f"Could not recognise a wafer map in this image (closest style: {style}, "
                f"colour error: {error:.1f} > {MAX_COLOUR_ERROR:.1f}). "
                "Select a preset or custom palette from the dropdown, or upload a .npy grid."
            )

        resolved_colors = custom_palette
        if resolved_colors is None:
            for name, pal_rgb in PALETTES:
                if name == style:
                    resolved_colors = pal_rgb
                    break
        palette_hex = [_rgb_to_hex(c) for c in resolved_colors] if resolved_colors else None

        return self.predict_map(
            wafer_map, style=style, colour_error=error, palette_colors=palette_hex
        )


_classifier: WaferClassifier | None = None


def get_classifier() -> WaferClassifier:
    global _classifier
    if _classifier is None:
        _classifier = WaferClassifier()
    return _classifier
