# Wafer-Map Defect Classifier

SIC AI Chapter 8 capstone. A CNN built from scratch (TensorFlow/Keras, no pretrained models) that classifies
semiconductor wafer maps from the public WM-811K dataset into 8 defect classes
(Center, Donut, Edge-Loc, Edge-Ring, Loc, Near-full, Random, Scratch) plus "none".

## Setup (Windows)
```
python -m venv venv
venv\Scripts\activate
pip install -r requirements.txt
```

## Data
Prepared on Kaggle (lot-based split, duplicates removed, maps resized to 64x64, "none" capped in train).
Put `wafer_data.npz` and `class_names.json` in `data/processed/`.

## Scripts (run from the project folder, in this order)
| Script | What it does |
|---|---|
| `scripts/01_check_local.py` | checks the data files and saves a sample picture |
| `scripts/02_baselines.py` | majority-class and random-forest baselines (validation only) |
| `scripts/03_smoke_test.py` | tiny CPU run to check the model code |
| `scripts/04_make_test_images.py` | saves test maps as .npy and .png, checks picture-to-map conversion |
| `scripts/05_convert_figure.py` | converts the 8-map web figure into 8 test maps |
| `scripts/06_check_single_image.py` | shows what the model would see for one picture |
| `scripts/07_check_model.py` | checks the trained model on the test set and `test_images/` |

Training runs in the Kaggle notebook `notebooks/wafer-training.ipynb` (GPU).

## Web App (Local)
```
uvicorn app.main:app --reload
```
Then open `http://127.0.0.1:8000` in your browser.

## Deploy on the Web
The repository includes a slim `Dockerfile` and `requirements-app.txt` (CPU-only TensorFlow, listens on `$PORT` or `7860` by default):
- **Hugging Face Spaces (recommended free tier, 16 GB RAM):** Create a new Space with the **Docker** SDK, push this repo (or connect GitHub), and it will build and serve on port `7860` automatically.
- **Render / Railway / Fly.io:** Deploy using `Dockerfile` (or `render.yaml` on Render). Note: TensorFlow typically needs >512 MB RAM, so a 1 GB+ RAM tier is recommended on those hosts.

## Files
- `wafer_utils.py`: class names, resizing, one-hot input, picture-to-map conversion (shared with the app)
- `wafer_model.py`: model code used by the smoke test
- `app/`: FastAPI backend (`main.py`, `predict.py`) and static web UI (`static/`)

## Notes
- The model reads a grid of die states (0 no die, 1 good die, 2 failed die), not colours.
  The app converts pictures of wafer maps into that grid first.
- Report macro-F1 and the confusion matrix, not accuracy: about 85% of validation maps are "none".
