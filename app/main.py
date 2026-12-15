from contextlib import asynccontextmanager
from pathlib import Path

from fastapi import FastAPI, File, Form, HTTPException, UploadFile
from fastapi.responses import FileResponse
from fastapi.staticfiles import StaticFiles

from app.predict import BASE_DIR, get_classifier, get_palettes_info, resolve_palette

STATIC_DIR = Path(__file__).resolve().parent / "static"
SAMPLES_DIR = BASE_DIR / "test_images"
MAX_UPLOAD_BYTES = 10 * 1024 * 1024  # 10 MB


@asynccontextmanager
async def lifespan(_app: FastAPI):
    # Preload the Keras model once at startup so the first request is fast.
    get_classifier()
    yield


app = FastAPI(
    title="Wafer-Map Defect Classifier",
    description="Classify semiconductor wafer maps into 8 defect patterns or none.",
    lifespan=lifespan,
)

app.mount("/static", StaticFiles(directory=STATIC_DIR), name="static")
if SAMPLES_DIR.exists():
    app.mount("/samples", StaticFiles(directory=SAMPLES_DIR), name="samples")


@app.get("/")
def index():
    return FileResponse(STATIC_DIR / "index.html")


@app.get("/health")
def health():
    clf = get_classifier()
    return {
        "status": "ok",
        "model_loaded": True,
        "classes": clf.class_names,
        "none_shift": clf.none_shift,
    }


@app.get("/api/palettes")
def list_palettes():
    return {"palettes": get_palettes_info()}


@app.get("/api/samples")
def list_samples():
    if not SAMPLES_DIR.exists():
        return {"samples": []}

    samples = []
    for path in sorted(SAMPLES_DIR.iterdir()):
        if path.suffix.lower() == ".png":
            label = path.stem.rsplit("_", 1)[0] if "_" in path.stem else path.stem
            samples.append(
                {
                    "filename": path.name,
                    "label": label,
                    "url": f"/samples/{path.name}",
                }
            )
    return {"samples": samples}


@app.post("/api/predict")
async def predict_upload(
    file: UploadFile = File(...),
    palette_mode: str = Form("auto"),
    no_die_color: str | None = Form(None),
    good_die_color: str | None = Form(None),
    failed_die_color: str | None = Form(None),
):
    content = await file.read()
    if not content:
        raise HTTPException(status_code=400, detail="Uploaded file is empty.")
    if len(content) > MAX_UPLOAD_BYTES:
        raise HTTPException(status_code=413, detail="File exceeds 10 MB limit.")

    clf = get_classifier()
    try:
        custom_palette, palette_name = resolve_palette(
            palette_mode, no_die_color, good_die_color, failed_die_color
        )
        result = clf.predict_bytes(
            file.filename or "upload.png",
            content,
            custom_palette=custom_palette,
            palette_name=palette_name,
        )
    except ValueError as exc:
        raise HTTPException(status_code=400, detail=str(exc)) from exc

    result["filename"] = file.filename or "upload"
    return result


@app.post("/api/predict-sample/{filename}")
def predict_sample(
    filename: str,
    palette_mode: str = "auto",
    no_die_color: str | None = None,
    good_die_color: str | None = None,
    failed_die_color: str | None = None,
):
    if not SAMPLES_DIR.exists():
        raise HTTPException(status_code=404, detail="Sample directory not found.")

    # Resolve safely inside SAMPLES_DIR to block path traversal.
    target = (SAMPLES_DIR / filename).resolve()
    if target.parent != SAMPLES_DIR.resolve() or not target.is_file():
        raise HTTPException(status_code=404, detail="Sample file not found.")
    if target.suffix.lower() not in {".png", ".npy"}:
        raise HTTPException(status_code=400, detail="Unsupported sample format.")

    clf = get_classifier()
    try:
        custom_palette, palette_name = resolve_palette(
            palette_mode, no_die_color, good_die_color, failed_die_color
        )
        result = clf.predict_bytes(
            target.name,
            target.read_bytes(),
            custom_palette=custom_palette,
            palette_name=palette_name,
        )
    except ValueError as exc:
        raise HTTPException(status_code=400, detail=str(exc)) from exc

    result["filename"] = target.name
    return result
