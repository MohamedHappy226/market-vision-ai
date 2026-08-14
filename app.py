"""FastAPI service around the trained supermarket product classifier.

Run:  uvicorn app:app --reload --port 8000
"""

from __future__ import annotations

import io
import json
from pathlib import Path

import torch
import torch.nn.functional as F
from fastapi import FastAPI, File, HTTPException, UploadFile
from fastapi.responses import FileResponse
from fastapi.staticfiles import StaticFiles
from PIL import Image, UnidentifiedImageError

from model import ProductClassifier, build_transforms

ROOT = Path(__file__).parent
MODELS_DIR = ROOT / "models"
STATIC_DIR = ROOT / "static"
WEIGHTS = MODELS_DIR / "product_classifier.pt"

MAX_UPLOAD_BYTES = 8 * 1024 * 1024

app = FastAPI(title="Market Vision — Supermarket Product Classifier")

device = torch.device("cpu")
transform = build_transforms(train=False)

state: dict = {"model": None, "classes": {}, "metrics": {}, "samples": []}


def _load_json(path: Path, default):
    if not path.exists():
        return default
    return json.loads(path.read_text(encoding="utf-8"))


@app.on_event("startup")
def load_model() -> None:
    state["classes"] = _load_json(MODELS_DIR / "classes.json", {})
    state["metrics"] = _load_json(MODELS_DIR / "metrics.json", {})
    state["samples"] = _load_json(MODELS_DIR / "samples.json", [])

    if not WEIGHTS.exists() or not state["classes"]:
        print("No trained model found — run `python train.py` first.")
        return

    fine_ids = [int(k) for k in state["classes"]]
    num_fine = max(fine_ids) + 1
    num_coarse = max(v["coarse_id"] for v in state["classes"].values()) + 1

    model = ProductClassifier(num_fine, num_coarse, pretrained=False)
    model.load_state_dict(torch.load(WEIGHTS, map_location=device))
    model.eval()

    state["model"] = model
    print(f"Loaded model — {len(fine_ids)} products, {num_coarse} product types.")


@app.get("/api/health")
def health():
    return {
        "status": "ok" if state["model"] is not None else "model-missing",
        "products": len(state["classes"]),
    }


@app.get("/api/metrics")
def metrics():
    if not state["metrics"]:
        raise HTTPException(404, "No metrics yet — train the model first.")
    return state["metrics"]


@app.get("/api/classes")
def classes():
    return state["classes"]


@app.get("/api/samples")
def samples():
    return state["samples"]


@app.get("/api/samples/{filename}")
def sample_image(filename: str):
    # Resolve and confine to the samples folder so "../" can't escape it.
    target = (STATIC_DIR / "samples" / filename).resolve()
    samples_root = (STATIC_DIR / "samples").resolve()

    if samples_root not in target.parents or not target.is_file():
        raise HTTPException(404, "Sample not found.")

    return FileResponse(target)


@app.post("/api/predict")
async def predict(file: UploadFile = File(...)):
    model = state["model"]
    if model is None:
        raise HTTPException(503, "Model not loaded — run `python train.py` first.")

    raw = await file.read()
    if not raw:
        raise HTTPException(400, "Empty upload.")
    if len(raw) > MAX_UPLOAD_BYTES:
        raise HTTPException(413, "Image too large (max 8 MB).")

    try:
        image = Image.open(io.BytesIO(raw)).convert("RGB")
    except UnidentifiedImageError:
        raise HTTPException(400, "That file isn't a readable image.")

    tensor = transform(image).unsqueeze(0)

    with torch.no_grad():
        fine_logits, coarse_logits = model(tensor)
        fine_probs = F.softmax(fine_logits, dim=1)[0]
        coarse_probs = F.softmax(coarse_logits, dim=1)[0]

    lookup = state["classes"]

    k = min(5, fine_probs.numel())
    top_scores, top_ids = fine_probs.topk(k)

    predictions = []
    for score, class_id in zip(top_scores.tolist(), top_ids.tolist()):
        info = lookup.get(str(class_id))
        predictions.append(
            {
                "product": info["fine"] if info else f"class {class_id}",
                "type": info["coarse"] if info else "",
                "category": info["category"] if info else "",
                "confidence": score,
            }
        )

    best_coarse_id = int(coarse_probs.argmax().item())
    coarse_name = next(
        (v["coarse"] for v in lookup.values() if v["coarse_id"] == best_coarse_id),
        "unknown",
    )

    return {
        "predictions": predictions,
        "product_type": {
            "name": coarse_name,
            "confidence": coarse_probs.max().item(),
        },
    }


app.mount("/", StaticFiles(directory=STATIC_DIR, html=True), name="static")
