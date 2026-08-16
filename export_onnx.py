"""Export the trained classifier to ONNX so it can run in a browser.

The web demo has no backend: onnxruntime-web loads this file and runs
inference on the visitor's own machine. That keeps the demo free to host,
instant (no cold starts), and private — the photo never leaves the browser.

Run:  python export_onnx.py
"""

from __future__ import annotations

import json
import shutil
from pathlib import Path

import torch

from data import ensure_extracted, load_classes
from model import IMAGE_SIZE, ProductClassifier

ROOT = Path(__file__).parent
MODELS_DIR = ROOT / "models"
WEB_DIR = ROOT / "web"
WEB_PUBLIC = WEB_DIR / "assets"

OPSET = 17  # onnxruntime-web supports up to 17 comfortably


def main() -> None:
    classes = load_classes(ensure_extracted())
    num_fine = max(classes) + 1
    num_coarse = max(c.coarse_id for c in classes.values()) + 1

    model = ProductClassifier(num_fine, num_coarse, pretrained=False)
    model.load_state_dict(
        torch.load(MODELS_DIR / "product_classifier.pt", map_location="cpu")
    )
    model.eval()

    WEB_PUBLIC.mkdir(parents=True, exist_ok=True)
    onnx_path = WEB_PUBLIC / "product-classifier.onnx"

    dummy = torch.randn(1, 3, IMAGE_SIZE, IMAGE_SIZE)

    torch.onnx.export(
        model,
        (dummy,),
        str(onnx_path),
        input_names=["image"],
        output_names=["fine_logits", "coarse_logits"],
        opset_version=OPSET,
        dynamo=False,
    )

    size_mb = onnx_path.stat().st_size / (1024 * 1024)
    print(f"Wrote {onnx_path.name} ({size_mb:.2f} MB)")

    # Sanity check: the ONNX graph must agree with PyTorch, otherwise the
    # browser would quietly serve different predictions than the API.
    import numpy as np
    import onnxruntime as ort

    session = ort.InferenceSession(str(onnx_path), providers=["CPUExecutionProvider"])
    onnx_fine, onnx_coarse = session.run(None, {"image": dummy.numpy()})

    with torch.no_grad():
        torch_fine, torch_coarse = model(dummy)

    fine_delta = np.abs(onnx_fine - torch_fine.numpy()).max()
    coarse_delta = np.abs(onnx_coarse - torch_coarse.numpy()).max()
    print(f"Max logit difference vs PyTorch: fine {fine_delta:.2e}, coarse {coarse_delta:.2e}")

    if max(fine_delta, coarse_delta) > 1e-3:
        raise SystemExit("ONNX output diverges from PyTorch — not shipping this.")

    # Class lookup and headline metrics travel with the model.
    payload = {
        str(info.fine_id): {
            "fine": info.fine_name,
            "coarse": info.coarse_name,
            "coarse_id": info.coarse_id,
            "category": info.category,
        }
        for info in classes.values()
    }
    (WEB_PUBLIC / "classes.json").write_text(
        json.dumps(payload, ensure_ascii=False), encoding="utf-8"
    )

    metrics = json.loads((MODELS_DIR / "metrics.json").read_text(encoding="utf-8"))
    slim = {
        key: metrics[key]
        for key in (
            "fine_accuracy",
            "coarse_accuracy",
            "fine_top5_accuracy",
            "test_images",
            "train_images",
            "num_fine_classes",
            "num_coarse_classes",
            "backbone",
            "per_class",
            "top_confusions",
        )
        if key in metrics
    }
    (WEB_PUBLIC / "metrics.json").write_text(
        json.dumps(slim, ensure_ascii=False), encoding="utf-8"
    )

    samples_src = ROOT / "static" / "samples"
    samples_manifest = MODELS_DIR / "samples.json"
    if samples_src.is_dir() and samples_manifest.exists():
        dest = WEB_PUBLIC / "samples"
        if dest.exists():
            shutil.rmtree(dest)
        shutil.copytree(samples_src, dest)
        shutil.copy(samples_manifest, WEB_PUBLIC / "samples.json")
        print(f"Copied {len(list(dest.iterdir()))} sample images")

    print("Done.")


if __name__ == "__main__":
    main()
