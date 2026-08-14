"""Train the supermarket product classifier.

Two phases:
  1. Backbone frozen, train only the new heads. Fast, and stops the random
     head from wrecking the pretrained features with huge early gradients.
  2. Unfreeze the last few blocks and fine-tune everything at a low LR.

Run:  python train.py
"""

from __future__ import annotations

import json
import shutil
import time
from collections import defaultdict
from pathlib import Path

import torch
import torch.nn as nn
from torch.utils.data import DataLoader

from data import (
    GroceryDataset,
    collate,
    ensure_extracted,
    load_classes,
    load_split,
)
from model import ProductClassifier, build_transforms

ROOT = Path(__file__).parent
MODELS_DIR = ROOT / "models"
SAMPLES_DIR = ROOT / "static" / "samples"

BATCH_SIZE = 32
WORKERS = 4
HEAD_EPOCHS = 4
FINETUNE_EPOCHS = 6
COARSE_LOSS_WEIGHT = 0.4
SAMPLES_PER_CATEGORY = 8


def run_epoch(model, loader, device, criterion, optimizer=None):
    training = optimizer is not None
    model.train(training)

    totals = {"loss": 0.0, "fine_ok": 0, "coarse_ok": 0, "n": 0}

    with torch.set_grad_enabled(training):
        for images, fine, coarse in loader:
            images, fine, coarse = images.to(device), fine.to(device), coarse.to(device)

            fine_logits, coarse_logits = model(images)
            loss = criterion(fine_logits, fine) + COARSE_LOSS_WEIGHT * criterion(
                coarse_logits, coarse
            )

            if training:
                optimizer.zero_grad()
                loss.backward()
                optimizer.step()

            batch = fine.size(0)
            totals["loss"] += loss.item() * batch
            totals["fine_ok"] += (fine_logits.argmax(1) == fine).sum().item()
            totals["coarse_ok"] += (coarse_logits.argmax(1) == coarse).sum().item()
            totals["n"] += batch

    n = max(1, totals["n"])
    return totals["loss"] / n, totals["fine_ok"] / n, totals["coarse_ok"] / n


@torch.no_grad()
def evaluate_detailed(model, loader, device, classes, num_fine):
    model.eval()

    per_class = defaultdict(lambda: {"correct": 0, "total": 0})
    confusions: list[tuple[int, int]] = []
    fine_ok = coarse_ok = total = 0
    top5_ok = 0

    for images, fine, coarse in loader:
        images = images.to(device)
        fine_logits, coarse_logits = model(images)

        fine_pred = fine_logits.argmax(1).cpu()
        coarse_pred = coarse_logits.argmax(1).cpu()

        k = min(5, num_fine)
        top5 = fine_logits.topk(k, dim=1).indices.cpu()
        top5_ok += (top5 == fine.unsqueeze(1)).any(dim=1).sum().item()

        for truth, pred in zip(fine.tolist(), fine_pred.tolist()):
            per_class[truth]["total"] += 1
            if truth == pred:
                per_class[truth]["correct"] += 1
            else:
                confusions.append((truth, pred))

        fine_ok += (fine_pred == fine).sum().item()
        coarse_ok += (coarse_pred == coarse).sum().item()
        total += fine.size(0)

    total = max(1, total)

    class_rows = []
    for fine_id, stats in sorted(per_class.items()):
        info = classes.get(fine_id)
        class_rows.append(
            {
                "id": fine_id,
                "name": info.fine_name if info else str(fine_id),
                "coarse": info.coarse_name if info else "",
                "category": info.category if info else "",
                "correct": stats["correct"],
                "total": stats["total"],
                "accuracy": stats["correct"] / max(1, stats["total"]),
            }
        )

    pair_counts = defaultdict(int)
    for truth, pred in confusions:
        pair_counts[(truth, pred)] += 1

    top_confusions = [
        {
            "truth": classes[t].fine_name if t in classes else str(t),
            "predicted": classes[p].fine_name if p in classes else str(p),
            "count": c,
        }
        for (t, p), c in sorted(pair_counts.items(), key=lambda kv: -kv[1])[:12]
    ]

    return {
        "fine_accuracy": fine_ok / total,
        "coarse_accuracy": coarse_ok / total,
        "fine_top5_accuracy": top5_ok / total,
        "per_class": class_rows,
        "top_confusions": top_confusions,
        "test_images": total,
    }


def export_samples(test_samples, classes) -> list[dict]:
    """Copy a handful of real test photos into static/ for the demo gallery."""
    if SAMPLES_DIR.exists():
        shutil.rmtree(SAMPLES_DIR)
    SAMPLES_DIR.mkdir(parents=True, exist_ok=True)

    by_category: dict[str, list] = defaultdict(list)
    for path, fine_id, coarse_id in test_samples:
        info = classes.get(fine_id)
        if info:
            by_category[info.category].append((path, fine_id, coarse_id))

    manifest = []
    for category, items in by_category.items():
        step = max(1, len(items) // SAMPLES_PER_CATEGORY)
        for path, fine_id, _ in items[::step][:SAMPLES_PER_CATEGORY]:
            if not path.exists():
                continue
            info = classes[fine_id]
            filename = f"{fine_id}_{path.name}"
            shutil.copy(path, SAMPLES_DIR / filename)
            manifest.append(
                {
                    "file": filename,
                    "truth": info.fine_name,
                    "coarse": info.coarse_name,
                    "category": category,
                }
            )

    return manifest


def main() -> None:
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"Device: {device}")

    dataset_dir = ensure_extracted()
    print(f"Dataset: {dataset_dir}")

    classes = load_classes(dataset_dir)
    num_fine = max(classes) + 1
    num_coarse = max(c.coarse_id for c in classes.values()) + 1
    print(f"{len(classes)} fine classes, {num_coarse} coarse classes")

    train_samples = load_split(dataset_dir, "train")
    val_samples = load_split(dataset_dir, "val")
    test_samples = load_split(dataset_dir, "test")

    missing = [p for p, _, _ in train_samples[:50] if not p.exists()]
    if missing:
        raise FileNotFoundError(f"Sample paths don't resolve, e.g. {missing[0]}")

    print(
        f"{len(train_samples)} train / {len(val_samples)} val / {len(test_samples)} test images"
    )

    train_loader = DataLoader(
        GroceryDataset(train_samples, build_transforms(True)),
        batch_size=BATCH_SIZE,
        shuffle=True,
        num_workers=WORKERS,
        collate_fn=collate,
    )
    val_loader = DataLoader(
        GroceryDataset(val_samples, build_transforms(False)),
        batch_size=BATCH_SIZE,
        num_workers=WORKERS,
        collate_fn=collate,
    )
    test_loader = DataLoader(
        GroceryDataset(test_samples, build_transforms(False)),
        batch_size=BATCH_SIZE,
        num_workers=WORKERS,
        collate_fn=collate,
    )

    model = ProductClassifier(num_fine, num_coarse).to(device)
    criterion = nn.CrossEntropyLoss(label_smoothing=0.05)

    MODELS_DIR.mkdir(exist_ok=True)
    best_val = 0.0
    history = []
    started = time.time()

    def train_phase(name: str, epochs: int, lr: float):
        nonlocal best_val

        params = [p for p in model.parameters() if p.requires_grad]
        optimizer = torch.optim.AdamW(params, lr=lr, weight_decay=1e-4)
        scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=epochs)

        for epoch in range(1, epochs + 1):
            t0 = time.time()
            tr_loss, tr_fine, tr_coarse = run_epoch(
                model, train_loader, device, criterion, optimizer
            )
            va_loss, va_fine, va_coarse = run_epoch(model, val_loader, device, criterion)
            scheduler.step()

            history.append(
                {
                    "phase": name,
                    "epoch": epoch,
                    "train_loss": round(tr_loss, 4),
                    "train_fine_acc": round(tr_fine, 4),
                    "val_loss": round(va_loss, 4),
                    "val_fine_acc": round(va_fine, 4),
                    "val_coarse_acc": round(va_coarse, 4),
                }
            )

            print(
                f"[{name} {epoch}/{epochs}] "
                f"train {tr_loss:.3f}/{tr_fine:.1%} · "
                f"val {va_loss:.3f}/{va_fine:.1%} fine, {va_coarse:.1%} coarse "
                f"({time.time() - t0:.0f}s)"
            )

            if va_fine > best_val:
                best_val = va_fine
                torch.save(model.state_dict(), MODELS_DIR / "product_classifier.pt")
                print(f"    ↳ saved (best val {best_val:.1%})")

    print("\nPhase 1 — frozen backbone, training heads")
    model.freeze_backbone()
    train_phase("head", HEAD_EPOCHS, 3e-3)

    print("\nPhase 2 — fine-tuning the last blocks")
    model.unfreeze_last_blocks(4)
    train_phase("finetune", FINETUNE_EPOCHS, 3e-4)

    print("\nEvaluating best checkpoint on the test split…")
    model.load_state_dict(torch.load(MODELS_DIR / "product_classifier.pt", map_location=device))
    results = evaluate_detailed(model, test_loader, device, classes, num_fine)

    print("Exporting demo samples…")
    manifest = export_samples(test_samples, classes)

    metrics = {
        "fine_accuracy": results["fine_accuracy"],
        "coarse_accuracy": results["coarse_accuracy"],
        "fine_top5_accuracy": results["fine_top5_accuracy"],
        "test_images": results["test_images"],
        "train_images": len(train_samples),
        "val_images": len(val_samples),
        "num_fine_classes": len(classes),
        "num_coarse_classes": num_coarse,
        "training_seconds": round(time.time() - started),
        "device": str(device),
        "backbone": "mobilenet_v3_small (ImageNet pretrained)",
        "history": history,
        "per_class": results["per_class"],
        "top_confusions": results["top_confusions"],
    }

    (MODELS_DIR / "metrics.json").write_text(
        json.dumps(metrics, indent=2, ensure_ascii=False), encoding="utf-8"
    )

    classes_payload = {
        str(info.fine_id): {
            "fine": info.fine_name,
            "coarse": info.coarse_name,
            "coarse_id": info.coarse_id,
            "category": info.category,
        }
        for info in classes.values()
    }
    (MODELS_DIR / "classes.json").write_text(
        json.dumps(classes_payload, indent=2, ensure_ascii=False), encoding="utf-8"
    )
    (MODELS_DIR / "samples.json").write_text(
        json.dumps(manifest, indent=2, ensure_ascii=False), encoding="utf-8"
    )

    print(
        f"\nDone in {metrics['training_seconds']}s — "
        f"test accuracy {results['fine_accuracy']:.1%} fine, "
        f"{results['coarse_accuracy']:.1%} coarse, "
        f"{results['fine_top5_accuracy']:.1%} top-5"
    )


if __name__ == "__main__":
    main()
