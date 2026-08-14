"""Loading the Grocery Store Dataset (Klasson et al.).

The dataset ships as folders of photos plus three split files and a
classes.csv that maps each fine-grained product to its coarser product type.
Everything here reads those files rather than re-deriving labels from folder
names, so the official train/val/test split is preserved.
"""

from __future__ import annotations

import csv
import io
import zipfile
from dataclasses import dataclass
from pathlib import Path

import torch
from PIL import Image
from torch.utils.data import Dataset

ROOT = Path(__file__).parent
DATA_DIR = ROOT / "data"
ZIP_PATH = DATA_DIR / "grocery.zip"
EXTRACT_DIR = DATA_DIR / "extracted"


def ensure_extracted() -> Path:
    """Unzip the dataset once and return the folder holding classes.csv."""
    marker = EXTRACT_DIR / ".complete"

    if not marker.exists():
        if not ZIP_PATH.exists():
            raise FileNotFoundError(
                f"{ZIP_PATH} is missing. Download the dataset first — see README."
            )

        EXTRACT_DIR.mkdir(parents=True, exist_ok=True)
        print(f"Extracting {ZIP_PATH.name}…")
        with zipfile.ZipFile(ZIP_PATH) as zf:
            zf.extractall(EXTRACT_DIR)
        marker.write_text("ok", encoding="utf-8")

    matches = list(EXTRACT_DIR.rglob("classes.csv"))
    if not matches:
        raise FileNotFoundError("classes.csv not found inside the extracted dataset.")

    return matches[0].parent


@dataclass(frozen=True)
class ClassInfo:
    fine_id: int
    fine_name: str
    coarse_id: int
    coarse_name: str
    category: str  # Fruit | Vegetables | Packages


def _clean(name: str) -> str:
    return name.strip().replace("-", " ")


def load_classes(dataset_dir: Path) -> dict[int, ClassInfo]:
    """Parse classes.csv into fine_id -> ClassInfo."""
    classes: dict[int, ClassInfo] = {}

    with (dataset_dir / "classes.csv").open(encoding="utf-8-sig", newline="") as fh:
        reader = csv.reader(fh)
        header = next(reader)
        # Headers carry a type suffix, e.g. "Class Name (str)", so match on prefix.
        cols = [h.strip().lower().split("(")[0].strip() for h in header]

        def col(name: str) -> int:
            if name not in cols:
                raise KeyError(f"{name!r} not in classes.csv header {header}")
            return cols.index(name)

        i_fine_name = col("class name")
        i_fine_id = col("class id")
        i_coarse_name = col("coarse class name")
        i_coarse_id = col("coarse class id")
        i_icon = col("iconic image path")

        for row in reader:
            if not row or not row[i_fine_id].strip():
                continue

            icon = row[i_icon].strip().replace("\\", "/")
            # Iconic paths look like "iconic-images-.../Fruit/Apple/....jpg";
            # the top-level category is the segment right after that folder.
            parts = [p for p in icon.split("/") if p]
            category = next(
                (p for p in parts if p in {"Fruit", "Vegetables", "Packages"}),
                "Unknown",
            )

            fine_id = int(row[i_fine_id])
            classes[fine_id] = ClassInfo(
                fine_id=fine_id,
                fine_name=_clean(row[i_fine_name]),
                coarse_id=int(row[i_coarse_id]),
                coarse_name=_clean(row[i_coarse_name]),
                category=category,
            )

    return classes


def load_split(dataset_dir: Path, split: str) -> list[tuple[Path, int, int]]:
    """Read train.txt / val.txt / test.txt into (image_path, fine_id, coarse_id)."""
    split_file = dataset_dir / f"{split}.txt"
    samples: list[tuple[Path, int, int]] = []

    with split_file.open(encoding="utf-8") as fh:
        for line in fh:
            line = line.strip()
            if not line:
                continue

            parts = [p.strip() for p in line.split(",")]
            rel, fine_id, coarse_id = parts[0], int(parts[1]), int(parts[2])

            # Paths in the split files are relative to the dataset folder and
            # sometimes carry a leading "dataset/" that would double up.
            rel_path = rel.replace("\\", "/")
            candidate = dataset_dir / rel_path
            if not candidate.exists() and rel_path.startswith("dataset/"):
                candidate = dataset_dir / rel_path[len("dataset/") :]

            samples.append((candidate, fine_id, coarse_id))

    return samples


class GroceryDataset(Dataset):
    def __init__(self, samples: list[tuple[Path, int, int]], transform):
        self.samples = samples
        self.transform = transform

    def __len__(self) -> int:
        return len(self.samples)

    def __getitem__(self, index: int):
        path, fine_id, coarse_id = self.samples[index]
        image = Image.open(path).convert("RGB")
        return self.transform(image), fine_id, coarse_id


def encode_thumbnail(path: Path, size: int = 160) -> bytes:
    """Small JPEG copy of an image, used for the demo gallery."""
    image = Image.open(path).convert("RGB")
    image.thumbnail((size, size))
    buffer = io.BytesIO()
    image.save(buffer, format="JPEG", quality=82)
    return buffer.getvalue()


def collate(batch):
    images = torch.stack([b[0] for b in batch])
    fine = torch.tensor([b[1] for b in batch], dtype=torch.long)
    coarse = torch.tensor([b[2] for b in batch], dtype=torch.long)
    return images, fine, coarse
