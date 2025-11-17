"""
Load the first image in the dataset and plot its bounding boxes.

Usage:
    python visualize_first_sample.py --dataset dataset --show
"""
from __future__ import annotations

import argparse
from pathlib import Path
from typing import List, Tuple

import matplotlib.pyplot as plt
import matplotlib.patches as patches
from PIL import Image
import yaml
import random


VALID_IMG_SUFFIXES = {".jpg", ".jpeg", ".png", ".bmp", ".tif", ".tiff", ".webp"}


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Visualize the first labeled image in the dataset.")
    parser.add_argument("--dataset", type=Path, default=Path("dataset"), help="Dataset directory containing data.yaml.")
    parser.add_argument(
        "--output",
        type=Path,
        default=None,
        help="Optional path to save the visualization (png/jpg). If omitted, only shows interactively.",
    )
    parser.add_argument("--show", action="store_true", help="Display the figure with matplotlib.")
    return parser.parse_args()


def load_class_names(data_yaml: Path) -> List[str]:
    with data_yaml.open("r", encoding="utf-8") as f:
        data = yaml.safe_load(f)
    names = data.get("names")
    if isinstance(names, dict):
        # Some YAMLs store names as a dict {0: name0, 1: name1, ...}
        names = [names[k] for k in sorted(names)]
    if not isinstance(names, list):
        raise ValueError("Could not parse class names from data.yaml")
    return names


def collect_all_images(dataset_dir: Path) -> List[Path]:
    split_dirs = [
        dataset_dir / "train" / "images",
        dataset_dir / "valid" / "images",
        dataset_dir / "test" / "images",
    ]
    images: List[Path] = []
    for img_dir in split_dirs:
        if not img_dir.exists():
            continue
        images.extend(
            p for p in img_dir.iterdir() if p.suffix.lower() in VALID_IMG_SUFFIXES and p.is_file()
        )
    if not images:
        raise FileNotFoundError("No images found under train/valid/test splits.")
    return images


def load_labels(image_path: Path) -> List[Tuple[int, float, float, float, float]]:
    label_dir = image_path.parent.parent / "labels"
    label_path = label_dir / f"{image_path.stem}.txt"
    if not label_path.exists():
        return []
    boxes: List[Tuple[int, float, float, float, float]] = []
    with label_path.open("r", encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if not line:
                continue
            parts = line.split()
            if len(parts) != 5 and len(parts) != 6:
                raise ValueError(f"Unexpected label format in {label_path}: '{line}'")
            cls = int(parts[0])
            x_c, y_c, w, h = map(float, parts[1:5])
            boxes.append((cls, x_c, y_c, w, h))
    return boxes


def denormalize_boxes(
    boxes: List[Tuple[int, float, float, float, float]],
    width: int,
    height: int,
) -> List[Tuple[int, float, float, float, float]]:
    denorm: List[Tuple[int, float, float, float, float]] = []
    for cls, x_c, y_c, w, h in boxes:
        box_w = w * width
        box_h = h * height
        x1 = (x_c * width) - box_w / 2
        y1 = (y_c * height) - box_h / 2
        denorm.append((cls, x1, y1, box_w, box_h))
    return denorm


def visualize(image_path: Path, boxes: List[Tuple[int, float, float, float, float]], class_names: List[str]) -> plt.Figure:
    image = Image.open(image_path).convert("RGB")
    width, height = image.size
    boxes_pixel = denormalize_boxes(boxes, width, height)

    fig, ax = plt.subplots(figsize=(10, 10))
    ax.imshow(image)
    ax.set_title(f"{image_path.name} ({width}x{height})")
    ax.axis("off")

    for cls, x1, y1, bw, bh in boxes_pixel:
        rect = patches.Rectangle(
            (x1, y1),
            bw,
            bh,
            linewidth=2,
            edgecolor="lime",
            facecolor="none",
        )
        ax.add_patch(rect)
        label = class_names[cls] if 0 <= cls < len(class_names) else f"class {cls}"
        ax.text(
            x1,
            y1 - 4,
            label,
            fontsize=10,
            color="black",
            bbox=dict(facecolor="lime", alpha=0.5, pad=2),
        )
    return fig


def main() -> None:
    args = parse_args()
    dataset_dir = args.dataset.resolve()
    data_yaml = dataset_dir / "data.yaml"
    if not data_yaml.exists():
        raise FileNotFoundError(f"{data_yaml} not found.")

    class_names = load_class_names(data_yaml)
    images = collect_all_images(dataset_dir)
    image_path = random.choice(images)
    boxes = load_labels(image_path)
    fig = visualize(image_path, boxes, class_names)

    if args.output:
        args.output.parent.mkdir(parents=True, exist_ok=True)
        fig.savefig(args.output, bbox_inches="tight")
        print(f"Saved visualization to {args.output}")
    if args.show or not args.output:
        plt.show()
    plt.close(fig)


if __name__ == "__main__":
    main()
