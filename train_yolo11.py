"""
Train a YOLOv11 detector on the bundled dataset.

Usage example (Apple M1/M2 with GPU acceleration):
    python train_yolo11.py --epochs 100 --batch 16 --imgsz 640
"""
from __future__ import annotations

import argparse
from pathlib import Path
from typing import Optional

from ultralytics import YOLO

try:
    import torch
except ImportError as exc:  # pragma: no cover - ultralytics pulls torch as dep
    raise SystemExit(
        "PyTorch is required but not installed. Install it first, e.g. "
        "'pip install torch --index-url https://download.pytorch.org/whl/cpu'."
    ) from exc


def default_device() -> str:
    """Prefer Apple Metal (MPS) on Apple Silicon, otherwise fall back to CUDA/CPU."""
    if torch.backends.mps.is_available():  # type: ignore[attr-defined]
        return "mps"
    if torch.cuda.is_available():
        return "cuda"
    return "cpu"


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Train YOLOv11 on the provided dataset.")
    parser.add_argument(
        "--data",
        type=Path,
        default=Path("dataset/data.yaml"),
        help="Path to the dataset YAML definition.",
    )
    parser.add_argument(
        "--size",
        choices=["n", "s", "m", "l", "x"],
        default="n",
        help="Model scale: nano, small, medium, large, extra large.",
    )
    parser.add_argument(
        "--weights",
        type=Path,
        default=None,
        help="Optional custom checkpoint path. Default loads the official YOLOv11 weights for --size.",
    )
    parser.add_argument("--epochs", type=int, default=100, help="Number of training epochs.")
    parser.add_argument("--batch", type=int, default=16, help="Batch size.")
    parser.add_argument("--imgsz", type=int, default=640, help="Training image size.")
    parser.add_argument("--device", type=str, default=None, help="Override device string, e.g. 'mps', 'cpu'.")
    parser.add_argument("--project", type=Path, default=Path("runs/train"), help="Parent directory for training runs.")
    parser.add_argument("--name", type=str, default="yolo11", help="Run name under the project directory.")
    parser.add_argument("--patience", type=int, default=50, help="Early stopping patience in epochs.")
    parser.add_argument(
        "--resume",
        action="store_true",
        help="Resume from the latest checkpoint inside project/name instead of starting fresh.",
    )
    return parser.parse_args()


def main() -> None:
    args = parse_args()

    data_file = args.data.expanduser().resolve()
    if not data_file.exists():
        raise FileNotFoundError(f"Dataset YAML not found: {data_file}")

    weights: Optional[Path] = args.weights
    if weights is None:
        weights = Path(f"yolo11{args.size}.pt")

    if not weights.exists():
        raise FileNotFoundError(
            f"Checkpoint '{weights}' not found. Download the official YOLOv11 weights "
            "from Ultralytics and place them next to this script, or set --weights."
        )

    device = args.device or default_device()

    model = YOLO(str(weights))
    model.train(
        data=str(data_file),
        epochs=args.epochs,
        batch=args.batch,
        imgsz=args.imgsz,
        device=device,
        project=str(args.project),
        name=args.name,
        patience=args.patience,
        resume=args.resume,

        # ===== Small-defect-friendly augmentation =====
        auto_augment=None,   # 禁用 RandAugment（会抹掉小缺陷）
        erasing=0.0,         # 禁用 Random Erasing（会破坏缺陷）
        mixup=0.0,           # 禁用混合增强
        cutmix=0.0,

        mosaic=0.5,          # 适中 mosaic，避免过度扭曲小物体
        scale=0.1,           # 随机缩放不能太大
        translate=0.05,      # 小幅平移
        fliplr=0.3,          # 水平翻转 OK
        hsv_s=0.3,
        hsv_v=0.2,

        # ===== Fix MPS NMS backward bug =====
        nms=False,           # 关闭 NMS，不影响训练，只是验证时不跑NMS
        val=False,       
    )



if __name__ == "__main__":
    main()
