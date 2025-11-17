# YOLOv11 Training

This repo bundles a Roboflow dataset and a minimal training script targeting Ultralytics YOLOv11.  
Tested on macOS Sonoma with an M1 Pro (Metal backend).

## 1. Environment

```bash
python3 -m venv .venv
source .venv/bin/activate
pip install --upgrade pip
pip install torch torchvision torchaudio  # use the official PyTorch instructions for Apple Silicon
pip install ultralytics
```

If `pip install torch ...` fails, grab the wheel from [pytorch.org](https://pytorch.org/get-started/locally/) for your Python version (the CPU wheel contains MPS support).

## 2. Train

```bash
python train_yolo11.py \
  --data dataset/data.yaml \
  --size n \
  --epochs 100 \
  --batch 16 \
  --imgsz 640
```

The script automatically switches to the best available device (prefers `mps`, then CUDA, then CPU). Pass `--device cpu` if you want to disable GPU/MPS.

### Common flags

- `--size {n,s,m,l,x}`: picks the Ultralytics checkpoint (e.g., `yolo11s.pt`) as the starting weights.
- `--weights /path/to/checkpoint.pt`: resume from a custom file instead of the stock weights.
- `--project runs/train --name my_run`: control where checkpoints/metrics are stored.
- `--resume`: continue a previous run from `project/name`.

Make sure the chosen `yolo11*.pt` file exists; download the official weights from Ultralytics and drop them next to the script before starting.
