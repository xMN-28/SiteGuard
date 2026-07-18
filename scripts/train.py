from __future__ import annotations

import argparse
from pathlib import Path

from common import DEFAULT_DATA_YAML, ROOT, read_yaml, resolve_device


def main() -> None:
    parser = argparse.ArgumentParser(description="Train a YOLO PPE detector.")
    parser.add_argument("--data", type=Path, default=DEFAULT_DATA_YAML)
    parser.add_argument("--config", type=Path, default=ROOT / "configs" / "train_config.yaml")
    parser.add_argument("--model", default=None, help="Override model, e.g. yolov8n.pt, yolov8s.pt, yolov8m.pt")
    parser.add_argument("--epochs", type=int, default=None)
    parser.add_argument("--imgsz", type=int, default=None)
    parser.add_argument("--batch", default=None, help="Batch size or -1 for Ultralytics auto batch.")
    parser.add_argument("--device", default=None, help="Use 0 for CUDA GPU, cpu for CPU, or auto.")
    args = parser.parse_args()

    try:
        from ultralytics import YOLO
    except ImportError as exc:
        raise SystemExit("Install dependencies first: pip install -r requirements.txt") from exc

    cfg = read_yaml(args.config)
    model_name = args.model or cfg.get("model", "yolov8s.pt")
    device = resolve_device(args.device or cfg.get("device", "auto"))
    model = YOLO(model_name)
    train_args = {
        "data": str(args.data),
        "imgsz": args.imgsz or cfg.get("imgsz", 640),
        "epochs": args.epochs or cfg.get("epochs", 120),
        "batch": int(args.batch if args.batch is not None else cfg.get("batch", -1)),
        "patience": cfg.get("patience", 25),
        "optimizer": cfg.get("optimizer", "auto"),
        "device": device,
        "project": str(ROOT / cfg.get("project", "runs/detect")),
        "name": cfg.get("name", "siteguard-yolov8s"),
        "seed": cfg.get("seed", 42),
        "cos_lr": cfg.get("cos_lr", True),
        "close_mosaic": cfg.get("close_mosaic", 10),
        "cache": cfg.get("cache", False),
        "workers": cfg.get("workers", 8),
        "pretrained": cfg.get("pretrained", True),
        "plots": True,
    }
    print(f"Training {model_name} on device={device}")
    results = model.train(**train_args)
    print(f"Training complete. Results saved under: {results.save_dir}")


if __name__ == "__main__":
    main()

