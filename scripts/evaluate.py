from __future__ import annotations

import argparse
import json
from pathlib import Path

from common import DEFAULT_DATA_YAML, DEFAULT_MODEL, resolve_device


def main() -> None:
    parser = argparse.ArgumentParser(description="Evaluate a trained YOLO model.")
    parser.add_argument("--model", type=Path, default=DEFAULT_MODEL)
    parser.add_argument("--data", type=Path, default=DEFAULT_DATA_YAML)
    parser.add_argument("--split", default="test", choices=["val", "test"])
    parser.add_argument("--imgsz", type=int, default=640)
    parser.add_argument("--device", default="auto")
    args = parser.parse_args()

    try:
        from ultralytics import YOLO
    except ImportError as exc:
        raise SystemExit("Install dependencies first: pip install -r requirements.txt") from exc

    model = YOLO(str(args.model))
    metrics = model.val(data=str(args.data), split=args.split, imgsz=args.imgsz, device=resolve_device(args.device), plots=True)
    box = metrics.box
    payload = {
        "model": str(args.model),
        "split": args.split,
        "precision": float(box.mp),
        "recall": float(box.mr),
        "map50": float(box.map50),
        "map50_95": float(box.map),
        "f1_estimate": float(2 * box.mp * box.mr / max(box.mp + box.mr, 1e-9)),
        "save_dir": str(metrics.save_dir),
    }
    print(json.dumps(payload, indent=2))


if __name__ == "__main__":
    main()

