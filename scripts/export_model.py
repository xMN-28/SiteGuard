from __future__ import annotations

import argparse
from pathlib import Path

from common import DEFAULT_MODEL


def main() -> None:
    parser = argparse.ArgumentParser(description="Export a trained Ultralytics model.")
    parser.add_argument("--model", type=Path, default=DEFAULT_MODEL)
    parser.add_argument("--format", default="onnx", choices=["onnx", "torchscript", "openvino", "engine"])
    parser.add_argument("--imgsz", type=int, default=640)
    args = parser.parse_args()
    try:
        from ultralytics import YOLO
    except ImportError as exc:
        raise SystemExit("Install dependencies first: pip install -r requirements.txt") from exc
    exported = YOLO(str(args.model)).export(format=args.format, imgsz=args.imgsz)
    print(f"Exported model: {exported}")


if __name__ == "__main__":
    main()

