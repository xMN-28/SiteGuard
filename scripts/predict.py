from __future__ import annotations

import argparse
import json
from pathlib import Path
import sys

sys.path.append(str(Path(__file__).resolve().parents[1] / "app" / "backend"))

from ppe_detector import PPEDetector
from common import DEFAULT_MODEL, ROOT


def main() -> None:
    parser = argparse.ArgumentParser(description="Run PPE detection on one image.")
    parser.add_argument("--model", type=Path, default=DEFAULT_MODEL)
    parser.add_argument("--source", type=Path, required=True)
    parser.add_argument("--out", type=Path, default=ROOT / "sample_outputs")
    parser.add_argument("--conf", type=float, default=0.25)
    parser.add_argument("--device", default="auto")
    args = parser.parse_args()
    detector = PPEDetector(args.model, conf=args.conf, device=args.device)
    result = detector.predict_image(args.source, args.out)
    result.pop("annotated_image_base64", None)
    print(json.dumps(result, indent=2))


if __name__ == "__main__":
    main()

