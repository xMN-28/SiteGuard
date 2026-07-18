from __future__ import annotations

import argparse
from pathlib import Path

from inspect_dataset import inspect_dataset
from common import DEFAULT_DATASET


def main() -> None:
    parser = argparse.ArgumentParser(description="Validate image/label matching and YOLO row format.")
    parser.add_argument("--dataset", type=Path, default=DEFAULT_DATASET)
    parser.add_argument("--strict", action="store_true", help="Fail on missing labels or orphan labels.")
    args = parser.parse_args()
    summary = inspect_dataset(args.dataset)
    errors: list[str] = []
    for split, data in summary["splits"].items():
        if data["images"] == 0:
            errors.append(f"{split}: no images found")
        if data["malformed_rows"]:
            errors.append(f"{split}: {data['malformed_rows']} malformed label rows")
        if args.strict and data["missing_labels"]:
            errors.append(f"{split}: images without labels: {data['missing_labels'][:5]}")
        if args.strict and data["orphan_labels"]:
            errors.append(f"{split}: labels without images: {data['orphan_labels'][:5]}")
    if errors:
        print("Dataset validation failed:")
        for err in errors:
            print(f"- {err}")
        raise SystemExit(1)
    print("Dataset validation passed.")


if __name__ == "__main__":
    main()

