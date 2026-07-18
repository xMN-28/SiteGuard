from __future__ import annotations

import argparse
from pathlib import Path

from common import DEFAULT_DATASET, DEFAULT_DATA_YAML, PPE_CLASS_NAMES, write_yaml


def main() -> None:
    parser = argparse.ArgumentParser(description="Create an Ultralytics data.yaml for the local dataset.")
    parser.add_argument("--dataset", type=Path, default=DEFAULT_DATASET)
    parser.add_argument("--out", type=Path, default=DEFAULT_DATA_YAML)
    args = parser.parse_args()
    payload = {
        "path": str(args.dataset.resolve()),
        "train": "train/images",
        "val": "valid/images",
        "test": "test/images",
        "names": {i: name for i, name in enumerate(PPE_CLASS_NAMES)},
    }
    write_yaml(args.out, payload)
    print(f"Wrote {args.out}")


if __name__ == "__main__":
    main()

