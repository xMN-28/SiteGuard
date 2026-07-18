from __future__ import annotations

import argparse
from collections import Counter
from pathlib import Path

from common import DEFAULT_DATASET, PPE_CLASS_NAMES

IMAGE_EXTS = {".jpg", ".jpeg", ".png", ".bmp", ".webp", ".jfif"}


def inspect_dataset(dataset_dir: Path) -> dict:
    summary = {"dataset_dir": str(dataset_dir), "splits": {}, "classes": PPE_CLASS_NAMES}
    for split in ("train", "valid", "test"):
        image_dir = dataset_dir / split / "images"
        label_dir = dataset_dir / split / "labels"
        images = {p.stem: p for p in image_dir.glob("*") if p.suffix.lower() in IMAGE_EXTS}
        labels = {p.stem: p for p in label_dir.glob("*.txt")}
        counts: Counter[int] = Counter()
        malformed = 0
        for label_path in labels.values():
            for line in label_path.read_text(encoding="utf-8").splitlines():
                if not line.strip():
                    continue
                parts = line.split()
                if len(parts) != 5:
                    malformed += 1
                    continue
                try:
                    cls_id = int(float(parts[0]))
                    coords = [float(v) for v in parts[1:]]
                    if cls_id < 0 or cls_id >= len(PPE_CLASS_NAMES) or any(v < 0 or v > 1 for v in coords):
                        malformed += 1
                    else:
                        counts[cls_id] += 1
                except ValueError:
                    malformed += 1
        summary["splits"][split] = {
            "images": len(images),
            "labels": len(labels),
            "missing_labels": sorted(set(images) - set(labels))[:20],
            "orphan_labels": sorted(set(labels) - set(images))[:20],
            "malformed_rows": malformed,
            "class_counts": {PPE_CLASS_NAMES[k]: counts[k] for k in range(len(PPE_CLASS_NAMES))},
        }
    return summary


def main() -> None:
    parser = argparse.ArgumentParser(description="Inspect the local Construction Site Safety YOLO dataset.")
    parser.add_argument("--dataset", type=Path, default=DEFAULT_DATASET)
    args = parser.parse_args()
    summary = inspect_dataset(args.dataset)
    print(f"Dataset: {summary['dataset_dir']}")
    print(f"Classes: {', '.join(summary['classes'])}")
    for split, data in summary["splits"].items():
        print(f"\n[{split}] images={data['images']} labels={data['labels']} malformed_rows={data['malformed_rows']}")
        print(f"missing_labels={len(data['missing_labels'])} shown={data['missing_labels']}")
        print(f"orphan_labels={len(data['orphan_labels'])} shown={data['orphan_labels']}")
        for name, count in data["class_counts"].items():
            print(f"  {name}: {count}")


if __name__ == "__main__":
    main()

