from __future__ import annotations

from pathlib import Path
from typing import Any

import yaml


ROOT = Path(__file__).resolve().parents[1]
DEFAULT_DATASET = ROOT / "dataset" / "css-data"
DEFAULT_DATA_YAML = ROOT / "configs" / "dataset.yaml"
DEFAULT_MODEL = ROOT / "models" / "best.pt"

PPE_CLASS_NAMES = [
    "Hardhat",
    "Mask",
    "NO-Hardhat",
    "NO-Mask",
    "NO-Safety Vest",
    "Person",
    "Safety Cone",
    "Safety Vest",
    "machinery",
    "vehicle",
]


def read_yaml(path: str | Path) -> dict[str, Any]:
    with Path(path).open("r", encoding="utf-8") as f:
        return yaml.safe_load(f) or {}


def write_yaml(path: str | Path, payload: dict[str, Any]) -> None:
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8") as f:
        yaml.safe_dump(payload, f, sort_keys=False)


def resolve_device(requested: str = "auto") -> str:
    if requested and requested != "auto":
        return requested
    try:
        import torch

        return "0" if torch.cuda.is_available() else "cpu"
    except Exception:
        return "cpu"


def class_names_from_yaml(data_yaml: str | Path = DEFAULT_DATA_YAML) -> list[str]:
    data = read_yaml(data_yaml)
    names = data.get("names", PPE_CLASS_NAMES)
    if isinstance(names, dict):
        return [names[i] for i in sorted(names)]
    return list(names)

