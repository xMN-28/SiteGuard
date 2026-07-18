from __future__ import annotations

import base64
import uuid
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import cv2
import numpy as np


DEFAULT_DISPLAY_CLASSES = {"Hardhat", "NO-Hardhat", "Safety Vest", "NO-Safety Vest", "Person"}
HELMET_POSITIVE = "Hardhat"
HELMET_NEGATIVE = "NO-Hardhat"
VEST_POSITIVE = "Safety Vest"
VEST_NEGATIVE = "NO-Safety Vest"
MASK_POSITIVE = "Mask"
MASK_NEGATIVE = "NO-Mask"
PERSON = "Person"

DISPLAY_LABELS = {
    PERSON: "P",
    HELMET_POSITIVE: "Helmet",
    HELMET_NEGATIVE: "No helmet",
    VEST_POSITIVE: "Vest",
    VEST_NEGATIVE: "No vest",
    MASK_POSITIVE: "Mask",
    MASK_NEGATIVE: "No mask",
}

DISPLAY_GROUPS = {
    "people": {PERSON},
    "helmets": {HELMET_POSITIVE, HELMET_NEGATIVE},
    "vests": {VEST_POSITIVE, VEST_NEGATIVE},
    "masks": {MASK_POSITIVE, MASK_NEGATIVE},
}


@dataclass
class Detection:
    class_id: int
    class_name: str
    confidence: float
    bbox: list[float]


def _iou(a: list[float], b: list[float]) -> float:
    ax1, ay1, ax2, ay2 = a
    bx1, by1, bx2, by2 = b
    ix1, iy1 = max(ax1, bx1), max(ay1, by1)
    ix2, iy2 = min(ax2, bx2), min(ay2, by2)
    iw, ih = max(0.0, ix2 - ix1), max(0.0, iy2 - iy1)
    inter = iw * ih
    if inter == 0:
        return 0.0
    area_a = max(0.0, ax2 - ax1) * max(0.0, ay2 - ay1)
    area_b = max(0.0, bx2 - bx1) * max(0.0, by2 - by1)
    return inter / max(area_a + area_b - inter, 1e-9)


def _center_inside(inner: list[float], outer: list[float]) -> bool:
    x1, y1, x2, y2 = inner
    ox1, oy1, ox2, oy2 = outer
    cx, cy = (x1 + x2) / 2, (y1 + y2) / 2
    return ox1 <= cx <= ox2 and oy1 <= cy <= oy2


def _image_to_base64(path: Path) -> str:
    return base64.b64encode(path.read_bytes()).decode("ascii")


class PPEDetector:
    def __init__(self, model_path: str | Path, conf: float = 0.25, iou: float = 0.45, device: str = "auto") -> None:
        try:
            from ultralytics import YOLO
            import torch
        except ImportError as exc:
            raise RuntimeError("Install backend dependencies with: pip install -r requirements.txt") from exc
        self.model_path = Path(model_path)
        self.model = YOLO(str(self.model_path))
        self.conf = conf
        self.iou = iou
        self.device = "0" if device == "auto" and torch.cuda.is_available() else ("cpu" if device == "auto" else device)
        raw_names = self.model.names
        self.names = [raw_names[i] for i in sorted(raw_names)] if isinstance(raw_names, dict) else list(raw_names)

    def predict_image(
        self,
        image_path: str | Path,
        output_dir: str | Path,
        display_classes: set[str] | None = None,
    ) -> dict[str, Any]:
        image_path = Path(image_path)
        output_dir = Path(output_dir)
        output_dir.mkdir(parents=True, exist_ok=True)
        results = self.model.predict(str(image_path), conf=self.conf, iou=self.iou, device=self.device, verbose=False)
        result = results[0]
        detections = self._parse_detections(result)
        display_classes = display_classes or DEFAULT_DISPLAY_CLASSES
        annotated = self._draw_annotated(result, detections, display_classes)
        output_path = output_dir / f"{image_path.stem}-{uuid.uuid4().hex[:8]}-annotated.jpg"
        cv2.imwrite(str(output_path), annotated)
        compliance = self._build_compliance(detections)
        return {
            "detections": [d.__dict__ for d in detections],
            "display_classes": sorted(display_classes),
            "summary": compliance,
            "annotated_image_path": str(output_path),
            "annotated_image_base64": _image_to_base64(output_path),
            "model": str(self.model_path),
            "device": self.device,
        }

    def _parse_detections(self, result: Any) -> list[Detection]:
        detections: list[Detection] = []
        if result.boxes is None:
            return detections
        for box in result.boxes:
            class_id = int(box.cls.item())
            class_name = self.names[class_id] if class_id < len(self.names) else str(class_id)
            xyxy = [float(v) for v in box.xyxy[0].tolist()]
            detections.append(Detection(class_id, class_name, float(box.conf.item()), xyxy))
        return detections

    def _draw_annotated(self, result: Any, detections: list[Detection], display_classes: set[str]) -> np.ndarray:
        image = result.orig_img.copy()
        colors = {
            HELMET_POSITIVE: (10, 161, 90),
            VEST_POSITIVE: (10, 161, 90),
            MASK_POSITIVE: (10, 161, 90),
            HELMET_NEGATIVE: (30, 64, 220),
            VEST_NEGATIVE: (30, 64, 220),
            MASK_NEGATIVE: (30, 64, 220),
            PERSON: (255, 128, 0),
        }
        label_rects: list[tuple[int, int, int, int]] = []
        visible = [d for d in detections if d.class_name in display_classes]
        visible.sort(key=lambda d: (d.class_name != PERSON, -d.confidence))

        for det in visible:
            x1, y1, x2, y2 = map(int, det.bbox)
            color = colors.get(det.class_name, (80, 80, 80))
            label = f"{DISPLAY_LABELS.get(det.class_name, det.class_name)} {det.confidence:.2f}"
            cv2.rectangle(image, (x1, y1), (x2, y2), color, 2)
            lx1, ly1, lx2, ly2, baseline = self._place_label(image.shape, x1, y1, label, label_rects)
            label_rects.append((lx1, ly1, lx2, ly2))
            cv2.rectangle(image, (lx1, ly1), (lx2, ly2), color, -1)
            cv2.putText(image, label, (lx1 + 4, ly2 - baseline - 3), cv2.FONT_HERSHEY_SIMPLEX, 0.44, (255, 255, 255), 1, cv2.LINE_AA)
        return image

    def _place_label(
        self,
        image_shape: tuple[int, int, int],
        x1: int,
        y1: int,
        label: str,
        existing: list[tuple[int, int, int, int]],
    ) -> tuple[int, int, int, int, int]:
        image_h, image_w = image_shape[:2]
        (text_w, text_h), baseline = cv2.getTextSize(label, cv2.FONT_HERSHEY_SIMPLEX, 0.44, 1)
        width = text_w + 8
        height = text_h + baseline + 7
        lx1 = min(max(0, x1), max(0, image_w - width - 1))

        candidates = [
            y1 - height - 2,
            y1 + 2,
            y1 - (height * 2) - 4,
            y1 + height + 4,
        ]
        for cy in candidates:
            ly1 = min(max(0, cy), max(0, image_h - height - 1))
            rect = (lx1, ly1, lx1 + width, ly1 + height)
            if not any(self._rect_overlap(rect, used) for used in existing):
                return (*rect, baseline)

        ly1 = min(max(0, y1 - height - 2), max(0, image_h - height - 1))
        return lx1, ly1, lx1 + width, ly1 + height, baseline

    @staticmethod
    def _rect_overlap(a: tuple[int, int, int, int], b: tuple[int, int, int, int]) -> bool:
        ax1, ay1, ax2, ay2 = a
        bx1, by1, bx2, by2 = b
        return ax1 < bx2 and ax2 > bx1 and ay1 < by2 and ay2 > by1

    def _build_compliance(self, detections: list[Detection]) -> dict[str, Any]:
        people = [d for d in detections if d.class_name == PERSON]
        hardhats = [d for d in detections if d.class_name == HELMET_POSITIVE]
        no_hardhats = [d for d in detections if d.class_name == HELMET_NEGATIVE]
        vests = [d for d in detections if d.class_name == VEST_POSITIVE]
        no_vests = [d for d in detections if d.class_name == VEST_NEGATIVE]

        if not people:
            helmet_ok = len(hardhats)
            vest_ok = len(vests)
            workers = max(helmet_ok, vest_ok, len(no_hardhats), len(no_vests))
            required = workers * 2
            detected_required = min(helmet_ok, workers) + min(vest_ok, workers)
            return {
                "people": workers,
                "helmet_violations": len(no_hardhats),
                "vest_violations": len(no_vests),
                "total_violations": len(no_hardhats) + len(no_vests),
                "compliance_score": round((detected_required / required) * 100, 1) if required else 100.0,
                "workers": [],
                "association_method": "No Person class detections; summary uses direct PPE/violation class counts.",
            }

        workers = []
        for index, person in enumerate(people, start=1):
            has_helmet = self._associated(person, hardhats) and not self._associated(person, no_hardhats)
            has_vest = self._associated(person, vests) and not self._associated(person, no_vests)
            violations = []
            if not has_helmet:
                violations.append("Missing Helmet")
            if not has_vest:
                violations.append("Missing Safety Vest")
            workers.append(
                {
                    "worker_id": index,
                    "bbox": person.bbox,
                    "helmet_detected": has_helmet,
                    "vest_detected": has_vest,
                    "violations": violations,
                }
            )
        required = len(people) * 2
        detected_required = sum(int(w["helmet_detected"]) + int(w["vest_detected"]) for w in workers)
        helmet_violations = sum(1 for w in workers if not w["helmet_detected"])
        vest_violations = sum(1 for w in workers if not w["vest_detected"])
        return {
            "people": len(people),
            "helmet_violations": helmet_violations,
            "vest_violations": vest_violations,
            "total_violations": helmet_violations + vest_violations,
            "compliance_score": round((detected_required / required) * 100, 1) if required else 100.0,
            "workers": workers,
            "association_method": "PPE center inside person box or IoU >= 0.02 with the person box.",
        }

    def _associated(self, person: Detection, items: list[Detection]) -> bool:
        return any(_center_inside(item.bbox, person.bbox) or _iou(item.bbox, person.bbox) >= 0.02 for item in items)
