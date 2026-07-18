from __future__ import annotations

from datetime import datetime
from typing import Any


def build_report(payload: dict[str, Any]) -> str:
    summary = payload["summary"]
    lines = [
        "SiteGuard AI PPE Detection Report",
        f"Generated: {datetime.now().isoformat(timespec='seconds')}",
        f"Model: {payload.get('model', 'unknown')}",
        f"Device: {payload.get('device', 'unknown')}",
        "",
        f"Workers detected: {summary['people']}",
        f"Helmet violations: {summary['helmet_violations']}",
        f"Vest violations: {summary['vest_violations']}",
        f"Compliance score: {summary['compliance_score']}%",
        f"Association: {summary['association_method']}",
        "",
        "Detections:",
    ]
    for det in payload.get("detections", []):
        lines.append(f"- {det['class_name']} {det['confidence']:.3f} bbox={det['bbox']}")
    return "\n".join(lines)

