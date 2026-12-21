"""Real models for the API (Ultralytics). Paths can be overridden with env vars:
  DENOM_MODEL            classifier weights   (default: $NEPALINOTE_WORK/notecheck-runs/denom_yolo11n-cls/weights/best.pt)
  CHECK_MODEL_<DENOM>_<SIDE>   e.g. CHECK_MODEL_RS1000_FRONT (default: the 640 px / 100-epoch run of that side)
"""
from __future__ import annotations

import os
from pathlib import Path

from common import RUNS, run_name

DENOM_RUN = "denom_yolo11n-cls"


def _path(env: str, default: Path) -> str:
    p = Path(os.environ.get(env, default))
    if not p.exists():
        raise FileNotFoundError(f"{p} not found (set {env})")
    return str(p)


def load_classifier():
    from ultralytics import YOLO
    model = YOLO(_path("DENOM_MODEL", RUNS / DENOM_RUN / "weights" / "best.pt"))

    def classify(img):
        r = model.predict(img, verbose=False)[0]
        probs = r.probs.data.tolist()
        order = sorted(range(len(probs)), key=lambda i: -probs[i])
        return [(r.names[i], probs[i]) for i in order]
    return classify


def load_checker():
    from ultralytics import YOLO
    cache = {}

    def check(img, denom, side):
        key = (denom, side)
        if key not in cache:
            default = RUNS / run_name(denom, side, "yolov8n-seg", 640, 100) / "weights" / "best.pt"
            cache[key] = YOLO(_path(f"CHECK_MODEL_{denom.upper()}_{side.upper()}", default))
        m = cache[key]
        r = m.predict(img, conf=0.05, verbose=False)[0]
        return [{"cls_name": r.names[int(c)], "conf": float(s), "box": [float(x) for x in b]}
                for c, s, b in zip(r.boxes.cls, r.boxes.conf, r.boxes.xyxyn)]
    return check
