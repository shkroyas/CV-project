"""NoteCheck API — denomination classifier + Rs 1000 counterfeit check (our extension, not in the paper).

Endpoints
  GET  /health
  POST /classify                 which note is it?          -> denomination, confidence, top 3
  POST /check?side=front|back    counterfeit check (Rs 1000) -> feature detections + GENUINE/FAKE/UNCERTAIN
  POST /analyze                  classify, then run the check if that denomination has counterfeit models

Uploads are decoded in memory (never written to disk, the client's filename is ignored), JPG/PNG only, <= 10 MB.
The verdict is pipeline/common.py::note_verdict, the same rule as the app and the offline evaluation.
Run: make api-run   (models from $NEPALINOTE_WORK, see api/models.py)
"""
from __future__ import annotations

import sys
from pathlib import Path
from typing import Callable, Literal

import cv2
import numpy as np
from fastapi import FastAPI, File, HTTPException, Query, UploadFile

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "pipeline"))
from common import features_for, load_config, note_verdict  # noqa: E402

MAX_BYTES = 10 * 1024 * 1024
ALLOWED_TYPES = {"image/jpeg", "image/png"}

# classifier(img_bgr) -> [(label, conf), ...] best first
# checker(img_bgr, denom_key, side) -> [{"cls_name": str, "conf": float, "box": [x1, y1, x2, y2] (0-1)}, ...]
Classifier = Callable[[np.ndarray], list]
Checker = Callable[[np.ndarray, str, str], list]


async def read_image(file: UploadFile) -> np.ndarray:
    if file.content_type not in ALLOWED_TYPES:
        raise HTTPException(415, "Only JPG and PNG images are accepted")
    data = await file.read(MAX_BYTES + 1)
    if len(data) > MAX_BYTES:
        raise HTTPException(413, "Image larger than 10 MB")
    img = cv2.imdecode(np.frombuffer(data, np.uint8), cv2.IMREAD_COLOR)
    if img is None:
        raise HTTPException(400, "File is not a readable image")
    return img


def create_app(classifier: Classifier | None = None, checker: Checker | None = None,
               cfg: dict | None = None) -> FastAPI:
    cfg = cfg or load_config()
    denoms = cfg["denominations"]
    label_to_key = {d.get("classifier_label"): k for k, d in denoms.items() if d.get("classifier_label")}
    if classifier is None or checker is None:
        from api.models import load_checker, load_classifier
        classifier = classifier or load_classifier()
        checker = checker or load_checker()

    app = FastAPI(title="NoteCheck API",
                  description="Nepali banknote denomination + Rs 1000 counterfeit check. Student prototype, "
                              "not an official check.")

    def classify(img):
        top = classifier(img)[:3]
        label, conf = top[0]
        return {"denomination": label, "confidence": round(float(conf), 4),
                "denom_key": label_to_key.get(label),
                "top": [{"denomination": l, "confidence": round(float(c), 4)} for l, c in top]}

    def check(img, key, side):
        dets = checker(img, key, side)
        v = note_verdict(dets, features_for(key, side, cfg), cfg["decision"])
        return {"denom_key": key, "side": side, "verdict": v["verdict"], "fake_ratio": v["fake_ratio"],
                "features_found": len({d["cls_name"].rpartition("_")[0] for d in dets
                                       if d["conf"] >= cfg["decision"].get("conf_threshold", 0.35)}),
                "features_expected": len(features_for(key, side, cfg)),
                "detections": [{"class": d["cls_name"], "confidence": round(float(d["conf"]), 4),
                                "box": [round(float(x), 4) for x in d.get("box", [])]} for d in dets]}

    @app.get("/health")
    def health():
        return {"status": "ok", "check_denominations": sorted(denoms)}

    @app.post("/classify")
    async def classify_ep(file: UploadFile = File(...)):
        return classify(await read_image(file))

    @app.post("/check")
    async def check_ep(file: UploadFile = File(...), side: Literal["front", "back"] = Query(...),
                       denom: str = Query("rs1000")):
        if denom not in denoms:
            raise HTTPException(404, f"No counterfeit model for {denom}")
        return check(await read_image(file), denom, side)

    @app.post("/analyze")
    async def analyze_ep(file: UploadFile = File(...)):
        img = await read_image(file)
        res = classify(img)
        key = res["denom_key"]
        res["check"] = None
        if key:
            # side unknown: run both side models, keep the one that recognises more of its features
            tries = [check(img, key, s) for s in ("front", "back")]
            res["check"] = max(tries, key=lambda t: (t["features_found"] / max(1, t["features_expected"]),
                                                     sum(d["confidence"] for d in t["detections"])))
        return res

    return app


def app_from_env() -> FastAPI:
    """Factory for uvicorn (--factory): loads the real models (api/models.py)."""
    return create_app()
