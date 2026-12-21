"""Denomination step 3 (ours, not in the paper) — export the note classifier for the Flutter app.

Writes mobile/assets/models/denom_cls.tflite and the "classifier" block of models.json: the model's classes in
its own order, each with label, value and (for notes we can check for fakes) the denomination key, plus the
vote thresholds. All of it comes from config/features.json -> denomination_classifier. The Rs 1000 front/back
entries written by s07_export.py are left as they are.

Usage:
  python pipeline/d03_denom_export.py                    # LiteRT (what ultralytics_yolo >= 0.8 expects)
  python pipeline/d03_denom_export.py --format tflite    # older plugin versions
"""
from __future__ import annotations

import argparse
import hashlib
import json
import shutil
from pathlib import Path

from common import MOBILE_MODELS as APP_MODELS, RUNS, load_config, write_json

MODEL_ID = "denom_cls"


def asset_name(model_file: Path, ext: str) -> str:
    """denom_cls-<first 8 hex of sha256>.<ext>. The phone app keeps its own copy of each model by file name
    (ultralytics_yolo 0.8.2), so an updated model must get a new name or old installs keep the old model."""
    return f"{MODEL_ID}-{hashlib.sha256(model_file.read_bytes()).hexdigest()[:8]}.{ext}"


def classifier_entry(names: dict[int, str], cfg: dict, fmt: str, imgsz: int, run: str) -> dict:
    """models.json "classifier" block for a model whose classes are `names` (index -> name)."""
    dc = cfg["denomination_classifier"]
    checked = {d["classifier_label"]: k for k, d in cfg["denominations"].items() if d.get("classifier_label")}
    unknown = [n for n in names.values() if n not in dc["classes"]]
    if unknown:
        raise SystemExit(f"model classes {unknown} are not in config denomination_classifier.classes")
    none, multiple = dc.get("none_class", "none"), dc.get("multiple_class", "multiple")
    classes = [{"name": n, "label": dc["classes"][n]["label"], "value": dc["classes"][n]["value"],
                "denom": checked.get(n), "none": n == none, "multiple": n == multiple} for _, n in sorted(names.items())]
    ext = "onnx" if fmt == "onnx" else "tflite"
    return {"id": MODEL_ID, "file": f"assets/models/{MODEL_ID}.{ext}", "format": fmt, "imgsz": imgsz,
            "task": "classify", "min_conf": dc["min_conf"], "window": dc["window"], "votes": dc["votes"],
            "classes": classes, "source_run": run}


def main():
    cfg = load_config()
    dc = cfg["denomination_classifier"]
    ap = argparse.ArgumentParser()
    ap.add_argument("--run", default=dc["run"])
    ap.add_argument("--imgsz", type=int, default=dc["imgsz"])
    ap.add_argument("--format", default="litert", choices=["litert", "tflite", "onnx"])
    a = ap.parse_args()

    from ultralytics import YOLO
    w = RUNS / a.run / "weights" / "best.pt"
    if not w.exists():
        raise SystemExit(f"{w} not found — train first (make denom-train)")
    model = YOLO(str(w))
    entry = classifier_entry(model.names, cfg, a.format, a.imgsz, a.run)  # check classes before exporting
    if a.format == "onnx":
        out = Path(model.export(format="onnx", imgsz=a.imgsz, opset=12, simplify=True))
    else:
        out = Path(model.export(format=a.format, imgsz=a.imgsz, **({"half": True} if a.format == "tflite" else {})))
        if out.is_dir():
            out = next(out.glob("*float16.tflite"), None) or next(out.rglob("*.tflite"))
    ext = Path(entry["file"]).suffix.lstrip(".")
    dst = APP_MODELS / asset_name(out, ext)
    dst.parent.mkdir(parents=True, exist_ok=True)
    for old in APP_MODELS.glob(f"{MODEL_ID}*.{ext}"):  # one classifier in the app at a time
        old.unlink()
    shutil.copy2(out, dst)
    entry["file"] = f"assets/models/{dst.name}"

    reg_path = APP_MODELS / "models.json"
    registry = json.loads(reg_path.read_text()) if reg_path.exists() else {"models": []}
    registry["classifier"] = entry
    write_json(reg_path, registry)
    print(f"{dst}  ({dst.stat().st_size / 1e6:.1f} MB)\nRegistry -> {reg_path}")


if __name__ == "__main__":
    main()
