"""Step 7 — export trained models for the Flutter app (LiteRT/TFLite, runs on the phone GPU).

Writes mobile/assets/models/<denom>_<side>.tflite and models.json (which side/denomination
each file is, its classes and the verdict thresholds). The Ultralytics Flutter plugin reads
the task and class names from the model's own metadata. Adding Rs 500 later = train rs500
models and run this again; the app lists whatever models.json contains.

Usage:
  python pipeline/s07_export.py --denom rs1000                  # yolov8n-seg runs
  python pipeline/s07_export.py --denom rs1000 --format onnx    # optional extra format
"""
from __future__ import annotations

import argparse
import json
import shutil
from pathlib import Path

from common import MOBILE_MODELS as APP_MODELS, content_name, RUNS, WORK, class_names, features_for, load_config, model_id, run_name, write_json


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--denom", default="rs1000")
    ap.add_argument("--arch", default="yolov8n-seg", help="which trained runs to export (arch stem)")
    ap.add_argument("--imgsz", type=int, default=640, help="also picks the run trained at this size")
    ap.add_argument("--epochs", type=int, default=50, help="picks the run trained for this many epochs")
    ap.add_argument("--format", default="litert", choices=["litert", "tflite", "onnx"],
                    help="litert = what the Ultralytics Flutter plugin >=0.8 expects (needs ultralytics>=8.4.142); "
                         "tflite = older plugin versions")
    ap.add_argument("--aug", default="", choices=["", "robust", "scene", "strong"], help="picks the run trained with this preset")
    ap.add_argument("--int8", action="store_true", help="int8 TFLite (faster on older phones, small accuracy cost)")
    a = ap.parse_args()

    from ultralytics import YOLO
    cfg = load_config()
    reg_path = APP_MODELS / "models.json"
    registry = json.loads(reg_path.read_text()) if reg_path.exists() else {}
    registry["decision"] = cfg["decision"]
    registry["note_aspect"] = cfg.get("note_aspect", 2.13)
    # ours: the app starts the check on this side (phone-like test: back 0.87 vs front 0.70, docs/phone_test.md)
    registry["start_side"] = {k: d["start_side"] for k, d in cfg["denominations"].items() if d.get("start_side")}
    models = {m["id"]: m for m in registry.get("models", [])}

    for side in ("front", "back"):
        run = run_name(a.denom, side, a.arch, a.imgsz, a.epochs, a.aug)
        w = RUNS / run / "weights" / "best.pt"
        if not w.exists():
            print(f"[{side}] {w} not found — skipped")
            continue
        model = YOLO(str(w))
        if a.format == "litert":
            out = Path(model.export(format="litert", imgsz=a.imgsz, nms=None))
            if out.is_dir():
                out = next(out.rglob("*.tflite"))
        elif a.format == "tflite":
            data = str(WORK / a.denom / "yolo" / side / "data.yaml")
            kw = {"int8": True, "data": data} if a.int8 else {"half": True}
            out = Path(model.export(format="tflite", imgsz=a.imgsz, **kw))
            if out.is_dir():  # some versions return the saved_model folder
                pat = "*int8.tflite" if a.int8 else "*float16.tflite"
                out = next(out.glob(pat), None) or next(out.glob("*.tflite"))
        else:
            out = Path(model.export(format="onnx", imgsz=a.imgsz, opset=12, simplify=True))
        mid = model_id(a.denom, side)
        ext = "onnx" if a.format == "onnx" else "tflite"
        for old in APP_MODELS.glob(f"{mid}*.{ext}"):  # one model per side in the app
            old.unlink()
        dst = APP_MODELS / content_name(mid, out, ext)
        dst.parent.mkdir(parents=True, exist_ok=True)
        shutil.copy2(out, dst)
        models[mid] = {
            "id": mid, "denom": a.denom, "label": cfg["denominations"][a.denom]["label"], "side": side,
            "file": f"assets/models/{dst.name}", "format": a.format, "imgsz": a.imgsz,
            "task": "segment" if "seg" in a.arch else "detect",
            "classes": class_names(a.denom, side, cfg), "features": features_for(a.denom, side, cfg),
            "source_run": run,
        }
        print(f"[{side}] {dst}  ({dst.stat().st_size / 1e6:.1f} MB)")
    registry["models"] = sorted(models.values(), key=lambda m: m["id"])
    write_json(reg_path, registry)
    print(f"Registry -> {reg_path}")


if __name__ == "__main__":
    main()
