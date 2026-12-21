"""Denomination step 2 (ours, not in the paper) — train and evaluate the note classifier.

Trains YOLO11n-cls on $DENOM_DATA (default $NEPALINOTE_WORK/denom, from d01_denom_prepare.py), then evaluates on the test split:
top-1 accuracy, per-class accuracy, confusion matrix, and the phone-photo robustness test from s09.

Usage:
  python pipeline/d02_denom_train.py                     # train + eval
  python pipeline/d02_denom_train.py --eval-only
Output: $NEPALINOTE_WORK/notecheck-runs/denom_yolo11n-cls/ and reports/denom.{md,json}
"""
from __future__ import annotations

import argparse
import json
import time
from collections import Counter
from pathlib import Path

import cv2

from common import DENOM_DATA, RUNS, WORK, write_json
from s05_train import start_wandb
from s09_robustness import CORRUPTIONS, corrupt

RUN = "denom_yolo11n-cls"


def train(a):
    from ultralytics import YOLO
    wb = start_wandb(RUN)
    t0 = time.time()
    try:
        model = YOLO(a.arch)
        model.train(data=str(DENOM_DATA), epochs=a.epochs, imgsz=a.imgsz, batch=a.batch, device=a.device,
                    project=str(RUNS), name=RUN, exist_ok=True, seed=42, patience=0, plots=True,
                    # phone photos: mild colour jitter (note colour is the main cue), more light/tilt variation
                    hsv_h=0.005, hsv_s=0.3, hsv_v=0.5, degrees=15.0, fliplr=0.5, erasing=0.2)
    finally:
        if wb:
            wb.finish()
    print(f"trained in {(time.time() - t0) / 60:.1f} min")


def evaluate(weights: Path) -> dict:
    from ultralytics import YOLO
    model = YOLO(str(weights))
    names = model.names
    test = sorted((DENOM_DATA / "test").glob("*/*"))
    res = {"weights": str(weights), "n_test": len(test), "per_corruption": {}}
    for kind in CORRUPTIONS:
        cm = Counter()
        for p in test:
            img = corrupt(cv2.imread(str(p)), kind)
            r = model.predict(img, verbose=False)[0]
            cm[(p.parent.name, names[int(r.probs.top1)])] += 1
        n = sum(cm.values())
        acc = sum(v for (t, pr), v in cm.items() if t == pr) / n
        res["per_corruption"][kind] = round(acc, 4)
        if kind == "clean":
            res["top1"] = round(acc, 4)
            classes = sorted({t for t, _ in cm})
            res["per_class"] = {c: round(cm[(c, c)] / max(1, sum(v for (t, _), v in cm.items() if t == c)), 4)
                                for c in classes}
            res["confusions"] = sorted(([t, pr, v] for (t, pr), v in cm.items() if t != pr), key=lambda x: -x[2])[:10]
        print(f"{kind:12} top-1 {acc:.3f}")
    return res


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--arch", default="yolo11n-cls.pt")
    ap.add_argument("--epochs", type=int, default=30)
    ap.add_argument("--imgsz", type=int, default=224)
    ap.add_argument("--batch", type=int, default=64, help="64 fits a 6 GB laptop GPU at 224 px")
    ap.add_argument("--device", default=None)
    ap.add_argument("--eval-only", action="store_true")
    a = ap.parse_args()
    if not (DENOM_DATA / "train").exists():
        raise SystemExit("run d01_denom_prepare.py first")
    if not a.eval_only:
        train(a)
    res = evaluate(RUNS / RUN / "weights" / "best.pt")
    res.update({"arch": a.arch, "epochs": a.epochs, "imgsz": a.imgsz,
                "dataset": json.loads((DENOM_DATA / "manifest.json").read_text())["counts"]})
    reports = WORK / "reports"
    write_json(reports / "denom.json", res)
    lines = [f"Denomination classifier ({a.arch}, {a.imgsz} px, {a.epochs} epochs) — test top-1 **{res['top1']:.3f}** "
             f"on {res['n_test']} images. Ours, not in the paper.", "",
             "| class | accuracy |", "|---|---|"] + [f"| {c} | {v:.3f} |" for c, v in res["per_class"].items()]
    lines += ["", "Most frequent confusions (true → predicted, count): "
              + ", ".join(f"{t}→{p} ({n})" for t, p, n in res["confusions"]) or "none", "",
              "| " + " | ".join(CORRUPTIONS) + " |", "|" + "---|" * len(CORRUPTIONS),
              "| " + " | ".join(f"{res['per_corruption'][k]:.3f}" for k in CORRUPTIONS) + " |"]
    (reports / "denom.md").write_text("\n".join(lines) + "\n")
    print("\n".join(lines))


if __name__ == "__main__":
    main()
