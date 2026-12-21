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

from common import DENOM_DATA, RUNS, WORK, load_config, write_json
from s05_train import start_wandb
from s09_robustness import CORRUPTIONS, corrupt



def train(a):
    from ultralytics import YOLO
    wb = start_wandb(a.run)
    t0 = time.time()
    try:
        model = YOLO(a.arch)
        model.train(data=str(DENOM_DATA), epochs=a.epochs, imgsz=a.imgsz, batch=a.batch, device=a.device,
                    project=str(RUNS), name=a.run, exist_ok=True, seed=42, patience=0, plots=True,
                    # phone photos: mild colour jitter (note colour is the main cue), more light/tilt variation
                    hsv_h=0.005, hsv_s=0.3, hsv_v=0.5, degrees=15.0, fliplr=0.5, erasing=0.2)
    finally:
        if wb:
            wb.finish()
    print(f"trained in {(time.time() - t0) / 60:.1f} min")


def subset_metrics(model, test: list[Path], none: str = "none") -> dict:
    """Own phone photos (phone_*) on their own, and how often 'no note' and real notes get mixed up."""
    names = model.names
    pred = {p: names[int(model.predict(cv2.imread(str(p)), verbose=False)[0].probs.top1)] for p in test}
    out = {}
    phone = [p for p in test if p.name.startswith("phone_")]
    if phone:
        out["phone_n"] = len(phone)
        out["phone_top1"] = round(sum(pred[p] == p.parent.name for p in phone) / len(phone), 4)
        cls = sorted({p.parent.name for p in phone})
        out["phone_per_class"] = {c: f"{sum(pred[p] == c for p in phone if p.parent.name == c)}/"
                                     f"{sum(p.parent.name == c for p in phone)}" for c in cls}
    nones = [p for p in test if p.parent.name == none]
    notes = [p for p in test if p.parent.name != none]
    if nones:
        out["none_read_as_note"] = f"{sum(pred[p] != none for p in nones)}/{len(nones)}"
    if notes and any(n == none for n in names.values()):
        out["note_read_as_none"] = f"{sum(pred[p] == none for p in notes)}/{len(notes)}"
    return out


def evaluate(weights: Path) -> dict:
    from ultralytics import YOLO
    model = YOLO(str(weights))
    names = model.names
    test = sorted((DENOM_DATA / "test").glob("*/*"))
    res = {"weights": str(weights), "n_test": len(test), "per_corruption": {}}
    res.update(subset_metrics(model, test))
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
    ap.add_argument("--run", default=load_config()["denomination_classifier"]["run"], help="run folder / W&B name")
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
    res = evaluate(RUNS / a.run / "weights" / "best.pt")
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
    if "phone_n" in res:
        lines += ["", f"**Own phone photos** (test split, {res['phone_n']} photos): top-1 **{res['phone_top1']:.3f}** — "
                  + ", ".join(f"{c} {v}" for c, v in res["phone_per_class"].items())]
    for k in ("none_read_as_note", "note_read_as_none"):
        if k in res:
            lines.append(f"{k.replace('_', ' ')}: {res[k]}")
    (reports / "denom.md").write_text("\n".join(lines) + "\n")
    print("\n".join(lines))


if __name__ == "__main__":
    main()
