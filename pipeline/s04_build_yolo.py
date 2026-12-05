"""Step 4 — convert VIA polygons into a YOLOv8-seg dataset, one per side
(the paper trains two models: front and back).

Class = <feature>_<genuine|fake>. You only label the *feature* in VIA; the
authenticity is taken from the dataset folder (Genuine/Fake), so annotators
never have to decide whether a region is fake.

Annotation precedence per image: reference_annotated > review_done > auto_all.
Images flagged for review and not reviewed are left out (use --include-flagged
to keep their automatic polygons instead).

Usage:
  python pipeline/s04_build_yolo.py --denom rs1000
"""
from __future__ import annotations

import argparse
import csv
import shutil
from collections import Counter
from pathlib import Path

import cv2

from common import WORK, class_names, features_for, load_config
from s03_annotate import read_via


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--denom", default="rs1000")
    ap.add_argument("--include-flagged", action="store_true")
    a = ap.parse_args()

    cfg = load_config()
    rows = list(csv.DictReader(open(WORK / a.denom / "manifest.csv", encoding="utf-8")))
    for side in ("front", "back"):
        ann_dir = WORK / a.denom / "annotate" / side
        layers = ["auto_all.via.json", "review_done.json", "reference_annotated.json"]
        if a.include_flagged:
            layers.insert(0, "review.via.json")
        ann = {}
        for name in layers:                       # later layers override earlier ones
            if (ann_dir / name).exists():
                ann.update(read_via(ann_dir / name))
        if not ann:
            print(f"[{side}] no annotations found in {ann_dir} — skipped")
            continue
        names = class_names(a.denom, side, cfg)
        idx = {n: i for i, n in enumerate(names)}
        feats = set(features_for(a.denom, side, cfg))
        out = WORK / a.denom / "yolo" / side
        if out.exists():
            shutil.rmtree(out)
        stats, missing, unknown = Counter(), 0, Counter()
        for r in rows:
            if r["side"] != side:
                continue
            p = Path(r["image"])
            regs = ann.get(p.name)
            if regs is None:
                missing += 1
                continue
            h, w = int(r.get("ih") or 0), int(r.get("iw") or 0)
            if not h or not w:
                h, w = cv2.imread(str(p)).shape[:2]
            lines = []
            for reg in regs:
                if reg["feature"] not in feats:
                    unknown[reg["feature"]] += 1
                    continue
                c = idx[f"{reg['feature']}_{r['auth']}"]
                coords = " ".join(f"{min(max(x / w, 0), 1):.6f} {min(max(y / h, 0), 1):.6f}"
                                  for x, y in reg["points"])
                lines.append(f"{c} {coords}")
            split = r["split"]
            (out / "images" / split).mkdir(parents=True, exist_ok=True)
            (out / "labels" / split).mkdir(parents=True, exist_ok=True)
            shutil.copy2(p, out / "images" / split / p.name)
            (out / "labels" / split / f"{p.stem}.txt").write_text("\n".join(lines) + ("\n" if lines else ""))
            stats[(split, r["auth"])] += 1
        yaml = [f"path: {out.resolve()}", "train: images/train", "val: images/val", "test: images/test", "names:"]
        yaml += [f"  {i}: {n}" for i, n in enumerate(names)]
        (out / "data.yaml").write_text("\n".join(yaml) + "\n")
        print(f"[{side}] {dict(sorted(stats.items()))}  not annotated/left out: {missing}")
        if unknown:
            print(f"        ignored unknown feature labels: {dict(unknown)}")
        print(f"        dataset -> {out / 'data.yaml'}")


if __name__ == "__main__":
    main()
