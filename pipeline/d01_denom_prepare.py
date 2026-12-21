"""Denomination step 1 (ours, not in the paper) — build a YOLO classification dataset from a Roboflow
`folder` export (train/valid/test/<class>/*.jpg), e.g. "money detection" (Roboflow Universe, CC BY 4.0).

Leakage guard: a train image that looks like a valid/test image (256-bit dHash, also mirrored/flipped,
because the export contains flipped copies) is dropped from train, so val/test stay unseen.
Class names come from the export's folders.

Usage:
  python pipeline/d01_denom_prepare.py                       # --src defaults to ../money-detection-data/money-detection
  python pipeline/d01_denom_prepare.py --src /content/money-detection
Output: $DENOM_DATA (default $NEPALINOTE_WORK/denom)/{train,val,test}/<class>/ and manifest.json
"""
from __future__ import annotations

import argparse
import os
import shutil
from collections import Counter
from pathlib import Path

import cv2
import numpy as np

from common import DENOM_DATA, ROOT, list_images, write_json

SPLITS = {"train": "train", "valid": "val", "val": "val", "test": "test"}


def hash_bits(img, size: int = 16) -> np.ndarray:
    """(4, size*size) bool: dHash of the image and its horizontal, vertical and double flips."""
    g = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)
    out = []
    for v in (g, g[:, ::-1], g[::-1, :], g[::-1, ::-1]):
        r = cv2.resize(v, (size + 1, size), interpolation=cv2.INTER_AREA).astype(np.int16)
        out.append((r[:, 1:] > r[:, :-1]).flatten())
    return np.stack(out)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--src", default=os.environ.get("DENOM_SRC", ROOT.parent / "money-detection-data" / "money-detection"))
    ap.add_argument("--dup-dist", type=int, default=30,
                    help="max differing bits (of 256) to count as the same photo; 30 = burst frames of the same note "
                         "(checked by eye on money-detection; no cross-class match up to 30)")
    a = ap.parse_args()
    src, out = Path(a.src), DENOM_DATA
    if not src.exists():
        raise SystemExit(f"{src} not found — download the Roboflow export (format 'folder') first")

    rows = []
    for split_dir in sorted(p for p in src.iterdir() if p.is_dir() and p.name in SPLITS):
        for cls_dir in sorted(p for p in split_dir.iterdir() if p.is_dir()):
            for p in list_images(cls_dir):
                rows.append({"split": SPLITS[split_dir.name], "cls": cls_dir.name, "path": p})
    for r in rows:
        r["bits"] = hash_bits(cv2.imread(str(r["path"])))

    held = [r for r in rows if r["split"] != "train"]
    H = np.stack([r["bits"][0] for r in held]) if held else np.zeros((0, 256), bool)
    removed = Counter()
    for r in rows:
        if r["split"] != "train" or not len(H):
            continue
        d = min(int((H != b).sum(1).min()) for b in r["bits"])
        if d <= a.dup_dist:
            r["drop"] = True
            removed[r["cls"]] += 1

    if out.exists():
        shutil.rmtree(out)
    counts = Counter()
    for r in rows:
        if r.get("drop"):
            continue
        dst = out / r["split"] / r["cls"] / r["path"].name
        dst.parent.mkdir(parents=True, exist_ok=True)
        shutil.copy2(r["path"], dst)
        counts[(r["split"], r["cls"])] += 1

    classes = sorted({r["cls"] for r in rows})
    write_json(out / "manifest.json", {"src": str(src), "classes": classes, "dup_dist": a.dup_dist,
                                       "removed_from_train": dict(removed),
                                       "counts": {f"{s}/{c}": n for (s, c), n in sorted(counts.items())}})
    print(f"{'class':14} train   val  test")
    for c in classes:
        print(f"{c:14} {counts[('train', c)]:5} {counts[('val', c)]:5} {counts[('test', c)]:5}")
    print(f"removed from train: {sum(removed.values())} (look-alikes of val/test images) {dict(removed)}")
    print(f"dataset -> {out}")


if __name__ == "__main__":
    main()
