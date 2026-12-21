"""Denomination step 1 (ours, not in the paper) — build a YOLO classification dataset from a Roboflow
`folder` export (train/valid/test/<class>/*.jpg), e.g. "money detection" (Roboflow Universe, CC BY 4.0).

Leakage guard: a train image that looks like a valid/test image (256-bit dHash, also mirrored/flipped,
because the export contains flipped copies) is dropped from train, so val/test stay unseen.
Class names come from the export's folders.

Optional (ours): --extra DIR adds own phone photos from DIR/<class>/*.jpg (a "none" folder = no note in view),
split per class in shooting order (file name) 60/15/25 into train/val/test, so test has real phone photos.
--negatives DIR adds generic photos that are not notes (e.g. Imagenette) as class "none", train/val only.
Both are stretched to 640x640 like the Roboflow export and prefixed phone_ / neg_.
--multiple N adds N collages of 2-3 notes (same split) on a negative or plain background as class "multiple",
so the app can say "multiple notes" instead of guessing one value (val N/10, test N/5).

Usage:
  python pipeline/d01_denom_prepare.py                       # --src defaults to ../money-detection-data/money-detection
  python pipeline/d01_denom_prepare.py --src /content/money-detection
Output: $DENOM_DATA (default $NEPALINOTE_WORK/denom)/{train,val,test}/<class>/ and manifest.json
"""
from __future__ import annotations

import argparse
import os
import random
import shutil
from collections import Counter
from pathlib import Path

import cv2
import numpy as np

from common import DENOM_DATA, IMG_EXT, ROOT, list_images, write_json

SPLITS = {"train": "train", "valid": "val", "val": "val", "test": "test"}


def hash_bits(img, size: int = 16) -> np.ndarray:
    """(4, size*size) bool: dHash of the image and its horizontal, vertical and double flips."""
    g = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)
    out = []
    for v in (g, g[:, ::-1], g[::-1, :], g[::-1, ::-1]):
        r = cv2.resize(v, (size + 1, size), interpolation=cv2.INTER_AREA).astype(np.int16)
        out.append((r[:, 1:] > r[:, :-1]).flatten())
    return np.stack(out)


def split_in_order(paths: list[Path]) -> list[tuple[Path, str]]:
    """Shooting order 60/15/25 -> train/val/test (photos next to each other stay in the same split)."""
    paths = sorted(paths, key=lambda p: p.name)
    n = len(paths)
    n_train = int(0.6 * n)
    n_val = max(1, int(0.15 * n)) if n >= 3 else 0
    return [(p, "train" if i < n_train else "val" if i < n_train + n_val else "test") for i, p in enumerate(paths)]


def collages(pool: list[Path], bgs: list[Path], n: int, seed: int, size: int = 640):
    """n images with 2-3 different note photos each, scaled 35-60 %, at random places (may overlap)."""
    rng = random.Random(seed)
    for _ in range(n):
        if bgs:
            canvas = cv2.resize(cv2.imread(str(rng.choice(bgs))), (size, size))
        else:
            canvas = np.full((size, size, 3), rng.randint(60, 200), np.uint8)
        k = rng.choice((2, 2, 3))
        for p in (rng.sample(pool, k) if len(pool) >= k else rng.choices(pool, k=k)):
            s = int(size * rng.uniform(0.35, 0.6))
            note = cv2.resize(cv2.imread(str(p)), (s, s))
            x, y = rng.randint(0, size - s), rng.randint(0, size - s)
            canvas[y:y + s, x:x + s] = note
        yield canvas


def extra_rows(a) -> list[dict]:
    rows = []
    for d in map(Path, a.extra):
        for cls_dir in sorted(p for p in d.iterdir() if p.is_dir()):
            for p, split in split_in_order(list_images(cls_dir)):
                rows.append({"split": split, "cls": cls_dir.name, "path": p, "name": f"phone_{p.stem}.jpg"})
    negs = sorted(p for d in map(Path, a.negatives) for p in Path(d).rglob("*") if p.suffix.lower() in IMG_EXT)
    if len(negs) > a.neg_max:
        negs = sorted(random.Random(42).sample(negs, a.neg_max))
    n_val = max(1, len(negs) // 10) if negs else 0
    for i, p in enumerate(negs):
        rows.append({"split": "val" if i < n_val else "train", "cls": "none", "path": p,
                     "name": f"neg_{p.parent.name}_{p.stem}.jpg"})
    return rows


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--src", default=os.environ.get("DENOM_SRC", ROOT.parent / "money-detection-data" / "money-detection"))
    ap.add_argument("--dup-dist", type=int, default=30,
                    help="max differing bits (of 256) to count as the same photo; 30 = burst frames of the same note "
                         "(checked by eye on money-detection; no cross-class match up to 30)")
    ap.add_argument("--extra", action="append", default=[], help="own photos: DIR/<class>/*.jpg (repeatable)")
    ap.add_argument("--negatives", action="append", default=[], help="non-note photos for class 'none' (repeatable)")
    ap.add_argument("--multiple", type=int, default=0, help="N train collages of 2-3 notes, class 'multiple'")
    ap.add_argument("--neg-max", type=int, default=2000, help="at most this many negatives (random, seed 42)")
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

    for r in extra_rows(a):
        img = cv2.resize(cv2.imread(str(r["path"])), (640, 640), interpolation=cv2.INTER_AREA)
        dst = out / r["split"] / r["cls"] / r["name"]
        dst.parent.mkdir(parents=True, exist_ok=True)
        cv2.imwrite(str(dst), img)
        counts[(r["split"], r["cls"])] += 1
        rows.append(r)

    if a.multiple:
        kept = [r for r in rows if not r.get("drop") and r["cls"] not in ("none", "multiple") and "name" not in r]
        negs = [r["path"] for r in rows if r["cls"] == "none"]
        for split, n in (("train", a.multiple), ("val", max(1, a.multiple // 10)), ("test", max(1, a.multiple // 5))):
            pool = [r["path"] for r in kept if r["split"] == split]
            if not pool:
                continue
            for i, img in enumerate(collages(pool, negs, n, seed=hash(split) % 1000)):
                dst = out / split / "multiple" / f"multi_{split}_{i:05d}.jpg"
                dst.parent.mkdir(parents=True, exist_ok=True)
                cv2.imwrite(str(dst), img)
                counts[(split, "multiple")] += 1
        rows.append({"split": "train", "cls": "multiple"})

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
