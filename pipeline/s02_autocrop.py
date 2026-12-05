"""Step 2 — automatic cropping of the note (paper's Algorithm 1).

Algorithm 1 (Giri et al., 2024): convert image I and template T to grayscale,
compute normalised cross-correlation R(x, y) (mean-subtracted, i.e. OpenCV
TM_CCOEFF_NORMED), take argmax, crop I to the template-sized box at that point.

Our additions (so it works on phone photos without manual work):
  * multi-scale search (the paper assumes the template has the right size)
  * automatic template: the largest note-shaped contour of one genuine image
  * images that are already tightly cropped are detected and just copied
  * every crop gets an NCC score; low scores are listed for a quick check
  * a contact sheet per side to eyeball the result in seconds

Usage:
  python pipeline/s02_autocrop.py --denom rs1000            # auto mode
  python pipeline/s02_autocrop.py --denom rs1000 --mode copy  # skip cropping
  python pipeline/s02_autocrop.py --denom rs1000 --template-front t.jpg --template-back t2.jpg
"""
from __future__ import annotations

import argparse
import csv

import cv2
import numpy as np

from common import WORK, load_config

WORK_SIDE = 900  # long side used for matching (speed)


def largest_note_box(img, aspect: float):
    """Bounding box of the largest roughly note-shaped contour, or None."""
    h, w = img.shape[:2]
    s = WORK_SIDE / max(h, w)
    small = cv2.resize(img, None, fx=s, fy=s, interpolation=cv2.INTER_AREA)
    g = cv2.GaussianBlur(cv2.cvtColor(small, cv2.COLOR_BGR2GRAY), (5, 5), 0)
    edges = cv2.dilate(cv2.Canny(g, 30, 100), np.ones((5, 5), np.uint8), iterations=2)
    cnts, _ = cv2.findContours(edges, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    best = None
    for c in cnts:
        x, y, bw, bh = cv2.boundingRect(c)
        if bw * bh < 0.15 * small.shape[0] * small.shape[1]:
            continue
        r = max(bw, bh) / max(1, min(bw, bh))
        if abs(r - aspect) / aspect > 0.35:
            continue
        if best is None or bw * bh > best[2] * best[3]:
            best = (x, y, bw, bh)
    if best is None:
        return None
    x, y, bw, bh = best
    return int(x / s), int(y / s), int(bw / s), int(bh / s)


def already_cropped(img, aspect: float) -> bool:
    h, w = img.shape[:2]
    r = max(w, h) / min(w, h)
    if abs(r - aspect) / aspect > 0.15:
        return False
    box = largest_note_box(img, aspect)
    return box is None or box[2] * box[3] > 0.80 * w * h


def ncc_crop(img, tmpl, scales=np.linspace(0.30, 1.0, 15)):
    """Algorithm 1 with a multi-scale loop. Returns (box, score).
    `scales` = fraction of the image width the note may occupy."""
    h, w = img.shape[:2]
    s = WORK_SIDE / max(h, w)
    Ig = cv2.cvtColor(cv2.resize(img, None, fx=s, fy=s, interpolation=cv2.INTER_AREA), cv2.COLOR_BGR2GRAY)
    Tg0 = cv2.cvtColor(tmpl, cv2.COLOR_BGR2GRAY)
    best = (None, -1.0)
    for sc in scales:
        tw = int(Ig.shape[1] * sc)
        th = int(tw * Tg0.shape[0] / Tg0.shape[1])
        if th > Ig.shape[0] or tw < 40 or th < 20:
            continue
        Tg = cv2.resize(Tg0, (tw, th), interpolation=cv2.INTER_AREA)
        R = cv2.matchTemplate(Ig, Tg, cv2.TM_CCOEFF_NORMED)        # step 3
        _, mx, _, loc = cv2.minMaxLoc(R)                             # step 4
        if mx > best[1]:
            best = ((loc[0], loc[1], tw, th), mx)                    # step 5
    if best[0] is None:
        return None, 0.0
    x, y, tw, th = best[0]
    return (int(x / s), int(y / s), int(tw / s), int(th / s)), float(best[1])


def contact_sheet(paths, out, cols=8, cell=(240, 112)):
    tiles = []
    for p in paths[: cols * 6]:
        im = cv2.imread(str(p))
        if im is None:
            continue
        tiles.append(cv2.resize(im, cell))
    if not tiles:
        return
    while len(tiles) % cols:
        tiles.append(np.zeros_like(tiles[0]))
    rows = [np.hstack(tiles[i:i + cols]) for i in range(0, len(tiles), cols)]
    cv2.imwrite(str(out), np.vstack(rows))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--denom", default="rs1000")
    ap.add_argument("--mode", choices=["auto", "crop", "copy"], default="auto")
    ap.add_argument("--template-front")
    ap.add_argument("--template-back")
    ap.add_argument("--max-side", type=int, default=1280, help="resize saved crops (saves space, speeds training)")
    ap.add_argument("--flag-below", type=float, default=0.35, help="NCC score below which a crop is flagged")
    a = ap.parse_args()

    cfg = load_config()
    aspect = cfg.get("note_aspect", 2.13)
    base = WORK / a.denom
    man = base / "manifest.csv"
    rows = list(csv.DictReader(open(man, encoding="utf-8")))
    if not rows:
        raise SystemExit("Empty manifest — run s01_prepare.py first")

    templates = {}
    for side in ("front", "back"):
        given = getattr(a, f"template_{side}")
        if given:
            templates[side] = cv2.imread(given)
            continue
        for r in rows:
            if r["side"] == side and r["auth"] == "genuine" and r["split"] == "train":
                img = cv2.imread(r["src"])
                box = largest_note_box(img, aspect)
                x, y, w, h = box if box else (0, 0, img.shape[1], img.shape[0])
                templates[side] = img[y:y + h, x:x + w]
                break
    for side, t in templates.items():
        cv2.imwrite(str(base / f"template_{side}.jpg"), t)

    flagged, stats = [], {"copied": 0, "cropped": 0}
    for r in rows:
        img = cv2.imread(r["src"])
        mode = a.mode
        if mode == "auto":
            mode = "copy" if already_cropped(img, aspect) else "crop"
        score = 1.0
        if mode == "crop" and r["side"] in templates:
            box, score = ncc_crop(img, templates[r["side"]])
            if box:
                x, y, w, h = box
                img = img[y:y + h, x:x + w]                          # step 6
            stats["cropped"] += 1
        else:
            stats["copied"] += 1
        if img.shape[0] > img.shape[1]:
            img = cv2.rotate(img, cv2.ROTATE_90_CLOCKWISE)          # notes are landscape
        s = a.max_side / max(img.shape[:2])
        if s < 1:
            img = cv2.resize(img, None, fx=s, fy=s, interpolation=cv2.INTER_AREA)
        out = base / "images" / r["side"] / f"{r['id']}.jpg"
        out.parent.mkdir(parents=True, exist_ok=True)
        cv2.imwrite(str(out), img, [cv2.IMWRITE_JPEG_QUALITY, 92])   # step 7
        r["image"], r["crop_score"], r["iw"], r["ih"] = str(out), f"{score:.3f}", img.shape[1], img.shape[0]
        if score < a.flag_below:
            flagged.append((r["id"], score))

    fields = list(rows[0].keys())
    with open(man, "w", newline="", encoding="utf-8") as f:
        wr = csv.DictWriter(f, fieldnames=fields)
        wr.writeheader()
        wr.writerows(rows)
    for side in ("front", "back"):
        imgs = [r["image"] for r in rows if r["side"] == side]
        contact_sheet(imgs, base / f"autocrop_preview_{side}.jpg")
    print(f"Done: {stats}. Previews: {base}/autocrop_preview_*.jpg")
    if flagged:
        print(f"{len(flagged)} crops scored below {a.flag_below} — glance at them:")
        for i, s in flagged[:20]:
            print(f"  {i}  score={s:.2f}")


if __name__ == "__main__":
    main()
