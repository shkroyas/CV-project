"""Step 10 (ours, not in the paper) — phone-like scenes for the genuine/fake models, and their evaluation.

Why: the front/back models are trained and tested on tightly cropped, upright notes (step 2). In the app they see
the whole camera frame: the note smaller, tilted, sometimes upside down, on a table, in other light. This step
pastes every cropped note — with its feature polygons — onto background photos in a portrait phone frame:
  - note width 35–90 % of the frame, rotated ±20°, upside down with p = 0.25, small perspective tilt;
  - brightness/contrast/colour-temperature changes, sometimes blur, noise and JPEG.
Train scenes use train notes + --bg-train photos, test scenes use test notes + --bg-test photos (kept apart).

Usage:
  python pipeline/s10_scenes.py --bg-train /content/imagenette2-160/train --bg-test /content/imagenette2-160/val
  python pipeline/s10_scenes.py --eval rs1000_front_yolov8n-seg-e100 rs1000_back_yolov8n-seg-e100 ...
Output: $NEPALINOTE_WORK/<denom>/yolo_scene/<side>/ (scenes), yolo_mix/<side>/data.yaml (cropped + scenes, for
`s05_train.py --aug scene`), reports/scenes_<denom>.{md,json} (with --eval).
"""
from __future__ import annotations

import argparse
import json
import shutil
from pathlib import Path

import cv2
import numpy as np

from common import IMG_EXT, RUNS, WORK, class_names, features_for, load_config, write_json

OUT_WH = (720, 960)  # portrait 3:4, like a phone camera frame


def make_scene(note: np.ndarray, polys: list[tuple[int, np.ndarray]], bg: np.ndarray, rng: np.random.Generator,
               out_wh=OUT_WH, scale=(0.35, 0.9), max_rot=20.0, p180=0.25, persp=0.06, photometric=True):
    """Paste `note` (H x W x 3) onto `bg` in a phone-like pose. polys: [(cls, Nx2 note-pixel points)].
    Returns (image, [(cls, Nx2 points normalised to the output frame)]). Always draws the same random numbers."""
    W, H = out_wh
    h, w = note.shape[:2]
    u, ang, flip, cx, cy = rng.uniform(*scale), rng.uniform(-max_rot, max_rot), rng.random() < p180, \
        rng.random(), rng.random()
    jit = rng.uniform(-persp, persp, (4, 2))
    # background: cover the frame, random crop
    s = max(W / bg.shape[1], H / bg.shape[0])
    big = cv2.resize(bg, (int(np.ceil(bg.shape[1] * s)), int(np.ceil(bg.shape[0] * s))))
    ox = int(rng.integers(0, big.shape[1] - W + 1))
    oy = int(rng.integers(0, big.shape[0] - H + 1))
    canvas = big[oy:oy + H, ox:ox + W].copy()

    src = np.float32([[0, 0], [w, 0], [w, h], [0, h]])
    a = np.deg2rad(ang + (180.0 if flip else 0.0))
    R = np.array([[np.cos(a), -np.sin(a)], [np.sin(a), np.cos(a)]])
    tw = u * W
    while True:  # shrink until the posed note fits inside the frame
        th = tw * h / w
        rect = np.array([[-tw / 2, -th / 2], [tw / 2, -th / 2], [tw / 2, th / 2], [-tw / 2, th / 2]])
        rect = rect + jit * np.array([tw, th])
        quad = rect @ R.T
        span = quad.max(0) - quad.min(0)
        if span[0] <= W * 0.98 and span[1] <= H * 0.98:
            break
        tw *= 0.9
    lo = -quad.min(0) + 1
    hi = np.array([W, H]) - quad.max(0) - 1
    centre = lo + np.array([cx, cy]) * (hi - lo)
    dst = np.float32(quad + centre)
    M = cv2.getPerspectiveTransform(src, dst)
    warped = cv2.warpPerspective(note, M, (W, H), flags=cv2.INTER_LINEAR)
    mask = cv2.warpPerspective(np.full((h, w), 255, np.uint8), M, (W, H), flags=cv2.INTER_NEAREST)
    canvas[mask > 0] = warped[mask > 0]

    labels = []
    for c, pts in polys:
        p = cv2.perspectiveTransform(pts.reshape(-1, 1, 2).astype(np.float32), M).reshape(-1, 2)
        labels.append((c, np.clip(p / np.array([W, H], np.float32), 0, 1)))

    if photometric:
        img = canvas.astype(np.float32)
        img = img * rng.uniform(0.6, 1.3) + rng.uniform(-30, 30)                       # brightness / contrast
        img = img * np.array([rng.uniform(0.85, 1.15), 1.0, rng.uniform(0.85, 1.15)])  # colour temperature (BGR)
        if rng.random() < 0.3:
            k = int(rng.choice([3, 5, 7]))
            img = cv2.GaussianBlur(img, (k, k), 0)
        if rng.random() < 0.3:
            img = img + rng.normal(0, rng.uniform(3, 10), img.shape)
        canvas = np.clip(img, 0, 255).astype(np.uint8)
        if rng.random() < 0.4:
            ok, buf = cv2.imencode(".jpg", canvas, [cv2.IMWRITE_JPEG_QUALITY, int(rng.integers(40, 90))])
            canvas = cv2.imdecode(buf, cv2.IMREAD_COLOR)
    return canvas, labels


def read_polys(label_file: Path, w: int, h: int) -> list[tuple[int, np.ndarray]]:
    out = []
    for line in label_file.read_text().split("\n"):
        v = line.split()
        if len(v) >= 7:
            out.append((int(v[0]), np.array(v[1:], np.float32).reshape(-1, 2) * (w, h)))
    return out


def backgrounds(d: Path) -> list[Path]:
    return sorted(p for p in Path(d).rglob("*") if p.suffix.lower() in IMG_EXT)


def build(denom: str, side: str, bg_train: Path, bg_test: Path, per_note: int, seed: int) -> None:
    src = WORK / denom / "yolo" / side
    out = WORK / denom / "yolo_scene" / side
    if out.exists():
        shutil.rmtree(out)
    rng = np.random.default_rng(seed)
    bgs = {"train": backgrounds(bg_train), "val": backgrounds(bg_train), "test": backgrounds(bg_test)}
    for split in ("train", "val", "test"):
        if not bgs[split]:
            raise SystemExit(f"no background photos for {split}")
        (out / "images" / split).mkdir(parents=True)
        (out / "labels" / split).mkdir(parents=True)
        n = 1 if split == "val" else per_note
        count = 0
        for p in sorted((src / "images" / split).glob("*")):
            note = cv2.imread(str(p))
            lf = src / "labels" / split / f"{p.stem}.txt"
            if note is None or not lf.exists():
                continue
            polys = read_polys(lf, note.shape[1], note.shape[0])
            for k in range(n):
                bg = cv2.imread(str(bgs[split][int(rng.integers(len(bgs[split])))]))
                img, labels = make_scene(note, polys, bg, rng)
                stem = f"{p.stem}_s{k}"
                cv2.imwrite(str(out / "images" / split / f"{stem}.jpg"), img, [cv2.IMWRITE_JPEG_QUALITY, 92])
                (out / "labels" / split / f"{stem}.txt").write_text(
                    "".join(f"{c} " + " ".join(f"{x:.6f}" for x in pts.flatten()) + "\n" for c, pts in labels))
                count += 1
        print(f"[{side}] {split}: {count} scenes")
    names = [ln for ln in (src / "data.yaml").read_text().splitlines() if ln.startswith("  ") or ln.startswith("names")]
    (out / "data.yaml").write_text(f"path: {out}\ntrain: images/train\nval: images/val\ntest: images/test\n"
                                   + "\n".join(names) + "\n")
    mix = WORK / denom / "yolo_mix" / side
    mix.mkdir(parents=True, exist_ok=True)
    (mix / "data.yaml").write_text(
        f"train:\n  - {src}/images/train\n  - {out}/images/train\n"
        f"val:\n  - {src}/images/val\n  - {out}/images/val\n"
        f"test: {out}/images/test\n" + "\n".join(names) + "\n")
    print(f"[{side}] scenes -> {out}\n[{side}] cropped + scenes -> {mix / 'data.yaml'}")


def evaluate(denom: str, runs: list[str]) -> None:
    from ultralytics import YOLO
    from s09_robustness import score
    cfg = load_config()
    dec = cfg["decision"]
    res = {}
    for rn in runs:
        w = RUNS / rn / "weights" / "best.pt"
        side = "front" if "_front_" in rn else "back"
        if not w.exists():
            print(f"{rn}: no weights — skipped")
            continue
        model = YOLO(str(w))
        names, feats = class_names(denom, side, cfg), features_for(denom, side, cfg)
        res[rn] = {split: score(model, sorted((WORK / denom / d / side / "images" / "test").glob("*")),
                                names, feats, dec)
                   for split, d in (("cropped", "yolo"), ("phone_like", "yolo_scene"))}
        print(rn, {k: round(v["note_acc"], 3) for k, v in res[rn].items()})
    f = lambda x: "–" if x is None else f"{x:.2f}"
    lines = ["Note-level accuracy on cropped test notes vs phone-like test scenes (ours, not in the paper).",
             "Cells: accuracy (fake caught / genuine flagged fake / uncertain).", "",
             "| run | cropped test | phone-like test |", "|---|---|---|"]
    for rn, r in res.items():
        lines.append(f"| {rn} | " + " | ".join(
            f"{f(r[k]['note_acc'])} ({f(r[k]['fake_caught'])} / {f(r[k]['genuine_flagged_fake'])} / "
            f"{f(r[k]['uncertain'])})" for k in ("cropped", "phone_like")) + " |")
    reports = WORK / "reports"
    write_json(reports / f"scenes_{denom}.json", res)
    (reports / f"scenes_{denom}.md").write_text("\n".join(lines) + "\n")
    print("\n".join(lines))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--denom", default="rs1000")
    ap.add_argument("--sides", nargs="+", default=["front", "back"])
    ap.add_argument("--bg-train", type=Path, help="background photos for train/val scenes")
    ap.add_argument("--bg-test", type=Path, help="other background photos for test scenes")
    ap.add_argument("--per-note", type=int, default=3, help="scenes per train/test note (val: 1)")
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--eval", nargs="*", metavar="RUN", help="evaluate these runs on cropped + phone-like test")
    a = ap.parse_args()
    if a.eval is not None:
        evaluate(a.denom, a.eval)
        return
    if not (a.bg_train and a.bg_test):
        raise SystemExit("--bg-train and --bg-test are needed to build scenes")
    for side in a.sides:
        build(a.denom, side, a.bg_train, a.bg_test, a.per_note, a.seed)


if __name__ == "__main__":
    main()
