"""Step 8 — figures for the report/slides: test images with predicted masks,
feature labels and the note-level verdict stamped on top, plus a grid.

Usage:
  python pipeline/s08_visualize.py --denom rs1000 --n 12
"""
from __future__ import annotations

import argparse
from pathlib import Path

import cv2
import numpy as np

from common import RUNS, WORK, class_names, features_for, load_config, note_verdict, run_name

COLORS = {"GENUINE": (60, 180, 75), "FAKE": (40, 40, 230), "UNCERTAIN": (0, 190, 255)}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--denom", default="rs1000")
    ap.add_argument("--arch", default="yolov8n-seg")
    ap.add_argument("--imgsz", type=int, default=640, help="picks the run trained at this size")
    ap.add_argument("--epochs", type=int, default=50, help="picks the run trained for this many epochs")
    ap.add_argument("--n", type=int, default=12)
    a = ap.parse_args()
    from ultralytics import YOLO
    cfg = load_config()
    out = WORK / "figures"
    out.mkdir(parents=True, exist_ok=True)
    for side in ("front", "back"):
        w = RUNS / run_name(a.denom, side, a.arch, a.imgsz, a.epochs) / "weights" / "best.pt"
        if not w.exists():
            continue
        names = class_names(a.denom, side, cfg)
        imgs = sorted((WORK / a.denom / "yolo" / side / "images" / "test").glob("*"))
        # half genuine, half fake
        pick = [p for p in imgs if "_genuine_" in p.name][: a.n // 2] + [p for p in imgs if "_fake_" in p.name][: a.n // 2]
        tiles = []
        for r in YOLO(str(w)).predict([str(p) for p in pick], conf=cfg["decision"]["conf_threshold"], verbose=False):
            vis = r.plot(line_width=2, font_size=12)
            dets = [{"cls_name": names[int(c)], "conf": float(s)} for c, s in zip(r.boxes.cls, r.boxes.conf)]
            v = note_verdict(dets, features_for(a.denom, side, cfg), cfg["decision"])
            truth = "fake" if "_fake_" in Path(r.path).name else "genuine"
            txt = f"pred {v['verdict']}  |  truth {truth.upper()}"
            cv2.rectangle(vis, (0, 0), (vis.shape[1], 44), COLORS[v["verdict"]], -1)
            cv2.putText(vis, txt, (10, 31), cv2.FONT_HERSHEY_SIMPLEX, 0.9, (255, 255, 255), 2)
            cv2.imwrite(str(out / f"{side}_{Path(r.path).stem}.jpg"), vis)
            tiles.append(cv2.resize(vis, (640, 300)))
        if tiles:
            while len(tiles) % 3:
                tiles.append(np.zeros_like(tiles[0]))
            grid = np.vstack([np.hstack(tiles[i:i + 3]) for i in range(0, len(tiles), 3)])
            cv2.imwrite(str(out / f"grid_{a.denom}_{side}.jpg"), grid)
            print(f"[{side}] figures -> {out}")


if __name__ == "__main__":
    main()
