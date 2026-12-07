"""Step 5 — train the two YOLOv8n segmentation models (front and back), paper setup:
YOLOv8 nano, ~50 epochs, augmentation = translation, scaling, shearing, perspective,
mosaic and flipping. (Paper used a Colab T4; we use a Colab Pro L4 — 24 GB, so batch 32.)

Monitoring: if you are logged in to Weights & Biases (`wandb login`, and
`yolo settings wandb=True`), every epoch's losses/metrics, GPU use, console logs,
sample predictions and best.pt go to the W&B project "notecheck-runs". Set
WANDB_ENTITY=<team> so both teammates see the same runs. When a run finishes or
crashes, a W&B alert (email/Slack) is sent.

Comparisons for the report (same data, same settings):
  --arch yolov5nu.pt       paper's YOLOv5 baseline (detection; polygons become boxes)
  --arch yolo11n-seg.pt    newer architecture
  --imgsz 960              small features (thread, microtext) at higher resolution

Usage:
  python pipeline/s05_train.py --denom rs1000                       # both sides
  python pipeline/s05_train.py --denom rs1000 --side back --resume  # continue after a Colab disconnect
"""
from __future__ import annotations

import argparse
import json
import time
from pathlib import Path

from common import RUNS, RUNS_NAME, WORK


def start_wandb(name: str):
    """Open the W&B run for this training (project notecheck-runs), or None without wandb / a key."""
    try:
        import wandb
        if not wandb.api.api_key:
            return None
        return wandb.init(project=RUNS_NAME, name=name, job_type="train", reinit=True)
    except Exception as e:  # monitoring must never break training
        print(f"(W&B run not started: {e})")
        return None


def alert(title: str, text: str, level: str = "INFO"):
    try:
        import wandb
        if not wandb.api.api_key:
            return
        run = wandb.init(project=RUNS_NAME, name=f"alert-{int(time.time())}", job_type="alert", reinit=True)
        wandb.alert(title=title, text=text, level=getattr(wandb.AlertLevel, level))
        run.finish()
    except Exception as e:  # monitoring must never break training
        print(f"(W&B alert skipped: {e})")


def train(denom, side, arch, epochs, imgsz, batch, device, patience, resume):
    from ultralytics import YOLO
    data = WORK / denom / "yolo" / side / "data.yaml"
    if not data.exists():
        raise SystemExit(f"{data} missing — run s04_build_yolo.py first")
    suffix = "" if imgsz == 640 else f"-{imgsz}"
    name = f"{denom}_{side}_{Path(arch).stem}{suffix}"
    last = RUNS / name / "weights" / "last.pt"
    # Absolute project: Ultralytics >= 8.4 puts a relative one under its own runs_dir (Colab local disk, not Drive).
    # The W&B run is started here so its project stays "notecheck-runs" (Ultralytics logs into an open run).
    wb = start_wandb(name)
    t0 = time.time()
    try:
        if resume and last.exists():
            model = YOLO(str(last))
            model.train(resume=True)
        else:
            model = YOLO(arch)
            model.train(
                data=str(data), epochs=epochs, imgsz=imgsz, batch=batch, device=device,
                project=str(RUNS), name=name, exist_ok=True, patience=patience, seed=42,
                save_period=10,                       # extra checkpoints in case Colab disconnects
                # paper's augmentations
                translate=0.1, scale=0.5, shear=2.0, perspective=0.0005, mosaic=1.0, fliplr=0.5, flipud=0.0,
                # mild colour jitter only (colour is a real security cue)
                hsv_h=0.005, hsv_s=0.3, hsv_v=0.3,
                plots=True,
            )
    except Exception as e:
        if wb:
            wb.finish(exit_code=1)
        alert(f"Training FAILED: {name}", f"{type(e).__name__}: {e}", "ERROR")
        raise
    if wb:
        wb.finish()
    mins = (time.time() - t0) / 60
    best = Path(model.trainer.save_dir) / "weights" / "best.pt"
    if best != RUNS / name / "weights" / "best.pt":
        print(f"warning: weights saved to {best}, not under {RUNS} — eval/export look in {RUNS}")
    alert(f"Training done: {name}", f"{mins:.0f} min. Weights: {best}")
    print(f"[{side}] best weights -> {best}")
    return {"side": side, "arch": arch, "imgsz": imgsz, "run": name, "weights": str(best)}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--denom", default="rs1000")
    ap.add_argument("--side", choices=["front", "back", "both"], default="both")
    ap.add_argument("--arch", default="yolov8n-seg.pt")
    ap.add_argument("--epochs", type=int, default=50)
    ap.add_argument("--imgsz", type=int, default=640)
    ap.add_argument("--batch", type=int, default=32, help="32 fits an L4 (24 GB) at 640; use 16 on a T4")
    ap.add_argument("--patience", type=int, default=0, help="0 = no early stop (paper ran fixed epochs)")
    ap.add_argument("--device", default=None)
    ap.add_argument("--resume", action="store_true")
    a = ap.parse_args()
    sides = ["front", "back"] if a.side == "both" else [a.side]
    runs = [train(a.denom, s, a.arch, a.epochs, a.imgsz, a.batch, a.device, a.patience, a.resume) for s in sides]
    RUNS.mkdir(parents=True, exist_ok=True)
    log = RUNS / "trained.json"
    prev = json.loads(log.read_text()) if log.exists() else []
    log.write_text(json.dumps(prev + runs, indent=2))


if __name__ == "__main__":
    main()
