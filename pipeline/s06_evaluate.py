"""Step 6 — evaluation on the held-out Test split.

Reports, per trained run:
  1. Ultralytics metrics: box/mask mAP@0.5 and mAP@0.5:0.95, precision, recall,
     per-class P/R (the paper reports recall: front 0.82, back 0.986).
  2. Region level (paper's chi-square table): on fake notes, a ground-truth
     feature region is a TP if a *_fake detection of the same feature overlaps
     it (IoU ≥ 0.5), else FN. With two runs you get the 2×2 chi-square test
     (Yates-corrected, as the paper's 28.99 implies).
  3. Note level (ours): GENUINE / FAKE / UNCERTAIN per test image using the same
     decision rule as the app (common.note_verdict) + confusion matrix.

Usage:
  python pipeline/s06_evaluate.py --denom rs1000                 # every run in work/runs/trained.json
  python pipeline/s06_evaluate.py --denom rs1000 --compare rs1000_back_yolov8n-seg rs1000_back_yolov5nu
"""
from __future__ import annotations

import argparse
import json
import math
from collections import Counter
from pathlib import Path

from common import RUNS, RUNS_NAME, WORK, class_names, features_for, load_config, note_verdict, write_json


def iou(a, b):
    ix = max(0, min(a[2], b[2]) - max(a[0], b[0]))
    iy = max(0, min(a[3], b[3]) - max(a[1], b[1]))
    inter = ix * iy
    u = (a[2] - a[0]) * (a[3] - a[1]) + (b[2] - b[0]) * (b[3] - b[1]) - inter
    return inter / u if u > 0 else 0.0


def gt_regions(label_file: Path, names):
    out = []
    if not label_file.exists():
        return out
    for line in label_file.read_text().splitlines():
        v = line.split()
        if len(v) < 5:
            continue
        c, pts = int(v[0]), list(map(float, v[1:]))
        xs, ys = pts[0::2], pts[1::2]
        out.append({"cls_name": names[c], "box": (min(xs), min(ys), max(xs), max(ys))})
    return out


def chi_square_yates(a, b, c, d):
    """2x2 table [[a, b], [c, d]] -> (chi2, p) with Yates correction, df = 1."""
    n = a + b + c + d
    den = (a + b) * (c + d) * (a + c) * (b + d)
    if den == 0:
        return float("nan"), float("nan")
    chi2 = n * max(0, abs(a * d - b * c) - n / 2) ** 2 / den
    return chi2, math.erfc(math.sqrt(chi2 / 2))


def chi_square_lines(name_a: str, ra: dict, name_b: str, rb: dict) -> list[str]:
    """Markdown lines: fake-region TP/FN of two runs and the chi-square test between them."""
    chi2, p = chi_square_yates(ra["region_fake_TP"], ra["region_fake_FN"], rb["region_fake_TP"], rb["region_fake_FN"])
    lines = ["", "| model | TP (fake) | FN |", "|---|---|---|",
             f"| {name_a} | {ra['region_fake_TP']} | {ra['region_fake_FN']} |",
             f"| {name_b} | {rb['region_fake_TP']} | {rb['region_fake_FN']} |"]
    if math.isnan(chi2):
        lines.append("\nChi-square not defined: a whole row or column of the table is zero "
                     "(e.g. both models found every fake region), so there is no difference to test.")
    else:
        lines.append(f"\nChi-square (Yates, df=1) = {chi2:.2f}, p = {p:.3g}")
    return lines


def evaluate_run(run: dict, denom: str, cfg: dict) -> dict:
    from ultralytics import YOLO
    side = run["side"]
    data_dir = WORK / denom / "yolo" / side
    names = class_names(denom, side, cfg)
    model = YOLO(run["weights"])
    m = model.val(data=str(data_dir / "data.yaml"), split="test", plots=True,
                  project=str(RUNS), name=f"{run['run']}_test", exist_ok=True)
    res = {"run": run["run"], "side": side, "arch": run["arch"],
           "box_map50": float(m.box.map50), "box_map50_95": float(m.box.map),
           "box_precision": float(m.box.mp), "box_recall": float(m.box.mr)}
    if getattr(m, "seg", None) is not None and hasattr(m.seg, "map50"):
        res.update({"mask_map50": float(m.seg.map50), "mask_map50_95": float(m.seg.map)})
    per_class = {}
    aci = getattr(m.box, "ap_class_index", None)
    if aci is None or len(aci) == 0:
        aci = getattr(m, "ap_class_index", [])
    for k, ci in enumerate(aci):
        per_class[names[int(ci)]] = {"P": float(m.box.p[k]), "R": float(m.box.r[k]), "AP50": float(m.box.ap50[k])}
    res["per_class"] = per_class
    fake_r = [v["R"] for n, v in per_class.items() if n.endswith("_fake")]
    res["fake_class_recall"] = sum(fake_r) / len(fake_r) if fake_r else None

    # region-level TP/FN on fake notes + note-level verdicts
    dec = cfg["decision"]
    feats = features_for(denom, side, cfg)
    tp = fn = 0
    cm = Counter()
    imgs = sorted((data_dir / "images" / "test").glob("*"))
    for r in model.predict([str(p) for p in imgs], conf=0.05, stream=True, verbose=False):
        p = Path(r.path)
        truth = "fake" if "_fake_" in p.name else "genuine"
        dets = [{"cls_name": names[int(c)], "conf": float(s), "box": tuple(map(float, b))}
                for c, s, b in zip(r.boxes.cls, r.boxes.conf, r.boxes.xyxyn)]
        v = note_verdict(dets, feats, dec)
        cm[(truth, v["verdict"])] += 1
        if truth == "fake":
            for g in gt_regions(data_dir / "labels" / "test" / f"{p.stem}.txt", names):
                hit = any(d["cls_name"] == g["cls_name"] and d["conf"] >= 0.25 and iou(d["box"], g["box"]) >= 0.5
                          for d in dets)
                tp += hit
                fn += not hit
    res["region_fake_TP"], res["region_fake_FN"] = tp, fn
    res["region_fake_recall"] = tp / (tp + fn) if tp + fn else None
    total = sum(cm.values())
    correct = cm[("genuine", "GENUINE")] + cm[("fake", "FAKE")]
    n_fake = sum(v for (t, _), v in cm.items() if t == "fake")
    res["note_confusion"] = {f"{t}->{p}": c for (t, p), c in sorted(cm.items())}
    res["note_accuracy"] = correct / total if total else None
    res["note_fake_recall"] = cm[("fake", "FAKE")] / n_fake if n_fake else None
    res["note_uncertain_rate"] = sum(v for (_, p), v in cm.items() if p == "UNCERTAIN") / total if total else None
    return res


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--denom", default="rs1000")
    ap.add_argument("--compare", nargs=2, action="append", metavar=("RUN_A", "RUN_B"),
                    help="chi-square between two runs (repeat for more pairs)")
    ap.add_argument("--wandb", action="store_true", help="log the results table to W&B (project notecheck-runs)")
    a = ap.parse_args()
    cfg = load_config()
    runs = json.loads((RUNS / "trained.json").read_text())
    runs = list({r["run"]: r for r in runs if r["run"].startswith(a.denom)}.values())
    reports = WORK / "reports"
    results = {}
    for run in runs:
        print(f"\n=== {run['run']} ===")
        results[run["run"]] = evaluate_run(run, a.denom, cfg)
        write_json(reports / f"{run['run']}.json", results[run["run"]])

    lines = ["| run | box mAP50 | mask mAP50 | recall | fake-class recall | region fake recall | note acc | note fake recall | uncertain |",
             "|---|---|---|---|---|---|---|---|---|"]
    f = lambda x: "–" if x is None else f"{x:.3f}"
    for k, r in results.items():
        lines.append(f"| {k} | {f(r['box_map50'])} | {f(r.get('mask_map50'))} | {f(r['box_recall'])} | "
                     f"{f(r['fake_class_recall'])} | {f(r['region_fake_recall'])} | {f(r['note_accuracy'])} | "
                     f"{f(r['note_fake_recall'])} | {f(r['note_uncertain_rate'])} |")
    lines.append("\nPaper (Giri et al., 2024): recall front 0.82456, back 0.9863.")
    for name_a, name_b in a.compare or []:
        ra, rb = (results.get(x) or json.loads((reports / f"{x}.json").read_text()) for x in (name_a, name_b))
        lines += chi_square_lines(name_a, ra, name_b, rb)
    (reports / f"summary_{a.denom}.md").write_text("\n".join(lines) + "\n")
    print("\n".join(lines))
    print(f"\nSaved -> {reports}")
    if a.wandb:
        log_to_wandb(a.denom, results, reports / f"summary_{a.denom}.md")


def log_to_wandb(denom, results, summary_md):
    try:
        import wandb
    except ImportError:
        print("wandb not installed — skipped")
        return
    cols = ["run", "box_map50", "mask_map50", "box_recall", "fake_class_recall", "region_fake_recall",
            "note_accuracy", "note_fake_recall", "note_uncertain_rate"]
    run = wandb.init(project=RUNS_NAME, name=f"eval-{denom}", job_type="eval", reinit=True)
    table = wandb.Table(columns=cols, data=[[k] + [r.get(c) for c in cols[1:]] for k, r in results.items()])
    run.log({"test_results": table})
    art = wandb.Artifact(f"eval-{denom}", type="evaluation")
    art.add_file(str(summary_md))
    run.log_artifact(art)
    run.finish()


if __name__ == "__main__":
    main()
