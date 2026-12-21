"""Step 9 (ours, not in the paper) — robustness to phone-photo problems.

Makes fixed, repeatable copies of the test notes with typical handheld-phone problems (blur, motion blur,
dark, bright, sensor noise, heavy JPEG, 10° tilt, perspective), runs trained models on them and reports
note-level accuracy and fake-catch rate per problem. Same verdict rule as s06 (common.note_verdict).

Usage:
  python pipeline/s09_robustness.py --denom rs1000                       # every run in trained.json
  python pipeline/s09_robustness.py --denom rs1000 --runs rs1000_front_yolov8n-seg-e100 rs1000_front_yolov8n-seg-e100-robust
Output: work/reports/robustness_<denom>.md and .json; corrupted images in work/robustness/.
"""
from __future__ import annotations

import argparse
import json
from collections import defaultdict
from pathlib import Path

import cv2
import numpy as np

from common import RUNS, WORK, class_names, features_for, load_config, note_verdict, write_json

CORRUPTIONS = ["clean", "blur", "motion_blur", "dark", "bright", "noise", "jpeg", "tilt10", "perspective"]


def corrupt(img: np.ndarray, kind: str) -> np.ndarray:
    """Deterministic phone-photo problem; keeps size and dtype."""
    h, w = img.shape[:2]
    if kind == "clean":
        return img.copy()
    if kind == "blur":
        return cv2.GaussianBlur(img, (9, 9), 0)
    if kind == "motion_blur":
        k = np.zeros((9, 9), np.float32)
        k[4, :] = 1 / 9
        return cv2.filter2D(img, -1, k)
    if kind == "dark":
        return np.clip(img.astype(np.float32) * 0.45, 0, 255).astype(np.uint8)
    if kind == "bright":
        return np.clip(img.astype(np.float32) * 1.15 + 60, 0, 255).astype(np.uint8)
    if kind == "noise":
        rng = np.random.default_rng(1234)
        return np.clip(img.astype(np.float32) + rng.normal(0, 12, img.shape), 0, 255).astype(np.uint8)
    if kind == "jpeg":
        ok, buf = cv2.imencode(".jpg", img, [cv2.IMWRITE_JPEG_QUALITY, 20])
        return cv2.imdecode(buf, cv2.IMREAD_COLOR).reshape(img.shape)
    if kind == "tilt10":
        m = cv2.getRotationMatrix2D((w / 2, h / 2), 10, 1.0)
        return cv2.warpAffine(img, m, (w, h), borderMode=cv2.BORDER_REPLICATE)
    if kind == "perspective":
        d = 0.06
        src = np.float32([[0, 0], [w, 0], [w, h], [0, h]])
        dst = np.float32([[w * d, h * d], [w * (1 - d / 2), 0], [w, h], [0, h * (1 - d)]])
        return cv2.warpPerspective(img, cv2.getPerspectiveTransform(src, dst), (w, h), borderMode=cv2.BORDER_REPLICATE)
    raise ValueError(kind)


def corrupted_set(denom: str, side: str, kind: str) -> list[Path]:
    """Write (once) and return the corrupted copies of the test images for one side."""
    src = sorted((WORK / denom / "yolo" / side / "images" / "test").glob("*"))
    out = WORK / "robustness" / denom / side / kind
    out.mkdir(parents=True, exist_ok=True)
    paths = []
    for p in src:
        q = out / p.name
        if not q.exists():
            cv2.imwrite(str(q), corrupt(cv2.imread(str(p)), kind))
        paths.append(q)
    return paths


def score(model, paths, names, feats, dec) -> dict:
    cm = defaultdict(int)
    for r in model.predict([str(p) for p in paths], conf=0.05, stream=True, verbose=False):
        truth = "fake" if "_fake_" in Path(r.path).name else "genuine"
        dets = [{"cls_name": names[int(c)], "conf": float(s)} for c, s in zip(r.boxes.cls, r.boxes.conf)]
        cm[(truth, note_verdict(dets, feats, dec)["verdict"])] += 1
    n = sum(cm.values())
    fakes = cm[("fake", "FAKE")] + cm[("fake", "GENUINE")] + cm[("fake", "UNCERTAIN")]
    gens = cm[("genuine", "FAKE")] + cm[("genuine", "GENUINE")] + cm[("genuine", "UNCERTAIN")]
    return {"n": n,
            "note_acc": (cm[("fake", "FAKE")] + cm[("genuine", "GENUINE")]) / n if n else None,
            "fake_caught": cm[("fake", "FAKE")] / fakes if fakes else None,
            "genuine_flagged_fake": cm[("genuine", "FAKE")] / gens if gens else None,
            "uncertain": (cm[("fake", "UNCERTAIN")] + cm[("genuine", "UNCERTAIN")]) / n if n else None}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--denom", default="rs1000")
    ap.add_argument("--runs", nargs="*", help="run names (default: every run in trained.json)")
    a = ap.parse_args()
    from ultralytics import YOLO
    cfg = load_config()
    dec = cfg["decision"]
    trained = {r["run"]: r for r in json.loads((RUNS / "trained.json").read_text()) if r["run"].startswith(a.denom)}
    names_ = a.runs or list(trained)
    results = {}
    for rn in names_:
        run = trained.get(rn)
        if run is None or not Path(run["weights"]).exists():
            print(f"{rn}: no weights — skipped")
            continue
        side = run["side"]
        model = YOLO(run["weights"])
        names, feats = class_names(a.denom, side, cfg), features_for(a.denom, side, cfg)
        results[rn] = {k: score(model, corrupted_set(a.denom, side, k), names, feats, dec) for k in CORRUPTIONS}
        print(rn, {k: round(v["note_acc"], 3) for k, v in results[rn].items()})

    f = lambda x: "–" if x is None else f"{x:.2f}"
    lines = ["Note accuracy under phone-photo problems (fake caught / genuine flagged fake). Ours, not in the paper.",
             "", "| run | " + " | ".join(CORRUPTIONS) + " | mean (problems) |",
             "|---|" + "---|" * (len(CORRUPTIONS) + 1)]
    for rn, res in results.items():
        cells = [f"{f(res[k]['note_acc'])} ({f(res[k]['fake_caught'])}/{f(res[k]['genuine_flagged_fake'])})"
                 for k in CORRUPTIONS]
        mean = np.mean([res[k]["note_acc"] for k in CORRUPTIONS[1:]])
        lines.append(f"| {rn} | " + " | ".join(cells) + f" | {mean:.3f} |")
    reports = WORK / "reports"
    reports.mkdir(parents=True, exist_ok=True)
    (reports / f"robustness_{a.denom}.md").write_text("\n".join(lines) + "\n")
    write_json(reports / f"robustness_{a.denom}.json", results)
    print("\n".join(lines))


if __name__ == "__main__":
    main()
