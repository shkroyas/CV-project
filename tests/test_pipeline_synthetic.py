"""End-to-end test of steps 1–4 on a synthetic banknote dataset (no GPU, no
internet, no ultralytics needed). Run:  python tests/test_pipeline_synthetic.py

It checks: folder-label parsing, duplicate/leakage detection, Algorithm 1 crop
accuracy, homography annotation propagation accuracy, VIA round-trip, YOLO
label generation, the note-level decision rule and the paper's chi-square.
"""
from __future__ import annotations

import json
from collections import Counter
import os
import shutil
import subprocess
import sys
import tempfile
from pathlib import Path

import cv2
import numpy as np

ROOT = Path(__file__).resolve().parents[1]
TMP = Path(tempfile.mkdtemp(prefix="nepalinote_test_"))
os.environ["NEPALINOTE_WORK"] = str(TMP / "work")
sys.path.insert(0, str(ROOT / "pipeline"))

import common  # noqa: E402
from s02_autocrop import ncc_crop  # noqa: E402
from s03_annotate import read_via, via_project  # noqa: E402
from s01_prepare import assign_splits  # noqa: E402
from s06_evaluate import chi_square_lines, chi_square_yates  # noqa: E402

W, H = 1065, 500  # ~2.13 aspect
FEATS = {"front": common.features_for("rs1000", "front"), "back": common.features_for("rs1000", "back")}
PY = [sys.executable]


def base_note(side: str):
    rng = np.random.default_rng(0 if side == "front" else 1)
    img = np.full((H, W, 3), (200, 215, 190) if side == "front" else (190, 200, 220), np.uint8)
    for _ in range(400):  # background guilloche-like texture
        c = tuple(int(v) for v in rng.integers(60, 200, 3))
        p1 = tuple(int(v) for v in (rng.integers(0, W), rng.integers(0, H)))
        cv2.circle(img, p1, int(rng.integers(5, 60)), c, 1)
    rects = {}
    n = len(FEATS[side])
    for i, f in enumerate(FEATS[side]):
        x = 40 + i * (W - 80) // n
        y = 60 + (i % 2) * 220
        w, h = (W - 80) // n - 20, 160
        rects[f] = (x, y, w, h)
        sub = img[y:y + h, x:x + w]
        for _ in range(60):
            c = tuple(int(v) for v in rng.integers(0, 255, 3))
            a = (int(rng.integers(0, w)), int(rng.integers(0, h)))
            b = (int(rng.integers(0, w)), int(rng.integers(0, h)))
            cv2.line(sub, a, b, c, 2)
        cv2.putText(img, f[:4].upper(), (x + 5, y + h - 10), cv2.FONT_HERSHEY_SIMPLEX, 0.9, (20, 20, 20), 2)
    return img, rects


def photo(base, rects, rng, fake: bool):
    j = 0.03
    src = np.float32([[0, 0], [W, 0], [W, H], [0, H]])
    dst = (src + rng.uniform(-j, j, (4, 2)) * [W, H]).astype(np.float32)
    Hm = cv2.getPerspectiveTransform(src, dst)
    im = base.copy()
    if fake:  # photocopy-like: colour shift + blur
        im = cv2.GaussianBlur(cv2.addWeighted(im, 0.85, np.full_like(im, 30), 0.15, 0), (3, 3), 0)
    im = cv2.warpPerspective(im, Hm, (W, H), borderMode=cv2.BORDER_REPLICATE)
    im = np.clip(im.astype(np.int16) + rng.integers(-8, 8, im.shape), 0, 255).astype(np.uint8)
    polys = {}
    for f, (x, y, w, h) in rects.items():
        pts = np.float32([[x, y], [x + w, y], [x + w, y + h], [x, y + h]])[None]
        polys[f] = cv2.perspectiveTransform(pts, Hm)[0]
    return im, polys


def run(*args):
    r = subprocess.run(PY + list(args), cwd=ROOT, capture_output=True, text=True, env=os.environ)
    print(r.stdout[-1500:])
    if r.returncode:
        print(r.stderr)
        raise SystemExit(f"FAILED: {args}")
    return r.stdout


def main():
    rng = np.random.default_rng(42)
    src = TMP / "src"
    gt = {}
    bases = {s: base_note(s) for s in ("front", "back")}
    for split, n in (("Train", 12), ("Test", 4)):
        for side in ("front", "back"):
            for auth in ("Genuine", "Fake"):
                d = src / split / side.capitalize() / auth
                d.mkdir(parents=True, exist_ok=True)
                for i in range(n):
                    im, polys = photo(*bases[side], rng, auth == "Fake")
                    p = d / f"img{i:03d}.jpg"
                    cv2.imwrite(str(p), im)
                    gt[f"{side}_{auth.lower()}_{split.lower()}_img{i:03d}"] = polys
    # a leak: copy a test image into train
    shutil.copy2(src / "Test/Front/Genuine/img000.jpg", src / "Train/Front/Genuine/leak.jpg")

    # --- unit checks
    assert common.parse_labels(Path("Train/Back/Fake/x.jpg")) == {"split": "train", "side": "back", "auth": "fake"}
    chi2, p = chi_square_yates(51, 0, 21, 20)
    assert abs(chi2 - 28.99) < 0.01, chi2
    txt = "\n".join(chi_square_lines("a", {"region_fake_TP": 120, "region_fake_FN": 0}, "b", {"region_fake_TP": 120, "region_fake_FN": 0}))
    assert "nan" not in txt and "not defined" in txt, txt          # both models found every fake region
    txt = "\n".join(chi_square_lines("v5", {"region_fake_TP": 51, "region_fake_FN": 0}, "v8", {"region_fake_TP": 21, "region_fake_FN": 20}))
    assert "= 28.99" in txt, txt
    dec = {"conf_threshold": 0.35, "min_features": 2, "fake_ratio_threshold": 0.5}
    v = common.note_verdict([{"cls_name": "security_thread_fake", "conf": 0.9},
                             {"cls_name": "watermark_genuine", "conf": 0.6},
                             {"cls_name": "watermark_fake", "conf": 0.3}], FEATS["front"], dec)
    assert v["verdict"] == "FAKE" and abs(v["fake_ratio"] - 0.6) < 1e-6, v
    assert common.note_verdict([{"cls_name": "watermark_genuine", "conf": 0.9}], FEATS["front"], dec)["verdict"] == "UNCERTAIN"
    v = common.note_verdict([{"cls_name": "security_thread_genuine", "conf": 0.9},
                             {"cls_name": "watermark_genuine", "conf": 0.8},
                             {"cls_name": "emboss_fake", "conf": 0.5}], FEATS["front"], dec)
    assert v["verdict"] == "GENUINE" and abs(v["fake_ratio"] - 0.5 / 2.2) < 1e-6, v

    # split: one near-duplicate group bigger than the val quota (NepaliNote back-fake case) must not
    # go to val whole; small groups stay together; every side/auth gets train and val images
    import random as _random
    rows = [{"side": "back", "auth": "fake", "orig_split": "train"} for _ in range(40)]        # one big group
    rows += [{"side": "back", "auth": "fake", "orig_split": "test"} for _ in range(4)]          # duplicates in test
    rows += [{"side": "back", "auth": "genuine", "orig_split": "train"} for _ in range(40)]    # 20 pairs
    groups = [list(range(44))] + [[44 + 2 * k, 45 + 2 * k] for k in range(20)]
    assign_splits(rows, groups, 0.10, _random.Random(0))
    sp = Counter((r["auth"], r["split"]) for r in rows)
    assert sp[("fake", "test")] == 4 and sp[("fake", "val")] == 4 and sp[("fake", "train")] == 36, sp
    assert sp[("genuine", "val")] == 4 and sp[("genuine", "train")] == 36, sp
    for g in groups[1:]:
        assert rows[g[0]]["split"] == rows[g[1]]["split"], "small duplicate group was split"
    try:
        assign_splits([{"side": "front", "auth": "fake", "orig_split": "train"}], [[0]], 0.10, _random.Random(0))
        raise AssertionError("a stratum with no val image must be an error")
    except SystemExit:
        pass
    print("unit checks OK (labels, chi-square 28.99 matches paper, decision rule, split)")

    # --- Algorithm 1 crop accuracy on a note placed on a big background
    note = bases["front"][0]
    bg = np.full((1600, 2400, 3), 90, np.uint8)
    bg = np.clip(bg + rng.integers(-40, 40, bg.shape), 0, 255).astype(np.uint8)
    x0, y0, sw = 500, 420, 1500
    sh = int(sw * H / W)
    bg[y0:y0 + sh, x0:x0 + sw] = cv2.resize(note, (sw, sh))
    box, score = ncc_crop(bg, note)
    ix = max(0, min(box[0] + box[2], x0 + sw) - max(box[0], x0))
    iy = max(0, min(box[1] + box[3], y0 + sh) - max(box[1], y0))
    iou = ix * iy / (box[2] * box[3] + sw * sh - ix * iy)
    print(f"Algorithm 1 crop: box={box} score={score:.2f} IoU={iou:.3f}")
    assert iou > 0.85

    # --- steps 1, 2
    run("pipeline/s01_prepare.py", "--denom", "rs1000", "--src", str(src))
    man = (TMP / "work/rs1000/manifest.csv").read_text()
    assert ",1," in man or ",1\n" in man  # leaky flag present
    run("pipeline/s02_autocrop.py", "--denom", "rs1000", "--mode", "auto")

    # --- step 3: init, then "annotate" the references with ground truth
    run("pipeline/s03_annotate.py", "init", "--denom", "rs1000")
    for side in ("front", "back"):
        folder = TMP / "work/rs1000/annotate" / side
        proj = json.loads((folder / "reference.via.json").read_text())
        entries = []
        for meta in proj["_via_img_metadata"].values():
            stem = Path(meta["filename"]).stem
            regs = [{"shape_attributes": {"name": "polygon", "all_points_x": [int(x) for x, _ in poly],
                                          "all_points_y": [int(y) for _, y in poly]},
                     "region_attributes": {"feature": f}} for f, poly in gt[stem].items()]
            entries.append({"filename": meta["filename"], "size": meta["size"], "regions": regs})
        (folder / "reference_annotated.json").write_text(json.dumps(via_project("x", FEATS[side], entries, "feature")))
    run("pipeline/s03_annotate.py", "propagate", "--denom", "rs1000")

    errs, n_auto = [], 0
    for side in ("front", "back"):
        ann = read_via(TMP / "work/rs1000/annotate" / side / "auto_all.via.json")
        n_auto += len(ann)
        for fn, regs in ann.items():
            stem = Path(fn).stem
            if stem not in gt:
                continue
            for r in regs:
                errs.append(np.abs(np.float32(r["points"]) - gt[stem][r["feature"]]).mean())
    print(f"propagation: {n_auto} images auto-annotated, mean corner error {np.mean(errs):.2f}px, max {np.max(errs):.2f}px")
    assert np.mean(errs) < 3.0

    # --- step 4
    run("pipeline/s04_build_yolo.py", "--denom", "rs1000")
    lab = TMP / "work/rs1000/yolo/front/labels"
    files = list(lab.rglob("*.txt"))
    assert files
    for f in files:
        for line in f.read_text().splitlines():
            c = int(line.split()[0])
            assert (c % 2 == 1) == ("_fake_" in f.name), (f, c)
    yaml = (TMP / "work/rs1000/yolo/front/data.yaml").read_text()
    assert "security_thread_fake" in yaml
    print(f"YOLO dataset OK: {len(files)} front label files, class parity matches authenticity")
    print(f"\nALL TESTS PASSED  (work dir: {TMP})")


if __name__ == "__main__":
    main()
