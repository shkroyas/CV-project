"""Denomination dataset prep (pipeline/d01_denom_prepare.py) on a tiny synthetic Roboflow-style export. Run:
    python tests/test_denom.py
"""
from __future__ import annotations

import os
import subprocess
import sys
import tempfile
from pathlib import Path

import cv2
import numpy as np

ROOT = Path(__file__).resolve().parents[1]


def note(seed):
    rng = np.random.default_rng(seed)
    img = np.zeros((128, 128, 3), np.uint8)
    for _ in range(12):
        x, y = rng.integers(0, 110, 2)
        cv2.rectangle(img, (int(x), int(y)), (int(x) + 20, int(y) + 14), tuple(int(v) for v in rng.integers(0, 255, 3)), -1)
    return img


def check_export_entry() -> None:
    """models.json "classifier" block: class order from the model, labels/values/denom from config."""
    sys.path.insert(0, str(ROOT / "pipeline"))
    from d03_denom_export import classifier_entry
    from common import load_config
    cfg = load_config()
    names = {0: "fifty", 1: "five", 2: "fivehundred", 3: "hundred", 4: "ten", 5: "thousand", 6: "twenty"}
    e = classifier_entry(names, cfg, fmt="litert", imgsz=224, run="denom_yolo11n-cls")
    assert e["task"] == "classify" and e["file"] == "assets/models/denom_cls.tflite" and e["imgsz"] == 224
    assert [c["name"] for c in e["classes"]] == list(names.values())
    by = {c["name"]: c for c in e["classes"]}
    assert by["thousand"] == {"name": "thousand", "label": "Rs 1000", "value": 1000, "denom": "rs1000"}, by["thousand"]
    assert by["five"]["denom"] is None and by["five"]["value"] == 5
    assert 0 < e["min_conf"] < 1 and 0 < e["votes"] <= e["window"]
    try:
        classifier_entry({0: "thousand", 1: "two"}, cfg, fmt="litert", imgsz=224, run="x")
        raise AssertionError("unknown class must fail")
    except SystemExit:
        pass
    print("denom export entry OK")


def main() -> None:
    check_export_entry()
    tmp = Path(tempfile.mkdtemp(prefix="notecheck_denom_"))
    src = tmp / "export"
    imgs = {}
    for split, cls, name, seed, flip in [
        ("train", "fifty", "a.jpg", 1, False), ("train", "fifty", "a_flip.jpg", 1, True),  # flipped copy of test b
        ("train", "fifty", "c.jpg", 2, False), ("train", "ten", "d.jpg", 3, False),
        ("valid", "ten", "e.jpg", 4, False), ("test", "fifty", "b.jpg", 1, False), ("test", "ten", "f.jpg", 5, False),
    ]:
        d = src / split / cls
        d.mkdir(parents=True, exist_ok=True)
        im = note(seed)
        cv2.imwrite(str(d / name), im[:, ::-1] if flip else im)
    env = dict(os.environ, NEPALINOTE_WORK=str(tmp / "work"))
    out = subprocess.run([sys.executable, str(ROOT / "pipeline" / "d01_denom_prepare.py"), "--src", str(src)],
                         env=env, capture_output=True, text=True)
    assert out.returncode == 0, out.stderr
    ds = tmp / "work" / "denom"
    got = {str(p.relative_to(ds)) for p in ds.rglob("*.jpg")}
    assert got == {"train/fifty/c.jpg", "train/ten/d.jpg", "val/ten/e.jpg", "test/fifty/b.jpg", "test/ten/f.jpg"}, got
    assert "removed from train: 2" in out.stdout, out.stdout

    # DENOM_DATA puts the dataset elsewhere (Colab: local disk, runs stay on Drive)
    env2 = dict(env, DENOM_DATA=str(tmp / "local_denom"))
    out = subprocess.run([sys.executable, str(ROOT / "pipeline" / "d01_denom_prepare.py"), "--src", str(src)],
                         env=env2, capture_output=True, text=True)
    assert out.returncode == 0, out.stderr
    assert (tmp / "local_denom" / "manifest.json").exists() and (tmp / "local_denom" / "test" / "ten" / "f.jpg").exists()
    print("denom prep checks OK (valid->val, train copies of test images removed incl. flipped, DENOM_DATA)")


if __name__ == "__main__":
    main()
