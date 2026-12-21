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
    assert by["thousand"] == {"name": "thousand", "label": "Rs 1000", "value": 1000, "denom": "rs1000",
                              "none": False, "multiple": False}, by["thousand"]
    assert by["five"]["denom"] is None and by["five"]["value"] == 5 and by["five"]["none"] is False
    e2 = classifier_entry({0: "fifty", 1: "none"}, cfg, fmt="litert", imgsz=224, run="x")
    assert e2["classes"][1] == {"name": "none", "label": "No note", "value": 0, "denom": None, "none": True,
                                "multiple": False}
    e3 = classifier_entry({0: "multiple"}, cfg, fmt="litert", imgsz=224, run="x")
    assert e3["classes"][0]["multiple"] is True and e3["classes"][0]["none"] is False
    assert 0 < e["min_conf"] < 1 and 0 < e["votes"] <= e["window"]
    try:
        classifier_entry({0: "thousand", 1: "two"}, cfg, fmt="litert", imgsz=224, run="x")
        raise AssertionError("unknown class must fail")
    except SystemExit:
        pass
    # the phone keeps a copy of each model by FILE NAME (ultralytics_yolo 0.8.2), so a new model needs a new name
    from d03_denom_export import asset_name
    tmp = Path(tempfile.mkdtemp(prefix="notecheck_asset_"))
    (tmp / "a.tflite").write_bytes(b"model one")
    (tmp / "b.tflite").write_bytes(b"model two")
    n1, n2 = asset_name(tmp / "a.tflite", "tflite"), asset_name(tmp / "b.tflite", "tflite")
    assert n1.startswith("denom_cls-") and n1.endswith(".tflite") and len(n1) == len("denom_cls-12345678.tflite"), n1
    assert n1 != n2 and asset_name(tmp / "a.tflite", "tflite") == n1
    print("denom export entry OK")


def check_subset_metrics() -> None:
    """Phone-photo accuracy and none/note mix-ups, with a stand-in model."""
    sys.path.insert(0, str(ROOT / "pipeline"))
    from d02_denom_train import subset_metrics
    from types import SimpleNamespace as NS
    tmp = Path(tempfile.mkdtemp(prefix="notecheck_sub_"))
    files = {"fifty/phone_a.jpg": 0, "fifty/phone_b.jpg": 1, "fifty/c.jpg": 0, "none/phone_n.jpg": 0, "none/neg_x.jpg": 1}
    answer = {}
    for rel, top in files.items():
        f = tmp / rel
        f.parent.mkdir(parents=True, exist_ok=True)
        cv2.imwrite(str(f), np.full((8, 8, 3), len(answer), np.uint8))
        answer[len(answer)] = top
    class Stub:
        names = {0: "fifty", 1: "none"}
        def predict(self, img, verbose=False):
            return [NS(probs=NS(top1=answer[int(img[0, 0, 0])]))]
    m = subset_metrics(Stub(), sorted(tmp.rglob("*.jpg")))
    assert m["phone_n"] == 3 and m["phone_top1"] == round(1 / 3, 4), m
    assert m["phone_per_class"] == {"fifty": "1/2", "none": "0/1"}, m
    assert m["none_read_as_note"] == "1/2" and m["note_read_as_none"] == "1/3", m
    print("denom subset metrics OK")


def main() -> None:
    check_export_entry()
    check_subset_metrics()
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

    # --extra: own phone photos <class>/*.jpg (incl. "none"), split in shooting order 60/15/25 train/val/test;
    # --negatives: generic non-note photos, all "none", train/val only. All stretched to 640x640 like the export.
    extra = tmp / "phone"
    for cls, n in (("fifty", 8), ("none", 4)):
        (extra / cls).mkdir(parents=True)
        for i in range(n):
            cv2.imwrite(str(extra / cls / f"IMG_{i:03d}.jpg"), note(100 + i + (50 if cls == "none" else 0))[:, :90])
    neg = tmp / "neg" / "n0001"
    neg.mkdir(parents=True)
    for i in range(5):
        cv2.imwrite(str(neg / f"x{i}.JPEG"), note(200 + i))
    env3 = dict(env, DENOM_DATA=str(tmp / "d3"))
    out = subprocess.run([sys.executable, str(ROOT / "pipeline" / "d01_denom_prepare.py"), "--src", str(src),
                          "--extra", str(extra), "--negatives", str(tmp / "neg")], env=env3, capture_output=True, text=True)
    assert out.returncode == 0, out.stderr
    d3 = tmp / "d3"
    def names(split, cls):
        return sorted(p.name for p in (d3 / split / cls).glob("*"))
    assert names("train", "fifty") == ["c.jpg", "phone_IMG_000.jpg", "phone_IMG_001.jpg", "phone_IMG_002.jpg",
                                       "phone_IMG_003.jpg"], names("train", "fifty")
    assert names("val", "fifty") == ["phone_IMG_004.jpg"], names("val", "fifty")
    assert names("test", "fifty") == ["b.jpg", "phone_IMG_005.jpg", "phone_IMG_006.jpg", "phone_IMG_007.jpg"]
    none_all = names("train", "none") + names("val", "none") + names("test", "none")
    assert sum(n.startswith("neg_") for n in none_all) == 5 and not any(n.startswith("neg_") for n in names("test", "none"))
    assert sum(n.startswith("phone_") for n in none_all) == 4
    assert cv2.imread(str(d3 / "train" / "fifty" / "phone_IMG_000.jpg")).shape[:2] == (640, 640)
    # --multiple: collages of 2-3 notes from the same split, class "multiple" (train n, val n/10, test n/5)
    env4 = dict(env, DENOM_DATA=str(tmp / "d4"))
    out = subprocess.run([sys.executable, str(ROOT / "pipeline" / "d01_denom_prepare.py"), "--src", str(src),
                          "--negatives", str(tmp / "neg"), "--multiple", "10"], env=env4, capture_output=True, text=True)
    assert out.returncode == 0, out.stderr
    d4 = tmp / "d4"
    assert [len(list((d4 / s_ / "multiple").glob("*.jpg"))) for s_ in ("train", "val", "test")] == [10, 1, 2]
    assert cv2.imread(str(sorted((d4 / "train" / "multiple").glob("*.jpg"))[0])).shape[:2] == (640, 640)
    print("denom prep checks OK (valid->val, train copies of test images removed incl. flipped, DENOM_DATA, "
          "phone photos + negatives)")


if __name__ == "__main__":
    main()
