"""Phone-like scenes (pipeline/s10_scenes.py) on a tiny synthetic note + backgrounds. No GPU, no ultralytics. Run:
    python tests/test_scenes.py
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
sys.path.insert(0, str(ROOT / "pipeline"))

from s10_scenes import make_scene  # noqa: E402

# a 400x170 "note": grey, with a pure red square where the one labelled feature is
NOTE = np.full((170, 400, 3), 128, np.uint8)
NOTE[50:110, 250:310] = (0, 0, 255)
POLY = [(0, np.array([[250, 50], [310, 50], [310, 110], [250, 110]], np.float32))]  # note pixels


def check_geometry() -> None:
    bg = np.full((500, 400, 3), (0, 255, 0), np.uint8)  # green background
    for seed in range(12):
        rng = np.random.default_rng(seed)
        img, labels = make_scene(NOTE, POLY, bg, rng, photometric=False)
        h, w = img.shape[:2]
        assert (w, h) == (720, 960), img.shape
        assert len(labels) == 1 and labels[0][0] == 0
        pts = labels[0][1]
        assert pts.shape == (4, 2) and (pts >= 0).all() and (pts <= 1).all(), pts
        cx, cy = pts.mean(0) * (w, h)
        b, g, r = img[int(cy), int(cx)].astype(int)
        assert r > 200 and g < 60 and b < 60, (seed, (b, g, r))  # the red feature landed where its label says
        green = (img[..., 1] > 200) & (img[..., 2] < 60)
        assert 0.5 < green.mean() < 0.99, green.mean()  # background still visible: a landscape note in a portrait frame


def check_upside_down() -> None:
    bg = np.zeros((300, 300, 3), np.uint8)
    rng = np.random.default_rng(0)
    _, up = make_scene(NOTE, POLY, bg, rng, photometric=False, p180=0.0, max_rot=0.0, persp=0.0)
    rng = np.random.default_rng(0)
    _, down = make_scene(NOTE, POLY, bg, rng, photometric=False, p180=1.0, max_rot=0.0, persp=0.0)
    # same pose except 180°: the feature (right of the note's centre) moves to the left
    assert up[0][1][:, 0].mean() > down[0][1][:, 0].mean() + 0.05, (up[0][1], down[0][1])


def check_cli() -> None:
    tmp = Path(tempfile.mkdtemp(prefix="notecheck_scenes_"))
    work = tmp / "work"
    yolo = work / "rs1000" / "yolo" / "front"
    names = "names:\n  0: watermark_genuine\n  1: watermark_fake\n"
    (yolo).mkdir(parents=True)
    (yolo / "data.yaml").write_text(f"path: {yolo}\ntrain: images/train\nval: images/val\ntest: images/test\n{names}")
    for split, n in (("train", 2), ("val", 1), ("test", 2)):
        (yolo / "images" / split).mkdir(parents=True)
        (yolo / "labels" / split).mkdir(parents=True)
        for i in range(n):
            auth = "fake" if i % 2 else "genuine"
            stem = f"front_{auth}_{split}_n{i}"
            cv2.imwrite(str(yolo / "images" / split / f"{stem}.jpg"), NOTE)
            (yolo / "labels" / split / f"{stem}.txt").write_text(
                f"{i % 2} 0.625 0.294 0.775 0.294 0.775 0.647 0.625 0.647\n")
    for d, colour in (("bg_train", 60), ("bg_test", 200)):
        (tmp / d / "x").mkdir(parents=True)
        for i in range(3):
            cv2.imwrite(str(tmp / d / "x" / f"b{i}.jpg"), np.full((240, 320, 3), colour, np.uint8))
    env = dict(os.environ, NEPALINOTE_WORK=str(work))
    out = subprocess.run([sys.executable, str(ROOT / "pipeline" / "s10_scenes.py"), "--sides", "front",
                          "--bg-train", str(tmp / "bg_train"), "--bg-test", str(tmp / "bg_test"),
                          "--per-note", "3"], env=env, capture_output=True, text=True)
    assert out.returncode == 0, out.stderr
    sc = work / "rs1000" / "yolo_scene" / "front"
    for split, n in (("train", 6), ("val", 1), ("test", 6)):  # val: one scene per note
        imgs = sorted((sc / "images" / split).glob("*.jpg"))
        assert len(imgs) == n, (split, len(imgs))
        assert all((sc / "labels" / split / f"{p.stem}.txt").exists() for p in imgs)
    assert all(("_fake_" in p.name) or ("_genuine_" in p.name) for p in (sc / "images" / "test").glob("*"))
    # test scenes only use test backgrounds (bright), train scenes only train backgrounds (dark)
    t = cv2.imread(str(sorted((sc / "images" / "test").glob("*"))[0]))
    r = cv2.imread(str(sorted((sc / "images" / "train").glob("*"))[0]))
    assert t[0, 0].mean() > r[0, 0].mean(), (t[0, 0], r[0, 0])
    mix = (work / "rs1000" / "yolo_mix" / "front" / "data.yaml").read_text()
    assert "yolo/front/images/train" in mix and "yolo_scene/front/images/train" in mix and "watermark_fake" in mix
    print("scenes CLI OK (train/val/test kept apart, mixed data.yaml)")


def check_content_name() -> None:
    """Phone models are named after their content: the app keeps its copy of a model by file name."""
    import common
    tmp = Path(tempfile.mkdtemp(prefix="notecheck_cn_"))
    (tmp / "a").write_bytes(b"one")
    (tmp / "b").write_bytes(b"two")
    a, b = common.content_name("rs1000_front", tmp / "a", "tflite"), common.content_name("rs1000_front", tmp / "b", "tflite")
    assert a.startswith("rs1000_front-") and a.endswith(".tflite") and len(a) == len("rs1000_front-12345678.tflite")
    assert a != b and "content_name(" in (ROOT / "pipeline" / "s07_export.py").read_text()


if __name__ == "__main__":
    check_content_name()
    check_geometry()
    check_upside_down()
    print("scene geometry OK (labels follow the note, background visible, upside-down)")
    check_cli()
