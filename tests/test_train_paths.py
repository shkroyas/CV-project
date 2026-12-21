"""s05_train.py saves runs where the rest of the pipeline looks for them (no GPU, no ultralytics needed). Run:
    python tests/test_train_paths.py

Ultralytics >= 8.4 nests a *relative* `project` under its own runs_dir/<task>/ (on Colab: local disk, not Drive),
so s05 must pass an absolute project = RUNS, and trained.json must be writable on a fresh work folder.
"""
from __future__ import annotations

import json
import os
import sys
import tempfile
import types
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
TMP = Path(tempfile.mkdtemp(prefix="notecheck_train_"))
os.environ["NEPALINOTE_WORK"] = str(TMP / "work")
os.environ.pop("WANDB_API_KEY", None)
sys.path.insert(0, str(ROOT / "pipeline"))

calls = []


class FakeYOLO:
    """Mimics ultralytics: relative project -> <runs_dir>/segment/<project>/<name>."""

    def __init__(self, weights):
        self.weights = weights

    def train(self, **kw):
        calls.append(kw)
        project = Path(kw.get("project", ""))
        if not project.is_absolute():
            project = TMP / "ultra_runs" / "segment" / project
        save = project / kw["name"]
        (save / "weights").mkdir(parents=True, exist_ok=True)
        (save / "weights" / "best.pt").write_text("w")
        self.trainer = types.SimpleNamespace(save_dir=save)


sys.modules["ultralytics"] = types.SimpleNamespace(YOLO=FakeYOLO)

import common  # noqa: E402
import s05_train  # noqa: E402


def main() -> None:
    (common.WORK / "rs1000" / "yolo" / "front").mkdir(parents=True)
    (common.WORK / "rs1000" / "yolo" / "front" / "data.yaml").write_text("")
    sys.argv = ["s05_train.py", "--denom", "rs1000", "--side", "front"]
    s05_train.main()
    best = common.RUNS / "rs1000_front_yolov8n-seg" / "weights" / "best.pt"
    assert best.exists(), f"weights not under RUNS ({common.RUNS}); project={calls[-1].get('project')}"
    log = json.loads((common.RUNS / "trained.json").read_text())
    assert log[-1]["weights"] == str(best), log

    # a longer run gets its own folder (never overwrites the paper-setup run) and the same name everywhere
    sys.argv = ["s05_train.py", "--denom", "rs1000", "--side", "front", "--epochs", "100"]
    s05_train.main()
    assert (common.RUNS / "rs1000_front_yolov8n-seg-e100" / "weights" / "best.pt").exists(), calls[-1]["name"]
    assert best.exists()
    # robust preset: own folder, stronger photometric/geometric augmentation, hue kept small
    sys.argv = ["s05_train.py", "--denom", "rs1000", "--side", "front", "--epochs", "100", "--aug", "robust"]
    s05_train.main()
    kw = calls[-1]
    assert kw["name"] == "rs1000_front_yolov8n-seg-e100-robust", kw["name"]
    assert kw["hsv_v"] >= 0.5 and kw["degrees"] >= 10 and kw["hsv_h"] <= 0.01, kw
    assert calls[0].get("degrees", 0.0) == 0.0, "paper-setup run must keep the paper's augmentation"
    # scene preset: trains on cropped notes + phone-like scenes (s10_scenes.py), own folder
    mix = common.WORK / "rs1000" / "yolo_mix" / "front"
    mix.mkdir(parents=True, exist_ok=True)
    (mix / "data.yaml").write_text("train: []\n")
    sys.argv = ["s05_train.py", "--denom", "rs1000", "--side", "front", "--epochs", "100", "--aug", "scene"]
    s05_train.main()
    kw = calls[-1]
    assert kw["name"] == "rs1000_front_yolov8n-seg-e100-scene", kw["name"]
    assert kw["data"] == str(mix / "data.yaml"), kw["data"]
    assert kw["degrees"] >= 10, kw
    # strong preset: scenes + heavy colour/light changes against the dataset camera's colours (phone test 8)
    sys.argv = ["s05_train.py", "--denom", "rs1000", "--side", "front", "--epochs", "100", "--aug", "strong"]
    s05_train.main()
    kw = calls[-1]
    assert kw["name"] == "rs1000_front_yolov8n-seg-e100-strong", kw["name"]
    assert kw["data"] == str(mix / "data.yaml"), kw["data"]
    assert kw["hsv_s"] >= 0.7 and kw["hsv_v"] >= 0.7 and kw["hsv_h"] >= 0.015, kw
    rn = common.run_name
    assert rn("rs1000", "back", "yolov8n-seg.pt") == "rs1000_back_yolov8n-seg"
    assert rn("rs1000", "back", "yolov8n-seg", 480) == "rs1000_back_yolov8n-seg-480"
    assert rn("rs1000", "back", "yolov5nu.pt", 640, 100) == "rs1000_back_yolov5nu-e100"
    assert rn("rs1000", "front", "yolov8n-seg", 480, 100) == "rs1000_front_yolov8n-seg-480-e100"
    for f in ("s07_export.py", "s08_visualize.py"):
        assert "run_name(" in (ROOT / "pipeline" / f).read_text(), f"{f} builds run names by hand"
    print("train path checks OK (weights under work/notecheck-runs, trained.json written, run names)")


if __name__ == "__main__":
    main()
