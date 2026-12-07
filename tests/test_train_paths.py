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
    print("train path checks OK (weights under work/notecheck-runs, trained.json written)")


if __name__ == "__main__":
    main()
