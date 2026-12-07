"""Phone-photo corruptions used by s09_robustness.py (no GPU, no ultralytics). Run:
    python tests/test_robustness.py
"""
from __future__ import annotations

import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "pipeline"))

import common  # noqa: E402
from s09_robustness import CORRUPTIONS, corrupt  # noqa: E402


def main() -> None:
    rng = np.random.default_rng(0)
    img = rng.integers(0, 256, (300, 640, 3), dtype=np.uint8)
    assert CORRUPTIONS[0] == "clean" and len(CORRUPTIONS) >= 8, CORRUPTIONS
    for kind in CORRUPTIONS:
        a, b = corrupt(img, kind), corrupt(img, kind)
        assert a.shape == img.shape and a.dtype == np.uint8, (kind, a.shape, a.dtype)
        assert np.array_equal(a, b), f"{kind} is not deterministic"
        if kind == "clean":
            assert np.array_equal(a, img)
        else:
            assert not np.array_equal(a, img), f"{kind} changed nothing"
    assert corrupt(img, "dark").mean() < img.mean() < corrupt(img, "bright").mean()
    assert common.run_name("rs1000", "front", "yolov8n-seg.pt", 640, 100, "robust") == "rs1000_front_yolov8n-seg-e100-robust"
    assert common.run_name("rs1000", "front", "yolov8n-seg.pt", 640, 50, "") == "rs1000_front_yolov8n-seg"
    print(f"robustness checks OK ({len(CORRUPTIONS) - 1} corruptions deterministic, run name -robust)")


if __name__ == "__main__":
    main()
