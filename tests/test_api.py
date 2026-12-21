"""NoteCheck API (api/app.py) with stand-in models: no GPU, no weights, no internet. Run:
    python tests/test_api.py
Needs: fastapi, python-multipart, httpx (api/requirements.txt).
"""
from __future__ import annotations

import sys
from pathlib import Path

import cv2
import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "pipeline"))

from fastapi.testclient import TestClient  # noqa: E402

from api.app import create_app  # noqa: E402

FRONT = ["security_thread", "watermark", "see_through_register", "braille_mark", "emboss", "denomination_numeral"]


def jpg(color=(200, 200, 200), size=(120, 260)) -> bytes:
    img = np.full((*size, 3), color, np.uint8)
    return cv2.imencode(".jpg", img)[1].tobytes()


class FakeClassifier:
    def __init__(self, label):
        self.label = label

    def __call__(self, img):
        assert img.ndim == 3 and img.dtype == np.uint8
        return [(self.label, 0.91), ("hundred", 0.05), ("fifty", 0.02)]


class FakeChecker:
    """Front: every feature found as fake. Back: nothing found (so /analyze must pick the front)."""

    def __init__(self):
        self.sides = []

    def __call__(self, img, denom, side):
        self.sides.append((denom, side))
        if side == "back":
            return []
        return [{"cls_name": f"{f}_fake", "conf": 0.9, "box": [0.1, 0.1, 0.2, 0.2]} for f in FRONT]


def main() -> None:
    checker = FakeChecker()
    c = TestClient(create_app(classifier=FakeClassifier("thousand"), checker=checker))

    assert c.get("/health").json()["status"] == "ok"

    r = c.post("/classify", files={"file": ("n.jpg", jpg(), "image/jpeg")})
    assert r.status_code == 200, r.text
    j = r.json()
    assert j["denomination"] == "thousand" and j["denom_key"] == "rs1000" and len(j["top"]) == 3, j

    r = c.post("/check?side=front", files={"file": ("n.jpg", jpg(), "image/jpeg")})
    assert r.status_code == 200, r.text
    j = r.json()
    assert j["verdict"] == "FAKE" and len(j["detections"]) == len(FRONT), j
    assert c.post("/check?side=middle", files={"file": ("n.jpg", jpg(), "image/jpeg")}).status_code == 422

    r = c.post("/analyze", files={"file": ("n.jpg", jpg(), "image/jpeg")})
    j = r.json()
    assert r.status_code == 200 and j["denomination"] == "thousand", j
    assert j["check"]["side"] == "front" and j["check"]["verdict"] == "FAKE", j

    # a denomination without a counterfeit model: classify only, no check
    c2 = TestClient(create_app(classifier=FakeClassifier("fifty"), checker=FakeChecker()))
    j = c2.post("/analyze", files={"file": ("n.png", cv2.imencode(".png", np.zeros((50, 90, 3), np.uint8))[1].tobytes(),
                                            "image/png")}).json()
    assert j["denomination"] == "fifty" and j["check"] is None, j

    # bad input
    assert c.post("/classify", files={"file": ("n.gif", b"GIF89a....", "image/gif")}).status_code == 415
    assert c.post("/classify", files={"file": ("n.jpg", b"not an image", "image/jpeg")}).status_code == 400
    big = b"\xff\xd8" + b"0" * (10 * 1024 * 1024 + 1)
    assert c.post("/classify", files={"file": ("n.jpg", big, "image/jpeg")}).status_code == 413
    # the client's filename is never used as a path
    r = c.post("/classify", files={"file": ("../../etc/passwd", jpg(), "image/jpeg")})
    assert r.status_code == 200 and not Path("/etc/passwd.jpg").exists()
    print("api checks OK (health, classify, check, analyze routing, bad type/size/content)")


if __name__ == "__main__":
    main()
