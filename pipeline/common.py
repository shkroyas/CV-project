"""Shared helpers for the NepaliNote pipeline.

Everything that more than one step needs lives here: config loading, class-name
generation, label parsing from folder names, image hashing and the note-level
decision rule (kept identical to app/yolo.js so offline metrics match the app).
"""
from __future__ import annotations

import json
import os
import re
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
CONFIG_PATH = Path(os.environ.get("NEPALINOTE_CONFIG", ROOT / "config" / "features.json"))
WORK = Path(os.environ.get("NEPALINOTE_WORK", ROOT / "work"))   # generated data (git-ignored)
RUNS_NAME = "notecheck-runs"   # also the W&B project name (s05 opens the W&B run with it)
RUNS = WORK / RUNS_NAME
# Denomination classifier dataset (ours). Override on Colab to keep 17k small files on local disk, not Drive.
DENOM_DATA = Path(os.environ.get("DENOM_DATA", WORK / "denom"))


def run_name(denom: str, side: str, arch: str, imgsz: int = 640, epochs: int = 50, aug: str = "") -> str:
    """Folder name of a training run. 640 px / 50 epochs / paper augmentation get no suffix, so other
    settings never overwrite the paper-setup run: rs1000_front_yolov8n-seg-480-e100-robust."""
    name = f"{denom}_{side}_{Path(arch).stem}"
    if imgsz != 640:
        name += f"-{imgsz}"
    if epochs != 50:
        name += f"-e{epochs}"
    if aug:
        name += f"-{aug}"
    return name
MOBILE_MODELS = ROOT / "mobile" / "assets" / "models"
IMG_EXT = {".jpg", ".jpeg", ".png", ".bmp", ".webp", ".tif", ".tiff"}

AUTH_ALIASES = {
    "genuine": "genuine", "real": "genuine", "original": "genuine", "authentic": "genuine",
    "fake": "fake", "counterfeit": "fake", "forged": "fake",
}
SIDE_ALIASES = {"front": "front", "obverse": "front", "back": "back", "reverse": "back"}
SPLIT_ALIASES = {"train": "train", "training": "train", "test": "test", "testing": "test",
                 "val": "val", "valid": "val", "validation": "val"}


def content_name(stem: str, model_file: Path, ext: str) -> str:
    """<stem>-<first 8 hex of sha256>.<ext>. The app (ultralytics_yolo 0.8.2) keeps its own copy of each asset model
    by file name, so an updated model must get a new name or installed apps keep running the old one."""
    import hashlib
    return f"{stem}-{hashlib.sha256(Path(model_file).read_bytes()).hexdigest()[:8]}.{ext}"


def load_config() -> dict:
    return json.loads(CONFIG_PATH.read_text(encoding="utf-8"))


def features_for(denom: str, side: str, cfg: dict | None = None) -> list[str]:
    cfg = cfg or load_config()
    try:
        return list(cfg["denominations"][denom]["sides"][side])
    except KeyError as e:
        raise SystemExit(f"No features configured for {denom}/{side} in {CONFIG_PATH}") from e


def class_names(denom: str, side: str, cfg: dict | None = None) -> list[str]:
    """Stable class order: for each feature -> [feature_genuine, feature_fake]."""
    names = []
    for f in features_for(denom, side, cfg):
        names += [f"{f}_genuine", f"{f}_fake"]
    return names


def model_id(denom: str, side: str) -> str:
    return f"{denom}_{side}"


def parse_labels(path: Path) -> dict:
    """Infer split / side / authenticity from any folder or file-name token."""
    tokens = [t for part in path.parts for t in re.split(r"[^a-z0-9]+", part.lower()) if t]
    out = {"split": None, "side": None, "auth": None}
    for t in tokens:
        if t in SPLIT_ALIASES and out["split"] is None:
            out["split"] = SPLIT_ALIASES[t]
        if t in SIDE_ALIASES:
            out["side"] = SIDE_ALIASES[t]
        if t in AUTH_ALIASES:
            out["auth"] = AUTH_ALIASES[t]
    return out


def list_images(folder: Path) -> list[Path]:
    return sorted(p for p in Path(folder).rglob("*") if p.suffix.lower() in IMG_EXT and p.is_file())


def dhash(img_bgr, size: int = 16) -> int:
    """256-bit difference hash. Different photos of the *same design* (all Rs 1000
    fronts look alike) still differ in many bits; re-saved/resized copies of the
    same photo differ in very few. Use a small threshold (default 10 bits)."""
    import cv2
    g = cv2.cvtColor(img_bgr, cv2.COLOR_BGR2GRAY) if img_bgr.ndim == 3 else img_bgr
    g = cv2.resize(g, (size + 1, size), interpolation=cv2.INTER_AREA)
    bits = (g[:, 1:] > g[:, :-1]).flatten()
    return int("".join("1" if b else "0" for b in bits), 2)


def hamming(a: int, b: int) -> int:
    return bin(a ^ b).count("1")


def note_verdict(detections: list[dict], expected_features: list[str], decision: dict) -> dict:
    """Note-level decision rule (our contribution; the paper does not specify one).

    detections: [{"cls_name": "security_thread_fake", "conf": 0.8}, ...]
    For every feature keep the most confident detection (genuine or fake variant).
    fake_score = sum of confidences of features whose best variant is *_fake;
    genuine_score likewise. Verdict:
      - UNCERTAIN if fewer than min_features distinct features were found
      - FAKE if fake_score / (fake_score + genuine_score) >= fake_ratio_threshold
      - GENUINE otherwise
    Mirrors noteVerdict() in app/yolo.js — keep both in sync.
    """
    thr = decision.get("conf_threshold", 0.35)
    best: dict[str, tuple[str, float]] = {}
    for d in detections:
        if d["conf"] < thr:
            continue
        name = d["cls_name"]
        feat, _, auth = name.rpartition("_")
        if feat not in best or d["conf"] > best[feat][1]:
            best[feat] = (auth, float(d["conf"]))
    fake = sum(c for a, c in best.values() if a == "fake")
    gen = sum(c for a, c in best.values() if a == "genuine")
    found = sorted(best)
    missing = [f for f in expected_features if f not in best]
    if len(found) < decision.get("min_features", 2):
        verdict, ratio = "UNCERTAIN", None
    else:
        ratio = fake / (fake + gen) if (fake + gen) > 0 else 0.0
        verdict = "FAKE" if ratio >= decision.get("fake_ratio_threshold", 0.5) else "GENUINE"
    return {"verdict": verdict, "fake_ratio": ratio, "fake_score": fake, "genuine_score": gen,
            "features": {f: {"auth": a, "conf": c} for f, (a, c) in best.items()},
            "missing": missing}


def write_json(path: Path, obj) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(obj, indent=2, ensure_ascii=False), encoding="utf-8")
