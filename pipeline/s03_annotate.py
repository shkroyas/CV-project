"""Step 3 — annotation with the VGG Image Annotator (VIA), as in the paper,
but with automatic pre-annotation so you only draw polygons on 1–3 notes per side.

  init       copy a few reference notes per side + a ready VIA project
             (the "feature" dropdown is pre-filled from config/features.json)
  propagate  align every other note to the annotated references
             (SIFT/ORB + RANSAC homography) and warp the polygons onto it.
             Badly aligned notes go into a small review project.

Workflow (≈30–60 min of manual work instead of ~4000 polygons):
  1. python pipeline/s03_annotate.py init --denom rs1000
  2. Open VIA 2 (https://www.robots.ox.ac.uk/~vgg/software/via/ -> Version 2, via.html)
     Project > Load  work/rs1000/annotate/front/reference.via.json
     Project > Add local files  -> select the images in the same folder
     Draw a polygon round each security feature, pick its name in the dropdown.
     Project > Save  -> save as work/rs1000/annotate/front/reference_annotated.json
     (repeat for back)
  3. python pipeline/s03_annotate.py propagate --denom rs1000
  4. Open work/rs1000/annotate/<side>/review.via.json the same way, fix the few
     flagged notes, save as review_done.json in that folder. Look at qa_<side>.jpg.
"""
from __future__ import annotations

import argparse
import csv
import json
import shutil
from pathlib import Path

import cv2
import numpy as np

from common import WORK, features_for, load_config, write_json

ALIGN_SIDE = 1000


# ---------------------------------------------------------------- VIA helpers
def via_project(name: str, features: list[str], entries: list[dict], attr: str) -> dict:
    meta, ids = {}, []
    for e in entries:
        key = f"{e['filename']}{e['size']}"
        meta[key] = {"filename": e["filename"], "size": e["size"],
                     "regions": e.get("regions", []), "file_attributes": {}}
        ids.append(key)
    return {
        "_via_settings": {
            "ui": {"annotation_editor_height": 25, "annotation_editor_fontsize": 0.8,
                   "leftsidebar_width": 18,
                   "image_grid": {"img_height": 80, "rshape_fill": "none", "rshape_fill_opacity": 0.3,
                                  "rshape_stroke": "yellow", "rshape_stroke_width": 2,
                                  "show_region_shape": True, "show_image_policy": "all"},
                   "image": {"region_label": attr, "region_color": attr,
                             "region_label_font": "10px Sans",
                             "on_image_annotation_editor_placement": "NEAR_REGION"}},
            "core": {"buffer_size": 18, "filepath": {}, "default_filepath": ""},
            "project": {"name": name},
        },
        "_via_img_metadata": meta,
        "_via_attributes": {
            "region": {attr: {"type": "dropdown", "description": "security feature",
                              "options": {f: f for f in features}, "default_options": {}}},
            "file": {},
        },
        "_via_data_format_version": "2.0.10",
        "_via_image_id_list": ids,
    }


def read_via(path: Path) -> dict[str, list[dict]]:
    """filename -> [{"feature": str, "points": [(x, y), ...]}]. Accepts project or export JSON."""
    d = json.loads(Path(path).read_text(encoding="utf-8"))
    meta = d.get("_via_img_metadata", d)
    cfg = load_config()
    attr = cfg.get("region_attribute", "feature")
    out = {}
    for v in meta.values():
        regs = []
        for r in v.get("regions", []):
            sa, ra = r["shape_attributes"], r.get("region_attributes", {})
            val = ra.get(attr)
            if isinstance(val, dict):  # checkbox style
                val = next((k for k, on in val.items() if on), None)
            if not val:
                continue
            if sa["name"] in ("polygon", "polyline"):
                pts = list(zip(sa["all_points_x"], sa["all_points_y"]))
            elif sa["name"] == "rect":
                x, y, w, h = sa["x"], sa["y"], sa["width"], sa["height"]
                pts = [(x, y), (x + w, y), (x + w, y + h), (x, y + h)]
            else:
                continue
            if len(pts) >= 3:
                regs.append({"feature": val.strip(), "points": [(float(a), float(b)) for a, b in pts]})
        out[v["filename"]] = regs
    return out


def to_via_regions(regs, attr):
    return [{"shape_attributes": {"name": "polygon",
                                  "all_points_x": [int(round(x)) for x, _ in r["points"]],
                                  "all_points_y": [int(round(y)) for _, y in r["points"]]},
             "region_attributes": {attr: r["feature"]}} for r in regs]


# ---------------------------------------------------------------- alignment
def make_detector():
    if hasattr(cv2, "SIFT_create"):
        return cv2.SIFT_create(4000), cv2.NORM_L2
    return cv2.ORB_create(5000), cv2.NORM_HAMMING


def features_of(img, det):
    s = ALIGN_SIDE / max(img.shape[:2])
    g = cv2.cvtColor(cv2.resize(img, None, fx=s, fy=s, interpolation=cv2.INTER_AREA), cv2.COLOR_BGR2GRAY)
    g = cv2.createCLAHE(2.0, (8, 8)).apply(g)
    kp, des = det.detectAndCompute(g, None)
    return kp, des, s, g.shape


def align(ref_f, tgt_f, norm):
    """Homography mapping reference pixels -> target pixels (full resolution)."""
    kp1, d1, s1, _ = ref_f
    kp2, d2, s2, shp2 = tgt_f
    if d1 is None or d2 is None or len(kp1) < 8 or len(kp2) < 8:
        return None, 0, 0.0
    m = cv2.BFMatcher(norm).knnMatch(d1, d2, k=2)
    good = [a for a, b in (p for p in m if len(p) == 2) if a.distance < 0.75 * b.distance]
    if len(good) < 12:
        return None, len(good), 0.0
    p1 = np.float32([kp1[g.queryIdx].pt for g in good]) / s1
    p2 = np.float32([kp2[g.trainIdx].pt for g in good]) / s2
    H, mask = cv2.findHomography(p1, p2, cv2.RANSAC, 6.0 / s2)
    if H is None:
        return None, 0, 0.0
    inl = int(mask.sum())
    return H, inl, inl / len(good)


def sane(H, ref_shape, tgt_shape) -> bool:
    h, w = ref_shape[:2]
    c = cv2.perspectiveTransform(np.float32([[0, 0], [w, 0], [w, h], [0, h]])[None], H)[0]
    area = cv2.contourArea(c)
    tgt_area = tgt_shape[0] * tgt_shape[1]
    return cv2.isContourConvex(c.astype(np.float32)) and 0.3 * tgt_area < area < 2.0 * tgt_area


def warp_regions(regs, H, shape):
    h, w = shape[:2]
    out = []
    for r in regs:
        pts = cv2.perspectiveTransform(np.float32(r["points"])[None], H)[0]
        pts[:, 0] = np.clip(pts[:, 0], 0, w - 1)
        pts[:, 1] = np.clip(pts[:, 1], 0, h - 1)
        if cv2.contourArea(pts) > 25:
            out.append({"feature": r["feature"], "points": [(float(x), float(y)) for x, y in pts]})
    return out


def draw_overlay(img, regs, color=(0, 255, 255)):
    vis = img.copy()
    for r in regs:
        pts = np.int32(r["points"])
        cv2.polylines(vis, [pts], True, color, max(2, img.shape[1] // 400))
        cv2.putText(vis, r["feature"], tuple(pts[0]), cv2.FONT_HERSHEY_SIMPLEX,
                    img.shape[1] / 1600, color, max(1, img.shape[1] // 800))
    return vis


# ---------------------------------------------------------------- commands
def load_manifest(denom):
    p = WORK / denom / "manifest.csv"
    rows = list(csv.DictReader(open(p, encoding="utf-8")))
    if not rows or "image" not in rows[0]:
        raise SystemExit("Run s02_autocrop.py first (manifest has no 'image' column)")
    return rows


def cmd_init(a):
    cfg = load_config()
    attr = cfg.get("region_attribute", "feature")
    rows = load_manifest(a.denom)
    for side in ("front", "back"):
        feats = features_for(a.denom, side, cfg)
        folder = WORK / a.denom / "annotate" / side
        folder.mkdir(parents=True, exist_ok=True)
        picks = []
        for auth, n in (("genuine", a.n_genuine), ("fake", a.n_fake)):
            cand = [r for r in rows if r["side"] == side and r["auth"] == auth and r["split"] == "train"]
            cand.sort(key=lambda r: -float(r.get("crop_score", 1)))   # cleanest crops first
            picks += cand[:n]
        entries = []
        for r in picks:
            src = Path(r["image"])
            dst = folder / src.name
            shutil.copy2(src, dst)
            entries.append({"filename": dst.name, "size": dst.stat().st_size})
        write_json(folder / "reference.via.json", via_project(f"{a.denom}_{side}_reference", feats, entries, attr))
        print(f"[{side}] {len(entries)} reference notes + reference.via.json in {folder}")
    print("\nNext: annotate them in VIA and save as reference_annotated.json in each side folder"
          " (see the docstring at the top of this file).")


def cmd_propagate(a):
    cfg = load_config()
    attr = cfg.get("region_attribute", "feature")
    rows = load_manifest(a.denom)
    det, norm = make_detector()
    for side in ("front", "back"):
        folder = WORK / a.denom / "annotate" / side
        ref_path = folder / "reference_annotated.json"
        if not ref_path.exists():
            print(f"[{side}] skipped — {ref_path} not found")
            continue
        feats = set(features_for(a.denom, side, cfg))
        refs = []
        for fn, regs in read_via(ref_path).items():
            bad = {r["feature"] for r in regs} - feats
            if bad:
                print(f"  warning: {fn} uses unknown features {bad} — fix config or labels")
            if regs and (folder / fn).exists():
                img = cv2.imread(str(folder / fn))
                refs.append({"fn": fn, "img": img, "regs": regs, "f": features_of(img, det)})
        if not refs:
            print(f"[{side}] no annotated references found in {ref_path}")
            continue
        ref_names = {r["fn"] for r in refs}
        auto, flagged, report, qa = [], [], [], []
        targets = [r for r in rows if r["side"] == side]
        for i, r in enumerate(targets):
            p = Path(r["image"])
            img = cv2.imread(str(p))
            entry = {"filename": p.name, "size": p.stat().st_size}
            if p.name in ref_names:
                regs = next(x["regs"] for x in refs if x["fn"] == p.name)
                entry["regions"] = to_via_regions(regs, attr)
                auto.append(entry)
                report.append({"image": p.name, "ref": "self", "inliers": -1, "ratio": 1, "status": "reference"})
                continue
            tf = features_of(img, det)
            best = (None, 0, 0.0, None)
            for ref in refs:
                H, inl, ratio = align(ref["f"], tf, norm)
                if H is not None and inl > best[1] and sane(H, ref["img"].shape, img.shape):
                    best = (H, inl, ratio, ref)
            H, inl, ratio, ref = best
            ok = H is not None and inl >= a.min_inliers and ratio >= a.min_ratio
            regs = warp_regions(ref["regs"], H, img.shape) if H is not None else []
            entry["regions"] = to_via_regions(regs, attr)
            (auto if ok else flagged).append(entry)
            report.append({"image": p.name, "ref": ref["fn"] if ref else "", "inliers": inl,
                           "ratio": round(ratio, 3), "status": "auto" if ok else "REVIEW"})
            if ok and len(qa) < 24:
                qa.append(cv2.resize(draw_overlay(img, regs), (480, 225)))
            if (i + 1) % 50 == 0:
                print(f"  [{side}] {i + 1}/{len(targets)}")
        feats_l = features_for(a.denom, side, cfg)
        write_json(folder / "auto_all.via.json", via_project(f"{a.denom}_{side}_auto", feats_l, auto, attr))
        write_json(folder / "review.via.json", via_project(f"{a.denom}_{side}_review", feats_l, flagged, attr))
        with open(folder / "alignment.csv", "w", newline="", encoding="utf-8") as f:
            wr = csv.DictWriter(f, fieldnames=list(report[0].keys()))
            wr.writeheader()
            wr.writerows(report)
        if qa:
            while len(qa) % 4:
                qa.append(np.zeros_like(qa[0]))
            cv2.imwrite(str(folder / f"qa_{side}.jpg"),
                        np.vstack([np.hstack(qa[k:k + 4]) for k in range(0, len(qa), 4)]))
        print(f"[{side}] auto-annotated {len(auto)}, need review {len(flagged)} -> {folder}/review.via.json")
        print(f"        check overlays in {folder}/qa_{side}.jpg")


def main():
    ap = argparse.ArgumentParser()
    sub = ap.add_subparsers(dest="cmd", required=True)
    i = sub.add_parser("init")
    i.add_argument("--denom", default="rs1000")
    i.add_argument("--n-genuine", type=int, default=2)
    i.add_argument("--n-fake", type=int, default=1)
    p = sub.add_parser("propagate")
    p.add_argument("--denom", default="rs1000")
    p.add_argument("--min-inliers", type=int, default=40)
    p.add_argument("--min-ratio", type=float, default=0.25)
    a = ap.parse_args()
    {"init": cmd_init, "propagate": cmd_propagate}[a.cmd](a)


if __name__ == "__main__":
    main()
