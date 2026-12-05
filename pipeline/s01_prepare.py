"""Step 1 — download NepaliNote (or use a local copy), inventory it, find
near-duplicates and make the splits.

Paper setup: 90:10 train/val on the training images, official Test folder kept
as the held-out test set. Extra rigour (ours): near-duplicate photos are grouped
so the same note never ends up in both train and val, and train↔test duplicates
are reported (and optionally dropped) to avoid leakage.

Usage:
  python pipeline/s01_prepare.py --denom rs1000                 # downloads from HF
  python pipeline/s01_prepare.py --denom rs500 --src /path/to/rs500_folder
"""
from __future__ import annotations

import argparse
import csv
import random
import re
from collections import Counter, defaultdict

import cv2

from common import WORK, dhash, hamming, list_images, load_config, parse_labels


def download(repo: str, dest) -> None:
    from huggingface_hub import snapshot_download  # gated dataset: run `huggingface-cli login` first
    snapshot_download(repo_id=repo, repo_type="dataset", local_dir=str(dest))


class DSU:
    def __init__(self, n):
        self.p = list(range(n))

    def find(self, x):
        while self.p[x] != x:
            self.p[x] = self.p[self.p[x]]
            x = self.p[x]
        return x

    def union(self, a, b):
        self.p[self.find(a)] = self.find(b)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--denom", default="rs1000")
    ap.add_argument("--src", help="local folder with the images (skip download)")
    ap.add_argument("--val-frac", type=float, default=0.10)
    ap.add_argument("--dup-dist", type=int, default=10, help="max dHash (256-bit) distance treated as the same photo")
    ap.add_argument("--drop-leaky", action="store_true", help="drop train images that duplicate a test image")
    ap.add_argument("--seed", type=int, default=42)
    a = ap.parse_args()

    cfg = load_config()
    out = WORK / a.denom
    raw = out / "raw"
    if a.src:
        src = a.src
    else:
        repo = cfg["denominations"][a.denom].get("hf_repo")
        if not repo:
            raise SystemExit("No hf_repo for this denomination; pass --src")
        if not raw.exists() or not any(raw.iterdir()):
            print(f"Downloading {repo} -> {raw}")
            download(repo, raw)
        src = raw

    rows = []
    skipped = Counter()
    for p in list_images(src):
        lab = parse_labels(p.relative_to(src))
        if not lab["side"] or not lab["auth"]:
            skipped["no side/auth in path"] += 1
            continue
        img = cv2.imread(str(p))
        if img is None:
            skipped["unreadable"] += 1
            continue
        stem = re.sub(r"[^A-Za-z0-9]+", "-", p.stem)[:60]
        rows.append({
            "id": f"{lab['side']}_{lab['auth']}_{lab['split'] or 'train'}_{stem}",
            "src": str(p.resolve()), "side": lab["side"], "auth": lab["auth"],
            "orig_split": lab["split"] or "train", "h": img.shape[0], "w": img.shape[1],
            "dhash": dhash(img),
        })
    # make ids unique
    seen = Counter()
    for r in rows:
        seen[r["id"]] += 1
        if seen[r["id"]] > 1:
            r["id"] += f"-{seen[r['id']]}"

    # near-duplicate groups
    dsu = DSU(len(rows))
    for i in range(len(rows)):
        for j in range(i + 1, len(rows)):
            if rows[i]["side"] == rows[j]["side"] and hamming(rows[i]["dhash"], rows[j]["dhash"]) <= a.dup_dist:
                dsu.union(i, j)
    groups = defaultdict(list)
    for i in range(len(rows)):
        groups[dsu.find(i)].append(i)
    leaky = 0
    for gi, members in enumerate(groups.values()):
        splits = {rows[m]["orig_split"] for m in members}
        for m in members:
            rows[m]["group"] = gi
            rows[m]["leaky"] = int("test" in splits and rows[m]["orig_split"] != "test")
            leaky += rows[m]["leaky"]
    dup_groups = sum(1 for g in groups.values() if len(g) > 1)

    # split: official test stays test; train -> train/val by group, stratified by side+auth
    rng = random.Random(a.seed)
    by_stratum = defaultdict(list)
    for gid, members in groups.items():
        tr = [m for m in members if rows[m]["orig_split"] != "test"]
        if tr:
            key = (rows[tr[0]]["side"], rows[tr[0]]["auth"])
            by_stratum[key].append(tr)
    for r in rows:
        r["split"] = "test" if r["orig_split"] == "test" else "train"
    for key, glist in by_stratum.items():
        rng.shuffle(glist)
        total = sum(len(g) for g in glist)
        n_val = 0
        for g in glist:
            if n_val >= a.val_frac * total:
                break
            for m in g:
                rows[m]["split"] = "val"
            n_val += len(g)
    if a.drop_leaky:
        rows = [r for r in rows if not r["leaky"]]

    out.mkdir(parents=True, exist_ok=True)
    fields = ["id", "src", "split", "side", "auth", "orig_split", "w", "h", "group", "leaky", "dhash"]
    with open(out / "manifest.csv", "w", newline="", encoding="utf-8") as f:
        wr = csv.DictWriter(f, fieldnames=fields, extrasaction="ignore")
        wr.writeheader()
        wr.writerows(rows)

    table = Counter((r["split"], r["side"], r["auth"]) for r in rows)
    print(f"\nImages: {len(rows)}   skipped: {dict(skipped)}")
    print(f"Near-duplicate groups: {dup_groups}   train images duplicating a test image: {leaky}"
          + (" (dropped)" if a.drop_leaky else ""))
    print(f"{'split':6} {'side':6} {'auth':8} count")
    for k in sorted(table):
        print(f"{k[0]:6} {k[1]:6} {k[2]:8} {table[k]}")
    sizes = Counter((r["w"], r["h"]) for r in rows).most_common(3)
    print("Most common image sizes:", sizes)
    print(f"Manifest -> {out / 'manifest.csv'}")


if __name__ == "__main__":
    main()
