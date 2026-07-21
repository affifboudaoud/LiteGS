#!/usr/bin/env python3
"""Interpolate, per scene, the ControlGS lambda_opacity that lands on AdaKeep's budget.

ControlGS exposes no primitive-count target: the count emerges from lambda_opacity,
whose penalty is `opacity.sum()` (train.py:186) and therefore scales with the number of
primitives. A single fixed lambda is consequently NOT a fair comparison point -- at the
paper's default 3e-7 it crushes large outdoor scenes (stump -> 377k primitives, 20.22 dB)
while leaving indoor scenes near their natural size. Comparing at fixed lambda would have
handed AdaKeep a 3-5 dB win that is an artifact of the operating point, not of quality.

So we do what the campaign plan specified: sweep lambda per scene, fit log(N_G) against
log(lambda) (the relation is close to a power law), and solve for the lambda that hits
AdaKeep's own per-scene count. Those interpolated points are then trained and become the
matched-budget ControlGS row.

Measured on stump, showing why a single lambda cannot serve every scene:
    1e-9 -> 18,413,057    1e-8 -> 7,093,363    1e-7 -> 2,393,241    3e-7 -> 376,825

Usage:
    python interp_matched_lambda.py                  # report + write the batch files
    python interp_matched_lambda.py --dry-run        # report only
"""
import argparse
import csv
import glob
import json
import math
import os
import re

ROOT = "/capstor/scratch/cscs/aboudaou/workspace/jiayi_3dgs"
OUT = f"{ROOT}/controlgs/output"
ADAKEEP = f"{ROOT}/cvpr2027_adp/results/E1_lambda1.csv"
DATA = "/capstor/scratch/cscs/aboudaou/data"

M360_OUTDOOR = ["bicycle", "flowers", "garden", "stump", "treehill"]
M360_INDOOR = ["room", "counter", "kitchen", "bonsai"]
IMAGES = {**{s: "images_4" for s in M360_OUTDOOR}, **{s: "images_2" for s in M360_INDOOR}}

GPUS_PER_NODE = 4
GATE = 0.05  # matched-count tolerance, same as extract_adaptive.py


def ply_count(run_dir):
    for p in glob.glob(f"{run_dir}/point_cloud/iteration_*/point_cloud.ply"):
        with open(p, "rb") as f:
            for _ in range(40):
                line = f.readline()
                if line.startswith(b"element vertex"):
                    return int(line.split()[2])
                if line.startswith(b"end_header"):
                    break
    return None


def collect():
    """scene -> {lambda: count} from every completed ControlGS run."""
    pts = {}
    for d in sorted(glob.glob(f"{OUT}/*_0")):
        b = os.path.basename(d)
        # <scene>_la<lambda>_<iters>_0  or  <scene>_diagL<lambda>_<iters>_0
        m = re.match(r"^(.+?)_(?:la|diagL)([0-9.]+e-?\d+)_(\d+k)_0$", b)
        if not m:
            continue
        scene, lam = m.group(1), float(m.group(2))
        n = ply_count(d)
        if n:
            pts.setdefault(scene, {})[lam] = n
    return pts


def targets():
    t = {}
    with open(ADAKEEP) as f:
        for r in csv.DictReader(f):
            t[r["scene"]] = int(r["num_gaussians"])
    return t


def fit_lambda(lam_counts, target):
    """Power-law fit of log N against log lambda; return the lambda hitting target."""
    pts = sorted((math.log10(l), math.log10(n)) for l, n in lam_counts.items() if n > 0)
    if len(pts) < 2:
        return None, "need >=2 sweep points"
    ly = math.log10(target)
    # Prefer the bracketing pair (local slope beats a global fit on a mild curve).
    below = [p for p in pts if p[1] >= ly]
    above = [p for p in pts if p[1] < ly]
    if below and above:
        x1, y1 = below[-1]
        x2, y2 = above[0]
        note = "interpolated"
    else:
        x1, y1 = pts[0]
        x2, y2 = pts[-1]
        note = "EXTRAPOLATED (target outside swept range)"
    if abs(y2 - y1) < 1e-9:
        return None, "degenerate fit"
    x = x1 + (ly - y1) * (x2 - x1) / (y2 - y1)
    return 10 ** x, note


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--dry-run", action="store_true")
    ap.add_argument("--iters", default="30000")
    args = ap.parse_args()

    pts, tgt = collect(), targets()
    rows = []
    print(f"{'scene':10s} {'sweep points (lambda -> N_G)':46s} {'target':>9s}  {'lambda*':>9s}  note")
    for scene in M360_OUTDOOR + M360_INDOOR:
        lc = pts.get(scene, {})
        if scene not in tgt:
            continue
        sweep = " ".join(f"{l:.0e}:{n/1e6:.2f}M" for l, n in sorted(lc.items()))
        lam, note = fit_lambda(lc, tgt[scene]) if lc else (None, "no sweep data yet")
        if lam:
            rows.append((scene, lam))
            print(f"{scene:10s} {sweep:46s} {tgt[scene]:>9d}  {lam:>9.3e}  {note}")
        else:
            print(f"{scene:10s} {sweep:46s} {tgt[scene]:>9d}  {'--':>9s}  {note}")

    if not rows:
        print("\nno scene has enough sweep data yet; re-run once the lambda sweep lands")
        return
    if args.dry_run:
        print(f"\n[dry-run] would write {len(rows)} matched runs")
        return

    lines = [
        f"{s}|{DATA}/mipnerf360/{s}|{IMAGES[s]}|matched|"
        f"--lambda_opacity {lam:.4e} --iterations {args.iters}"
        for s, lam in rows
    ]
    written = []
    for i in range(0, len(lines), GPUS_PER_NODE):
        p = f"{ROOT}/controlgs/matched_b{i // GPUS_PER_NODE + 1}.txt"
        with open(p, "w") as f:
            f.write("\n".join(lines[i:i + GPUS_PER_NODE]) + "\n")
        written.append(p)
    print(f"\nwrote {len(written)} batch file(s) covering {len(rows)} scenes:")
    for p in written:
        print(f"  {p}")
    print(f"\nAfter these run, verify with extract_adaptive.py that every scene lands\n"
          f"within {GATE:.0%} of its target; re-interpolate any that do not.")


if __name__ == "__main__":
    main()
