#!/usr/bin/env python3
"""Extract the adaptive-baseline campaign runs (E22/E24/E25/E26) into per-method CSVs.

Generalizes results/extract_mcmc.py to the four methods re-run for the head-to-head
adaptive comparison, and replaces its tqdm-regex wall-clock scrape with the
train_time.txt written by each run_e2*.sh (minisplatting/extract_e21.py pattern),
which is exact rather than best-effort.

Usage:
    python extract_adaptive.py --method controlgs   > /dev/null   # writes E22_controlgs.csv
    python extract_adaptive.py --method all

Output schema matches results/README.md:
    scene,dataset,variant,seed,psnr,ssim,lpips,num_gaussians,train_time_s,run_name

Verification behaviour (V4 in the campaign plan):
  * a run whose training did not reach its final iteration is REJECTED even if a
    stale results.json exists, since a mid-training crash can leave one behind;
  * runs matched to AdaKeep's per-scene count are gated at 5% and the gate table is
    printed, so an off-budget scene can never be quietly averaged in.
"""
import argparse
import csv
import json
import os
import re
import sys

ROOT = "/capstor/scratch/cscs/aboudaou/workspace/jiayi_3dgs"
RESULTS = f"{ROOT}/cvpr2027_adp/results"
ADAKEEP_CSV = f"{RESULTS}/E1_lambda1.csv"

DATASET = {
    "bicycle": "m360", "flowers": "m360", "garden": "m360", "stump": "m360",
    "treehill": "m360", "bonsai": "m360", "counter": "m360", "kitchen": "m360",
    "room": "m360", "truck": "tnt", "train": "tnt",
    "drjohnson": "db", "playroom": "db",
}

# method -> (repo dir, output CSV, experiment id)
METHODS = {
    "controlgs":    ("controlgs",    "E22_controlgs.csv",    "E22"),
    "taming3dgs":   ("taming3dgs",   "E24_taming.csv",       "E24"),
    "lp3dgs":       ("lp3dgs",       "E25_lp3dgs.csv",       "E25"),
    "dashgaussian": ("dashgaussian", "E26_dashgaussian.csv", "E26"),
}

FIELDS = ["scene", "dataset", "variant", "seed", "psnr", "ssim", "lpips",
          "num_gaussians", "train_time_s", "run_name"]


def ply_vertex_count(ply):
    with open(ply, "rb") as f:
        for _ in range(40):
            line = f.readline()
            if line.startswith(b"element vertex"):
                return int(line.split()[2])
            if line.startswith(b"end_header"):
                break
    return None


def train_time_s(run_dir):
    """Exact wall-clock, written by run_e2*.sh as 'train_time_s <n>'."""
    p = os.path.join(run_dir, "train_time.txt")
    if not os.path.exists(p):
        return ""
    m = re.search(r"train_time_s\s+(\d+)", open(p, errors="ignore").read())
    return float(m.group(1)) if m else ""


def training_completed(log_path, iters):
    """V4: a stale results.json from a crashed run must not be trusted."""
    if not os.path.exists(log_path):
        return False, "no training log"
    txt = open(log_path, errors="ignore").read()
    if f"{iters}/{iters}" in txt or f"[ITER {iters}]" in txt:
        return True, ""
    if re.search(r"Training complete", txt):
        return True, ""
    return False, f"log never reached iteration {iters}"


def iters_from_variant(extra_or_variant, default=30000):
    m = re.search(r"(\d+)k\b", extra_or_variant)
    if m:
        return int(m.group(1)) * 1000
    return default


def load_adakeep_targets():
    t = {}
    if os.path.exists(ADAKEEP_CSV):
        with open(ADAKEEP_CSV) as f:
            for r in csv.DictReader(f):
                t[r["scene"]] = int(r["num_gaussians"])
    return t


def extract(method, targets):
    repo, out_name, eid = METHODS[method]
    out_dir = f"{ROOT}/{repo}/output"
    log_dir = f"{ROOT}/{repo}/logs"
    out_csv = f"{RESULTS}/{out_name}"

    if not os.path.isdir(out_dir):
        print(f"[{method}] no output dir {out_dir}, nothing to extract", file=sys.stderr)
        return

    rows, gate, rejected = [], [], []
    for run in sorted(os.listdir(out_dir)):
        d = os.path.join(out_dir, run)
        if not os.path.isdir(d):
            continue
        # run dir name is <scene>_<variant>_<seed>
        m = re.match(r"^(.+?)_(.+)_(\d+)$", run)
        if not m:
            print(f"[{method}] {run}: unparseable run name, skipped", file=sys.stderr)
            continue
        scene, variant, seed = m.group(1), m.group(2), int(m.group(3))
        if scene not in DATASET:
            print(f"[{method}] {run}: unknown scene '{scene}', skipped", file=sys.stderr)
            continue

        iters = iters_from_variant(variant)
        rj = os.path.join(d, "results.json")
        ply = os.path.join(d, "point_cloud", f"iteration_{iters}", "point_cloud.ply")
        log = os.path.join(log_dir, f"{run}.log")

        if not os.path.exists(rj):
            print(f"[{method}] {run}: no results.json, skipped", file=sys.stderr)
            continue
        ok, why = training_completed(log, iters)
        if not ok:
            rejected.append((run, why))
            print(f"[{method}] {run}: REJECTED ({why})", file=sys.stderr)
            continue
        if not os.path.exists(ply):
            print(f"[{method}] {run}: missing {ply}, skipped", file=sys.stderr)
            continue

        with open(rj) as fp:
            j = json.load(fp)
        key = f"ours_{iters}" if f"ours_{iters}" in j else next(iter(j))
        ng = ply_vertex_count(ply)
        rows.append({
            "scene": scene, "dataset": DATASET[scene], "variant": f"{method}_{variant}",
            "seed": seed,
            "psnr": round(j[key]["PSNR"], 4),
            "ssim": round(j[key]["SSIM"], 4),
            "lpips": round(j[key]["LPIPS"], 4),
            "num_gaussians": ng if ng is not None else "",
            "train_time_s": train_time_s(d),
            "run_name": run,
        })
        if variant.startswith("matched") and ng and scene in targets:
            tgt = targets[scene]
            gate.append((scene, ng, tgt, abs(ng - tgt) / tgt))

    rows.sort(key=lambda r: (r["variant"], r["scene"]))
    with open(out_csv, "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=FIELDS)
        w.writeheader()
        w.writerows(rows)
    print(f"[{eid}] wrote {out_csv} ({len(rows)} rows, {len(rejected)} rejected)")

    if gate:
        print(f"\n=== [{method}] matched-count gate  |num_G - AdaKeep| / AdaKeep ===")
        bad = 0
        for scene, ng, tgt, err in sorted(gate, key=lambda x: -x[3]):
            flag = "  <-- OFF >5%" if err > 0.05 else ""
            bad += err > 0.05
            print(f"  {scene:10s} num_G={ng:>9d}  target={tgt:>9d}  err={err*100:5.1f}%{flag}")
        print(f"  {bad} scene(s) exceed the 5% matched-count tolerance\n")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--method", required=True,
                    choices=list(METHODS) + ["all"])
    args = ap.parse_args()
    targets = load_adakeep_targets()
    for m in (list(METHODS) if args.method == "all" else [args.method]):
        extract(m, targets)


if __name__ == "__main__":
    main()
