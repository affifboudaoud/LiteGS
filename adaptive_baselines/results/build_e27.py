#!/usr/bin/env python3
"""Concatenate the adaptive-baseline CSVs plus AdaKeep into results/E27_adaptive.csv.

E27_adaptive.csv is the single input to both the head-to-head table
(gen_tables.py adaptive) and the Pareto figure (figs/src/make_adaptive_pareto.py),
so the paper cannot desynchronize from the runs.

Inputs (missing ones are skipped with a warning, so this is safe to run mid-campaign):
    E22_controlgs.csv     ControlGS       (E22)
    E24_taming.csv        Taming-3DGS     (E24)
    E25_lp3dgs.csv        LP-3DGS         (E25)
    E26_dashgaussian.csv  DashGaussian    (E26)
    E1_lambda1.csv        AdaKeep (ours)  -> variant rewritten to "adakeep"

Mirrors build_e16.py.
"""
import csv
import sys
from pathlib import Path

HERE = Path(__file__).parent
OUT = HERE / "E27_adaptive.csv"
FIELDS = ["scene", "dataset", "variant", "seed", "psnr", "ssim", "lpips",
          "num_gaussians", "train_time_s", "run_name"]

SOURCES = [
    ("E22_controlgs.csv", None),
    ("E24_taming.csv", None),
    ("E25_lp3dgs.csv", None),
    ("E26_dashgaussian.csv", None),
    ("E1_lambda1.csv", "adakeep"),  # our method, variant normalized from "lam1"
]


def main():
    rows, missing = [], []
    for name, force_variant in SOURCES:
        p = HERE / name
        if not p.exists():
            missing.append(name)
            print(f"[warn] {name} not present yet, skipped", file=sys.stderr)
            continue
        n = 0
        with open(p) as f:
            for r in csv.DictReader(f):
                # Drop the pre-campaign smoke runs: those are 2k-iteration harness
                # tests, not results, and would corrupt every mean and the Pareto curve.
                if "smoke" in r.get("variant", ""):
                    continue
                if force_variant:
                    r["variant"] = force_variant
                rows.append({k: r.get(k, "") for k in FIELDS})
                n += 1
        print(f"  {name:24s} {n:4d} rows")

    rows.sort(key=lambda r: (r["variant"], r["scene"]))
    with open(OUT, "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=FIELDS)
        w.writeheader()
        w.writerows(rows)

    variants = sorted({r["variant"] for r in rows})
    print(f"\nwrote {OUT} ({len(rows)} rows, {len(variants)} variants)")
    print("variants:", ", ".join(variants))
    if missing:
        print(f"\nINCOMPLETE: still waiting on {', '.join(missing)}", file=sys.stderr)


if __name__ == "__main__":
    main()
