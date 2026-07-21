#!/usr/bin/env python3
"""Regenerate LaTeX table rows from results/*.csv (see README.md for the schema).

Prints booktabs rows to stdout; paste (or redirect) into tables/*.tex.
Usage:
    python gen_tables.py main       # per-scene rows for tab_main_benchmark.tex (E1_lambda1 + E3 + E20)
    python gen_tables.py dataset    # per-dataset averages for tab_per_dataset.tex
"""
import csv
import sys
from collections import defaultdict
from pathlib import Path

HERE = Path(__file__).parent
SCENE_ORDER = ["bicycle", "flowers", "garden", "stump", "treehill", "room",
               "counter", "kitchen", "bonsai", "truck", "train", "drjohnson", "playroom"]
DATASET_LABEL = {"m360": "Mip-NeRF 360", "tnt": "Tanks \\& Temples", "db": "Deep Blending"}


def load(csv_name):
    """rows[(scene, variant)] -> list of seed-dicts (floats parsed)."""
    rows = defaultdict(list)
    path = HERE / csv_name
    if not path.exists():
        return rows
    with open(path) as f:
        for r in csv.DictReader(f):
            for k in ("psnr", "ssim", "lpips", "num_gaussians", "train_time_s"):
                # train_time_s can be blank for runs whose wall-clock was not captured
                # (e.g. re-run metrics only); treat as 0 rather than aborting the table.
                r[k] = float(r[k]) if str(r[k]).strip() else 0.0
            rows[(r["scene"], r["variant"])].append(r)
    return rows


def mean(rs, key):
    return sum(r[key] for r in rs) / len(rs)


def fmt_g(n):
    return f"{n / 1e6:.2f}M"


def main_table():
    # Columns: LiteGS (3M) | LiteGS (1M) | AdaKeep (ours). PSNR-only bolding
    # (per-scene best across the three methods); #G/time are trade-off axes, unranked.
    adp, l3m, l1m = load("E1_lambda1.csv"), load("E3.csv"), load("E20_litegs1m.csv")
    # Each CSV holds a single variant; derive it so we don't hard-code the name.
    def only_variant(d):
        return next(iter(d))[1] if d else None
    blocks = [(l3m, only_variant(l3m)), (l1m, only_variant(l1m)), (adp, only_variant(adp))]
    for scene in SCENE_ORDER:
        psnrs = [mean(d[(scene, v)], "psnr") for d, v in blocks if d.get((scene, v))]
        best = max(psnrs) if psnrs else None
        cells = []
        for d, v in blocks:
            rows = d.get((scene, v))
            if rows:
                p = mean(rows, "psnr")
                pcell = f"\\textbf{{{p:.2f}}}" if best is not None and p == best else f"{p:.2f}"
                cells += [pcell, fmt_g(mean(rows, "num_gaussians")),
                          f"{mean(rows,'train_time_s'):.0f}s"]
            else:
                cells += ["--", "--", "--"]
        print(f" & {scene} & " + " & ".join(cells) + r" \\")


def dataset_table():
    sources = {  # variant -> csv (extend as baselines land)
        "litegs3m": "E3.csv", "litegs1m": "E20_litegs1m.csv", "adp": "E1_lambda1.csv", "speedy": "E5.csv",
    }
    per = {v: load(c) for v, c in sources.items()}
    scene_ds = {}
    for v in per.values():
        for (scene, _), rs in v.items():
            scene_ds[scene] = rs[0]["dataset"]
    for variant, data in per.items():
        cells = []
        for ds in ("m360", "tnt", "db"):
            rs = [r for (sc, _), rows in data.items() if scene_ds.get(sc) == ds for r in rows]
            if rs:
                cells += [f"{mean(rs,'psnr'):.2f}", f"{mean(rs,'ssim'):.3f}",
                          f"{mean(rs,'lpips'):.3f}", fmt_g(mean(rs, "num_gaussians"))]
            else:
                cells += ["--"] * 4
        print(f"{variant} & " + " & ".join(cells) + r" \\")


def adaptive_table():
    """Head-to-head rows for tables/tab_adaptive.tex from E27_adaptive.csv.

    Every row here is our own GH200 run under one protocol, which is the point of the
    E22-E26 campaign: the methods closest to ours used to be transcribed (\\reported).
    Restricted to the nine Mip-NeRF 360 scenes, the arena the old positional table used.

    Bolding follows main_table(): PSNR only. Primitive count and train time are
    trade-off axes, not things a method can be "best" at.
    """
    M360 = {"bicycle", "flowers", "garden", "stump", "treehill",
            "room", "counter", "kitchen", "bonsai"}
    # variant -> (display label, base method, control mode)
    LABELS = {
        "adakeep":            ("\\textbf{\\method{} (ours)}", "LiteGS", "\\textbf{auto-calibrated, knob-free}"),
        "controlgs_matched":  ("ControlGS (matched)", "3DGS", "single knob $\\lambda_\\alpha$ (swept)"),
        "taming3dgs_matched": ("Taming 3DGS (matched)", "3DGS", "preset primitive budget"),
        "dashgaussian_matched": ("DashGaussian (matched)", "3DGS", "preset primitive budget"),
        "lp3dgs_mask":        ("LP-3DGS", "RadSplat", "learned prune mask (no densify ctrl)"),
    }

    data = load("E27_adaptive.csv")
    agg = defaultdict(list)
    for (scene, variant), rows in data.items():
        if scene in M360:
            agg[variant].extend(rows)

    best_psnr = max((mean(rs, "psnr") for v, rs in agg.items() if v in LABELS),
                    default=None)
    for variant, (label, base, control) in LABELS.items():
        rs = agg.get(variant)
        if not rs:
            print(f"% {variant}: no data yet ({len(agg.get(variant, []))} rows)")
            continue
        psnr = mean(rs, "psnr")
        p = f"\\best{{{psnr:.2f}}}" if best_psnr and abs(psnr - best_psnr) < 1e-9 else f"{psnr:.2f}"
        t = mean(rs, "train_time_s")
        print(f"{label} & {p} & {mean(rs,'ssim'):.3f} & {mean(rs,'lpips'):.3f} & "
              f"{fmt_g(mean(rs,'num_gaussians'))} & {t:.0f}s & {base} & {control}"
              + r" \\" + f"  % n={len(rs)}/9 scenes")

    extra = sorted(v for v in agg if v not in LABELS)
    if extra:
        print("\n% sweep points present but not in the main table (used by fig_adaptive_pareto):")
        for v in extra:
            rs = agg[v]
            print(f"%   {v:28s} PSNR {mean(rs,'psnr'):.2f}  "
                  f"{fmt_g(mean(rs,'num_gaussians'))}  n={len(rs)}/9")


if __name__ == "__main__":
    {"main": main_table,
     "dataset": dataset_table,
     "adaptive": adaptive_table}[sys.argv[1] if len(sys.argv) > 1 else "main"]()
