#!/usr/bin/env python3
"""F7: head-to-head Pareto figure -- adaptive density-control methods, same hardware.

Test PSNR vs. final primitive count, averaged over the nine Mip-NeRF 360 scenes.
One curve per baseline, traced through its knob sweep (E22/E24/E25/E26); AdaKeep is a
single star, because it has no knob to sweep. The absence of a curve under the star is
the argument: a knob-free run lands on a frontier the others need N runs to trace.

Reads
  - results/E27_adaptive.csv   (built by results/build_e27.py)
Writes
  - figs/fig_adaptive_pareto.pdf

Runs cleanly on partial data: knob points with no completed scenes are skipped and
reported, so this is safe to re-run mid-campaign. Idempotent.

Run:  python figs/src/make_adaptive_pareto.py    (CPU only)
"""
import csv
import os
import re
from collections import defaultdict
from pathlib import Path

# Keep matplotlib's font cache off /users: home is near quota, and a full home makes
# the cache silently unwritable, which surfaces much later as a "failed to find font
# DejaVu Sans" crash rather than a disk error.
os.environ.setdefault("MPLCONFIGDIR", "/capstor/scratch/cscs/aboudaou/mpl_cache")
os.makedirs(os.environ["MPLCONFIGDIR"], exist_ok=True)

import matplotlib as mpl

mpl.use("Agg")
import matplotlib.pyplot as plt

PAPER = Path(__file__).resolve().parents[2]
E27 = PAPER / "results" / "E27_adaptive.csv"
OUT_PDF = PAPER / "figs" / "fig_adaptive_pareto.pdf"

M360 = ["bicycle", "flowers", "garden", "stump", "treehill",
        "room", "counter", "kitchen", "bonsai"]

# variant prefix -> (legend label, color, marker)
METHODS = {
    "controlgs":    ("ControlGS",     "#d62728", "o"),
    "taming3dgs":   ("Taming-3DGS",   "#1f77b4", "s"),
    "lp3dgs":       ("LP-3DGS",       "#2ca02c", "^"),
    "dashgaussian": ("DashGaussian",  "#ff7f0e", "D"),
}
OURS = "adakeep"


def knob_sort_key(variant):
    """Order sweep points along the knob axis (lambda_opacity, budget, prune_percent)."""
    m = re.search(r"(\d+(?:\.\d+)?(?:e-?\d+)?)", variant.split("_", 1)[-1])
    return float(m.group(1)) if m else 0.0


def main():
    if not E27.exists():
        raise SystemExit(f"missing {E27}; run results/build_e27.py first")

    # (variant) -> {scene: (psnr, ng)}
    by_variant = defaultdict(dict)
    with open(E27) as f:
        for r in csv.DictReader(f):
            if r["scene"] not in M360 or not r["num_gaussians"]:
                continue
            by_variant[r["variant"]][r["scene"]] = (
                float(r["psnr"]), float(r["num_gaussians"]))

    fig, ax = plt.subplots(figsize=(5.0, 3.6))
    skipped = []

    for prefix, (label, color, marker) in METHODS.items():
        pts = []
        for variant, scenes in by_variant.items():
            if not variant.startswith(prefix + "_"):
                continue
            if len(scenes) < len(M360):
                skipped.append(f"{variant}: {len(scenes)}/{len(M360)} scenes")
                continue
            psnr = sum(p for p, _ in scenes.values()) / len(scenes)
            ng = sum(g for _, g in scenes.values()) / len(scenes)
            pts.append((ng, psnr, variant))
        if not pts:
            continue
        pts.sort(key=lambda t: knob_sort_key(t[2]))
        xs = [p[0] / 1e6 for p in pts]
        ys = [p[1] for p in pts]
        ax.plot(xs, ys, marker=marker, color=color, label=label,
                lw=1.4, ms=4.5, alpha=0.9, zorder=2)

    ours = by_variant.get(OURS, {})
    if len(ours) == len(M360):
        px = sum(g for _, g in ours.values()) / len(ours) / 1e6
        py = sum(p for p, _ in ours.values()) / len(ours)
        ax.plot([px], [py], marker="*", ms=17, color="k", ls="none",
                label="AdaKeep (ours), no sweep", zorder=5)
    else:
        skipped.append(f"{OURS}: {len(ours)}/{len(M360)} scenes")

    ax.set_xlabel(r"Final primitives $N_G$ (M), Mip-NeRF 360 mean")
    ax.set_ylabel("Test PSNR (dB)")
    ax.grid(alpha=0.25, lw=0.5)
    ax.legend(fontsize=7.5, loc="lower right", framealpha=0.92)
    fig.tight_layout()
    fig.savefig(OUT_PDF)
    print(f"wrote {OUT_PDF}")

    if skipped:
        print("\nincomplete (skipped):")
        for s in sorted(skipped):
            print(f"  {s}")


if __name__ == "__main__":
    main()
