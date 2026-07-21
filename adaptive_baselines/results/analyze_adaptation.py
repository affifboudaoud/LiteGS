#!/usr/bin/env python3
r"""Measure ADAPTATION quality, not quality at someone else's budget.

Why this exists
---------------
The matched-budget table answers "given the same primitive count, who reconstructs
better?". That isolates the keep/split mechanism but deliberately removes the thing
\method{} actually claims: choosing a good per-scene operating point by itself. It also
makes OUR chosen count the reference, which quietly favours us.

This script asks the question the paper is really about, and asks it the way
sec 4.3 already does for \method{} vs fixed keep ratios: for each method that HAS an
automatic mode, does its self-selected point lie on that method's OWN knob-swept
frontier, and what did it cost to get there?

A method is only credited with adaptation if it selects the operating point itself:
    AdaKeep       auto  (calibrated keep ratio)
    DashGaussian  auto  (momentum-based primitive upper bound)
    LP-3DGS       auto  (learned prune mask)
    Taming-3DGS   NO    (requires a preset budget)
    ControlGS     NO    (lambda_opacity is a user preference knob)
The last two can only appear as frontiers. That is itself a finding: they cannot
self-select at all, so "1 run vs N runs" is not a tuning detail but a capability gap.

Reported per method:
  * where the automatic point lands (PSNR, N_G)
  * `dominated`: does a point on its own frontier beat it on BOTH axes? If yes the
    adaptation left quality or size on the table.
  * `frontier gap`: PSNR of the auto point minus the frontier's PSNR interpolated at the
    same N_G. >= 0 means the automatic choice is on or above its own frontier.
  * runs needed to reach the operating point (1 if automatic, else the sweep size).

Usage: python analyze_adaptation.py
"""
import csv
from collections import defaultdict
from pathlib import Path

HERE = Path(__file__).parent
M360 = ["bicycle", "flowers", "garden", "stump", "treehill",
        "room", "counter", "kitchen", "bonsai"]

# method -> (label, auto-mode variant or None, frontier variant prefix)
METHODS = [
    ("AdaKeep (ours)",  "adakeep",             None),          # frontier from E2.csv
    ("DashGaussian",    "dashgaussian_auto",   "dashgaussian_b"),
    ("LP-3DGS",         "lp3dgs_mask",         "lp3dgs_p"),
    ("Taming-3DGS",     None,                  "taming3dgs_b"),
    ("ControlGS",       None,                  "controlgs_la"),
]


def load(name):
    p = HERE / name
    rows = []
    if not p.exists():
        return rows
    with open(p) as f:
        for r in csv.DictReader(f):
            try:
                r["psnr"] = float(r["psnr"])
                r["num_gaussians"] = float(r["num_gaussians"])
            except (ValueError, KeyError):
                continue
            rows.append(r)
    return rows


def mean_over(rows, variant_test, scenes):
    """Mean (psnr, N_G) over `scenes` for variants passing variant_test, complete only."""
    by_variant = defaultdict(dict)
    for r in rows:
        if r["scene"] in scenes and variant_test(r["variant"]):
            by_variant[r["variant"]][r["scene"]] = (r["psnr"], r["num_gaussians"])
    out = {}
    for v, d in by_variant.items():
        if len(d) == len(scenes):  # only complete sweeps are comparable
            out[v] = (sum(p for p, _ in d.values()) / len(d),
                      sum(g for _, g in d.values()) / len(d))
    return out


def frontier_psnr_at(frontier, target_g):
    """Interpolate the frontier's PSNR at a given primitive count (log-count linear)."""
    pts = sorted(frontier.values(), key=lambda t: t[1])
    if len(pts) < 2:
        return None
    import math
    lg = math.log10(target_g)
    for (p1, g1), (p2, g2) in zip(pts, pts[1:]):
        if g1 <= target_g <= g2:
            l1, l2 = math.log10(g1), math.log10(g2)
            if abs(l2 - l1) < 1e-12:
                return (p1 + p2) / 2
            return p1 + (p2 - p1) * (lg - l1) / (l2 - l1)
    return None  # outside the swept range


def main():
    e27 = load("E27_adaptive.csv")
    e2 = load("E2.csv")  # AdaKeep's own fixed-keep-ratio sweep (paper sec 4.3)

    print("ADAPTATION QUALITY -- automatic point vs the method's OWN frontier")
    print(f"Mip-NeRF 360, {len(M360)} scenes, means over complete runs only\n")
    print(f"{'method':16s} {'auto point':>18s}  {'on own frontier':>16s}  {'runs':>5s}  note")

    for label, auto_v, front_pre in METHODS:
        if label.startswith("AdaKeep"):
            frontier = mean_over(e2, lambda v: v.startswith("fixed"), M360)
        else:
            frontier = mean_over(e27, lambda v, p=front_pre: p and v.startswith(p), M360)
        auto = mean_over(e27, lambda v, a=auto_v: a is not None and v == a, M360)

        if auto_v is None:
            n = len(frontier)
            print(f"{label:16s} {'-- none --':>18s}  {'n/a':>16s}  {n if n else '?':>5}  "
                  f"no automatic mode: operating point must be preset")
            continue
        if not auto:
            print(f"{label:16s} {'(incomplete)':>18s}  {'--':>16s}  {'1':>5s}  "
                  f"auto run not finished on all {len(M360)} scenes")
            continue

        ap, ag = next(iter(auto.values()))
        cell = f"{ap:.2f} @ {ag/1e6:.2f}M"
        if len(frontier) < 2:
            print(f"{label:16s} {cell:>18s}  {'no frontier':>16s}  {'1':>5s}  "
                  f"sweep incomplete")
            continue

        dominated = [v for v, (p, g) in frontier.items() if p > ap and g <= ag]
        fp = frontier_psnr_at(frontier, ag)
        gap = f"{ap - fp:+.2f} dB" if fp is not None else "outside sweep"
        verdict = "yes" if (fp is not None and ap >= fp) else ("no" if fp is not None else "?")
        note = ("on/above its own frontier" if verdict == "yes"
                else f"dominated by {len(dominated)} sweep point(s)" if dominated
                else "below its own frontier")
        print(f"{label:16s} {cell:>18s}  {verdict + ' (' + gap + ')':>16s}  {'1':>5s}  {note}")

    print("\nfrontier detail (mean over complete scenes):")
    for label, auto_v, front_pre in METHODS:
        if label.startswith("AdaKeep"):
            fr = mean_over(e2, lambda v: v.startswith("fixed"), M360)
        else:
            fr = mean_over(e27, lambda v, p=front_pre: p and v.startswith(p), M360)
        if fr:
            pts = " ".join(f"{g/1e6:.2f}M:{p:.2f}"
                           for p, g in sorted(fr.values(), key=lambda t: t[1]))
            print(f"  {label:16s} {pts}")

    print("\nReading: a method is only credited with ADAPTATION if it picks the operating\n"
          "point itself. Taming-3DGS and ControlGS cannot, so they appear as frontiers\n"
          "only -- reaching any given point costs them a sweep, not one run.")


if __name__ == "__main__":
    main()
