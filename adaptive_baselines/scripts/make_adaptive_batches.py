#!/usr/bin/env python3
"""Generate all batch + queue files for the E22-E26 adaptive-baseline campaign.

Protocol is taken verbatim from the AdaKeep runs it must be compared against
(repro/lam1_b*.txt, which produced cvpr2027_adp/results/E1_lambda1.csv):
    m360 outdoor  -> images_4
    m360 indoor   -> images_2
    T&T, DeepBlend-> images
Any deviation here silently shifts PSNR by more than the effect being measured
(V3 in the campaign plan), so the resolution map lives in exactly one place: SCENES.

Batch line format (shared by run_e22/24/25/26.sh):
    name|source_path|image_folder|variant|extra_flags

Stages:
    stage0  V2 reproduction gate: 4 probe scenes per method at PUBLISHED defaults.
    stage1  matched-AdaKeep-budget point, all 13 scenes.
            ControlGS is excluded: it has no count target, so its matched knob must
            be interpolated from the stage2 sweep (see campaign plan section 3).
    stage2  5-point knob sweep, 9 Mip-NeRF 360 scenes (the arena of tab_baselines).
"""
import pathlib

ROOT = pathlib.Path("/capstor/scratch/cscs/aboudaou/workspace/jiayi_3dgs")
DATA = pathlib.Path("/capstor/scratch/cscs/aboudaou/data")
GPUS_PER_NODE = 4

# name -> (source_path, image_folder, dataset)
SCENES = {
    "bicycle":   (DATA / "mipnerf360/bicycle",  "images_4", "m360"),
    "flowers":   (DATA / "mipnerf360/flowers",  "images_4", "m360"),
    "garden":    (DATA / "mipnerf360/garden",   "images_4", "m360"),
    "stump":     (DATA / "mipnerf360/stump",    "images_4", "m360"),
    "treehill":  (DATA / "mipnerf360/treehill", "images_4", "m360"),
    "room":      (DATA / "mipnerf360/room",     "images_2", "m360"),
    "counter":   (DATA / "mipnerf360/counter",  "images_2", "m360"),
    "kitchen":   (DATA / "mipnerf360/kitchen",  "images_2", "m360"),
    "bonsai":    (DATA / "mipnerf360/bonsai",   "images_2", "m360"),
    "truck":     (ROOT / "{repo}/scenes/truck", "images",   "tnt"),
    "train":     (ROOT / "{repo}/scenes/train", "images",   "tnt"),
    "drjohnson": (DATA / "deep_blending/drjohnson", "images", "db"),
    "playroom":  (DATA / "deep_blending/playroom",  "images", "db"),
}
M360 = [s for s, v in SCENES.items() if v[2] == "m360"]
ALL13 = list(SCENES)
PROBE = ["garden", "room", "truck", "drjohnson"]  # one per dataset family, mixed in/outdoor

# AdaKeep per-scene final counts -- the matched-budget targets.
# Source: cvpr2027_adp/results/E1_lambda1.csv (num_gaussians column).
ADAKEEP_NG = {
    "bicycle": 1161344, "bonsai": 696320, "counter": 841088, "drjohnson": 639872,
    "flowers": 1096704, "garden": 935168, "kitchen": 725376, "playroom": 643584,
    "room": 665344, "stump": 891008, "train": 1179264, "treehill": 1051136,
    "truck": 1081984,
}

# Taming "big" mode per-scene budgets (code/full_eval.py:21) -- the config behind the
# 3.01M row currently transcribed in our Table 1. Used as the stage0 reproduction target.
TAMING_BIG = {
    "bicycle": 5987095, "flowers": 3618411, "garden": 5728191, "stump": 4867429,
    "treehill": 3770257, "room": 1548960, "counter": 1190919, "kitchen": 1803735,
    "bonsai": 1252367, "truck": 2584171, "train": 1085480, "playroom": 2326100,
    "drjohnson": 3273600,
}


def src_for(scene, repo):
    path, img, _ = SCENES[scene]
    return str(path).format(repo=repo), img


def line(scene, repo, variant, extra):
    src, img = src_for(scene, repo)
    return f"{scene}|{src}|{img}|{variant}|{extra}"


def write_batches(repo, tag, rows):
    """Split rows into GPUS_PER_NODE-sized batch files; return their paths."""
    d = ROOT / repo
    out = []
    for i in range(0, len(rows), GPUS_PER_NODE):
        chunk = rows[i : i + GPUS_PER_NODE]
        p = d / f"{tag}_b{i // GPUS_PER_NODE + 1}.txt"
        p.write_text("\n".join(chunk) + "\n")
        out.append(p)
    return out


def main():
    runscript = {
        "controlgs": "run_e22.sh",
        "taming3dgs": "run_e24.sh",
        "lp3dgs": "run_e25.sh",
        "dashgaussian": "run_e26.sh",
    }
    queues = {}  # repo -> list of "script|batchfile"

    def add(repo, batches):
        q = queues.setdefault(repo, [])
        for b in batches:
            q.append(f"{ROOT / repo / runscript[repo]}|{b}")

    # ---------------- stage0: V2 reproduction gate, published defaults ----------------
    add("controlgs", write_batches("controlgs", "stage0", [
        line(s, "controlgs", "repro100k", "--lambda_opacity 3e-7 --iterations 100000")
        for s in PROBE]))
    add("taming3dgs", write_batches("taming3dgs", "stage0", [
        line(s, "taming3dgs", "repro_big",
             f"--budget {TAMING_BIG[s]} --mode final_count --densification_interval 100")
        for s in PROBE]))
    add("lp3dgs", write_batches("lp3dgs", "stage0", [
        line(s, "lp3dgs", "repro_mask", "--use_importance_mask") for s in PROBE]))
    add("dashgaussian", write_batches("dashgaussian", "stage0", [
        line(s, "dashgaussian", "repro_auto", "") for s in PROBE]))

    # ---------------- stage1: matched AdaKeep budget, all 13 scenes ----------------
    # ControlGS omitted on purpose: no count target exists, its matched lambda_opacity
    # is interpolated from the stage2 sweep and submitted afterwards.
    add("taming3dgs", write_batches("taming3dgs", "stage1", [
        line(s, "taming3dgs", "matched",
             f"--budget {ADAKEEP_NG[s]} --mode final_count --densification_interval 100")
        for s in ALL13]))
    add("dashgaussian", write_batches("dashgaussian", "stage1", [
        line(s, "dashgaussian", "matched", f"--max_n_gaussian {ADAKEEP_NG[s]}")
        for s in ALL13]))
    # LP-3DGS learns its own ratio and cannot be pinned to a count; its knob-free point
    # IS its operating point. Same situation as Speedy-Splat in 4_experiments.tex:60.
    add("lp3dgs", write_batches("lp3dgs", "stage1", [
        line(s, "lp3dgs", "mask", "--use_importance_mask") for s in ALL13]))
    # ControlGS at both budgets on all 13 scenes at its DEFAULT knob, so the
    # 100k-vs-30k iteration confound is measured on the full benchmark.
    add("controlgs", write_batches("controlgs", "stage1", [
        line(s, "controlgs", "la3e-7_100k", "--lambda_opacity 3e-7 --iterations 100000")
        for s in ALL13] + [
        line(s, "controlgs", "la3e-7_30k", "--lambda_opacity 3e-7 --iterations 30000")
        for s in ALL13]))

    # ---------------- stage2: 5-point knob sweep, 9 m360 scenes ----------------
    # ControlGS: paper's documented lambda_opacity range is [1e-7, 1e-6]; 3e-7 is the
    # default. Swept at 30k so the frontier is iteration-matched to AdaKeep.
    add("controlgs", write_batches("controlgs", "stage2", [
        line(s, "controlgs", f"la{lo}_30k", f"--lambda_opacity {lo} --iterations 30000")
        for lo in ["1e-7", "2e-7", "5e-7", "8e-7"] for s in M360]))
    # Taming: absolute final counts spanning below and above AdaKeep's 0.90M mean.
    add("taming3dgs", write_batches("taming3dgs", "stage2", [
        line(s, "taming3dgs", f"b{b // 1000}k",
             f"--budget {b} --mode final_count --densification_interval 100")
        for b in [300000, 600000, 1200000, 2000000] for s in M360]))
    # DashGaussian: pinned upper bounds around the same range.
    add("dashgaussian", write_batches("dashgaussian", "stage2", [
        line(s, "dashgaussian", f"b{b // 1000}k", f"--max_n_gaussian {b}")
        for b in [300000, 600000, 1200000, 2000000] for s in M360]))
    # LP-3DGS: their own sweep axis is --prune_percent
    # (code/scripts/radsplat_sweep_360.sh sweeps 0.0 .. 0.98). No importance mask here,
    # since the mask is what makes the ratio automatic.
    add("lp3dgs", write_batches("lp3dgs", "stage2", [
        line(s, "lp3dgs", f"p{int(p * 100)}", f"--prune_percent {p}")
        for p in [0.4, 0.6, 0.8, 0.9] for s in M360]))

    total = 0
    for repo, q in sorted(queues.items()):
        qf = ROOT / repo / "queue_campaign.txt"
        qf.write_text("\n".join(q) + "\n")
        runs = sum(len((ROOT / repo / b.split("|")[1]).read_text().strip().splitlines())
                   for b in q)
        total += runs
        print(f"{repo:14s} {len(q):3d} jobs  {runs:4d} runs  -> {qf}")
    print(f"{'TOTAL':14s} {sum(len(q) for q in queues.values()):3d} jobs  {total:4d} runs")


if __name__ == "__main__":
    main()
