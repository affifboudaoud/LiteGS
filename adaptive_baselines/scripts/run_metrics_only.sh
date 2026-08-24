#!/bin/bash
#SBATCH -A g34
#SBATCH -J cgs_metrics
#SBATCH --partition=normal
#SBATCH --nodes=1
#SBATCH -t 02:00:00
#SBATCH -o /capstor/scratch/cscs/aboudaou/workspace/adakeep/baselines/controlgs/logs/mo_%j.out
#SBATCH -e /capstor/scratch/cscs/aboudaou/workspace/adakeep/baselines/controlgs/logs/mo_%j.err
#
# Recover metrics for ControlGS sweep runs that trained but never got evaluated: the
# stage-2 jobs hit their walltime during the render/metrics phase, so the point clouds
# exist but results.json does not. Retraining would be pure waste.
#
# This matters because the lambda ~= 2e-7 sweep point is where our per-scene counts
# average ~1.04M, i.e. essentially ControlGS's published operating point (28.08 dB @
# 1.10M on Mip-NeRF 360). Reproducing that number there is the reproduction gate for
# ControlGS; a fixed-lambda comparison was the wrong gate (see VERIFICATION.md).
#
# Usage: sbatch run_metrics_only.sh            (scans output/ for gaps)
set -o pipefail
SS_ROOT=/capstor/scratch/cscs/aboudaou/workspace/adakeep/baselines/controlgs
CODE=$SS_ROOT/code
OUT=$SS_ROOT/output
LOG=$SS_ROOT/logs
source "$SS_ROOT/env.sh"
cd "$CODE"
echo "===== metrics-only recovery | $(hostname) | $(date) ====="
python /capstor/scratch/cscs/aboudaou/workspace/adakeep/v0_check.py controlgs || exit 1

# Collect run dirs that have a trained point cloud but no results.json.
mapfile -t TODO < <(
  for d in "$OUT"/*_0; do
    [ -d "$d" ] || continue
    [ -f "$d/results.json" ] && continue
    ls "$d"/point_cloud/iteration_*/point_cloud.ply >/dev/null 2>&1 || continue
    echo "$d"
  done
)
echo "found ${#TODO[@]} run(s) needing metrics"
[ "${#TODO[@]}" -eq 0 ] && { echo "nothing to do"; exit 0; }

i=0; DONE=()
for d in "${TODO[@]}"; do
    name=$(basename "$d")
    # source path and images live in the cfg_args written at training time
    src=$(sed -n "s/.*source_path='\([^']*\)'.*/\1/p" "$d/cfg_args" 2>/dev/null)
    img=$(sed -n "s/.*images='\([^']*\)'.*/\1/p" "$d/cfg_args" 2>/dev/null)
    iter=$(ls -d "$d"/point_cloud/iteration_* 2>/dev/null | sed 's/.*iteration_//' | sort -n | tail -1)
    if [ -z "$src" ] || [ -z "$iter" ]; then echo "  skip $name (no cfg_args/iteration)"; continue; fi
    DONE+=("$d")
    gpu=$((i % 4))
    echo "  render $name iter=$iter on GPU $gpu"
    (
        export CUDA_VISIBLE_DEVICES=$gpu
        python render.py -s "$src" -i "$img" -m "$d" --iteration "$iter" --eval --skip_train --quiet
    ) > "$LOG/mo_${name}.log" 2>&1 &
    i=$((i+1))
    [ $((i % 4)) -eq 0 ] && wait
done
wait
echo "===== METRICS ====="
python metrics.py -m "${DONE[@]}" 2>&1 | tail -30
echo "done $(date)"
