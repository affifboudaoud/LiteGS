#!/bin/bash
#SBATCH -A g34
#SBATCH -J e25_lp3dgs
#SBATCH --partition=normal
#SBATCH --nodes=1
#SBATCH -t 01:30:00
#SBATCH -o /capstor/scratch/cscs/aboudaou/workspace/adakeep/baselines/lp3dgs/logs/e25_%x_%j.out
#SBATCH -e /capstor/scratch/cscs/aboudaou/workspace/adakeep/baselines/lp3dgs/logs/e25_%x_%j.err
#
# E25 -- LP-3DGS (NeurIPS'24) re-run on GH200 under OUR protocol.
#
# IMPORTANT: the repo ships its OWN RadSplat implementation
# (code/scene/gaussian_model_rad_splat.py, class RadSplat, registered in
# scene/__init__.py:104), so the paper's headline RadSplat-based row is reproducible
# directly. No base-method substitution and no disclosure caveat are needed.
#
# Two kinds of run:
#   headline (knob-free): --prune_method rad_splat --use_importance_mask
#       LP-3DGS learns its own prune ratio, so it has no count target. This is the
#       row that goes head-to-head with AdaKeep on the "auto" axis.
#   frontier sweep:       --prune_method rad_splat --prune_percent <p>
#       Their own sweep axis (scripts/radsplat_sweep_360.sh sweeps prune_percent).
#
# Batch line:  name|source_path|image_folder|variant|extra_flags
# Output: output/<name>_<variant>_0
#
# NOTE: train.py:243 calls wandb.init() unconditionally, which would hang on a compute
# node with no outbound network. WANDB_MODE=offline is required, matching the repro
# convention used elsewhere in this workspace.
set -o pipefail
SS_ROOT=/capstor/scratch/cscs/aboudaou/workspace/adakeep/baselines/lp3dgs
CODE=$SS_ROOT/code
OUT=$SS_ROOT/output
LOG=$SS_ROOT/logs
mkdir -p "$OUT" "$LOG"
BATCH="${1:?usage: sbatch run_e25.sh <batchfile.txt>}"
[ -f "$BATCH" ] || { echo "batch file not found: $BATCH"; exit 1; }
BATCH=$(readlink -f "$BATCH")
source "$SS_ROOT/env.sh"
export WANDB_MODE=offline
export WANDB_DIR=/capstor/scratch/cscs/aboudaou/LiteGS_wandb
mkdir -p "$WANDB_DIR"
cd "$CODE"
echo "===== node $(hostname) | batch=$BATCH | $(date) ====="

python /capstor/scratch/cscs/aboudaou/workspace/adakeep/v0_check.py lp3dgs || exit 1

mapfile -t SCENES < <(grep -vE '^\s*$|^#' "$BATCH")
i=0; MODELPATHS=()
for entry in "${SCENES[@]}"; do
    IFS='|' read -r name src img variant extra <<< "$entry"
    out="$OUT/${name}_${variant}_0"; MODELPATHS+=("$out")
    IMGARG=""; [ -n "$img" ] && IMGARG="-i $img"
    echo "  launch $name variant=$variant on GPU $i -> $out"
    (
        export CUDA_VISIBLE_DEVICES=$i
        t0=$SECONDS
        python train.py -s "$src" $IMGARG -m "$out" --eval --quiet \
               --prune_method rad_splat --wandb_run_name "${name}_${variant}" \
               --port $((6009 + i)) $extra \
        && echo "train_time_s $((SECONDS - t0))" > "$out/train_time.txt" \
        && python render.py -s "$src" $IMGARG -m "$out" --iteration 30000 \
               --eval --skip_train --quiet
    ) > "$LOG/${name}_${variant}_0.log" 2>&1 &
    i=$((i+1))
done
wait
echo "===== train+render done ====="
for entry in "${SCENES[@]}"; do
    IFS='|' read -r name src img variant extra <<< "$entry"
    out="$OUT/${name}_${variant}_0"
    ply="$out/point_cloud/iteration_30000/point_cloud.ply"
    if [ -f "$ply" ]; then
        echo "  $name/$variant: #G=$(grep -a -m1 'element vertex' "$ply" | awk '{print $3}') t=$(cat "$out/train_time.txt" 2>/dev/null)"
    else
        echo "  $name/$variant: MISSING ply"; tail -15 "$LOG/${name}_${variant}_0.log"
    fi
done
echo "===== METRICS ====="
bname=$(basename "$BATCH" .txt)
python metrics.py -m "${MODELPATHS[@]}" 2>&1 | tee "$LOG/metrics_${bname}.log"
echo "done $(date)"
