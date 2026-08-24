#!/bin/bash
#SBATCH -A g34
#SBATCH -J e24_taming
#SBATCH --partition=normal
#SBATCH --nodes=1
#SBATCH -t 01:30:00
#SBATCH -o /capstor/scratch/cscs/aboudaou/workspace/adakeep/baselines/taming3dgs/logs/e24_%x_%j.out
#SBATCH -e /capstor/scratch/cscs/aboudaou/workspace/adakeep/baselines/taming3dgs/logs/e24_%x_%j.err
#
# E24 -- Taming-3DGS (SIGGRAPH Asia'24) re-run on GH200 under OUR protocol.
#   knob: --budget with --mode final_count (exact primitive count by construction),
#         which is what makes the matched-AdaKeep-budget row exact for this method.
#
# Batch line:  name|source_path|image_folder|variant|extra_flags
#   e.g.  garden|/.../mipnerf360/garden|images_4|b900k|--budget 900000 --mode final_count --densification_interval 100
# Output: output/<name>_<variant>_0
#
# Config provenance (code/full_eval.py): the paper's "Ours(Big)" setting, which is the
# 3.01M row currently transcribed in our Table 1, is
#     --densification_interval 100 --mode final_count --budget <per-scene big_budgets>
#     --sh_lower --quiet --eval --test_iterations -1
# and its "Ours" budgeted setting is --densification_interval 500 --mode multiplier.
# We keep --sh_lower and the default --optimizer_type since those are the flags behind
# the published numbers; mixing them would invalidate the reproduction gate.
set -o pipefail
SS_ROOT=/capstor/scratch/cscs/aboudaou/workspace/adakeep/baselines/taming3dgs
CODE=$SS_ROOT/code
OUT=$SS_ROOT/output
LOG=$SS_ROOT/logs
mkdir -p "$OUT" "$LOG"
BATCH="${1:?usage: sbatch run_e24.sh <batchfile.txt>}"
[ -f "$BATCH" ] || { echo "batch file not found: $BATCH"; exit 1; }
BATCH=$(readlink -f "$BATCH")
source "$SS_ROOT/env.sh"
cd "$CODE"
echo "===== node $(hostname) | batch=$BATCH | $(date) ====="

python /capstor/scratch/cscs/aboudaou/workspace/adakeep/v0_check.py taming3dgs || exit 1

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
        python train.py -s "$src" $IMGARG -m "$out" --eval --quiet --test_iterations -1 \
               --sh_lower --port $((6009 + i)) $extra \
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
