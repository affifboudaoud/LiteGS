#!/bin/bash
#SBATCH -A g34
#SBATCH -J e28_lp3dgs
#SBATCH --partition=normal
#SBATCH --nodes=1
#SBATCH -t 01:30:00
#SBATCH -o /capstor/scratch/cscs/aboudaou/workspace/jiayi_3dgs/repro/logs/e28_%x_%j.out
#SBATCH -e /capstor/scratch/cscs/aboudaou/workspace/jiayi_3dgs/repro/logs/e28_%x_%j.err
#
# E28 -- LP-3DGS's learned prune mask running INSIDE LiteGS, so their adaptation and
# ours are measured on the same substrate (see LiteGS_forked/litegs/training/lp3dgs_mask.py).
# Batch line: name|source|images|variant|extra_flags
set -o pipefail
ROOT=/capstor/scratch/cscs/aboudaou/workspace/jiayi_3dgs
CODE=$ROOT/LiteGS_forked
OUT=$ROOT/repro/output/e28
LOG=$ROOT/repro/logs
mkdir -p "$OUT" "$LOG"
BATCH="${1:?usage: sbatch run_e28.sh <batchfile>}"; BATCH=$(readlink -f "$BATCH")
source "$CODE/env_litegs.sh"
cd "$CODE"
echo "===== node $(hostname) | $BATCH | $(date) ====="
mapfile -t SCENES < <(grep -vE '^\s*$|^#' "$BATCH")
i=0
for entry in "${SCENES[@]}"; do
    IFS='|' read -r name src img variant extra <<< "$entry"
    out="$OUT/${name}_${variant}_0"
    echo "  launch $name/$variant on GPU $i -> $out"
    (
        export CUDA_VISIBLE_DEVICES=$i
        python example_train.py --sh_degree 3 -s "$src" -i "$img" -m "$out" --eval $extra \
        && python example_metrics.py --sh_degree 3 -s "$src" -i "$img" -m "$out" --eval
    ) > "$LOG/e28_${name}_${variant}.log" 2>&1 &
    i=$((i+1))
done
wait
echo "===== done $(date) ====="
for entry in "${SCENES[@]}"; do
    IFS='|' read -r name src img variant extra <<< "$entry"
    echo "---- $name/$variant"
    grep -E "^\[LP-3DGS\]|Testset|PSNR" "$LOG/e28_${name}_${variant}.log" 2>/dev/null | tail -6
done
