#!/bin/bash
#SBATCH -A g34
#SBATCH -J e26_dash
#SBATCH --partition=normal
#SBATCH --nodes=1
#SBATCH -t 01:30:00
#SBATCH -o /capstor/scratch/cscs/aboudaou/workspace/adakeep/baselines/dashgaussian/logs/e26_%x_%j.out
#SBATCH -e /capstor/scratch/cscs/aboudaou/workspace/adakeep/baselines/dashgaussian/logs/e26_%x_%j.err
#
# E26 -- DashGaussian (CVPR'25 highlight) re-run on GH200 under OUR protocol.
#
# DashGaussian is knob-free BY DEFAULT: its primitive upper bound is set by a
# momentum-based budgeting rule (utils/schedule_utils.py:41). Passing
# --max_n_gaussian N disables that rule and pins the budget (schedule_utils.py:36-37),
# which is the exact matched-AdaKeep-budget mechanism for this method.
#
# Canonical config from code/full_eval.py:68,84 --
#     python train_dash.py --disable_viewer --eval --quiet
#         --densify_mode freq --resolution_mode freq --densify_until_iter 27000
# with m360 indoor at images_2 and outdoor at images_4, matching our protocol.
# --fast (sparse Adam) is NOT enabled: it is a speed option orthogonal to the
# density-control comparison, and leaving it off keeps the timing column honest.
#
# Batch line:  name|source_path|image_folder|variant|extra_flags
# Output: output/<name>_<variant>_0
set -o pipefail
SS_ROOT=/capstor/scratch/cscs/aboudaou/workspace/adakeep/baselines/dashgaussian
CODE=$SS_ROOT/code
OUT=$SS_ROOT/output
LOG=$SS_ROOT/logs
mkdir -p "$OUT" "$LOG"
BATCH="${1:?usage: sbatch run_e26.sh <batchfile.txt>}"
[ -f "$BATCH" ] || { echo "batch file not found: $BATCH"; exit 1; }
BATCH=$(readlink -f "$BATCH")
source "$SS_ROOT/env.sh"
cd "$CODE"
echo "===== node $(hostname) | batch=$BATCH | $(date) ====="

python /capstor/scratch/cscs/aboudaou/workspace/adakeep/v0_check.py dashgaussian || exit 1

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
        python train_dash.py -s "$src" $IMGARG -m "$out" --eval --quiet --disable_viewer \
               --densify_mode freq --resolution_mode freq --densify_until_iter 27000 \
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
