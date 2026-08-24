#!/bin/bash
#SBATCH -A g34
#SBATCH -J e22_controlgs
#SBATCH --partition=normal
#SBATCH --nodes=1
#SBATCH -t 02:30:00
#SBATCH -o /capstor/scratch/cscs/aboudaou/workspace/adakeep/baselines/controlgs/logs/e22_%x_%j.out
#SBATCH -e /capstor/scratch/cscs/aboudaou/workspace/adakeep/baselines/controlgs/logs/e22_%x_%j.err
#
# E22 -- ControlGS (arXiv:2505.10473) re-run on GH200 under OUR protocol.
#   knob: --lambda_opacity (paper's documented range [1e-7, 1e-6], default 3e-7)
#
# Batch line:  name|source_path|image_folder|variant|extra_flags
#   e.g.  garden|/.../mipnerf360/garden|images_4|la3e-7_100k|--lambda_opacity 3e-7 --iterations 100000
# Output: output/<name>_<variant>_0
#
# NOTE on walltime: ControlGS defaults to 100k iterations (arguments/__init__.py:83),
# 3.3x the 30k every other method in the paper uses. We run BOTH 100k (its published
# protocol, reproduces its numbers) and 30k (iteration-matched to AdaKeep). 8h covers
# 100k on the heaviest scenes with 4 sharing a node.
#
# NOTE on --test_iterations -1: ControlGS calls scene.save() at every test iteration
# (train.py:365), which would write ~10 full point clouds per run. We only need the
# final one, which train.py:293 always writes at opt.iterations.
set -o pipefail
SS_ROOT=/capstor/scratch/cscs/aboudaou/workspace/adakeep/baselines/controlgs
CODE=$SS_ROOT/code
OUT=$SS_ROOT/output
LOG=$SS_ROOT/logs
mkdir -p "$OUT" "$LOG"
BATCH="${1:?usage: sbatch run_e22.sh <batchfile.txt>}"
[ -f "$BATCH" ] || { echo "batch file not found: $BATCH"; exit 1; }
BATCH=$(readlink -f "$BATCH")
source "$SS_ROOT/env.sh"
cd "$CODE"
echo "===== node $(hostname) | batch=$BATCH | $(date) ====="

# V0: extensions must import AND resolve inside THIS baseline's env, not a sibling's.
python /capstor/scratch/cscs/aboudaou/workspace/adakeep/v0_check.py controlgs || exit 1

mapfile -t SCENES < <(grep -vE '^\s*$|^#' "$BATCH")
i=0; MODELPATHS=()
for entry in "${SCENES[@]}"; do
    IFS='|' read -r name src img variant extra <<< "$entry"
    out="$OUT/${name}_${variant}_0"; MODELPATHS+=("$out")
    # iteration count is carried in extra_flags; default to the repo default 100k
    iters=$(sed -n 's/.*--iterations[= ]\+\([0-9]\+\).*/\1/p' <<< "$extra")
    iters=${iters:-100000}
    echo "  launch $name variant=$variant on GPU $i (iters=$iters -> $out)"
    (
        export CUDA_VISIBLE_DEVICES=$i
        t0=$SECONDS
        python train.py -s "$src" -i "$img" -m "$out" --eval --quiet --disable_viewer \
               --test_iterations -1 --port $((6009 + i)) $extra \
        && echo "train_time_s $((SECONDS - t0))" > "$out/train_time.txt" \
        && python render.py -s "$src" -i "$img" -m "$out" --iteration "$iters" \
               --eval --skip_train --quiet
    ) > "$LOG/${name}_${variant}_0.log" 2>&1 &
    i=$((i+1))
done
wait
echo "===== train+render done ====="
for entry in "${SCENES[@]}"; do
    IFS='|' read -r name src img variant extra <<< "$entry"
    out="$OUT/${name}_${variant}_0"
    iters=$(sed -n 's/.*--iterations[= ]\+\([0-9]\+\).*/\1/p' <<< "$extra"); iters=${iters:-100000}
    ply="$out/point_cloud/iteration_${iters}/point_cloud.ply"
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
