#!/bin/bash
#SBATCH -A g34
#SBATCH -J v1_scene_ckpt
#SBATCH --partition=debug
#SBATCH --nodes=1
#SBATCH -t 00:30:00
#SBATCH -o /capstor/scratch/cscs/aboudaou/workspace/adakeep/baselines/controlgs/logs/v1s_%j.out
#SBATCH -e /capstor/scratch/cscs/aboudaou/workspace/adakeep/baselines/controlgs/logs/v1s_%j.err
#
# V1 (per scene): evaluate ControlGS's OWN RELEASED Zenodo checkpoints through our
# eval, to separate two explanations for our low Stage-0 ControlGS numbers on the
# outdoor scenes (garden 24.36, truck 20.07, vs ~27.5/24.6 for the other baselines):
#
#   (a) our ControlGS TRAINING is broken  -> their released ply scores much higher
#                                            than our trained one at a similar count;
#   (b) ControlGS genuinely is weaker here -> their released ply scores about the same.
#
# This matters because our trained ControlGS currently sits 3-5 dB BELOW AdaKeep at a
# comparable primitive count, and a broken baseline always flatters us. Per the
# campaign's V4 rule, a result that favourable must be verified before it is believed.
#
# Usage: sbatch run_v1_scene.sh <scene> <images_dir> [source_path]
set -o pipefail
SS_ROOT=/capstor/scratch/cscs/aboudaou/workspace/adakeep/baselines/controlgs
CKPT=$SS_ROOT/zenodo_ckpt
CODE=$SS_ROOT/code
LOG=$SS_ROOT/logs
SCENE="${1:?usage: run_v1_scene.sh <scene> <images_dir> [source]}"
IMG="${2:?need images dir}"
SRC="${3:-/capstor/scratch/cscs/aboudaou/data/mipnerf360/$SCENE}"
OUT=$SS_ROOT/output/v1_$SCENE
mkdir -p "$OUT" "$LOG"
source "$SS_ROOT/env.sh"
cd "$CODE"
echo "===== V1 $SCENE checkpoint eval | $(hostname) | $(date) ====="
python /capstor/scratch/cscs/aboudaou/workspace/adakeep/v0_check.py controlgs || exit 1

ITER=30000
# cfg_args must come from a REAL ControlGS run: ModelParams carries fields a
# hand-written Namespace misses (depths, masks, resolution, ...) and render.py dies
# with AttributeError on the first one absent.
TEMPLATE_CFG=$(ls -d "$SS_ROOT"/output/${SCENE}_*_0/cfg_args 2>/dev/null | head -1)
[ -f "$TEMPLATE_CFG" ] || { echo "no cfg_args template for $SCENE"; exit 1; }
echo "template: $TEMPLATE_CFG"

i=0; MODELPATHS=()
for ply in "$CKPT"/${SCENE}_*.ply; do
    [ -f "$ply" ] || continue
    lam=$(basename "$ply" .ply | sed "s/${SCENE}_//")
    case "$lam" in 1e-7|3e-7|5e-7|8e-7|1e-6) ;; *) continue ;; esac  # sweep subset
    m="$OUT/${SCENE}_${lam}"
    mkdir -p "$m/point_cloud/iteration_${ITER}"
    cp "$ply" "$m/point_cloud/iteration_${ITER}/point_cloud.ply"
    sed -e "s|model_path='[^']*'|model_path='$m'|" \
        -e "s|source_path='[^']*'|source_path='$SRC'|" \
        -e "s|images='[^']*'|images='$IMG'|" "$TEMPLATE_CFG" > "$m/cfg_args"
    MODELPATHS+=("$m")
    gpu=$((i % 4))
    echo "  render ${SCENE}_${lam} (#G=$(grep -a -m1 'element vertex' "$ply"|awk '{print $3}')) GPU $gpu"
    (
        export CUDA_VISIBLE_DEVICES=$gpu
        python render.py -s "$SRC" -i "$IMG" -m "$m" --iteration "$ITER" --eval --skip_train --quiet
    ) > "$LOG/v1_${SCENE}_${lam}.log" 2>&1 &
    i=$((i+1))
    [ $((i % 4)) -eq 0 ] && wait
done
wait
echo "===== METRICS ====="
python metrics.py -m "${MODELPATHS[@]}" 2>&1 | tee "$LOG/v1_${SCENE}_metrics.log" | tail -20
echo "=== V1 $SCENE summary: THEIR released weights through OUR eval ==="
for m in "${MODELPATHS[@]}"; do
    lam=$(basename "$m" | sed "s/${SCENE}_//")
    ng=$(grep -a -m1 'element vertex' "$m/point_cloud/iteration_${ITER}/point_cloud.ply"|awk '{print $3}')
    psnr=$(python3 -c "import json;d=json.load(open('$m/results.json'));k=list(d)[-1];print('%.2f'%d[k]['PSNR'])" 2>/dev/null || echo "FAIL")
    echo "  lambda=$lam  #G=$ng  PSNR=$psnr"
done
echo "done $(date)"
