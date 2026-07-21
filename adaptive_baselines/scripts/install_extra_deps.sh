#!/bin/bash
# Runtime deps each baseline needs beyond what the copied speedysplat env provides.
# Found by the pre-campaign smoke test (garden, 2k iters). These are import-time
# requirements of each repo's train.py, so a missing one aborts before any GPU work.
# Idempotent. Run on the login node.
set -o pipefail
ROOT=/capstor/scratch/cscs/aboudaou/workspace/jiayi_3dgs

declare -A DEPS=(
  [controlgs]="matplotlib scipy opencv-python-headless joblib open3d"  # train.py plotting + its environment.yml pip deps
  [taming3dgs]="websockets"     # gaussian_renderer/network_gui_ws.py (web viewer)
  [lp3dgs]="wandb scipy opencv-python-headless"  # train.py wandb.init() (forced offline) + common 3DGS deps
  [dashgaussian]="scipy opencv-python-headless"  # dashgaussian passed smoke; add scipy defensively for full runs
)

for d in "${!DEPS[@]}"; do
  pkgs="${DEPS[$d]}"
  [ -z "$pkgs" ] && { echo "$d: no extra deps"; continue; }
  echo "=== $d: installing $pkgs ==="
  ( source "$ROOT/$d/env.sh" 2>/dev/null
    python -m pip install --no-cache-dir $pkgs 2>&1 | tail -1
  ) 2>&1 | grep -viE "cross-compiler|activate-binutils"
done
echo "done"
