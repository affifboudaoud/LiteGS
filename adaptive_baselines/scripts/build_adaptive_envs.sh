#!/bin/bash
# Build the four adaptive-baseline envs (E22/E24/E25/E26) on the LOGIN node.
# The CUDA extensions compile without a GPU, so this never touches the queue.
#
# Strategy: copy the known-good speedysplat env (sbsa CUDA 12.x toolchain +
# torch 2.5.1 + aarch64 conda compilers), then build EACH repo's OWN submodules
# into it. Separate envs are mandatory: all four install a module literally named
# diff_gaussian_rasterization from different sources, so a shared env would
# silently cross-contaminate (see V0 in the campaign plan).
#
# We use `cp -a`, NOT `conda create --clone`. The shared package cache at
# /capstor/scratch/cscs/aboudaou/conda_pkgs is corrupted: 20+ extracted packages,
# including the whole CUDA toolchain, are missing files, so conda's transaction
# verification aborts every clone (CondaVerificationError). The installed envs
# themselves are fine, which is why a straight copy works where a clone does not.
# Consequence: bin/pip in the copy carries the SOURCE prefix in its shebang, so
# every install below goes through `python -m pip`, which is prefix-independent.
# NOT `set -u`: conda's own deactivate hooks (etc/conda/deactivate.d/ruby_deactivate.sh)
# reference unbound vars like ZSH_VERSION, which under -u aborts the script the moment
# env.sh sources conda.
set -o pipefail
ROOT=/capstor/scratch/cscs/aboudaou/workspace/jiayi_3dgs
ENVS=/capstor/scratch/cscs/aboudaou/envs
SRC_ENV=$ENVS/speedysplat
source /users/aboudaou/miniconda3/etc/profile.d/conda.sh
export CONDA_PKGS_DIRS=/capstor/scratch/cscs/aboudaou/conda_pkgs
export PIP_CACHE_DIR=/capstor/scratch/cscs/aboudaou/pip_cache
export TMPDIR=/capstor/scratch/cscs/aboudaou/tmp
mkdir -p "$TMPDIR" "$PIP_CACHE_DIR"

BASELINES="${1:-controlgs taming3dgs lp3dgs dashgaussian}"

for d in $BASELINES; do
  echo "=============== $d ==============="
  LOG=$ROOT/$d/logs/build.log
  mkdir -p "$(dirname "$LOG")"
  {
    echo "### build start $(date)"
    # Reuse only a DEMONSTRABLY working env: a prior half-built dashgaussian env had
    # a 38MB torch and an interpreter that would not start, and silently reusing it
    # would have produced a confusing failure much later.
    if [ -x "$ENVS/$d/bin/python" ] && "$ENVS/$d/bin/python" -c "import torch" 2>/dev/null; then
      echo "--- env $ENVS/$d already usable, reusing"
    else
      echo "--- copying env from $SRC_ENV (cp -a; see header for why not conda clone)"
      rm -rf "$ENVS/$d"
      cp -a "$SRC_ENV" "$ENVS/$d" || { echo "ENV COPY FAILED"; exit 1; }
      "$ENVS/$d/bin/python" -c "import torch;print('  copied env torch', torch.__version__)" \
        || { echo "COPIED ENV UNUSABLE"; exit 1; }
    fi

    source "$ROOT/$d/env.sh"
    echo "--- python: $(which python)"
    cd "$ROOT/$d/code"

    # Build every submodule this repo actually ships, from ITS OWN source.
    for sm in submodules/simple-knn submodules/diff-gaussian-rasterization submodules/fused-ssim; do
      if [ -f "$sm/setup.py" ]; then
        echo "--- pip install $sm"
        python -m pip install --no-build-isolation --no-cache-dir -v "./$sm" 2>&1 | tail -5
      else
        echo "--- skip $sm (not shipped)"
      fi
    done
    # Taming vendors its rasterizer outside submodules/; catch any stray setup.py.
    for sm in $(find . -maxdepth 3 -name setup.py -not -path "./submodules/*" -not -path "./SIBR_viewers/*" 2>/dev/null); do
      echo "--- pip install $(dirname "$sm") (vendored)"
      python -m pip install --no-build-isolation --no-cache-dir "$(dirname "$sm")" 2>&1 | tail -5
    done

    python -m pip install --no-cache-dir plyfile tqdm opencv-python-headless 2>&1 | tail -2

    echo "--- V0 import check (must resolve inside $ENVS/$d)"
    python - <<PY
import sys
ok = True
for m in ("diff_gaussian_rasterization", "simple_knn"):
    try:
        mod = __import__(m)
        p = getattr(mod, "__file__", "?")
        good = "/envs/$d/" in str(p)
        print(f"  {m}: {p}  {'OK' if good else 'WRONG ENV'}")
        ok &= good
    except Exception as e:
        print(f"  {m}: IMPORT FAILED {e}")
        ok = False
sys.exit(0 if ok else 1)
PY
    echo "### build result rc=$? $(date)"
  } > "$LOG" 2>&1
  tail -12 "$LOG"
done
echo "=============== all builds attempted ==============="
