#!/bin/bash
# Rebuild the litegs conda env, which the CSCS scratch 30-day purge destroyed on
# 2026-07-21 (its Python stdlib was reduced to a single file, so the interpreter
# will not start). Data, results and model outputs were unaffected.
#
# Same strategy as build_adaptive_envs.sh: cp -a a known-good env rather than
# `conda create --clone`, because the shared package cache is missing files for 20+
# packages including the CUDA toolchain. Install via `python -m pip` since the copy's
# bin/pip keeps the source prefix in its shebang. No `set -u`: conda's deactivate hooks
# reference an unbound ZSH_VERSION.
#
# LiteGS needs three custom extensions (CLAUDE.md): simple-knn, fused_ssim and its own
# CUDA rasterizer gaussian_raster (installs as litegs_fused).
set -o pipefail
ROOT=/capstor/scratch/cscs/aboudaou/workspace/jiayi_3dgs
ENVS=/capstor/scratch/cscs/aboudaou/envs
SRC=$ENVS/speedysplat
DST=$ENVS/litegs
LOG=$ROOT/logs_rebuild_litegs.log

source /users/aboudaou/miniconda3/etc/profile.d/conda.sh
export CONDA_PKGS_DIRS=/capstor/scratch/cscs/aboudaou/conda_pkgs
export PIP_CACHE_DIR=/capstor/scratch/cscs/aboudaou/pip_cache
export TMPDIR=/capstor/scratch/cscs/aboudaou/tmp
mkdir -p "$TMPDIR" "$PIP_CACHE_DIR"

{
echo "### rebuild start $(date)"
if [ -x "$DST/bin/python" ] && "$DST/bin/python" -c "import torch" 2>/dev/null; then
    echo "--- litegs env already usable, skipping copy"
else
    echo "--- replacing broken env from $SRC"
    rm -rf "$DST"
    cp -a "$SRC" "$DST" || { echo "COPY FAILED"; exit 1; }
    "$DST/bin/python" -c "import torch;print('  torch',torch.__version__)" || { echo "COPY UNUSABLE"; exit 1; }
fi

# Toolchain env (mirrors the baseline env.sh files; sbsa CUDA, sm_90 GH200)
export CUDA_HOME="$DST"
mkdir -p "$ROOT/LiteGS_forked/buildbin"
ln -sf "$DST/bin/aarch64-conda-linux-gnu-gcc" "$ROOT/LiteGS_forked/buildbin/gcc"
ln -sf "$DST/bin/aarch64-conda-linux-gnu-gcc" "$ROOT/LiteGS_forked/buildbin/cc"
ln -sf "$DST/bin/aarch64-conda-linux-gnu-g++" "$ROOT/LiteGS_forked/buildbin/g++"
ln -sf "$DST/bin/aarch64-conda-linux-gnu-g++" "$ROOT/LiteGS_forked/buildbin/c++"
export PATH="$ROOT/LiteGS_forked/buildbin:$CUDA_HOME/bin:$PATH"
export CPATH="$CUDA_HOME/targets/sbsa-linux/include${CPATH:+:$CPATH}"
export TORCH_CUDA_ARCH_LIST="9.0"
_TL=$("$DST/bin/python" -c 'import torch,os;print(os.path.join(os.path.dirname(torch.__file__),"lib"))' 2>/dev/null)
export LD_LIBRARY_PATH="$CUDA_HOME/lib:$CUDA_HOME/targets/sbsa-linux/lib:${_TL}${LD_LIBRARY_PATH:+:$LD_LIBRARY_PATH}"

conda activate "$DST"
cd "$ROOT/LiteGS_forked"

# LiteGS's own deps (matplotlib is needed by the paper figure scripts too)
python -m pip install --no-cache-dir plyfile tqdm opencv-python-headless matplotlib scipy wandb 2>&1 | tail -1

for sm in litegs/submodules/simple-knn litegs/submodules/fused_ssim litegs/submodules/gaussian_raster; do
    [ -f "$sm/setup.py" ] || { echo "--- skip $sm (no setup.py)"; continue; }
    echo "--- building $sm"
    ( cd "$sm" && rm -rf build dist ./*.egg-info && find . -name "*.so" -delete )
    python -m pip install -v --no-build-isolation --no-cache-dir "./$sm" 2>&1 | tail -4
done

echo "--- import check"
python - <<'PY'
import sys
ok=True
for m in ("torch","simple_knn","fused_ssim","litegs_fused","plyfile","matplotlib"):
    try:
        mod=__import__(m); print(f"  {m}: OK")
    except Exception as e:
        print(f"  {m}: FAILED {e}"); ok=False
sys.exit(0 if ok else 1)
PY
echo "### rebuild result rc=$? $(date)"
} > "$LOG" 2>&1
tail -20 "$LOG"
