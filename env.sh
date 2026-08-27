# AdaKeep on pristine upstream LiteGS (this tree = upstream @ 004b9521 + the minimal
# AdaKeep port) — source before building or running. Kept SEPARATE from both the
# `litegs` (old fork) and `litegs_upstream` environments on purpose: all three install
# a module named litegs_fused from different sources, and this tree's rasterizer emits
# the per-Gaussian pruning score that upstream's does not. Sharing an environment would
# silently swap the rasterizer under whichever ran second.
SS_ROOT=/capstor/scratch/cscs/aboudaou/workspace/adakeep/method/litegs_up_adakeep
SS_ENV=/capstor/scratch/cscs/aboudaou/envs/litegs_up_adakeep

source /users/aboudaou/miniconda3/etc/profile.d/conda.sh
export CONDA_PKGS_DIRS=/capstor/scratch/cscs/aboudaou/conda_pkgs
export PIP_CACHE_DIR=/capstor/scratch/cscs/aboudaou/pip_cache
export TMPDIR=/capstor/scratch/cscs/aboudaou/tmp
mkdir -p "$TMPDIR" "$PIP_CACHE_DIR"

conda activate "$SS_ENV"

export CUDA_HOME="$SS_ENV"
export PATH="$SS_ROOT/buildbin:$CUDA_HOME/bin:$PATH"
export CPATH="$CUDA_HOME/targets/sbsa-linux/include${CPATH:+:$CPATH}"
# The 2026-08-26 purge emptied the CUDA math-library include dirs everywhere on scratch
# (cusparse.h, cublas*.h, cusolver*.h), and torch's ATen headers include them. They were
# restored by reinstalling the pinned nvidia-*-cu12 wheels, which ship their headers under
# site-packages/nvidia/<lib>/include; put those on CPATH so nvcc can find them.
_SP=$(python -c 'import site;print(site.getsitepackages()[0])' 2>/dev/null)
for _l in cusparse cublas cusolver cuda_runtime nvjitlink cuda_nvrtc; do
    [ -d "$_SP/nvidia/$_l/include" ] && export CPATH="$_SP/nvidia/$_l/include:$CPATH"
done
export TORCH_CUDA_ARCH_LIST="9.0"
_TORCH_LIB=$(python -c 'import torch,os;print(os.path.join(os.path.dirname(torch.__file__),"lib"))' 2>/dev/null)
export LD_LIBRARY_PATH="$CUDA_HOME/lib:$CUDA_HOME/targets/sbsa-linux/lib:${_TORCH_LIB}${LD_LIBRARY_PATH:+:$LD_LIBRARY_PATH}"

export WANDB_MODE=offline
export WANDB_SILENT=true
export LITEGS_WANDB_DIR=${LITEGS_WANDB_DIR:-/capstor/scratch/cscs/aboudaou/LiteGS_wandb}
export WANDB_DIR="$LITEGS_WANDB_DIR"
