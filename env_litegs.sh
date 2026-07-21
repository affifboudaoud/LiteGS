# LiteGS / AdaKeep environment. Source before building or training.
#
# Rebuilt 2026-07-21 after the CSCS scratch 30-day purge destroyed the original env
# (docs.cscs.ch/storage/filesystems: files under /capstor/scratch not ACCESSED for 30
# days are deleted, no backups). Results, datasets and model outputs were unaffected.
#
# The purge also removed CUDA headers that the toolchain needs, so this env pulls the
# missing ones from NVIDIA's pip wheels. Load-bearing details:
#   * the env's own targets/sbsa-linux/include is only a 53-header partial CUDA install
#     and lacks cuComplex.h; litegs_fused needs it transitively via
#     ATen/cuda/CUDAContextLight.h -> cusparse.h -> cuComplex.h
#   * hence CPATH lists the nvidia/*/include wheel dirs alongside the conda includes
#   * buildbin shims the env's aarch64 gcc/g++ as plain gcc/g++ (system gcc 7.5 is too
#     old for nvcc)
# The "cross-compiler package contains no program ...-ar / -cpp" warnings on activation
# are pre-existing and harmless; only gcc/g++ were ever installed.
LITEGS_ROOT=/capstor/scratch/cscs/aboudaou/workspace/jiayi_3dgs/LiteGS_forked
LITEGS_ENV=/capstor/scratch/cscs/aboudaou/envs/litegs

source /users/aboudaou/miniconda3/etc/profile.d/conda.sh
export CONDA_PKGS_DIRS=/capstor/scratch/cscs/aboudaou/conda_pkgs
export PIP_CACHE_DIR=/capstor/scratch/cscs/aboudaou/pip_cache
export TMPDIR=/capstor/scratch/cscs/aboudaou/tmp
export MPLCONFIGDIR=/capstor/scratch/cscs/aboudaou/mpl_cache
mkdir -p "$TMPDIR" "$PIP_CACHE_DIR" "$MPLCONFIGDIR"

conda activate "$LITEGS_ENV"

export CUDA_HOME="$LITEGS_ENV"
export PATH="$LITEGS_ROOT/buildbin:$CUDA_HOME/bin:$PATH"
export TORCH_CUDA_ARCH_LIST="9.0"

_NV="$LITEGS_ENV/lib/python3.11/site-packages/nvidia"
export CPATH="$CUDA_HOME/targets/sbsa-linux/include:$_NV/cuda_runtime/include:$_NV/cusparse/include:$_NV/cublas/include:$_NV/cusolver/include:$_NV/cuda_nvrtc/include${CPATH:+:$CPATH}"

_TORCH_LIB=$(python -c 'import torch,os;print(os.path.join(os.path.dirname(torch.__file__),"lib"))' 2>/dev/null)
export LD_LIBRARY_PATH="$CUDA_HOME/lib:$CUDA_HOME/targets/sbsa-linux/lib:${_TORCH_LIB}${LD_LIBRARY_PATH:+:$LD_LIBRARY_PATH}"

export WANDB_MODE=offline
export LITEGS_WANDB_DIR=/capstor/scratch/cscs/aboudaou/LiteGS_wandb
