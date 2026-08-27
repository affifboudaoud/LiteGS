# LiteGS — pristine upstream

Source: https://github.com/MooreThreads/LiteGS @ `004b95215c90c36cdaf4b354301132b700ac287b`
(2026-03-09, "remove: delete obsolete/unused scripts").

## Why this exists

`method/litegs/` is our fork, and it has diverged from upstream in a way that changes the
baseline it is used to produce: upstream's `DensityControllerTamingGS.step()` prunes at every
densification interval, and our fork does not (see
`experiments/13_stump_diagnostic/README.md`). Every LiteGS number in the paper comes from the
fork, so this tree exists to produce them from the published code instead.

`litegs/training/densify.py` at our fork point (`7f6a87d`) is byte-identical to this commit,
so the differences in `method/litegs/` are ours, not upstream drift.

## Environment

`/capstor/scratch/cscs/aboudaou/envs/litegs_upstream`, separate on purpose: both trees install
a module named `litegs_fused`, from different sources, and our fork's rasterizer additionally
writes the per-Gaussian sensitivity scores. One shared environment would silently swap the
rasterizer under whichever ran second. `run_upstream.sh` asserts `sys.prefix` and the
`litegs_fused` path before it trains anything.

Built by `cp -a` from `envs/litegs`, then repaired: **the `litegs` environment is hollowed for
building.** Its `bin/nvcc` is a dangling symlink and its compiler toolchain is largely gone
(`bin` 6.4 MB against speedysplat's 78 MB, `libexec` 20 KB against 121 MB) — the 2026-08-26
purge. It still *runs*, because its extensions were compiled before the purge, but the CUDA
extensions cannot currently be rebuilt in it. The missing toolchain was copied in from
`envs/speedysplat` with `cp -a -n`, which carries the same torch 2.5.1 and CUDA 12.4.127.

```bash
source baselines/litegs_upstream/env.sh
python -m pip install litegs/submodules/{simple-knn,fused_ssim,gaussian_raster}
```

## Published numbers this tree should reproduce

The README table upstream ships is the **aggressive** config, not the default:
`--iterations 10000 --position_lr_max_steps 10000 --position_lr_final 0.000016
--densification_interval 2`, at `--target_primitives 1000000`. It is not our 30k protocol,
so both are run. Upstream's own default is 30k iterations at a 1M target; our fork's default
target is 3M.

Per-scene, at 1M (aggressive): stump 27.10 / 0.7847, bicycle 25.10, garden 27.23,
treehill 23.17, flowers 21.75, room 31.63, counter 28.98, kitchen 31.33, bonsai 32.02,
truck 25.78, train 21.50, drjohnson 29.55, playroom 30.82.

Against our fork's 1M re-run, 12 of 13 scenes agree to within 1.0 dB (ours is better on the
four indoor scenes). *stump* alone is off by −3.68 dB and −0.145 SSIM.

## The one patch applied to this tree

`litegs/io_manager/colmap.py` accepted only `PINHOLE` cameras. Every Mip-NeRF 360
reconstruction ships `SIMPLE_RADIAL`, so upstream loaded **zero** cameras and died in the
DataLoader with `num_samples=0`. The camera-model mapping from `method/litegs` was applied,
the same one `env/patch_camera_models.py` applies to the other baseline forks. It touches
intrinsics only and leaves density control untouched. With it, stump loads 125 frames and
32,049 sparse points, matching the count upstream's own `full_eval.py` records for that scene.

Nothing else in this tree is modified.

## Usage

```bash
sbatch run_upstream.sh batches/upstream_stump.txt   # max 4 lines per job = 4 GPUs
```
