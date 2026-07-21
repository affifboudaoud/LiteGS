# Adaptive density-control baselines (E22-E27)

Same-hardware re-run of the adaptive / closed-loop density-control methods closest to
AdaKeep, so that section 4.4 of the CVPR paper is a real head-to-head instead of a table
of numbers transcribed from other papers under other protocols.

Committed here because `/capstor/scratch` deletes files not accessed for 30 days and has
no backups; it destroyed the `litegs` and `minisplatting` conda envs on 2026-07-21. Only
small, expensive-to-regenerate artifacts live here. Model checkpoints, datasets, and
conda envs are deliberately excluded: they are large and reproducible from `scripts/`.

## Result

Mip-NeRF 360, nine scenes, every method re-run by us on one GH200 under one protocol
(every-8th test split, indoor `images_2` / outdoor `images_4`, LPIPS = VGG, 30k iters),
each at AdaKeep's own per-scene primitive budget where the method accepts a count target.

| Method | PSNR | SSIM | LPIPS | #G | Time |
|---|---|---|---|---|---|
| **AdaKeep (ours)** | **27.78** | 0.815 | 0.228 | 0.90M | 334s |
| Taming-3DGS (matched) | 26.96 | 0.782 | 0.258 | 0.90M | 346s |
| DashGaussian (matched) | 26.91 | 0.780 | 0.263 | 0.89M | 267s |
| LP-3DGS (learned ratio) | 26.77 | 0.789 | 0.240 | 1.22M | 1486s |

Matched counts are exact (0.0% error vs target on every scene for Taming/Dash).
ControlGS is still outstanding, see below.

## Layout

- `results/` -- per-method CSVs (`E24` Taming, `E25` LP-3DGS, `E26` DashGaussian),
  `E27_adaptive.csv` (the aggregate feeding both table and figure), and the tooling:
  `extract_adaptive.py` (run dirs -> CSV, with the matched-count gate and a reject for
  runs whose log never reached the final iteration), `build_e27.py`, `gen_tables.py`.
- `tables/tab_adaptive.tex`, `figs/make_adaptive_pareto.py` -- paper artifacts.
- `scripts/` -- everything needed to rebuild the campaign from nothing.
- `batches/` -- the exact scene x knob grid per method.
- `VERIFICATION.md` -- the ControlGS investigation.

## Reproducing

```bash
bash scripts/build_adaptive_envs.sh      # cp -a a known-good env, build each repo's own submodules
bash scripts/install_extra_deps.sh       # per-repo runtime deps found by the smoke test
python scripts/patch_camera_models.py    # SIMPLE_RADIAL loader patch (10 of 13 scenes need it)
bash scripts/lp3dgs_restore_topk_kernel.sh
python scripts/make_adaptive_batches.py
sbatch scripts/run_e24.sh batches/taming3dgs/stage1_b1.txt   # etc.
```

## Things that bit us, recorded so they do not bite again

- **LP-3DGS does not compile as released.** Upstream commit `0e97321` ("compile error
  fix") deleted the `renderCUDA_topk_dt` kernel and its `FORWARD::topk_dt_gaussian`
  wrapper from `forward.cu` but left the declaration in `forward.h` and an unconditional
  call in `rasterizer_impl.cu`, so the extension fails to link. `lp3dgs_restore_topk_kernel.sh`
  restores the authors' own deleted code from the parent commit while keeping the
  `atomicAdd` race fix that the same commit introduced. **This modifies a competitor's
  method and must be disclosed in the paper.**
- **`conda create --clone` cannot work on this system**: the shared package cache is
  missing files for 20+ packages including the whole CUDA toolchain. Use `cp -a`, and
  install via `python -m pip` because the copy's `bin/pip` keeps the source prefix in
  its shebang. Do not use `set -u` in build scripts: conda's own deactivate hooks
  reference an unbound `ZSH_VERSION`.
- **`cp -a` preserves access times**, so a freshly built env inherits the source's old
  atimes and is immediately eligible for the 30-day scratch purge.
- **Do not trust a naive `mod.__file__` env check**: `simple_knn` ships only `_C.so`
  with no `__init__.py`, so it is a namespace package whose `__file__` is `None`.
  `scripts/v0_check.py` resolves via `__path__` and verifies each extension comes from
  the expected env, since all four repos install a module named
  `diff_gaussian_rasterization` built from different sources.
- **Short-iteration smoke runs are not evidence of quality.** Taming scored 11.98 dB at
  2k iterations and 27.61 dB at 30k on the same scene. `build_e27.py` drops any variant
  containing `smoke` so these cannot contaminate a mean or the Pareto curve.

## ControlGS (E22): outstanding

Its regularizer is `opacity.sum()` (`train.py:186`), not a mean, so the penalty scales
with the number of primitives and a fixed `lambda_opacity` bites far harder on large
outdoor scenes. At the paper's default `3e-7` our stump run collapses to 377k primitives
(published 3DGS stump is ~4.8M) and scores 20.22 dB, against 30.09 dB averaged over the
indoor scenes.

That means comparing ControlGS at a **fixed lambda** is the wrong gate: it has no count
target, so its lambda has to be interpolated per scene from its own sweep to reach
AdaKeep's budget. The lambda sweep is running. Until it lands, no ControlGS number is
reported.

The 3-5 dB deficit this initially produced would have flattered AdaKeep, which is why it
was treated as a defect to be explained rather than a result to be published.
