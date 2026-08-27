# LiteGS upstream + AdaKeep (minimal port)

This tree is pristine upstream LiteGS
(https://github.com/MooreThreads/LiteGS @ `004b95215c90c36cdaf4b354301132b700ac287b`,
2026-03-09) plus a minimal port of the AdaKeep method, on branch `adakeep-port`
with one commit per port step. `git diff 004b9521` is the complete port surface.

## Why this exists

Campaigns 20-21 (`experiments/20_train_diagnostic`, `experiments/21_hull_guard`)
established that the old fork's substrate (`method/litegs`), not AdaKeep, loses
~1 dB on the Tanks-and-Temples scenes at equal size against upstream, and that
the fork diverged from upstream by thousands of kernel lines while AdaKeep's own
footprint is ~40 CUDA lines plus ~700 Python lines. This tree re-implements the
method on the published code instead. `method/litegs` is kept for provenance of
every number produced before 2026-08-27; new results come from here.

## The port surface

| file | change |
|---|---|
| `litegs/submodules/gaussian_raster/raster.cu` | backward kernel accumulates the per-primitive pruning score (opacity² × squared unit-gradient d_alpha, summed over pixels) into a new tensor appended as `rasterize_backward`'s 7th return |
| `litegs/utils/wrapper.py` | `PruningScoreSink` collects that score per epoch, honoring the `valid_length` dirty-tail convention of the GPU-driven pipeline |
| `litegs/training/densify.py` | calibrated keep ratio (affine form), score-mass top-k prune, hard-prune chain, adaptive densification target, prune-aware growth; `step()` composes the score prune and upstream's zero-weight prune through one mask |
| `litegs/training/trainer.py` | calibration accumulation and scheduling, score-buffer arming, AABB rebuild after hard prunes, repaired `--test_epochs` eval |
| `litegs/arguments.py` | the minimal `DensifyParams` set + `--no_<flag>` pairs for bools |
| `example_train.py` | offline `wandb.init` |

Deliberate behavioral differences from the fork (each changes numbers, all are
intentional): upstream's zero-weight prune is available under AdaKeep via
`weight_prune` (default True; A/B in `experiments/22_upstream_port` settles the
batch configuration), the growth budget keeps upstream's `+prune_num` term, and
the renderer numerics are upstream's. Ablation switches from the fork
(calibration window form, coarse bins, fixed ratios, component ablations,
schedule rescaling, LP-3DGS, hull guard) were not carried; configurations other
than the paper's raise instead of silently diverging.

`--adp_components none` (with `weight_prune` on) reduces the controller exactly
to upstream: that arm is the substrate baseline.

## Environment

`source env.sh` — activates `/capstor/scratch/cscs/aboudaou/envs/litegs_up_adakeep`
(a `cp -a` of `litegs_upstream`; the three extensions are rebuilt from this tree,
so its `litegs_fused` emits the pruning score). Never share environments between
the three LiteGS trees: all install a module named `litegs_fused`. Build and
validation drivers live in `experiments/22_upstream_port/`.
