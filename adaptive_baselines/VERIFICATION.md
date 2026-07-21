# ControlGS (E22) verification log

## Stage 0 reproduction gate (2026-07-21)

Probe scenes, published default config (`--lambda_opacity 3e-7 --iterations 100000`):

| scene | PSNR | SSIM | #G | other baselines (garden/room/truck/drjohnson) |
|---|---|---|---|---|
| garden | 24.36 | 0.780 | 1,066,517 | Taming 27.61 / LP-3DGS 27.40 / Dash 27.71 |
| room | 32.10 | 0.922 | 490,312 | 31.99 / 31.14 / 31.61 |
| truck | 20.07 | 0.738 | 663,412 | 24.60 / 23.81 / 24.59 |
| drjohnson | 29.15 | 0.900 | 493,183 | 29.81 / 29.27 / 29.15 |

ControlGS is normal on the indoor scenes and 3-5 dB below the other baselines on the
two outdoor scenes. Against AdaKeep at a comparable primitive count that reads as
+3.1 dB (garden, 27.46 @ 0.94M) and +4.75 dB (truck, 24.82 @ 1.08M) in OUR favour.

**Per the campaign's V4 rule, a result this favourable to us is not believed until
verified.** A mis-built baseline always flatters the proposed method, and ControlGS is
the one competitor whose published numbers threaten our claim, so an unearned win here
would be the single most damaging error the paper could make.

## V1: evaluating ControlGS's own released Zenodo checkpoints -- INCONCLUSIVE

Downloaded the authors' released garden checkpoints and rendered them through our eval.

| lambda | #G | PSNR through our eval |
|---|---|---|
| 1e-7 | 1,925,067 | 16.46 |
| 3e-7 | 905,431 | 16.50 |
| 5e-7 | 695,714 | 16.54 |
| 8e-7 | 554,945 | 16.58 |
| 1e-6 | 470,551 | 16.60 |

PSNR is flat to within 0.15 dB across a 4x range of model size, and slightly *better*
for the smallest model. A real quality curve cannot behave that way, so this measures
our cross-evaluation harness, not ControlGS.

Ruled out: PLY format and SH degree are identical to ours (45 `f_rest` fields, degree 3);
render and GT are the same size (1297x840) and count (24 test views); renders are not
garbage (per-image mean 0.403 vs GT 0.385, std 0.234 vs 0.230).

Diagnosis: global image statistics match while per-pixel MSE is high, which is the
signature of a small camera-intrinsics misalignment rather than a broken model. The
likely cause is our `SIMPLE_RADIAL` loader patch, which drops the radial distortion
coefficient. garden is a SIMPLE_RADIAL scene. Our own runs are unaffected because they
use the same patched loader for training and evaluation, which is why our trained
ControlGS room scores a normal 32.10.

**Conclusion: cross-evaluating a third party's checkpoints through a differently
undistorted loader is not a valid check here. V1 is abandoned as a ControlGS
diagnostic.** It remains valid for methods whose checkpoints we train ourselves.

## V2: 9-scene Mip-NeRF 360 aggregate -- the decisive test (running)

ControlGS publishes an aggregate m360 figure (28.08 PSNR @ 1.10M, arXiv:2505.10473v3
Tab. II) but no per-scene numbers, so the aggregate is the only published quantity we
can check against. Unlike V1 this is fully self-consistent: our loader, our protocol,
train and test both.

Launched as E22 stage 1 (13 scenes at `3e-7`, both 100k and 30k iterations).

Early signal: the two m360 probe scenes already average (24.36 + 32.10) / 2 = 28.23,
close to the published 28.08, which is consistent with our build being correct and
garden simply being a scene where ControlGS trades quality for compactness.

Decision rule:
- 9-scene aggregate within ~0.3 dB of 28.08 -> build validated, the per-scene profile
  (weak outdoor, strong indoor) is genuine and the head-to-head numbers stand.
- aggregate well below 28.08 -> our ControlGS is misconfigured; do not report any
  ControlGS comparison until fixed.
