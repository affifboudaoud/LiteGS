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

## RESOLVED: the gate was mis-specified, not the build

Root cause: ControlGS's regularizer is `opacity.sum()` (`train.py:186`), a **sum** and not
a mean, so the penalty grows with the number of primitives. A single fixed
`lambda_opacity` therefore lands on wildly different operating points depending on how
many primitives a scene naturally wants, biting hardest on large outdoor scenes.

Confirmed by sweeping lambda on stump, holding everything else fixed:

| lambda | final #G |
|---|---|
| 1e-9 (regularization effectively off) | 18,413,057 |
| 1e-8 | 7,093,363 |
| 1e-7 | 2,393,241 |
| 3e-7 (paper default) | 376,825 |

The knob spans **49x in primitive count over two decades of lambda**, and with the
regularizer off ControlGS grows to 18.4M primitives like an unregularized 3DGS. The build
is therefore correct. The 20.22 dB on stump was never a quality defect: at 3e-7 the scene
is compressed to 377k primitives, against ~4.8M for published 3DGS and 891k for AdaKeep.

**Our Stage 0 gate compared ControlGS at a fixed lambda rather than at a matched size.**
For the three other baselines that is harmless because they accept an explicit count
target; for ControlGS it is meaningless. The 3-5 dB deficit it produced would have
flattered AdaKeep, which is exactly the failure mode the V4 rule exists to catch.

Correct procedure (as the campaign plan originally specified): sweep lambda per scene,
fit log N_G against log lambda, solve for AdaKeep's per-scene count, and train those
points. Implemented in `interp_matched_lambda.py`. Interpolated values:

| scene | sweep span | AdaKeep target | lambda* |
|---|---|---|---|
| bicycle | 3.06M .. 0.18M | 1,161,344 | 1.946e-7 |
| flowers | 2.76M .. 0.30M | 1,096,704 | 2.444e-7 |
| garden | 2.39M .. 0.52M | 935,168 | 3.771e-7 |
| stump | 18.41M .. 0.11M | 891,008 | 1.806e-7 |
| treehill | 2.96M .. 0.25M | 1,051,136 | 2.291e-7 |
| bonsai | 1.21M .. 0.60M | 696,320 | 2.351e-7 |

Most scenes need a lambda *below* the 3e-7 default to reach AdaKeep's budget, i.e. the
default over-compresses relative to our operating point. No ControlGS number is reported
until these matched runs complete and pass the 5% count gate.

## VERDICT (2026-07-21): ControlGS FAILS the reproduction gate. Do not report it.

With the full sweep evaluated on all nine Mip-NeRF 360 scenes:

| lambda | iters | PSNR | #G |
|---|---|---|---|
| 1e-7 | 30k | 25.37 | 2.12M |
| 2e-7 | 30k | **25.49** | **1.03M** |
| 3e-7 | 30k | 25.45 | 0.71M |
| 3e-7 | 100k | 25.95 | 0.67M |
| 5e-7 | 30k | 25.59 | 0.46M |
| 8e-7 | 30k | 25.46 | 0.30M |

At lambda = 2e-7 our models average 1.03M primitives, essentially ControlGS's published
operating point of **28.08 dB @ 1.10M** (arXiv:2505.10473v3 Tab. II). We measure **25.49
dB**, a 2.6 dB shortfall at matched size.

Worse, the curve is **flat**: PSNR varies by 0.58 dB while the primitive count varies 7x,
and the *largest* model (2.12M) is not the best. A genuine quality-size curve cannot behave
that way. This is the same flat-and-insensitive signature seen when evaluating their
released checkpoints (16.5 dB across a 4x size range), and it traces to the outdoor scenes
being pinned near 20 dB regardless of lambda while indoor scenes look normal
(room 31.27, counter 28.48, kitchen 30.28).

What we ruled out: the build compiles and runs; the lambda knob spans 49x in primitive
count and reaches vanilla-3DGS-like density with the regulariser off; matched counts hit
their targets on 7 of 9 scenes; indoor scenes produce sane numbers; the loader patch and
protocol are shared with three other baselines that all reproduce their published quality.
We could not identify the cause of the outdoor collapse.

**Consequence.** Per the campaign's own V2 rule, a baseline that fails reproduction is
debugged, not silently included and not silently dropped. We cannot publish a ControlGS
number we cannot stand behind: reporting 25.49 against our 27.78 would claim a 2.3 dB win
over a competitor whose own paper reports 28.08, which a reviewer with a working ControlGS
build would immediately overturn.

ControlGS therefore stays `\reported{}` in the supplement alongside RLGS and Prune Wisely,
with an explicit note that we attempted a same-hardware re-run and could not reproduce the
published aggregate. That is an honest negative result about our reproduction, not a claim
about their method.

## V2: 9-scene Mip-NeRF 360 aggregate (evidence above)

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
