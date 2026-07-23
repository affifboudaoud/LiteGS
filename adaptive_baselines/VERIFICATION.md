# ControlGS (E22) verification log

## E0 lambda_opacity=0 probe (2026-07-22) -- narrows the failure, does not close it

Purpose: separate an environment/data-path fault from a ControlGS-specific one by running
their code with the opacity regulariser off, so the count is not compressed at all.

| scene | #G | test PSNR (lam=0) | test PSNR (lam=2e-7) |
|---|---|---|---|
| bicycle | 13.8M | 14.49 (train 22.78) | 20.46 |
| garden | 24.2M | 27.11 (train 34.06) | 24.41 |
| room | 25.7M | 32.03 | 31.22 |
| counter | 21.8M | 28.16 | 28.40 |

**The rebuttal-grade fact: garden at lam=0 reaches 27.11 dB** (Taming 26.98, Dash 27.27,
LP-3DGS 27.31, published 3DGS 27.41), render visually indistinguishable from GT. A
full-quality outdoor reconstruction through ControlGS's OWN code on our data path, poses,
SIMPLE_RADIAL loader, rasterizer and eval. Every environment-level explanation (loader,
poses, rasterizer, eval, radial distortion) dies here. Lead any reviewer response with this.

bicycle at lam=0 collapses to 14.49 (floater soup), but that is expected and uninformative:
ControlGS has no opacity reset, no gradient prune and no screen-space prune, so
`prune_by_opacity` (train.py:226) is its only floater control and lam=0 removes the sole
force pushing opacity down. lam=0 is not a valid build-sanity control on floater-forming
scenes.

**The premise was too broad.** Against published 3DGS per-scene numbers, only FOUR of
thirteen scenes are deficient: stump -6.60, bicycle -4.79, truck -4.58, garden -3.00.
flowers (-0.30), treehill (-0.63) and train (-0.32) are fine; published 3DGS is simply low
there. Nine of thirteen reproduce within 0.75 dB. "Outdoor", "sky fraction" and "unbounded"
all fail to separate {stump, bicycle, truck, garden} from {flowers, treehill, train}. So
this is NOT a blanket reproduction failure; it is a placement degradation on four scenes we
cannot yet characterise.

Ruled out this pass (beyond the prior log): scene extent (cameras_extent identical to the
three reproducing baselines; ControlGS has no percent_dense); sky/background (error is
global, 18.1/20.6/21.7 dB over image thirds); SH schedule; fork defaults; radial distortion
(0.31 px at images_4, |k| does not order the damage); init clouds; scale shrinkage (refuted
by sweeping --max_densification 2/3/4/6 on bicycle: quality rises 19.99 -> 20.53, i.e. the
correlation reverses at lam=0).

Signature: a placement failure. On bicycle, capacity buys TRAIN PSNR (21.15 -> 24.20 over
17x count) while TEST PSNR falls (21.27 -> 20.30). The authors' own Zenodo checkpoints show
the same needle geometry as ours, so our models are not the more degenerate ones -- the
degeneracy is in ControlGS, not in our reproduction of it. Root cause: still not identified.
Runs are under variants lam0_30k and md{2,3,4}_la3e-7_30k; E22_controlgs.csv untouched.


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

## 2026-07-22: E0-E3. The collapse is inside ControlGS, not our harness; cause still unidentified

### E0 (lambda_opacity = 0, 30k) -- the missing number

| scene | #G | train PSNR | test PSNR | test at 2e-7 |
|---|---|---|---|---|
| bicycle | 13,766,182 | 22.78 | **14.49** | 20.46 |
| garden | 24,244,393 | 34.06 | **27.11** | 24.41 |
| room | 25,665,545 | 36.98 | 32.03 | 31.22 |
| counter | 21,808,089 | 31.89 | 28.16 | 28.40 |

Neither of the two outcomes the experiment was set up to distinguish. What it establishes:

**garden at lambda=0 reaches 27.11**, against Taming 26.98, DashGaussian 27.27, LP-3DGS 27.31
and published 3DGS 27.41. The render is visually indistinguishable from GT. This is the
single most useful result in the whole investigation: an *outdoor* mip-NeRF 360 scene
reconstructed to full published quality **through ControlGS's own code**, on our data path,
our poses, our `SIMPLE_RADIAL` loader, our rasterizer build and our eval. Every
environment-level explanation (H1-H4) dies here. Whatever costs 3-6 dB lives inside
ControlGS's densify/regularise loop.

**bicycle at lambda=0 goes the other way, to 14.49**, and the render is a near-camera
floater soup. This is expected rather than informative. ControlGS has no opacity reset, no
gradient-based prune and no screen-space size prune; `prune_by_opacity`
(`train.py:226-227`, `gaussian_model.py:413`) is its only floater control and it only
removes `alpha < 0.005`, so setting lambda to 0 removes the sole force that pushes opacity
down. lambda=0 is therefore not a valid "is the fork sane" control on any scene that forms
floaters, and its low number is not evidence against the build.

Conclusion from E0: the regulariser is not the cause of the collapse (turning it off makes
bicycle worse, not better), and the fork is sound. Continue to H1-H4.

### The anomaly was mis-specified: it is not "outdoor"

Measured against published 3DGS per-scene numbers rather than against each other:

| scene | 3DGS pub | ControlGS | delta | | scene | 3DGS pub | ControlGS | delta |
|---|---|---|---|---|---|---|---|---|
| stump | 26.55 | 19.95 | **-6.60** | | flowers | 21.52 | 21.22 | -0.30 |
| bicycle | 25.25 | 20.46 | **-4.79** | | treehill | 22.49 | 21.86 | -0.63 |
| truck | 25.19 | 20.61 | **-4.58** | | train | 21.10 | 20.78 | -0.32 |
| garden | 27.41 | 24.41 | **-3.00** | | room | 30.63 | 31.22 | +0.59 |
| | | | | | counter | 28.70 | 28.40 | -0.30 |
| | | | | | kitchen | 30.32 | 30.62 | +0.30 |
| | | | | | bonsai | 31.98 | 31.25 | -0.73 |
| | | | | | drjohnson | 28.77 | 29.17 | +0.40 |
| | | | | | playroom | 30.04 | 30.40 | +0.36 |

Only **four** scenes are deficient. flowers and treehill were previously counted as part of
an "outdoor collapse"; they are not broken, published 3DGS is simply low there and we match
it to within 0.63 dB. The same holds for T&T train. Nine of thirteen scenes reproduce
published 3DGS within 0.75 dB. Any correct explanation has to separate
{stump, bicycle, truck, garden} from {flowers, treehill, train}, which "outdoor",
"sky fraction" and "unbounded" all fail to do.

### E1: train vs test

| run | #G | train | test | gap |
|---|---|---|---|---|
| bicycle 8e-7 | 178k | 21.15 | 21.27 | -0.1 |
| bicycle 3e-7 | 642k | 22.69 | 20.53 | 2.2 |
| bicycle 2e-7 | 1.12M | 23.35 | 20.46 | 2.9 |
| bicycle 1e-7 | 3.06M | 24.20 | 20.30 | 3.9 |
| garden 3e-7 | 1.10M | 27.31 | 24.20 | 3.1 |
| garden lam0 | 24.2M | 34.06 | 27.11 | 7.0 |
| room 2e-7 | 0.71M | 34.75 | 31.22 | 3.5 |

On bicycle, added capacity buys train PSNR (21.15 -> 24.20, +3.1 dB over a 17x count range)
and simultaneously *loses* test PSNR (21.27 -> 20.30). The primitives ControlGS adds do not
generalise. This is a placement failure, not a capacity failure, and it rules out anything
that would cap train and test together (resolution, intrinsics, pose, exposure, split).

### E2: renders

bicycle: structure, pose and colour are correct and the bench and bicycle are sharp; the
image is overlaid with elongated semi-transparent white streaks and the vegetation is
smeared. Per-pixel error over 25 test views is 18.13 / 20.62 / 21.69 dB across top /
middle / bottom thirds and 20.43 centre vs 19.72 periphery: the deficit is **global**, not
sky or far-field. That refutes H2. room is clean.

### E3: octree depth vs count (refutes our own leading hypothesis)

Median final scale over median SfM-init kNN distance ("shrink") separated the scenes almost
perfectly at first look -- indoor 2-3x, outdoor 12-57x -- and PSNR fell monotonically with
it. The mechanism proposed was that `octree_densify` (`gaussian_model.py:423`) divides scale
by 1.6 per round while pruning kills most children, so covering power collapses. Two results
kill it:

1. garden at lambda=0 has shrink 33.45, the *highest* of any garden run, and the *best*
   PSNR (27.11). bicycle at lambda=0 has shrink 6.31, the *lowest* of any bicycle run, and
   the *worst* PSNR (14.49). The correlation reverses at the ends.
2. Sweeping `--max_densification` directly, at fixed lambda=3e-7 on bicycle:

| max_densification | #G | train | test |
|---|---|---|---|
| 2 | 101,203 | 20.45 | 19.99 |
| 3 | 166,949 | 21.02 | 20.14 |
| 4 | 265,517 | 21.70 | 20.41 |
| 6 (default) | 642,131 | 22.69 | 20.53 |

  Capping octree depth lowers quality monotonically. stump at max_densification 3 gives
  19.26. Shrinkage is a correlate of the failure, not its cause.

bicycle is pinned at 20.0-21.3 dB test across lambda in [1e-7, 8e-7] (0.18M-3.06M),
max_densification in {2,3,4,6} (0.10M-0.64M), and 30k/100k iterations. Nothing we can set
moves it into the 24.9-25.3 dB band that Taming, DashGaussian, LP-3DGS and 3DGS-MCMC all
reach on the identical data.

### Also eliminated this pass

- **H1 scene extent.** `cameras_extent` is 4.995 (bicycle), 4.907 (stump), 4.937 (garden),
  6.451 (room), and is identical to the value DashGaussian, Taming and MCMC compute on the
  same scenes (bicycle 4.99 in all four repos). Position LRs and the extent-scaled prune are
  correct. ControlGS also has no `percent_dense` at all -- it replaced gradient densification
  with `octree_densify` -- so the classic `percent_dense * extent` outdoor failure does not
  exist in this code.
- **H3 SH schedule.** `train.py:153` raises the degree every 1000 iterations exactly as
  vanilla 3DGS; degree 3 is reached at iteration 3000 of 30000.
- **H4 fork defaults.** Depth regularisation is inert (`depth_reliable` False with
  `depths=''`), masks are None, `train_test_exp=False` so no exposure crop is applied in
  training or eval, and `SparseGaussianAdam` is absent from our rasterizer build so
  `separate_sh` and sparse Adam are both off -- the plain upstream path.
- **Camera distortion, now quantified.** Every m360 scene is `SIMPLE_RADIAL` or `PINHOLE`
  with |k| <= 0.00263. For bicycle (k=0.00122, f=4649, corner r^2=0.407) the dropped term
  displaces a corner pixel by 1.2 px at full resolution and 0.31 px at `images_4`. An order
  of magnitude too small to matter, and |k| does not order the scenes by damage
  (stump k=0.00046 is the worst scene, flowers k=0.00263 is fine).
- **Init point clouds.** No NaNs, ~1% exact duplicates, sane radial spread and colours, and
  byte-identical to what the reproducing baselines read.

### Where this leaves the number

Quality is flat in lambda on **every** scene, indoor and outdoor (spread over
lambda in [1e-7, 8e-7]: bicycle 0.97, flowers 0.54, garden 0.52, treehill 0.39, room 0.74,
counter 0.37, kitchen 0.44, bonsai 1.00, stump 2.18 dB). The nine-scene aggregate is
25.37 / 25.49 / 25.45 / 25.59 / 25.46 at mean counts 2.12M / 1.03M / 0.71M / 0.46M / 0.30M.
Indoor scenes are flat at the right level; the four bad scenes are flat at the wrong one.

At matched budget (lambda=2e-7, mean 1.03M) we measure **25.49 dB against the published
28.08 dB @ 1.10M** (arXiv:2505.10473v3 Tab. II). The 2.6 dB shortfall is unexplained. The
root cause is **not identified**. It is bounded to ControlGS's own densification and pruning
loop, and it presents as a placement/generalisation failure on the four scenes above.

**Recommendation: unchanged. Keep ControlGS in the supplement as `\reported{}` with a
documented reproduction failure; do not put it in the matched-budget head-to-head table.**
Reporting 25.49 against AdaKeep's 27.78 would claim a 2.3 dB win over a competitor whose own
paper reports 28.08, and we cannot defend it. For a rebuttal, the garden lambda=0 = 27.11
result is the thing to lead with: it shows our harness reaches full published outdoor
quality through ControlGS's own code, which pre-empts "you built it wrong".

*(Runs recorded under new variants `lam0_30k` and `md{2,3,4}_la3e-7_30k`. `E22_controlgs.csv`
untouched.)*
