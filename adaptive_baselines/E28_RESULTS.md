# E28: LP-3DGS's adaptation vs ours on one substrate (Mip-NeRF 360, 9 scenes)

Removes the substrate confound: both methods self-select their own primitive count,
running inside LiteGS, dense-gradient path for every arm.

| Arm | PSNR | #G | learned prune ratio |
|---|---|---|---|
| **AdaKeep (ours)** | **27.04** | **0.90M** | -- |
| LP-3DGS mask, published lambda 5e-4 | 26.74 | 1.92M | 0.354 |
| LP-3DGS mask, lambda 5e-3 | 26.64 | 1.02M | 0.657 |
| LiteGS base, no adaptation | 26.63 | 2.98M | -- |

## Reading

At lambda 5e-3 LP-3DGS prunes 65.7%, i.e. its own published ~60% regime, which confirms
the port reproduces the mechanism and that the published constant simply does not transfer
to LiteGS's loss scale (the regulariser is a mean over primitives competing against a loss
of different magnitude). That row is also the closest to size-matched: **1.02M vs 0.90M,
with AdaKeep +0.40 dB at 12% fewer primitives**.

A single-scene run on garden pointed the other way (LP-3DGS 26.87 @ 1.54M vs AdaKeep
26.37 @ 0.95M). Nine scenes reverse it; garden is an outlier.

## Must be disclosed

* We implemented the port ourselves, and reimplemented RadSplat's max-blending-weight
  score inside LiteGS's rasterizer (verified: source=radsplat_max, range [0, 0.972]).
* LP-3DGS's released rasterizer does not link as published; we restored a kernel their own
  commit deleted.
* lambda 5e-3 was chosen by us, not by them. It *helps* LP-3DGS (it reaches their published
  pruning regime and a better size/quality point), so it strengthens rather than weakens
  the comparison, but it is our choice and must be stated.
* All arms use the dense-gradient path, which costs AdaKeep 1.1 dB on garden (27.46 sparse
  vs 26.37 dense). E28 numbers are therefore NOT comparable to the main table.
* Single seed.

## Verification that gates this result

1. no-op: with the mask off, garden gives 27.407 vs the 27.458 reference, inside the
   0.19 dB per-scene seed noise, so the shared CUDA change did not disturb our own method.
2. score provenance and range logged at mask-build time.
3. mechanism: exactly one mask build, keep-fraction trajectory logged, prune fires once.
4. fidelity: learned prune ratio 0.657 matches LP-3DGS's own regime.
