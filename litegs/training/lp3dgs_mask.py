"""LP-3DGS learned prune mask, ported into LiteGS (paper experiment E28).

Why this exists
---------------
Our head-to-head against LP-3DGS ran each method on its own substrate, so the measured
gap mixed two things: the density-control policy and the base renderer. Decomposing it on
Mip-NeRF 360 at ~0.9M primitives showed most of the gap is substrate (LiteGS's own 1M
default already beats the 3DGS-based baselines before any adaptive controller is
involved). LP-3DGS is the one competitor whose contribution is genuinely an *automatic*
adaptation -- it learns a mask, so the prune ratio emerges rather than being set -- so
porting that mechanism into LiteGS puts its adaptation and ours on identical ground.

Note the direction is deliberately unflattering to us: LiteGS is the stronger substrate,
so this hands LP-3DGS an advantage it does not have in its own repository.

What LP-3DGS does (lp3dgs/code/mask.py, scene/gaussian_model_rad_splat.py)
-------------------------------------------------------------------------
1. Freeze an importance score per primitive (RadSplat: max blending weight over views).
2. Add one learnable scalar per primitive with its OWN AdamW optimizer, separate from the
   Gaussian optimizer.
3. For a short window, gate opacity by ``gumbel_sigmoid(mask * score)`` and add
   ``lambda_mask * mean(sigmoid(mask))`` to the loss, so the regulariser pushes masks down
   while reconstruction pushes the useful ones back up.
4. Once, at the end of the window, drop every primitive whose ``gumbel_sigmoid(mask)``
   fell below 0.5. Nothing sets the ratio; it is whatever that balance produced.

Porting notes specific to LiteGS
--------------------------------
* ``pp.sparse_grad`` is on by default and the fused CUDA op applies the opacity sigmoid
  *internally*, so opacity cannot be gated after activation without editing CUDA. Instead
  we gate in parameter space (see ``gate_opacity``): culling is a pure gather, so an
  elementwise pre-transform on the full clustered tensor is exactly equivalent to gating
  after activation, and it works identically in the sparse and dense paths.
* The mask window is placed at LP-3DGS's *relative* position (a fixed fraction of training
  after densification stops) rather than their absolute iterations. LiteGS densifies to
  ~80% of training where LP-3DGS stops at 50%, so their literal 19.5k-20k of 30k would
  land mid-densification, where split/clone and cluster re-layout would resize the mask
  underneath us. Placing it after densification preserves the method's intent (learn a
  mask on a settled point cloud) and keeps the mask off the cluster-surgery path.
* Point removal reuses the density controller's existing ``_prune_optimizer``, which
  already handles optimizer-state surgery and re-clustering.

Everything here is inert unless ``dp.lp3dgs_mask`` is set.
"""
import torch
from torch import nn

# LP-3DGS's schedule, as fractions of its own 30k-iteration training run:
# densification ends at 15k, the mask is built at 19.5k and prunes at 20k.
# We keep the gap (4.5k = 15% of training) and the window (500 = 1.67%).
_LP3DGS_GAP_FRAC = 4500.0 / 30000.0
_LP3DGS_TOTAL = 30000.0


def gumbel_sigmoid(logits: torch.Tensor, temperature: float = 1.0,
                   eps: float = 1e-10) -> torch.Tensor:
    """Gumbel-sigmoid relaxation of the indicator #[logit > 0].

    Ported from lp3dgs/code/mask.py (LP-3DGS, NeurIPS 2024) so the stochastic gate matches
    theirs exactly. Sigmoid is a two-logit softmax over {a, 0}; adding Gumbel noise to both
    and dividing by the temperature yields sigmoid((a + g1 - g2) / t), and the difference of
    two Gumbel samples is computed in closed form for numerical stability.
    """
    with torch.no_grad():
        u1 = torch.rand(logits.shape, device=logits.device)
        u2 = torch.rand(logits.shape, device=logits.device)
        gumbel_noise = -torch.log(torch.log(u1 + eps) / torch.log(u2 + eps) + eps)
    return torch.sigmoid((logits + gumbel_noise) / temperature)


def gate_opacity(opacity: torch.Tensor, gate: torch.Tensor,
                 eps: float = 1e-6) -> torch.Tensor:
    """Return raw opacity logits whose sigmoid equals ``sigmoid(opacity) * gate``.

    LiteGS activates opacity inside a fused CUDA kernel, so we cannot multiply the gate in
    after the sigmoid without touching CUDA. Because that activation is elementwise and
    culling is a pure gather, pre-transforming the logits is mathematically identical:

        sigmoid(gate_opacity(o, g)) == sigmoid(o) * g

    ``log(p) - log1p(-p)`` is used rather than ``log(p / (1 - p))`` for stability, and p is
    clamped away from 0 and 1 so the logit stays finite. Gradients flow to both ``opacity``
    and ``gate``.
    """
    p = (torch.sigmoid(opacity) * gate).clamp(eps, 1.0 - eps)
    return torch.log(p) - torch.log1p(-p)


radsplat_last_source = "unset"


def radsplat_importance(statistics_helper) -> torch.Tensor | None:
    """Per-primitive importance for the mask, following RadSplat's blending-weight family.

    RadSplat scores a primitive by the maximum blending weight (alpha*T) it attains at any
    pixel, maxed over training views. LiteGS's rasterizer accumulates blending weight with
    an ``atomicAdd`` into ``fragment_weight_sum`` (raster.cu:290) and reports a count, so
    the *mean* over views and pixels is available while the *max over pixels* is not.

    Two sources, in order of fidelity:

    ``fragment_weight_max``
        Populated only if the rasterizer is built with the optional per-primitive
        ``atomicMax`` buffer. This is the faithful RadSplat score. Preferred when present.

    ``fragment_weight`` (mean)
        The fallback used today. Same underlying quantity (alpha*T per primitive) reduced
        with a mean instead of a max. This is also the signal LiteGS's own weight-based
        pruning uses (densify.py:563), and LP-3DGS is explicitly score-agnostic -- their
        repository swaps between RadSplat, Mini-Splatting and Compact-3DGS scores -- so the
        learned-mask mechanism, which is their actual contribution, is unaffected.

    The reduction difference must be disclosed in the paper while the fallback is in use.
    Returns ``None`` if no statistics were collected, which the caller treats as "not ready".
    """
    hard = statistics_helper.get_max("fragment_weight_max")
    if hard is not None:
        radsplat_importance.last_source = "radsplat_max"
        # Primitives never rasterised keep the -inf the max buffer is initialised with.
        # Clamping to 0 is both numerically necessary (mask * -inf gives NaN once a mask
        # reaches 0) and semantically right: a primitive that contributed to no pixel has
        # zero importance and should be the first thing the mask drops.
        return hard.squeeze().detach().float().clamp_min(0.0)
    soft = statistics_helper.get_mean("fragment_weight")
    if soft is None:
        return None
    radsplat_importance.last_source = "FALLBACK_mean"
    mean = soft[0] if isinstance(soft, (tuple, list)) else soft
    return mean.squeeze().detach().float()


class PruneMask:
    """One learnable scalar per primitive, with its own optimizer.

    Mirrors LP-3DGS's ``PruneMask``. Two distinct read-outs, matching their usage:
      * ``opacity_gate``  = gumbel_sigmoid(mask * importance)  -- gates opacity in the loss
      * ``keep_gate``     = gumbel_sigmoid(mask)               -- decides the final prune
    Keeping the importance score out of the prune decision is theirs, not an oversight: the
    score shapes the gradient the mask receives, while the mask alone carries the decision.
    """

    def __init__(self, importance: torch.Tensor, lr: float, temperature: float):
        # LP-3DGS initialises the mask to ones, i.e. every primitive starts kept.
        self._mask = nn.Parameter(torch.ones_like(importance), requires_grad=True)
        self.importance = importance.detach()
        self.temperature = temperature
        self.optimizer = torch.optim.AdamW([{"params": [self._mask], "lr": lr,
                                             "name": "lp3dgs_mask"}], lr=0.0, eps=1e-15)

    @property
    def opacity_gate(self) -> torch.Tensor:
        return gumbel_sigmoid(self._mask * self.importance, self.temperature)

    @property
    def keep_gate(self) -> torch.Tensor:
        return gumbel_sigmoid(self._mask, self.temperature)

    def regularisation(self, lambda_mask: float) -> torch.Tensor:
        """LP-3DGS's sparsity term: pushes masks toward zero so only useful ones survive."""
        return lambda_mask * torch.mean(torch.sigmoid(self._mask))

    def step(self) -> None:
        self.optimizer.step()
        self.optimizer.zero_grad(set_to_none=True)

    @torch.no_grad()
    def keep_fraction(self) -> float:
        return (self.keep_gate >= 0.5).float().mean().item()


class LPMaskController:
    """Schedules the mask phase: build, train briefly, prune once, restore.

    Inert unless ``dp.lp3dgs_mask`` is true, so with the flag off LiteGS behaves exactly as
    before -- no tensor is allocated and every hook returns immediately. That property is
    load-bearing: this file shares a training loop with our own method, and verification
    step 1 of the plan checks the flag-off path still reproduces E1.
    """

    def __init__(self, dp, op, density_controller, total_iterations: int,
                 iters_per_epoch: int, pp=None):
        self.enabled = bool(getattr(dp, "lp3dgs_mask", False))
        self.dp, self.op, self.pp = dp, op, pp
        self._sparse_grad_saved = getattr(pp, "sparse_grad", None) if pp is not None else None
        self.density_controller = density_controller
        self.total_iterations = total_iterations
        self.iters_per_epoch = max(1, iters_per_epoch)
        self.mask: PruneMask | None = None
        self.pruned = False
        self._log = []

        # Window placement: LP-3DGS's relative offset after densification ends.
        densify_until_epoch = getattr(dp, "densify_until", -1)
        densify_until_iter = (densify_until_epoch * self.iters_per_epoch
                              if densify_until_epoch and densify_until_epoch > 0 else
                              int(0.8 * total_iterations))
        gap = int(_LP3DGS_GAP_FRAC * total_iterations)
        self.start_iter = min(densify_until_iter + gap,
                              total_iterations - int(getattr(dp, "lp3dgs_train_mask_iters", 500)) - 1)
        self.end_iter = self.start_iter + int(getattr(dp, "lp3dgs_train_mask_iters", 500))

    # -- hooks -------------------------------------------------------------
    def needs_stats(self, epoch: int) -> bool:
        """True for epochs overlapping the mask window, so statistics stay live.

        LiteGS only accumulates per-primitive statistics on epochs where
        ``DensityController.is_stats_needed`` says so, which is densification and
        hard-prune epochs. Our window deliberately sits *after* densification, so without
        this the importance score is simply absent and the mask never gets built. The
        trainer composes this with the controller's own predicate.
        """
        if not self.enabled or self.pruned:
            return False
        lo = self.start_iter // self.iters_per_epoch - 1
        hi = self.end_iter // self.iters_per_epoch + 1
        return lo <= epoch <= hi

    def active(self, iteration: int) -> bool:
        return self.enabled and self.mask is not None and not self.pruned

    def gate(self, opacity: torch.Tensor) -> torch.Tensor:
        """Apply the opacity gate. No-op when the mask is not live."""
        if self.mask is None or self.pruned:
            return opacity
        gate = self.mask.opacity_gate
        # opacity is [1, N_cluster, cluster_size] (or [1, N]); the mask is flat per-primitive.
        return gate_opacity(opacity, gate.view_as(opacity))

    def regularisation(self) -> float | torch.Tensor:
        if self.mask is None or self.pruned:
            return 0.0
        return self.mask.regularisation(float(getattr(self.dp, "lp3dgs_lambda_mask", 5e-4)))

    def step(self, iteration: int) -> None:
        if self.mask is None or self.pruned:
            return
        self.mask.step()
        if iteration % 50 == 0:
            self._log.append((iteration, self.mask.keep_fraction()))

    def maybe_build(self, iteration: int, importance: torch.Tensor) -> bool:
        """Create the mask once the window opens. Returns True when it was built."""
        # `self.pruned` is essential, not redundant: maybe_prune() clears self.mask, so
        # without it the window re-opens after the prune and builds a second mask that
        # gates opacity for the rest of training and never fires. That silently degrades
        # quality rather than erroring.
        if (not self.enabled or self.pruned or self.mask is not None
                or iteration < self.start_iter):
            return False
        self.mask = PruneMask(importance.flatten().float(),
                              lr=float(getattr(self.dp, "lp3dgs_mask_lr", 0.05)),
                              temperature=float(getattr(self.dp, "lp3dgs_gumbel_temp", 0.5)))
        # V2: the score's provenance and range decide whether this is RadSplat's signal at
        # all. A true blending weight lies in [0,1]; a max near 128 means INV_SCALER was
        # missed, and "source=mean" means the rasterizer statistic is absent and we silently
        # fell back. Either way the gate behaves differently from LP-3DGS, so print it
        # rather than infer it from the prune ratio afterwards.
        self._score_source = getattr(radsplat_importance, "last_source", "unknown")
        imp = importance.flatten().float()
        print(f"[LP-3DGS] importance source={self._score_source} "
              f"min={imp.min().item():.4g} mean={imp.mean().item():.4g} "
              f"max={imp.max().item():.4g} nonzero={(imp > 0).float().mean().item():.3f}")
        print(f"[LP-3DGS] mask built at iter {iteration} over {importance.numel()} primitives "
              f"(window {self.start_iter}-{self.end_iter})")
        return True

    @torch.no_grad()
    def maybe_prune(self, iteration: int, optimizer):
        """Fire the one-shot prune at the end of the window.

        Returns the refreshed ``(xyz, scale, rot, sh_0, sh_rest, opacity)`` when the prune
        fired, else ``None``. ``_prune_optimizer`` rebuilds the parameters in place, so the
        caller must adopt the new tensors rather than keep its stale references.
        """
        if self.mask is None or self.pruned or iteration < self.end_iter:
            return None
        keep = (self.mask.keep_gate >= 0.5).view(-1)
        kept, total = int(keep.sum()), keep.numel()
        if kept == 0:  # degenerate; refuse rather than delete the scene
            print("[LP-3DGS] mask would remove every primitive; skipping prune")
            self.pruned, self.mask = True, None
            return None
        # Reuse the density controller's existing surgery (optimizer state + re-clustering).
        self.density_controller._prune_optimizer(keep, optimizer)
        self.learned_keep_ratio = kept / total
        print(f"[LP-3DGS] pruned at iter {iteration}: kept {kept}/{total} "
              f"({100.0*kept/total:.1f}%), learned prune ratio {1.0-kept/total:.3f}")
        if self._log:
            print("[LP-3DGS] keep-fraction trajectory  "
                  + " ".join(f"{i}:{f:.3f}" for i, f in self._log))
        self.pruned, self.mask = True, None
        return self.density_controller._get_params_from_optimizer(optimizer)
