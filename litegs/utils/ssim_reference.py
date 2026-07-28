"""Reference SSIM estimator, matching the official 3DGS `utils/loss_utils.py`.

Every published 3DGS-family number (3DGS, Taming 3DGS, Mini-Splatting, 3DGS-MCMC,
Speedy-Splat, Compact-3DGS, LP-3DGS, DashGaussian, ...) is produced by the official
3DGS `metrics.py`, which calls the SSIM below. torchmetrics'
`StructuralSimilarityIndexMeasure` implements a different estimator: it discards the
border ring instead of convolving with zero padding, which makes it read roughly
0.001-0.004 lower on these scenes. Mixing the two inside one comparison table biases
whichever rows use torchmetrics.

This module exists so LiteGS-side evaluations are measured on the same estimator as
everything they are compared against. Verified against the checked-in
`speedysplat/output/*/results.json` values, which were written by the official
3DGS `metrics.py`:

    room_matched_0       0.9162112 vs 0.9162112   (torchmetrics 0.9155320, -0.0007)
    truck_matched_0      0.8458710 vs 0.8458710   (torchmetrics 0.8416613, -0.0042)
    bicycle_matched_0    0.7765687 vs 0.7765687   (torchmetrics 0.7732690, -0.0033)
    drjohnson_matched_0  0.9037545 vs 0.9037544   (torchmetrics 0.9025864, -0.0012)

agreeing to ~3e-8 (float32 reduction order), against a torchmetrics gap two to five
orders of magnitude larger.

Code below is the official implementation, kept verbatim so the correspondence stays
auditable.
"""
from math import exp

import torch
import torch.nn.functional as F
from torch.autograd import Variable


def _gaussian(window_size, sigma):
    gauss = torch.Tensor([exp(-(x - window_size // 2) ** 2 / float(2 * sigma ** 2))
                          for x in range(window_size)])
    return gauss / gauss.sum()


def _create_window(window_size, channel):
    _1D_window = _gaussian(window_size, 1.5).unsqueeze(1)
    _2D_window = _1D_window.mm(_1D_window.t()).float().unsqueeze(0).unsqueeze(0)
    window = Variable(_2D_window.expand(channel, 1, window_size, window_size).contiguous())
    return window


def _ssim(img1, img2, window, window_size, channel, size_average=True):
    mu1 = F.conv2d(img1, window, padding=window_size // 2, groups=channel)
    mu2 = F.conv2d(img2, window, padding=window_size // 2, groups=channel)

    mu1_sq = mu1.pow(2)
    mu2_sq = mu2.pow(2)
    mu1_mu2 = mu1 * mu2

    sigma1_sq = F.conv2d(img1 * img1, window, padding=window_size // 2, groups=channel) - mu1_sq
    sigma2_sq = F.conv2d(img2 * img2, window, padding=window_size // 2, groups=channel) - mu2_sq
    sigma12 = F.conv2d(img1 * img2, window, padding=window_size // 2, groups=channel) - mu1_mu2

    C1 = 0.01 ** 2
    C2 = 0.03 ** 2

    ssim_map = (((2 * mu1_mu2 + C1) * (2 * sigma12 + C2))
                / ((mu1_sq + mu2_sq + C1) * (sigma1_sq + sigma2_sq + C2)))

    if size_average:
        return ssim_map.mean()
    return ssim_map.mean(1).mean(1).mean(1)


def ssim(img1, img2, window_size=11, size_average=True):
    """SSIM as computed by the official 3DGS metrics.py. Inputs are [B,C,H,W] in [0,1]."""
    channel = img1.size(-3)
    window = _create_window(window_size, channel)
    window = window.to(img1.device).type_as(img1)
    return _ssim(img1, img2, window, window_size, channel, size_average)
