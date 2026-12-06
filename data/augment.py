"""Differentiable Siamese augmentation (DSA) for 32x32 image batches.

Mirrors the DSA used throughout the dataset-distillation literature
(strategy ``color_crop_cutout_flip_scale_rotate`` in single-family mode: each
call applies ONE randomly chosen family). Two ways to call it:

* ``dsa(x)``: every sample draws its own parameters and the whole batch shares
  one family (what classifier training on a synthetic set uses);
* ``dsa(x, groups, num_groups)``: samples in the same group share the family and
  all parameters (Siamese). Putting the real and synthetic images of a class in
  one group gives them the identical transform, as distribution matching needs.

All operations are differentiable with respect to ``x``.
"""

from __future__ import annotations

import math

import torch
import torch.nn.functional as F


FAMILIES = ("color", "crop", "cutout", "flip", "scale", "rotate")
RATIO_SCALE = 1.2
RATIO_ROTATE = 15.0
RATIO_CROP_PAD = 0.125
RATIO_CUTOUT = 0.5
BRIGHTNESS = 1.0
SATURATION = 2.0
CONTRAST = 0.5
PROB_FLIP = 0.5


def _rand(num_groups: int, groups: torch.Tensor, device) -> torch.Tensor:
    return torch.rand(num_groups, device=device)[groups]


def _brightness(x, groups, num_groups):
    r = _rand(num_groups, groups, x.device).view(-1, 1, 1, 1)
    return x + (r - 0.5) * BRIGHTNESS


def _saturation(x, groups, num_groups):
    mean = x.mean(dim=1, keepdim=True)
    r = _rand(num_groups, groups, x.device).view(-1, 1, 1, 1)
    return (x - mean) * (r * SATURATION) + mean


def _contrast(x, groups, num_groups):
    mean = x.mean(dim=[1, 2, 3], keepdim=True)
    r = _rand(num_groups, groups, x.device).view(-1, 1, 1, 1)
    return (x - mean) * (r + CONTRAST) + mean


def _crop(x, groups, num_groups):
    n, _, h, w = x.shape
    sx, sy = int(h * RATIO_CROP_PAD + 0.5), int(w * RATIO_CROP_PAD + 0.5)
    tx = torch.randint(-sx, sx + 1, (num_groups,), device=x.device)[groups].view(-1, 1, 1)
    ty = torch.randint(-sy, sy + 1, (num_groups,), device=x.device)[groups].view(-1, 1, 1)
    gb, gx, gy = torch.meshgrid(
        torch.arange(n, device=x.device),
        torch.arange(h, device=x.device),
        torch.arange(w, device=x.device),
        indexing="ij",
    )
    gx = torch.clamp(gx + tx + 1, 0, h + 1)
    gy = torch.clamp(gy + ty + 1, 0, w + 1)
    x_pad = F.pad(x, [1, 1, 1, 1])
    return x_pad.permute(0, 2, 3, 1)[gb, gx, gy].permute(0, 3, 1, 2)


def _cutout(x, groups, num_groups):
    n, _, h, w = x.shape
    ch, cw = int(h * RATIO_CUTOUT + 0.5), int(w * RATIO_CUTOUT + 0.5)
    ox = torch.randint(0, h + (1 - ch % 2), (num_groups,), device=x.device)[groups].view(-1, 1, 1)
    oy = torch.randint(0, w + (1 - cw % 2), (num_groups,), device=x.device)[groups].view(-1, 1, 1)
    gb, gx, gy = torch.meshgrid(
        torch.arange(n, device=x.device),
        torch.arange(ch, device=x.device),
        torch.arange(cw, device=x.device),
        indexing="ij",
    )
    gx = torch.clamp(gx + ox - ch // 2, min=0, max=h - 1)
    gy = torch.clamp(gy + oy - cw // 2, min=0, max=w - 1)
    mask = torch.ones(n, h, w, dtype=x.dtype, device=x.device)
    mask[gb, gx, gy] = 0
    return x * mask.unsqueeze(1)


def _flip(x, groups, num_groups):
    r = _rand(num_groups, groups, x.device).view(-1, 1, 1, 1)
    return torch.where(r < PROB_FLIP, x.flip(3), x)


def _affine(x, theta):
    grid = F.affine_grid(theta, list(x.shape), align_corners=False)
    return F.grid_sample(x, grid, align_corners=False)


def _scale(x, groups, num_groups):
    lo = 1.0 / RATIO_SCALE
    sx = torch.rand(num_groups, device=x.device) * (RATIO_SCALE - lo) + lo
    sy = torch.rand(num_groups, device=x.device) * (RATIO_SCALE - lo) + lo
    theta = torch.zeros(num_groups, 2, 3, device=x.device, dtype=x.dtype)
    theta[:, 0, 0] = sx
    theta[:, 1, 1] = sy
    return _affine(x, theta[groups])


def _rotate(x, groups, num_groups):
    t = (torch.rand(num_groups, device=x.device) - 0.5) * 2 * RATIO_ROTATE / 180 * math.pi
    theta = torch.zeros(num_groups, 2, 3, device=x.device, dtype=x.dtype)
    theta[:, 0, 0] = torch.cos(t)
    theta[:, 0, 1] = torch.sin(-t)
    theta[:, 1, 0] = torch.sin(t)
    theta[:, 1, 1] = torch.cos(t)
    return _affine(x, theta[groups])


FAMILY_FNS = {
    "color": (_brightness, _saturation, _contrast),
    "crop": (_crop,),
    "cutout": (_cutout,),
    "flip": (_flip,),
    "scale": (_scale,),
    "rotate": (_rotate,),
}


def dsa(x: torch.Tensor, groups: torch.Tensor | None = None, num_groups: int | None = None) -> torch.Tensor:
    """Apply DSA. ``groups`` (CPU LongTensor, one entry per sample) selects Siamese groups."""
    n = x.shape[0]
    if groups is None:
        family = FAMILIES[int(torch.randint(0, len(FAMILIES), (1,)).item())]
        out = x
        g = torch.arange(n, device=x.device)
        for fn in FAMILY_FNS[family]:
            out = fn(out, g, n)
        return out.contiguous()

    groups = groups.cpu().long()
    if num_groups is None:
        num_groups = int(groups.max().item()) + 1
    fam_per_group = torch.randint(0, len(FAMILIES), (num_groups,))
    fam_per_sample = fam_per_group[groups]
    out = None
    for f_idx, family in enumerate(FAMILIES):
        sel_cpu = (fam_per_sample == f_idx).nonzero(as_tuple=False).view(-1)
        if sel_cpu.numel() == 0:
            continue
        sel = sel_cpu.to(x.device)
        sub = x.index_select(0, sel)
        sub_groups = groups[sel_cpu].to(x.device)
        for fn in FAMILY_FNS[family]:
            sub = fn(sub, sub_groups, num_groups)
        if sel_cpu.numel() == n:
            return sub.contiguous()
        out = (torch.zeros_like(x) if out is None else out).index_copy(0, sel, sub)
    return out.contiguous()
