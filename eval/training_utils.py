from __future__ import annotations

import random

import numpy as np
import torch
import torch.nn.functional as F


def set_seed(seed: int) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)


def sample_by_class(images: torch.Tensor, indices_by_class: list[torch.Tensor], cls: int, n: int) -> torch.Tensor:
    indices = indices_by_class[cls]
    pick = indices[torch.randint(0, len(indices), (n,), device=indices.device)]
    return images[pick]


def random_crop_flip(x: torch.Tensor, seed: int | None = None) -> torch.Tensor:
    if seed is not None:
        state = torch.random.get_rng_state()
        torch.manual_seed(seed)
    padded = F.pad(x, (4, 4, 4, 4), mode="reflect")
    top = torch.randint(0, 9, (1,), device=x.device).item()
    left = torch.randint(0, 9, (1,), device=x.device).item()
    x = padded[:, :, top : top + x.shape[-2], left : left + x.shape[-1]]
    mask = torch.rand(x.shape[0], 1, 1, 1, device=x.device) < 0.5
    x = torch.where(mask, torch.flip(x, dims=[3]), x)
    if seed is not None:
        torch.random.set_rng_state(state)
    return x
