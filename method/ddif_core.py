"""DDiF synthetic neural fields: one SIREN per decoded synthetic instance.

All fields share one architecture, so their parameters are stored as stacked tensors
and decoded in a single batched pass (mathematically identical to looping over
independent per-field networks). ``export_state_dict`` writes the per-field
artifact format the evaluator reads.
"""

from __future__ import annotations

from math import sqrt

import torch
from torch import nn


NUM_CLASSES = 10
CHANNELS = 3
IMAGE_SIZE = 32
BUDGET_TOTAL = NUM_CLASSES * CHANNELS * IMAGE_SIZE * IMAGE_SIZE  # one input-sized image per class
CONFIG_SCALARS = 2  # w0_initial and w0 are stored with the artifact and counted


def coordinate_grid(height: int, width: int, device: torch.device | str) -> torch.Tensor:
    ys = torch.linspace(-1.0, 1.0, height, device=device)
    xs = torch.linspace(-1.0, 1.0, width, device=device)
    yy, xx = torch.meshgrid(ys, xs, indexing="ij")
    return torch.stack([yy, xx], dim=-1).reshape(-1, 2)


def params_per_field(dim_hidden: int, num_layers: int, dim_in: int = 2, dim_out: int = CHANNELS) -> int:
    dims = [dim_in] + [dim_hidden] * num_layers + [dim_out]
    return sum(dims[i + 1] * (dims[i] + 1) for i in range(len(dims) - 1))


def max_fields_per_class(dim_hidden: int, num_layers: int, ipc: int = 1) -> int:
    budget = ipc * BUDGET_TOTAL - CONFIG_SCALARS
    return budget // (NUM_CLASSES * params_per_field(dim_hidden, num_layers))


class FieldBank(nn.Module):
    """``num_fields`` independent SIRENs (Sitzmann et al.) with identical shape."""

    def __init__(
        self,
        num_fields: int,
        dim_hidden: int = 6,
        num_layers: int = 2,
        w0_initial: float = 30.0,
        w0: float = 10.0,
        dim_in: int = 2,
        dim_out: int = CHANNELS,
    ):
        super().__init__()
        self.num_fields = num_fields
        self.dim_hidden = dim_hidden
        self.num_layers = num_layers
        self.w0_initial = float(w0_initial)
        self.w0 = float(w0)
        dims = [dim_in] + [dim_hidden] * num_layers + [dim_out]
        self.weights = nn.ParameterList()
        self.biases = nn.ParameterList()
        for layer in range(num_layers + 1):
            fan_in, fan_out = dims[layer], dims[layer + 1]
            bound = (1.0 / fan_in) if layer == 0 else (sqrt(6.0 / fan_in) / self.w0)
            self.weights.append(nn.Parameter(torch.empty(num_fields, fan_out, fan_in).uniform_(-bound, bound)))
            self.biases.append(nn.Parameter(torch.empty(num_fields, fan_out).uniform_(-bound, bound)))

    def forward(self, coords: torch.Tensor, idx: torch.Tensor | None = None) -> torch.Tensor:
        """Evaluate fields ``idx`` (default: all) at ``coords`` [P, 2] -> [k, P, dim_out]."""
        k = self.num_fields if idx is None else int(idx.numel())
        x = coords.unsqueeze(0).expand(k, -1, -1)
        for layer in range(self.num_layers + 1):
            weight = self.weights[layer] if idx is None else self.weights[layer][idx]
            bias = self.biases[layer] if idx is None else self.biases[layer][idx]
            x = torch.baddbmm(bias.unsqueeze(1), x, weight.transpose(1, 2))
            if layer < self.num_layers:
                x = torch.sin((self.w0_initial if layer == 0 else self.w0) * x)
        return x

    def decode(self, size: int = IMAGE_SIZE, idx: torch.Tensor | None = None, coords: torch.Tensor | None = None) -> torch.Tensor:
        if coords is None:
            coords = coordinate_grid(size, size, self.weights[0].device)
        out = self.forward(coords, idx)
        return out.reshape(out.shape[0], size, size, -1).permute(0, 3, 1, 2)

    @property
    def stored_values(self) -> int:
        return sum(p.numel() for p in self.parameters()) + CONFIG_SCALARS

    def export_state_dict(self) -> dict[str, torch.Tensor]:
        state = {}
        for i in range(self.num_fields):
            for layer in range(self.num_layers + 1):
                state[f"fields.{i}.net.{layer}.linear.weight"] = self.weights[layer][i].detach().cpu().clone()
                state[f"fields.{i}.net.{layer}.linear.bias"] = self.biases[layer][i].detach().cpu().clone()
        return state

    def field_config(self, decoded_per_class: int) -> dict:
        return {
            "num_classes": NUM_CLASSES,
            "channels": CHANNELS,
            "image_size": IMAGE_SIZE,
            "dim_hidden": self.dim_hidden,
            "num_layers": self.num_layers,
            "w0_initial": self.w0_initial,
            "w0": self.w0,
            "decoded_per_class": decoded_per_class,
            "coordinate_range": [-1.0, 1.0],
        }
