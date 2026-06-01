from __future__ import annotations

from math import sqrt

import torch
from torch import nn


def coordinate_grid(height: int, width: int, device: torch.device | str) -> torch.Tensor:
    ys = torch.linspace(-1.0, 1.0, height, device=device)
    xs = torch.linspace(-1.0, 1.0, width, device=device)
    yy, xx = torch.meshgrid(ys, xs, indexing="ij")
    return torch.stack([yy, xx], dim=-1).reshape(-1, 2)


class Sine(nn.Module):
    def __init__(self, w0: float = 1.0):
        super().__init__()
        self.w0 = w0

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return torch.sin(self.w0 * x)


class SirenLayer(nn.Module):
    def __init__(
        self,
        dim_in: int,
        dim_out: int,
        *,
        w0: float,
        is_first: bool,
        activation: nn.Module | None = None,
    ):
        super().__init__()
        self.linear = nn.Linear(dim_in, dim_out)
        bound = (1.0 / dim_in) if is_first else (sqrt(6.0 / dim_in) / w0)
        nn.init.uniform_(self.linear.weight, -bound, bound)
        nn.init.uniform_(self.linear.bias, -bound, bound)
        self.activation = activation if activation is not None else Sine(w0)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.activation(self.linear(x))


class Siren(nn.Module):
    """SIREN neural field used by DDiF for one synthetic instance."""

    def __init__(
        self,
        dim_in: int = 2,
        dim_hidden: int = 6,
        dim_out: int = 3,
        num_layers: int = 2,
        w0_initial: float = 30.0,
        w0: float = 10.0,
    ):
        super().__init__()
        layers: list[nn.Module] = []
        for layer_idx in range(num_layers):
            is_first = layer_idx == 0
            layers.append(
                SirenLayer(
                    dim_in if is_first else dim_hidden,
                    dim_hidden,
                    w0=w0_initial if is_first else w0,
                    is_first=is_first,
                )
            )
        layers.append(
            SirenLayer(
                dim_hidden,
                dim_out,
                w0=w0,
                is_first=False,
                activation=nn.Identity(),
            )
        )
        self.net = nn.Sequential(*layers)

    def forward(self, coords: torch.Tensor) -> torch.Tensor:
        return self.net(coords)


class DDiFSyntheticSet(nn.Module):
    """One neural field per decoded synthetic instance, as in DDiF."""

    def __init__(
        self,
        num_classes: int = 10,
        ipc: int = 1,
        channels: int = 3,
        image_size: int = 32,
        dim_hidden: int = 6,
        num_layers: int = 2,
        w0_initial: float = 30.0,
        w0: float = 10.0,
        decoded_per_class: int | None = None,
    ):
        super().__init__()
        probe = Siren(2, dim_hidden, channels, num_layers, w0_initial, w0)
        self.params_per_field = sum(p.numel() for p in probe.parameters())
        del probe
        allowed = ipc * channels * image_size * image_size
        self.decoded_per_class = decoded_per_class or max(1, allowed // self.params_per_field)
        self.num_classes = num_classes
        self.channels = channels
        self.image_size = image_size
        self.fields = nn.ModuleList(
            [
                Siren(2, dim_hidden, channels, num_layers, w0_initial, w0)
                for _ in range(num_classes * self.decoded_per_class)
            ]
        )
        labels = torch.arange(num_classes).repeat_interleave(self.decoded_per_class)
        self.register_buffer("labels", labels.long())

    @property
    def stored_parameters_total(self) -> int:
        return sum(p.numel() for p in self.parameters())

    def decode(self, indices: torch.Tensor | list[int] | None = None, size: int | None = None) -> tuple[torch.Tensor, torch.Tensor]:
        if indices is None:
            indices_t = torch.arange(len(self.fields), device=self.labels.device)
        else:
            indices_t = torch.as_tensor(indices, device=self.labels.device, dtype=torch.long)
        out_size = size or self.image_size
        coords = coordinate_grid(out_size, out_size, self.labels.device)
        images = []
        for idx in indices_t.tolist():
            image = self.fields[idx](coords).reshape(out_size, out_size, self.channels).permute(2, 0, 1)
            images.append(image)
        return torch.stack(images, dim=0), self.labels[indices_t]
