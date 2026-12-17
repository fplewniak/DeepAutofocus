import torch
from torch import nn as nn


class DeltaZConditioner(nn.Module):
    """Maps delta-z values to per-channel scale/shift for the transformer."""

    def __init__(self, n_images: int, dim: int):
        super().__init__()
        self.mlp = nn.Sequential(
            nn.Linear(n_images - 1, dim),
            nn.SiLU(),
            nn.Linear(dim, 2 * dim),
        )
        # start as identity: gamma=1, beta=0 -> no perturbation at init
        nn.init.zeros_(self.mlp[-1].weight)
        nn.init.zeros_(self.mlp[-1].bias)
        nn.init.ones_(self.mlp[-1].bias[dim:])   # bias for gamma = 1

    def forward(self, dz: torch.Tensor, dim: int) -> tuple[torch.Tensor, torch.Tensor]:
        params = self.mlp(dz)                              # (N, 2D)
        gamma, beta = params.chunk(2, dim=-1)              # (N, D), (N, D)
        return 1 + gamma, beta


class FiLMBlock(nn.Module):
    def __init__(self, layer, dim, n_images):
        super().__init__()
        self.layer = layer
        self.cond = DeltaZConditioner(n_images, dim)

    def forward(self, x, H, W, dz=None):
        x = self.layer(x, H, W)
        if dz is None:
            return x
        gamma, beta = self.cond(dz, x.shape[-1])
        return x * gamma[:, None, :] + beta[:, None, :]


class FiLMResBlock(nn.Module):
    def __init__(self, block, dim, cond_dim):
        super().__init__()
        self.block = block
        self.to_gamma_beta = nn.Linear(cond_dim, 2 * dim)

    def forward(self, x, dz):
        out = self.block(x)
        gb = self.to_gamma_beta(dz)                        # (N, 2C)
        gamma, beta = gb.chunk(2, dim=-1)
        return x + (1 + gamma[:, :, None, None]) * out + beta[:, :, None, None]
