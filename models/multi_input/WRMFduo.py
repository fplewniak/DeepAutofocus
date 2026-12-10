import collections

import torch
import torch.nn as nn

from layers import WRMFduo
from layers.LGT import PatchEmbed, LocalGlobalTransformerLayer
from models import Nonlinear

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


class VisionLocalGlobalTransformer(nn.Module):
    def __init__(
        self,
        in_channels: int = 4,          # now n_images * 4 if you stack channels
        embed_dims=(96, 192, 384),
        depths=(2, 2, 6),
        num_heads=(3, 6, 12),
        patch_size: int = 4,
        window_size: int = 7,
        num_global_tokens: int = 16,
        mlp_ratio: float = 4.0,
        drop_rate: float = 0.0,
        n_images: int = 2,             # <-- new: 1 reference + n-1 auxiliary
        use_film: bool = True,         # <-- new
    ):
        super().__init__()
        self.patch_embed = PatchEmbed(in_channels, embed_dims[0], patch_size)
        self.window_size = window_size
        self.use_film = use_film

        self.stages = nn.ModuleList()
        self.downsamples = nn.ModuleList()
        dims = list(embed_dims)

        for i, depth in enumerate(depths):
            if i > 0:
                self.downsamples.append(nn.Conv2d(dims[i - 1], dims[i], kernel_size=2, stride=2))

            if use_film:
                # each stage gets its own conditioner, sized for THIS stage's dim
                stage_layers = nn.ModuleList([
                    FiLMBlock(
                        LocalGlobalTransformerLayer(
                            dim=dims[i], num_heads=num_heads[i],
                            num_global_tokens=num_global_tokens,
                            window_size=window_size, mlp_ratio=mlp_ratio, drop=drop_rate,
                        ),
                        dim=dims[i],
                        n_images=n_images,
                    ) for _ in range(depth)
                ])
            else:
                stage_layers = nn.ModuleList([
                    LocalGlobalTransformerLayer(
                        dim=dims[i], num_heads=num_heads[i],
                        num_global_tokens=num_global_tokens,
                        window_size=window_size, mlp_ratio=mlp_ratio, drop=drop_rate,
                    ) for _ in range(depth)
                ])
            self.stages.append(stage_layers)

        self.norm = nn.LayerNorm(dims[-1])

    def forward(self, x: torch.Tensor, dz: torch.Tensor | None = None) -> dict:
        N, C, W, H = x.shape
        x = self.patch_embed(x)
        Hp, Wp = W // self.patch_embed.proj.stride[0], H // self.patch_embed.proj.stride[1]

        #dz = None if (dz is None or not self.use_film) else dz

        for i, (down, layers) in enumerate(zip([None] + list(self.downsamples), self.stages)):
            if down is not None:
                x = x.transpose(1, 2).reshape(N, -1, Hp, Wp)
                x = down(x)
                Hp, Wp = Hp // 2, Wp // 2
                x = x.flatten(2).transpose(1, 2)

            for layer in layers:
                x = layer(x, Hp, Wp, dz)   # FiLMBlock or plain layer: same signature

        x = self.norm(x)
        feature_map = x.transpose(1, 2).reshape(N, -1, Hp, Wp)
        pooled = feature_map.mean(dim=(2, 3))
        return {"feature_map": feature_map, "pooled": pooled}


class WRMFduoNet(nn.Module):
    def __init__(self, initw: str = 'kaiming', input_size=512, nonlinear='LeakyReLU', batch_size=16,
                 embed_dims=(12, 24, 48),
                 # embed_dims=(96, 192, 384),
                 depths=(2, 2, 6),
                 num_heads=(3, 6, 12),
                 patch_size: int = 4,
                 window_size: int = 7,
                 num_global_tokens: int = 16,
                 mlp_ratio: float = 4.0,
                 drop_rate: float = 0.0,
                 ):
        super(WRMFduoNet, self).__init__()

        self.wrmf = WRMFduo(initw, input_size)
        self.vision_lgt = VisionLocalGlobalTransformer(in_channels=12, embed_dims=embed_dims, depths=depths,
                                                       patch_size=patch_size, window_size=window_size,
                                                       num_global_tokens=num_global_tokens,
                                                       num_heads=num_heads, mlp_ratio=mlp_ratio, drop_rate=drop_rate)
        # Global average pooling and final classifier
        self.avgpool = nn.AdaptiveAvgPool2d((1, 1))
        # self.fc = nn.Linear(512 * block.expansion, num_classes)
        self.regression = nn.Sequential(
            collections.OrderedDict(
                [
                    ('nonlinear', Nonlinear.layers[nonlinear]()),
                    ('linear1', nn.LazyLinear(1)),
                ]
            )
        )

        if input_size is not None:
            dummy = torch.ones(batch_size, 1, input_size, input_size, dtype=torch.float32)
            self.forward(dummy, dummy, torch.ones((batch_size, 1)))
        # Initialize weights properly
        self._initialize_weights()

        self.blocks = {
            'wrmf': self.wrmf,
            'vision_lgt': self.vision_lgt,
            'avgpool': self.avgpool,
            'regression': self.regression,
        }

    def _initialize_weights(self):
        """Initialize network weights using proper initialization schemes"""
        for m in self.modules():
            if isinstance(m, nn.Conv2d):
                # He initialization for convolutional layers
                nn.init.kaiming_normal_(m.weight, mode='fan_out', nonlinearity='conv2d')
            elif isinstance(m, nn.BatchNorm2d):
                # Initialize batch norm parameters
                nn.init.constant_(m.weight, 1)
                nn.init.constant_(m.bias, 0)
            # elif isinstance(m, nn.Linear):
            #     nn.init.trunc_normal_(m.weight, std=0.01)
            # elif hasattr(m, 'weight'):
            #     # Initialize batch norm parameters
            #     nn.init.normal_(m.weight, mean=0.0, std=1.0)

    def forward(self, x, y, dz):
        wrmf = self.wrmf(x, y)
        vlgt = self.vision_lgt(wrmf, dz)
        # out = torch.flatten(vlgt['feature_map'], 1)
        out = self.regression(vlgt['pooled'])
        return out

    def get_feature_map(self, x, y, dz):
        torch.no_grad()
        self.forward(x, y, dz)
        return self.blocks['vision_lgt'].feature_map

    def get_pooled_features(self, x, y, dz):
        torch.no_grad()
        self.forward(x, y, dz)
        return self.blocks['vision_lgt'].pooled

    @staticmethod
    def _final_linear(head: nn.Sequential) -> nn.Linear:
        """Return the last nn.Linear module of a Sequential head."""
        for m in reversed(list(head)):
            if isinstance(m, nn.Linear):
                return m
        raise ValueError("No nn.Linear found in the head's Sequential modules.")

    @torch.no_grad()
    def spatial_attribution(self, image_ref: torch.Tensor, image_aux: torch.Tensor,
                            delta_z: float) -> torch.Tensor:
        """
        Attribution heatmap for a two-image input.

        Args:
            image_ref: reference image, (C_in, H, W) or (H, W).
            image_aux: auxiliary image, same shape.
            delta_z:   float, RAW (unstandardized) z-distance from reference
                       to auxiliary image.

        Returns:
            (1, 1, H_dwt, W_dwt) heatmap: per-cell contribution to the
            pooled vector fed to the head, FiLM conditioning included.
        """
        # --- shapes: accept (H,W) or (C,H,W) ---
        if image_ref.dim() == 2:
            image_ref = image_ref[None]
        if image_aux.dim() == 2:
            image_aux = image_aux[None]

        # --- DWT: stack the two images along channels ---
        coeffs_r = self.wrmf(image_ref[None])  # (1, 4, 256, 256)
        coeffs_a = self.wrmf(image_aux[None])  # (1, 4, 256, 256)
        coeffs = torch.cat([coeffs_r, coeffs_a], dim=1)  # (1, 8, 256, 256)

        # --- same normalization as training ---
        mean = coeffs.mean(dim=(2, 3), keepdim=True)
        std = coeffs.std(dim=(2, 3), keepdim=True).clamp(min=1e-6)
        coeffs = (coeffs - mean) / std

        # --- standardize delta-z with TRAINING statistics ---
        dz = torch.tensor(
            [(delta_z - self.dz_mean) / self.dz_std],
            dtype=coeffs.dtype, device=coeffs.device,
        )  # (1, 1)

        # --- conditioned transformer ---
        fm = self.vision_lgt(coeffs, dz)["feature_map"]  # (1, D, h, w)

        # --- last linear layer of the head ---
        first_linear = next(m for m in self.head.modules() if isinstance(m, nn.Linear))
        w = first_linear.weight  # (out_dim, D) for pooled-input head

        contrib = torch.einsum("od,ndhw->nohw", w, fm)
        heat = contrib.abs().mean(dim=1, keepdim=True)  # (1, 1, h, w)
        return nn.functional.interpolate(heat, size=coeffs.shape[-2:], mode="bilinear", align_corners=False)