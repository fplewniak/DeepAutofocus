import collections

import torch
import torch.nn as nn

from layers import WRMF
from layers.LGT import VisionLocalGlobalTransformer
from models import Nonlinear


class WRMFnet(nn.Module):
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
        super(WRMFnet, self).__init__()

        self.wrmf = WRMF(initw, input_size)
        self.vision_lgt = VisionLocalGlobalTransformer(in_channels=4, embed_dims=embed_dims, depths=depths,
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
            self.forward(dummy)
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

    def forward(self, x):
        x = self.wrmf(x)
        vlgt = self.vision_lgt(x)
        # x = self.avgpool(x)
        # x = torch.flatten(vlgt['feature_map'], 1)
        x = self.regression(vlgt['pooled'])
        return x

    def get_feature_map(self, x):
        torch.no_grad()
        self.forward(x)
        return self.blocks['vision_lgt'].feature_map

    def get_pooled_features(self, x):
        torch.no_grad()
        self.forward(x)
        return self.blocks['vision_lgt'].pooled

    @staticmethod
    def _final_linear(head: nn.Sequential) -> nn.Linear:
        """Return the last nn.Linear module of a Sequential head."""
        for m in reversed(list(head)):
            if isinstance(m, nn.Linear):
                return m
        raise ValueError("No nn.Linear found in the head's Sequential modules.")

    @torch.no_grad()
    def spatial_attribution(self, image: torch.Tensor) -> torch.Tensor:
        """
        Upsampled (N, 1, H_dwt, W_dwt) heatmap: how much each spatial cell's
        features influence the pooled vector fed to the head.
        """
        image = image[None] if image.dim() == 3 else image
        coeffs = self.wrmf(image)
        coeffs = (coeffs - coeffs.mean(dim=(2, 3), keepdim=True)) \
                 / coeffs.std(dim=(2, 3), keepdim=True).clamp(min=1e-6)

        fm = self.vision_lgt(coeffs)["feature_map"].detach()      # (N, D, h, w)
        # print(f'{fm[0,0,...]=}')

        # weight of the LAST linear layer, whatever the Sequential contains
        final = self._final_linear(self.regression)              # e.g. Linear(D, 1)
        w = final.weight.detach()                          # (out_dim, D)
        # print(f'{w.shape=}')

        contrib = torch.einsum("od,ndhw->nohw", w, fm)     # signed contribution (batch multiplication w.fm)
        # print(f'{contrib[0,0,...]=}')
        heat = contrib.abs().mean(dim=1, keepdim=True)     # (N, 1, h, w)
        return nn.functional.interpolate(heat, size=coeffs.shape[-2:], mode="bilinear", align_corners=False)


    def spatial_attribution_grad(self, image: torch.Tensor, output_idx: int = 0) -> torch.Tensor:
        image = image[None] if image.dim() == 3 else image
        coeffs = self.wrmf(image)
        coeffs = (coeffs - coeffs.mean(dim=(2, 3), keepdim=True)) \
                 / coeffs.std(dim=(2, 3), keepdim=True).clamp(min=1e-6)
        coeffs.requires_grad_(True)

        pred = self.regression(self.vision_lgt(coeffs)["pooled"])       # (N, out_dim)
        sel = pred[:, output_idx].sum()
        grad, = torch.autograd.grad(sel, coeffs)           # (N, 4, H, W)
        heat = grad.abs().mean(dim=1, keepdim=True)        # (N, 1, H, W)
        return heat / (heat.amax(dim=(2, 3), keepdim=True).clamp(min=1e-8))  # normalize to [0,1]

    # @torch.no_grad()
    # def spatial_attribution(self, image: torch.Tensor) -> torch.Tensor:
    #     """
    #     Upsampled (N, 1, H_dwt, W_dwt) heatmap: how much each spatial cell's
    #     features influence the pooled vector fed to the head.
    #     """
    #     image = image[None] if image.dim() == 3 else image
    #     coeffs = self.wrmf(image)
    #     coeffs = (coeffs - coeffs.mean(dim=(2, 3), keepdim=True)) / coeffs.std(dim=(2, 3), keepdim=True).clamp(min=1e-6)
    #
    #     fm = self.vision_lgt(coeffs)["feature_map"].detach()      # (N, D, h, w)
    #     # channel weight of the head on each spatial position
    #     w = self.regression.weight.detach()                      # (out_dim, D)
    #     contrib = torch.einsum("od,ndhw->nohw", w, fm)     # signed contribution
    #     heat = contrib.abs().mean(dim=1, keepdim=True)     # (N, 1, h, w)
    #     return nn.functional.interpolate(heat, size=coeffs.shape[-2:], mode="bilinear", align_corners=False)