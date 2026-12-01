import collections

import torch
import torch.nn as nn

from layers import WRMF
from layers.LGT import VisionLocalGlobalTransformer
from models import Nonlinear


class WRMFnet(nn.Module):
    def __init__(self, initw: str = 'kaiming', input_size=512, nonlinear='LeakyReLU', batch_size=16,
                 # embed_dims=(36, 72),
                 embed_dims=(12, 24, 48),
                 # embed_dims=(96, 192, 384),
                 depths=(2, 2, 6),
                 # depths=(2, 2),
                 num_heads=(3, 6, 12),
                 # num_heads=(3, 6),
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