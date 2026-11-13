import torch
import torch.nn as nn

from layers import WRMF


class WRMFnet(nn.Module):
    def __init__(self, initw: str = 'kaiming', input_size=512):
        super(WRMFnet, self).__init__()
        self.wrmf = WRMF(initw, input_size)

    def forward(self, x):
        return self.wrmf.forward(x)