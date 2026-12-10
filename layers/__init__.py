import torch
import torch.nn as nn

from layers.filters import LowpassFilter, HorizontalEdgesFilter, VerticalEdgesFilter, DiagonalFilter

class DWT(nn.Module):
    def __init__(self, initw: str = 'kaiming', input_size=512):
        super(DWT, self).__init__()
        self.lowpass_filter = LowpassFilter(stride=2)
        self.horizontal_filter = HorizontalEdgesFilter(stride=2)
        self.vertical_filter = VerticalEdgesFilter(stride=2)
        self.diagonal_filter = DiagonalFilter(stride=2)

        self.ll_conv = nn.Conv2d(in_channels=1, out_channels=1, kernel_size=3, padding='same')
        self.lh_conv = nn.Conv2d(in_channels=1, out_channels=1, kernel_size=3, padding='same')
        self.hl_conv = nn.Conv2d(in_channels=1, out_channels=1, kernel_size=3, padding='same')
        self.hh_conv = nn.Conv2d(in_channels=1, out_channels=1, kernel_size=3, padding='same')

        dummy = torch.ones(16, 1, input_size, input_size)
        self.forward(dummy)
        match initw:
            case 'kaiming':
                nn.init.kaiming_normal_(self.ll_conv.weight, mode='fan_out', nonlinearity='conv2d')
                nn.init.kaiming_normal_(self.lh_conv.weight, mode='fan_out', nonlinearity='conv2d')
                nn.init.kaiming_normal_(self.hl_conv.weight, mode='fan_out', nonlinearity='conv2d')
                nn.init.kaiming_normal_(self.hh_conv.weight, mode='fan_out', nonlinearity='conv2d')
            case 'xavier':
                nn.init.xavier_normal_(self.ll_conv.weight, gain=1)
                nn.init.xavier_normal_(self.lh_conv.weight, gain=1)
                nn.init.xavier_normal_(self.hl_conv.weight, gain=1)
                nn.init.xavier_normal_(self.hh_conv.weight, gain=1)

    def forward(self, x):
        """
        Forward loop
        :param x: image data
        :return: DWT filters as 4 channels
        """
        ll = self.lowpass_filter(x)
        ll = self.ll_conv(ll)

        lh = self.horizontal_filter(x)
        lh = self.lh_conv(lh)

        hl = self.vertical_filter(x)
        hl = self.hl_conv(hl)

        hh = self.diagonal_filter(x)
        hh = self.hh_conv(hh)
        return torch.cat([ll, lh, hl, hh], dim=1)

class WRMF(nn.Module):
    """
    Class for Wavelet Residual Multiscale Fusion layer
    """
    def __init__(self, initw: str = 'kaiming', input_size=512):
        super(WRMF, self).__init__()
        self.dwt = DWT(initw=initw, input_size=input_size)

        # self.conv_out = nn.Conv2d(in_channels=4, out_channels=4, kernel_size=3, padding='same')

        self.conv_down1 = nn.Conv2d(in_channels=1, out_channels=1, kernel_size=3, stride=2, padding=1)

        self.downsampling = nn.Sequential(
            self.conv_down1,
        )
        dummy =  torch.ones(16, 1, input_size, input_size)
        self.forward(dummy)
        match initw:
            case 'kaiming':
                nn.init.kaiming_normal_(self.conv_down1.weight, mode='fan_out', nonlinearity='conv2d')
                # nn.init.kaiming_normal_(self.conv_out.weight, mode='fan_out', nonlinearity='conv2d')
            case 'xavier':
                nn.init.xavier_normal_(self.conv_down1.weight, gain=1)
                # nn.init.xavier_normal_(self.conv_out.weight, gain=1)


    def forward(self, x):
        """
        Forward loop
        :param x: image data
        :return: Wavelet Residual Multiscale Fusion
        """
        residuals = self.downsampling(x)
        x = self.dwt(x)
        x = residuals + x
        # x = self.conv_out(x)
        return x

class WRMFduo(nn.Module):
    """
    Class for Wavelet Residual Multiscale Fusion layer
    """
    def __init__(self, initw: str = 'kaiming', input_size=512):
        super(WRMFduo, self).__init__()
        self.dwtx = DWT(initw=initw, input_size=input_size)
        self.dwty = DWT(initw=initw, input_size=input_size)

        # self.conv_out = nn.Conv2d(in_channels=4, out_channels=4, kernel_size=3, padding='same')

        self.conv_downX1 = nn.Conv2d(in_channels=1, out_channels=1, kernel_size=3, stride=2, padding=1)

        self.downsamplingX = nn.Sequential(
            self.conv_downX1,
        )

        self.conv_downY1 = nn.Conv2d(in_channels=1, out_channels=1, kernel_size=3, stride=2, padding=1)

        self.downsamplingY = nn.Sequential(
            self.conv_downY1,
        )
        dummy =  torch.ones(16, 1, input_size, input_size)
        self.forward(dummy, dummy)
        match initw:
            case 'kaiming':
                nn.init.kaiming_normal_(self.conv_downX1.weight, mode='fan_out', nonlinearity='conv2d')
                nn.init.kaiming_normal_(self.conv_downY1.weight, mode='fan_out', nonlinearity='conv2d')
                # nn.init.kaiming_normal_(self.conv_out.weight, mode='fan_out', nonlinearity='conv2d')
            case 'xavier':
                nn.init.xavier_normal_(self.conv_downX1.weight, gain=1)
                nn.init.xavier_normal_(self.conv_downY1.weight, gain=1)
                # nn.init.xavier_normal_(self.conv_out.weight, gain=1)


    def forward(self, x, y):
        """
        Forward loop
        :param x: image data
        :return: Wavelet Residual Multiscale Fusion
        """
        residualsX = self.downsamplingX(x)
        residualsY = self.downsamplingY(y)

        x = self.dwtx(x) + residualsX
        y = self.dwty(y) + residualsY
        difference = x - y
        out = torch.cat([x, y, difference], dim=1)
        return out