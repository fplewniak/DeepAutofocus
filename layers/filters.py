import torch
import torchvision
from torch import nn
import torch.nn.functional as F
import torchvision.transforms.v2.functional as Fviz


class LaplacianFilterLayer(nn.Module):
    def __init__(self, blur=False, stride=1, padding=0, dilation=1):
        super(LaplacianFilterLayer, self).__init__()
        self.blur = blur
        kernel = [[0, -1.0, 0],
                  [-1.0, 4.0, -1.0],
                  [0, -1.0, 0]]
        self.weight = nn.Parameter(data=torch.FloatTensor(kernel).unsqueeze(0).unsqueeze(0), requires_grad=False)
        self.stride = stride
        self.padding = padding
        self.dilation = dilation

    def forward(self, x):
        if self.blur:
            x = Fviz.gaussian_blur(x, [1])
        x = F.conv2d(x, self.weight, stride=self.stride, padding=self.padding, dilation=self.dilation)
        return x + 1e-6


class SobelFilterLayer(nn.Module):
    def __init__(self, blur=False, stride=1, padding=0, dilation=1):
        super(SobelFilterLayer, self).__init__()
        self.blur = blur
        kernel_y = [[-0.5, -1, -0.5],
                    [0, 0, 0],
                    [0.5, 1, 0.5]]
        kernel_x = [[-0.5, 0, 0.5],
                    [-1.0, 0, 1.0],
                    [-0.5, 0, 0.5]]
        self.weight_x = nn.Parameter(data=torch.FloatTensor(kernel_x).unsqueeze(0).unsqueeze(0), requires_grad=False)
        self.weight_y = nn.Parameter(data=torch.FloatTensor(kernel_y).unsqueeze(0).unsqueeze(0), requires_grad=False)
        self.stride = stride
        self.padding = padding
        self.dilation = dilation

    def forward(self, x):
        if self.blur:
            x = Fviz.gaussian_blur(x, [1])
        x_x = F.conv2d(x, self.weight_x, stride=self.stride, padding=self.padding, dilation=self.dilation)
        x_y = F.conv2d(x, self.weight_y, stride=self.stride, padding=self.padding, dilation=self.dilation)

        return torch.sqrt(torch.pow(x_x, 2) + torch.pow(x_y, 2) + 1e-6)


class ScharrFilterLayer(nn.Module):
    def __init__(self, blur=False, stride=1, padding=0, dilation=1):
        super(ScharrFilterLayer, self).__init__()
        self.blur = blur
        kernel_y = [[3, 10, 3],
                    [0, 0, 0],
                    [-3, -10, -3]]
        kernel_x = [[3, 0, -3],
                    [10, 0, -10],
                    [3, 0, -3]]
        self.weight_x = nn.Parameter(data=torch.FloatTensor(kernel_x).unsqueeze(0).unsqueeze(0), requires_grad=False)
        self.weight_y = nn.Parameter(data=torch.FloatTensor(kernel_y).unsqueeze(0).unsqueeze(0), requires_grad=False)
        self.stride = stride
        self.padding = padding
        self.dilation = dilation

    def forward(self, x):
        if self.blur:
            x = Fviz.gaussian_blur(x, [1])
        x_x = F.conv2d(x, self.weight_x, stride=self.stride, padding=self.padding, dilation=self.dilation)
        x_y = F.conv2d(x, self.weight_y, stride=self.stride, padding=self.padding, dilation=self.dilation)

        return torch.sqrt(torch.pow(x_x, 2) + torch.pow(x_y, 2) + 1e-6)


class LowpassFilter(nn.Module):
    def __init__(self, stride=1, padding=0, dilation=1):
        super(LowpassFilter, self).__init__()
        kernel = [[1, 1],
                  [1, 1]]
        self.weight = nn.Parameter(data=torch.FloatTensor(kernel).unsqueeze(0).unsqueeze(0), requires_grad=False)
        self.stride = stride
        self.padding = padding
        self.dilation = dilation

    def forward(self, x):
        output = F.conv2d(x, self.weight, stride=self.stride, padding=self.padding, dilation=self.dilation)
        return output


class HorizontalEdgesFilter(nn.Module):
    def __init__(self, stride=1, padding=0, dilation=1):
        super(HorizontalEdgesFilter, self).__init__()
        kernel = [[1, 1],
                  [-1, -1]]
        self.weight = nn.Parameter(data=torch.FloatTensor(kernel).unsqueeze(0).unsqueeze(0), requires_grad=False)
        self.stride = stride
        self.padding = padding
        self.dilation = dilation

    def forward(self, x):
        output = F.conv2d(x, self.weight, stride=self.stride, padding=self.padding, dilation=self.dilation)
        return output

class VerticalEdgesFilter(nn.Module):
    def __init__(self, stride=1, padding=0, dilation=1):
        super(VerticalEdgesFilter, self).__init__()
        kernel = [[1, -1],
                  [1, -1]]
        self.weight = nn.Parameter(data=torch.FloatTensor(kernel).unsqueeze(0).unsqueeze(0), requires_grad=False)
        self.stride = stride
        self.padding = padding
        self.dilation = dilation

    def forward(self, x):
        output = F.conv2d(x, self.weight, stride=self.stride, padding=self.padding, dilation=self.dilation)
        return output

class DiagonalFilter(nn.Module):
    def __init__(self, stride=1, padding=0, dilation=1):
        super(DiagonalFilter, self).__init__()
        kernel = [[1, -1],
                  [-1, 1]]
        self.weight = nn.Parameter(data=torch.FloatTensor(kernel).unsqueeze(0).unsqueeze(0), requires_grad=False)
        self.stride = stride
        self.padding = padding
        self.dilation = dilation

    def forward(self, x):
        output = F.conv2d(x, self.weight, stride=self.stride, padding=self.padding, dilation=self.dilation)
        return output
