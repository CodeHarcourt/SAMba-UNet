import torch
import torch.nn as nn


class ChannelAttention(nn.Module):
    def __init__(self, channels: int, reduction: int = 16):
        super().__init__()
        hidden = max(1, channels // reduction)
        self.fc1 = nn.Linear(channels * 2, hidden, bias=True)
        self.act = nn.ReLU(inplace=True)
        self.fc2 = nn.Linear(hidden, channels, bias=True)
        self.gate = nn.Sigmoid()

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        avg = torch.mean(x, dim=(2, 3))
        mx = torch.amax(x, dim=(2, 3))
        y = torch.cat([avg, mx], dim=1)
        y = self.fc2(self.act(self.fc1(y)))
        y = self.gate(y).unsqueeze(-1).unsqueeze(-1)
        return x * y


class DFFR(nn.Module):
    def __init__(
        self,
        channels: int,
        reduction: int = 16,
        kernel_size: int = 3,
    ):
        super().__init__()
        padding = (kernel_size - 1) // 2
        self.attn = ChannelAttention(channels=channels, reduction=reduction)
        self.conv = nn.Conv2d(channels, channels, kernel_size=kernel_size, padding=padding, bias=True)
        self.act1 = nn.ReLU(inplace=True)
        self.deconv = nn.ConvTranspose2d(channels, channels, kernel_size=kernel_size, padding=padding, bias=True)
        self.act2 = nn.ReLU(inplace=True)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        y = self.attn(x)
        y = self.act1(self.conv(y))
        y = self.act2(self.deconv(y))
        return x + y


DynamicFeatureFusionRefiner = DFFR
