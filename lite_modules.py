# lite_modules.py
import math
import torch
import torch.nn as nn
import torch.nn.functional as F

try:
    # Ultralytics Conv (BN+SiLU) wrapper
    from ultralytics.nn.modules import Conv
except Exception as e:
    raise ImportError("Ultralytics not found or changed API. Install ultralytics and retry.") from e


class ECALayer(nn.Module):
    """
    Efficient Channel Attention (ECA)
    Very lightweight attention: GAP -> 1D conv -> sigmoid -> channel-wise scale
    """
    def __init__(self, channels: int, k_size: int = 3):
        super().__init__()
        self.avg_pool = nn.AdaptiveAvgPool2d(1)
        self.conv1d = nn.Conv1d(1, 1, kernel_size=k_size, padding=(k_size - 1) // 2, bias=False)
        self.sigmoid = nn.Sigmoid()

    def forward(self, x):
        # x: (B, C, H, W)
        y = self.avg_pool(x)              # (B, C, 1, 1)
        y = y.squeeze(-1).transpose(-1, -2)  # (B, 1, C)
        y = self.conv1d(y)                # (B, 1, C)
        y = self.sigmoid(y)
        y = y.transpose(-1, -2).unsqueeze(-1)  # (B, C, 1, 1)
        return x * y


class SEBlock(nn.Module):
    """
    Squeeze-and-Excitation (SE) - still light but heavier than ECA
    """
    def __init__(self, channels: int, reduction: int = 16):
        super().__init__()
        hidden = max(8, channels // reduction)
        self.pool = nn.AdaptiveAvgPool2d(1)
        self.fc1 = nn.Conv2d(channels, hidden, 1, bias=True)
        self.fc2 = nn.Conv2d(hidden, channels, 1, bias=True)
        self.act = nn.SiLU()
        self.sig = nn.Sigmoid()

    def forward(self, x):
        y = self.pool(x)
        y = self.act(self.fc1(y))
        y = self.sig(self.fc2(y))
        return x * y


class DWConv(nn.Module):
    """
    Depthwise separable conv using Ultralytics Conv wrapper:
    depthwise: groups=c1
    pointwise: 1x1
    """
    def __init__(self, c1, c2, k=3, s=1, act=True):
        super().__init__()
        self.dw = Conv(c1, c1, k=k, s=s, g=c1, act=act)
        self.pw = Conv(c1, c2, k=1, s=1, act=act)

    def forward(self, x):
        return self.pw(self.dw(x))


class GhostConv(nn.Module):
    """
    GhostConv: primary conv + cheap depthwise conv to generate more feature maps
    """
    def __init__(self, c1, c2, k=1, s=1, act=True, ratio=2):
        super().__init__()
        # primary channels
        c_ = math.ceil(c2 / ratio)
        # cheap channels
        c_ghost = c2 - c_

        self.primary = Conv(c1, c_, k=k, s=s, act=act)
        # cheap op: depthwise 3x3
        self.cheap = Conv(c_, c_ghost, k=3, s=1, g=c_, act=act) if c_ghost > 0 else None

    def forward(self, x):
        y = self.primary(x)
        if self.cheap is None:
            return y
        y2 = self.cheap(y)
        return torch.cat([y, y2], dim=1)


class LiteBottleneck(nn.Module):
    """
    Lightweight bottleneck:
    - 1x1 reduce/expand with GhostConv
    - 3x3 with DWConv or GhostConv (configurable)
    - optional attention (ECA/SE)
    """
    def __init__(self, c1, c2, shortcut=True, use_dw=True, attn="eca"):
        super().__init__()
        self.shortcut = shortcut and (c1 == c2)

        # expand
        self.cv1 = GhostConv(c1, c2, k=1, s=1)

        # spatial
        self.cv2 = DWConv(c2, c2, k=3, s=1) if use_dw else GhostConv(c2, c2, k=3, s=1)

        if attn == "eca":
            self.attn = ECALayer(c2, k_size=3)
        elif attn == "se":
            self.attn = SEBlock(c2, reduction=16)
        else:
            self.attn = nn.Identity()

    def forward(self, x):
        y = self.attn(self.cv2(self.cv1(x)))
        return x + y if self.shortcut else y


class LiteC2f(nn.Module):
    """
    Drop-in-ish replacement for Ultralytics C2f:
    Keeps similar topology: split -> n blocks -> concat -> fuse.
    Uses GhostConv + (DWConv) + ECA/SE to reduce params/latency.
    """
    def __init__(self, c1, c2, n=1, shortcut=False, e=0.5, use_dw=True, attn="eca"):
        super().__init__()
        c_ = int(c2 * e)  # hidden channels
        self.cv1 = GhostConv(c1, 2 * c_, k=1, s=1)
        self.m = nn.ModuleList([LiteBottleneck(c_, c_, shortcut=shortcut, use_dw=use_dw, attn=attn) for _ in range(n)])
        self.cv2 = GhostConv((2 + n) * c_, c2, k=1, s=1)
        self.n = n

    def forward(self, x):
        y = list(self.cv1(x).chunk(2, 1))
        for i in range(self.n):
            y.append(self.m[i](y[-1]))
        return self.cv2(torch.cat(y, 1))
