"""
model.py — ASU-Net architecture, exactly matching the layer naming used in
complete_updated_asunet_training.ipynb. Attribute names (self.h, self.e1,
self.d1, etc.) are kept identical to the notebook's compressed style
DELIBERATELY - state_dict keys are derived from these names, so renaming
them would break loading checkpoints saved by that notebook.
"""

import torch
import torch.nn as nn
import torch.nn.functional as F


class ECA(nn.Module):
    def __init__(self, c):
        super().__init__()
        self.p = nn.AdaptiveAvgPool2d(1)
        self.c = nn.Conv1d(1, 1, 3, padding=1, bias=False)

    def forward(self, x):
        y = self.p(x).squeeze(-1).transpose(-1, -2)
        return x * torch.sigmoid(self.c(y).transpose(-1, -2).unsqueeze(-1))


class Gate(nn.Module):
    def forward(self, x):
        a, b = x.chunk(2, 1)
        return a * b


class NAF(nn.Module):
    def __init__(self, c):
        super().__init__()
        self.n1 = nn.GroupNorm(1, c)
        self.c1 = nn.Conv2d(c, c * 2, 1)
        self.dw = nn.Conv2d(c * 2, c * 2, 3, padding=1, groups=c * 2)
        self.g = Gate()
        self.e = ECA(c)
        self.c2 = nn.Conv2d(c, c, 1)
        self.n2 = nn.GroupNorm(1, c)
        self.ffn = nn.Sequential(nn.Conv2d(c, c * 2, 1), Gate(), nn.Conv2d(c, c, 1))
        self.b = nn.Parameter(torch.zeros(1, c, 1, 1))
        self.a = nn.Parameter(torch.zeros(1, c, 1, 1))

    def forward(self, x):
        y = self.c2(self.e(self.g(self.dw(self.c1(self.n1(x))))))
        x = x + self.b * y
        return x + self.a * self.ffn(self.n2(x))


class SG(nn.Module):
    def __init__(self, c):
        super().__init__()
        self.g = nn.Sequential(nn.Conv2d(c * 2, c, 1), nn.GELU(), nn.Conv2d(c, c, 1), nn.Sigmoid())

    def forward(self, e, d):
        return e * self.g(torch.cat([e, d], 1))


class ASUNet(nn.Module):
    def __init__(self, base=32, blocks=3, bottleneck=4):
        super().__init__()
        c1, c2, c3 = base, base * 2, base * 4
        self.h = nn.Conv2d(1, c1, 3, padding=1)
        self.e1 = nn.Sequential(*[NAF(c1) for _ in range(blocks)])
        self.d1 = nn.Conv2d(c1, c2, 2, 2)
        self.e2 = nn.Sequential(*[NAF(c2) for _ in range(blocks)])
        self.d2 = nn.Conv2d(c2, c3, 2, 2)
        self.m = nn.Sequential(*[NAF(c3) for _ in range(bottleneck)])
        self.u2 = nn.Conv2d(c3, c2 * 4, 3, padding=1)
        self.p2 = nn.PixelShuffle(2)
        self.s2 = SG(c2)
        self.x2 = nn.Sequential(*[NAF(c2) for _ in range(blocks)])
        self.u1 = nn.Conv2d(c2, c1 * 4, 3, padding=1)
        self.p1 = nn.PixelShuffle(2)
        self.s1 = SG(c1)
        self.x1 = nn.Sequential(*[NAF(c1) for _ in range(blocks)])
        self.o = nn.Sequential(nn.Conv2d(c1, c1 * 4, 3, padding=1), nn.PixelShuffle(2), nn.Conv2d(c1, 1, 3, padding=1))

    def forward(self, x, scale=2):
        if scale != 2:
            raise ValueError("Only scale=2 supported")
        b = F.interpolate(x, scale_factor=2, mode="bicubic", align_corners=False)
        f1 = self.e1(self.h(x))
        f2 = self.e2(self.d1(f1))
        z = self.m(self.d2(f2))
        z2 = self.p2(self.u2(z))
        z2 = self.x2(z2 + self.s2(f2, z2))
        z1 = self.p1(self.u1(z2))
        z1 = self.x1(z1 + self.s1(f1, z1))
        return b + self.o(z1)


def build_model(base=32, blocks=3, bottleneck=4, **kwargs):
    return ASUNet(base=base, blocks=blocks, bottleneck=bottleneck)


if __name__ == "__main__":
    m = build_model()
    n_params = sum(p.numel() for p in m.parameters())
    print(f"Params: {n_params:,} ({n_params/1e6:.3f}M)")
    x = torch.randn(1, 1, 128, 128)
    y = m(x)
    print("in:", x.shape, "out:", y.shape)
