"""Model architectures for BrahmaSurrogate.

Includes:
- BrahmaResUNet (default): configurable 4-level Residual U-Net with GroupNorm, SiLU,
  bilinear upsampling (no checkerboard artifacts), Dropout2d, and raw logit output
  (numerically stable for BCEWithLogitsLoss + AMP mixed precision).
- BrahmaUNet: legacy 2-level baseline U-Net (kept for hackathon ablation comparisons).
"""

from __future__ import annotations

import torch
import torch.nn as nn
import torch.nn.functional as F


def _make_norm(channels: int, max_groups: int = 8) -> nn.GroupNorm:
    groups = min(max_groups, channels)
    while channels % groups != 0:
        groups -= 1
    return nn.GroupNorm(groups, channels)


class ResConvBlock(nn.Module):
    """Two 3x3 conv layers with GroupNorm, SiLU, optional Dropout2d, and residual skip."""

    def __init__(self, in_ch: int, out_ch: int, dropout: float = 0.0) -> None:
        super().__init__()
        self.conv1 = nn.Conv2d(in_ch, out_ch, kernel_size=3, padding=1, bias=False)
        self.norm1 = _make_norm(out_ch)
        self.conv2 = nn.Conv2d(out_ch, out_ch, kernel_size=3, padding=1, bias=False)
        self.norm2 = _make_norm(out_ch)
        self.act = nn.SiLU(inplace=True)
        self.drop = nn.Dropout2d(dropout) if dropout > 0 else nn.Identity()
        self.skip = (
            nn.Conv2d(in_ch, out_ch, kernel_size=1, bias=False)
            if in_ch != out_ch
            else nn.Identity()
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        h = self.act(self.norm1(self.conv1(x)))
        h = self.drop(h)
        h = self.norm2(self.conv2(h))
        return self.act(h + self.skip(x))


class BrahmaResUNet(nn.Module):
    """Multi-scale Residual U-Net outputting raw flood logits (B, out_channels, H, W)."""

    def __init__(
        self,
        in_channels: int = 6,
        out_channels: int = 1,
        base: int = 32,
        depth: int = 4,
        dropout: float = 0.1,
    ) -> None:
        super().__init__()
        self.depth = depth
        self.pool = nn.MaxPool2d(2)

        self.encoders = nn.ModuleList()
        ch_list: list[int] = []
        in_c = in_channels
        for i in range(depth):
            out_c = base * (2 ** i)
            self.encoders.append(ResConvBlock(in_c, out_c, dropout=dropout if i >= depth - 2 else 0.0))
            ch_list.append(out_c)
            in_c = out_c

        bn_c = base * (2 ** depth)
        self.bottleneck = ResConvBlock(in_c, bn_c, dropout=dropout)

        self.dec_convs = nn.ModuleList()
        self.up_projs = nn.ModuleList()
        cur_c = bn_c
        for skip_c in reversed(ch_list):
            self.up_projs.append(nn.Conv2d(cur_c, skip_c, kernel_size=1, bias=False))
            self.dec_convs.append(ResConvBlock(skip_c * 2, skip_c, dropout=dropout * 0.5))
            cur_c = skip_c

        self.head = nn.Conv2d(base, out_channels, kernel_size=1)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        skips: list[torch.Tensor] = []
        h = x
        for enc in self.encoders:
            h = enc(h)
            skips.append(h)
            h = self.pool(h)

        h = self.bottleneck(h)

        for up_proj, dec, skip in zip(self.up_projs, self.dec_convs, reversed(skips)):
            h = F.interpolate(h, size=skip.shape[-2:], mode="bilinear", align_corners=False)
            h = up_proj(h)
            h = dec(torch.cat([h, skip], dim=1))

        return self.head(h)  # raw logits


# Legacy 2-level U-Net kept for ablation comparison against v1 PoC
class _LegacyConvBlock(nn.Module):
    def __init__(self, in_ch: int, out_ch: int) -> None:
        super().__init__()
        self.net = nn.Sequential(
            nn.Conv2d(in_ch, out_ch, kernel_size=3, padding=1, bias=False),
            nn.BatchNorm2d(out_ch),
            nn.ReLU(inplace=True),
            nn.Conv2d(out_ch, out_ch, kernel_size=3, padding=1, bias=False),
            nn.BatchNorm2d(out_ch),
            nn.ReLU(inplace=True),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.net(x)


class BrahmaUNet(nn.Module):
    """Legacy 2-level U-Net (outputs raw logits when return_logits=True)."""

    def __init__(
        self,
        in_channels: int = 3,
        out_channels: int = 1,
        base: int = 32,
        return_logits: bool = False,
    ) -> None:
        super().__init__()
        self.return_logits = return_logits
        self.enc1 = _LegacyConvBlock(in_channels, base)
        self.enc2 = _LegacyConvBlock(base, base * 2)
        self.pool = nn.MaxPool2d(2)
        self.bottleneck = _LegacyConvBlock(base * 2, base * 4)
        self.up2 = nn.ConvTranspose2d(base * 4, base * 2, kernel_size=2, stride=2)
        self.dec2 = _LegacyConvBlock(base * 4, base * 2)
        self.up1 = nn.ConvTranspose2d(base * 2, base, kernel_size=2, stride=2)
        self.dec1 = _LegacyConvBlock(base * 2, base)
        self.head = nn.Conv2d(base, out_channels, kernel_size=1)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        e1 = self.enc1(x)
        e2 = self.enc2(self.pool(e1))
        b = self.bottleneck(self.pool(e2))
        d2 = self.dec2(torch.cat([self.up2(b), e2], dim=1))
        d1 = self.dec1(torch.cat([self.up1(d2), e1], dim=1))
        logits = self.head(d1)
        return logits if self.return_logits else torch.sigmoid(logits)


def build_model(
    arch: str,
    in_channels: int,
    out_channels: int = 1,
    base: int = 32,
    depth: int = 4,
    dropout: float = 0.1,
) -> nn.Module:
    if arch == "resunet":
        return BrahmaResUNet(
            in_channels=in_channels,
            out_channels=out_channels,
            base=base,
            depth=depth,
            dropout=dropout,
        )
    if arch == "legacy":
        return BrahmaUNet(
            in_channels=in_channels,
            out_channels=out_channels,
            base=base,
            return_logits=True,
        )
    raise ValueError(f"Unknown arch '{arch}'. Expected 'resunet' or 'legacy'.")


if __name__ == "__main__":
    for arch, ch, d in [("legacy", 3, 2), ("resunet", 6, 4)]:
        m = build_model(arch, in_channels=ch, depth=d, base=24 if arch == "resunet" else 32)
        x = torch.randn(2, ch, 256, 256)
        y = m(x)
        print(f"{arch:8s} (in={ch}, depth={d}): out={tuple(y.shape)}, params={sum(p.numel() for p in m.parameters()):,}")
