"""Lightweight encoder variants for the SpectralLPIENet fusion model.

The encoder/decoder skeleton, fusion, decoder, inverse block and attention tail
are inherited unchanged from ``arch.new_fused_arch``. Only the two feature
extractors are rebuilt with a configurable block family:

    baseline      current Conv3x3 -> BaseBlock x2 -> AttentionBlock
    dsc_cleanup   depthwise-separable cleanup of the remaining standard convs
    mbconv        MobileNetV2/V3-style inverted residual blocks
    ghost         GhostNet-style cheap feature generation
    pconv         FasterNet-style partial convolution blocks

Use ``build_model(encoder=...)`` as the single selection point.
"""

from typing import List

import torch
import torch.nn as nn
import torch.nn.functional as F

from .dsc_cleanup_fused_arch import DSCAttentionBlock, DepthwiseSeparableConv
from .new_fused_arch import (
    AttentionBlock,
    AttentionTail,
    BaseBlock,
    InverseBlock,
    MIRNetFused as BaselineMIRNetFused,
    SpectralLPIENet,
)
from .dsc_cleanup_fused_arch import MIRNetFused as DSCCleanupMIRNetFused


class SqueezeExcite(nn.Module):
    def __init__(self, channels: int, reduction: int = 4):
        super(SqueezeExcite, self).__init__()
        hidden = max(channels // reduction, 4)
        self._pool = nn.AdaptiveAvgPool2d(1)
        self._fc = nn.Sequential(
            nn.Conv2d(channels, hidden, kernel_size=1),
            nn.ReLU(inplace=True),
            nn.Conv2d(hidden, channels, kernel_size=1),
            nn.Sigmoid(),
        )

    def forward(self, x: torch.Tensor):
        return x * self._fc(self._pool(x))


class MBConvBlock(nn.Module):
    def __init__(
        self,
        in_channels: int,
        out_channels: int,
        expand_ratio: int = 1,
        use_se: bool = False,
    ):
        super(MBConvBlock, self).__init__()
        hidden = in_channels * expand_ratio
        layers = []
        if expand_ratio != 1:
            layers += [
                nn.Conv2d(in_channels, hidden, kernel_size=1, bias=False),
                nn.BatchNorm2d(hidden),
                nn.ReLU6(inplace=True),
            ]
        layers += [
            nn.Conv2d(
                hidden,
                hidden,
                kernel_size=3,
                padding=1,
                groups=hidden,
                bias=False,
            ),
            nn.BatchNorm2d(hidden),
            nn.ReLU6(inplace=True),
        ]
        if use_se:
            layers.append(SqueezeExcite(hidden))
        layers += [
            nn.Conv2d(hidden, out_channels, kernel_size=1, bias=False),
            nn.BatchNorm2d(out_channels),
        ]
        self._body = nn.Sequential(*layers)
        self._use_residual = in_channels == out_channels

    def forward(self, x: torch.Tensor):
        out = self._body(x)
        return x + out if self._use_residual else out


class GhostBlock(nn.Module):
    def __init__(self, in_channels: int, out_channels: int):
        super(GhostBlock, self).__init__()
        if out_channels % 2 != 0:
            raise ValueError(
                f"GhostBlock expects even out_channels, got {out_channels}."
            )
        mid = out_channels // 2
        self._primary = nn.Sequential(
            nn.Conv2d(in_channels, mid, kernel_size=1, bias=False),
            nn.BatchNorm2d(mid),
            nn.ReLU(inplace=True),
        )
        self._cheap = nn.Sequential(
            nn.Conv2d(mid, mid, kernel_size=3, padding=1, groups=mid, bias=False),
            nn.BatchNorm2d(mid),
            nn.ReLU(inplace=True),
        )
        self._use_residual = in_channels == out_channels

    def forward(self, x: torch.Tensor):
        primary = self._primary(x)
        cheap = self._cheap(primary)
        out = torch.cat([primary, cheap], dim=1)
        return x + out if self._use_residual else out


class PConvBlock(nn.Module):
    def __init__(self, in_channels: int, out_channels: int, n_div: int = 4):
        super(PConvBlock, self).__init__()
        self._cp = max(in_channels // n_div, 1)
        self._partial = nn.Conv2d(
            self._cp, self._cp, kernel_size=3, padding=1, bias=False
        )
        self._bn_partial = nn.BatchNorm2d(self._cp)
        self._pw1 = nn.Conv2d(in_channels, in_channels, kernel_size=1, bias=False)
        self._bn1 = nn.BatchNorm2d(in_channels)
        self._pw2 = nn.Conv2d(in_channels, out_channels, kernel_size=1, bias=False)
        self._bn2 = nn.BatchNorm2d(out_channels)
        self._use_residual = in_channels == out_channels

    def forward(self, x: torch.Tensor):
        partial = F.relu(
            self._bn_partial(self._partial(x[:, : self._cp])), inplace=True
        )
        out = torch.cat([partial, x[:, self._cp :]], dim=1)
        out = F.relu(self._bn1(self._pw1(out)), inplace=True)
        out = self._bn2(self._pw2(out))
        return x + out if self._use_residual else out


_BLOCK_FACTORIES = {
    "mbconv": lambda i, o, cfg: MBConvBlock(
        i, o, expand_ratio=cfg["expand_ratio"], use_se=cfg["use_se"]
    ),
    "ghost": lambda i, o, cfg: GhostBlock(i, o),
    "pconv": lambda i, o, cfg: PConvBlock(i, o, n_div=cfg["pconv_div"]),
}


class LightweightSpectralLPIENet(SpectralLPIENet):
    def __init__(
        self,
        rgb_input_channels: int = 3,
        spectral_input_channels: int = 1,
        output_channels: int = 1,
        encoder_dims: List[int] = None,
        decoder_dims: List[int] = None,
        encoder_type: str = "mbconv",
        blocks_per_stage: int = 2,
        expand_ratio: int = 1,
        use_se: bool = False,
        pconv_div: int = 4,
        illuminant_head: bool = False,
        illuminant_hidden: int = 128,
        finetune: bool = False,
    ):
        if encoder_dims is None:
            encoder_dims = [8, 16, 32]
        if encoder_type not in _BLOCK_FACTORIES:
            raise ValueError(
                f"Unsupported encoder_type {encoder_type!r}; "
                f"expected one of {sorted(_BLOCK_FACTORIES)}."
            )

        super(LightweightSpectralLPIENet, self).__init__(
            rgb_input_channels=rgb_input_channels,
            spectral_input_channels=spectral_input_channels,
            output_channels=output_channels,
            encoder_dims=encoder_dims,
            decoder_dims=decoder_dims,
            illuminant_head=illuminant_head,
            illuminant_hidden=illuminant_hidden,
            finetune=finetune,
        )

        config = {
            "expand_ratio": expand_ratio,
            "use_se": use_se,
            "pconv_div": pconv_div,
        }
        factory = _BLOCK_FACTORIES[encoder_type]
        self._rgb_encoders = self._build_encoders(
            rgb_input_channels, encoder_dims, factory, config, blocks_per_stage
        )
        self._spectral_encoders = self._build_encoders(
            spectral_input_channels, encoder_dims, factory, config, blocks_per_stage
        )

    @staticmethod
    def _build_encoders(
        input_channels: int,
        encoder_dims: List[int],
        factory,
        config,
        blocks_per_stage: int,
    ) -> nn.ModuleList:
        encoders = []
        for i, encoder_dim in enumerate(encoder_dims):
            input_dim = input_channels if i == 0 else encoder_dims[i - 1]
            blocks = [factory(input_dim, encoder_dim, config)]
            blocks += [
                factory(encoder_dim, encoder_dim, config)
                for _ in range(blocks_per_stage)
            ]
            blocks.append(DSCAttentionBlock(encoder_dim))
            encoders.append(nn.Sequential(*blocks))
        return nn.ModuleList(encoders)


class LightweightMIRNetFused(nn.Module):
    def __init__(self, encoder_type: str = "mbconv", **kwargs):
        super(LightweightMIRNetFused, self).__init__()
        self.model = LightweightSpectralLPIENet(encoder_type=encoder_type, **kwargs)

    def forward(self, rgb: torch.Tensor, nir_up: torch.Tensor):
        return self.model(rgb, nir_up)


def build_model(encoder: str = "baseline", **kwargs) -> nn.Module:
    key = encoder.lower()
    if key in ("baseline", "base", "spectral", "new"):
        return BaselineMIRNetFused(**kwargs)
    if key in ("dsc", "dsc_cleanup", "cleanup"):
        return DSCCleanupMIRNetFused(**kwargs)
    if key in _BLOCK_FACTORIES:
        return LightweightMIRNetFused(encoder_type=key, **kwargs)
    raise ValueError(
        f"Unsupported encoder {encoder!r}; expected 'baseline', 'dsc_cleanup', "
        f"or one of {sorted(_BLOCK_FACTORIES)}."
    )
