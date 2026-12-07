"""DSC-cleanup variant of the dual-extractor SpectralLPIENet fusion model.

The encoder/decoder skeleton, block count, fusion, decoder, inverse block and
attention tail are inherited unchanged from ``arch.new_fused_arch``. The only
change is that the remaining standard 3x3 convolutions inside the two feature
extractors (the per-stage entry convolution and the encoder-side spatial
attention convolution) are factorised into depthwise + pointwise convolutions.
"""

from typing import List

import torch
import torch.nn as nn

from .new_fused_arch import (
    AttentionBlock,
    AttentionTail,
    BaseBlock,
    InverseBlock,
    SpectralLPIENet,
)


class DepthwiseSeparableConv(nn.Module):
    def __init__(
        self,
        in_channels: int,
        out_channels: int,
        kernel_size: int = 3,
        padding: int = 1,
    ):
        super(DepthwiseSeparableConv, self).__init__()
        self._depthwise = nn.Conv2d(
            in_channels,
            in_channels,
            kernel_size=kernel_size,
            padding=padding,
            groups=in_channels,
        )
        self._pointwise = nn.Conv2d(in_channels, out_channels, kernel_size=1)

    def forward(self, x: torch.Tensor):
        return self._pointwise(self._depthwise(x))


class DSCAttentionBlock(AttentionBlock):
    def __init__(self, dim: int):
        super(DSCAttentionBlock, self).__init__(dim)
        self._spatial_attention_conv = DepthwiseSeparableConv(
            2, dim, kernel_size=3, padding=1
        )


class DSCSpectralLPIENet(SpectralLPIENet):
    def __init__(
        self,
        rgb_input_channels: int = 3,
        spectral_input_channels: int = 1,
        output_channels: int = 1,
        encoder_dims: List[int] = None,
        decoder_dims: List[int] = None,
        illuminant_head: bool = False,
        illuminant_hidden: int = 128,
        finetune: bool = False,
    ):
        if encoder_dims is None:
            encoder_dims = [8, 16, 32]

        super(DSCSpectralLPIENet, self).__init__(
            rgb_input_channels=rgb_input_channels,
            spectral_input_channels=spectral_input_channels,
            output_channels=output_channels,
            encoder_dims=encoder_dims,
            decoder_dims=decoder_dims,
            illuminant_head=illuminant_head,
            illuminant_hidden=illuminant_hidden,
            finetune=finetune,
        )

        self._rgb_encoders = self._build_cleanup_encoders(
            rgb_input_channels, encoder_dims
        )
        self._spectral_encoders = self._build_cleanup_encoders(
            spectral_input_channels, encoder_dims
        )

    @staticmethod
    def _build_cleanup_encoders(
        input_channels: int, encoder_dims: List[int]
    ) -> nn.ModuleList:
        encoders = []
        for i, encoder_dim in enumerate(encoder_dims):
            input_dim = input_channels if i == 0 else encoder_dims[i - 1]
            encoders.append(
                nn.Sequential(
                    DepthwiseSeparableConv(
                        input_dim, encoder_dim, kernel_size=3, padding=1
                    ),
                    BaseBlock(encoder_dim),
                    BaseBlock(encoder_dim),
                    DSCAttentionBlock(encoder_dim),
                )
            )
        return nn.ModuleList(encoders)


class MIRNetFused(nn.Module):
    def __init__(
        self,
        rgb_input_channels: int = 3,
        spectral_input_channels: int = 1,
        output_channels: int = 1,
        encoder_dims: List[int] = None,
        decoder_dims: List[int] = None,
    ):
        super(MIRNetFused, self).__init__()
        self.model = DSCSpectralLPIENet(
            rgb_input_channels=rgb_input_channels,
            spectral_input_channels=spectral_input_channels,
            output_channels=output_channels,
            encoder_dims=encoder_dims,
            decoder_dims=decoder_dims,
        )

    def forward(self, rgb: torch.Tensor, nir_up: torch.Tensor):
        return self.model(rgb, nir_up)


DSCMIRNetFused = MIRNetFused
