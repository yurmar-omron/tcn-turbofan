"""Causal temporal convolutional network for turbofan RUL regression."""

import torch
from torch import Tensor, nn
import torch.nn.functional as F


class Chomp1d(nn.Module):
    """Remove trailing padding so convolutions remain causal."""

    def __init__(self, chomp_size: int) -> None:
        super().__init__()
        self.chomp_size = chomp_size

    def forward(self, inputs: Tensor) -> Tensor:
        if self.chomp_size == 0:
            return inputs
        return inputs[:, :, :-self.chomp_size]


class TemporalBlock(nn.Module):
    """One causal dilated convolution residual block."""

    def __init__(
        self,
        input_channels: int,
        output_channels: int,
        kernel_size: int,
        dilation: int,
        dropout: float,
    ) -> None:
        super().__init__()
        padding = (kernel_size - 1) * dilation
        self.conv1 = nn.Conv1d(
            input_channels,
            output_channels,
            kernel_size,
            dilation=dilation,
        )
        self.padding = padding
        self.relu1 = nn.ReLU()
        self.dropout1 = nn.Dropout(dropout)
        self.conv2 = nn.Conv1d(
            output_channels,
            output_channels,
            kernel_size,
            dilation=dilation,
        )
        self.relu2 = nn.ReLU()
        self.dropout2 = nn.Dropout(dropout)
        self.downsample = (
            nn.Conv1d(input_channels, output_channels, kernel_size=1)
            if input_channels != output_channels
            else nn.Identity()
        )
        self.relu = nn.ReLU()

    def forward(self, inputs: Tensor) -> Tensor:
        residual = self.downsample(inputs)
        output = self.conv1(F.pad(inputs, (self.padding, 0)))
        output = self.dropout1(self.relu1(output))
        output = self.conv2(F.pad(output, (self.padding, 0)))
        output = self.dropout2(self.relu2(output))
        return self.relu(output + residual)


class TemporalConvolutionalNetwork(nn.Module):
    """Stack of causal temporal residual blocks."""

    def __init__(
        self,
        channels: tuple[int, ...],
        kernel_size: int,
        dropout: float,
    ) -> None:
        super().__init__()
        if len(channels) < 2:
            raise ValueError("channels must contain an input and output size")
        blocks = []
        for index in range(len(channels) - 1):
            blocks.append(
                TemporalBlock(
                    channels[index],
                    channels[index + 1],
                    kernel_size,
                    dilation=2 ** index,
                    dropout=dropout,
                )
            )
        self.network = nn.Sequential(*blocks)

    def forward(self, inputs: Tensor) -> Tensor:
        return self.network(inputs)

    @property
    def receptive_field(self) -> int:
        receptive_field = 1
        for index in range(len(self.network)):
            receptive_field += 2 * (self.network[index].conv1.kernel_size[0] - 1) * self.network[index].conv1.dilation[0]
        return receptive_field


class TurbofanTCN(nn.Module):
    """Causal TCN mapping sensor windows to one RUL value."""

    def __init__(
        self,
        channels: tuple[int, ...],
        kernel_size: int,
        dropout: float,
    ) -> None:
        super().__init__()
        self.tcn = TemporalConvolutionalNetwork(
            channels, kernel_size, dropout
        )
        self.head = nn.Linear(channels[-1], 1)

        receptive_field = 1
        for index in range(len(channels) - 1):
            receptive_field += 2 * (kernel_size - 1) * (2 ** index)
        self.receptive_field = receptive_field

    def forward(self, inputs: Tensor) -> Tensor:
        features = self.tcn(inputs)
        pooled = features[:, :, -1]
        return self.head(pooled).squeeze(-1)
