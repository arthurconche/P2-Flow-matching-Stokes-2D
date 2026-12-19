"""Conditional flow matching (PyTorch)."""
import torch
import torch.nn as nn


class SmallUNet(nn.Module):
    """Small 2D U-Net for 32 x 32 fields, conditioned on (t, nu)."""

    def __init__(self, in_channels, out_channels, width=32):
        super().__init__()
        raise NotImplementedError

    def forward(self, x, t, nu):
        raise NotImplementedError


def flow_matching_loss(model, x1, nu, div_weight=0.0):
    raise NotImplementedError


@torch.no_grad()
def sample(model, n, nu, shape, n_steps=100):
    raise NotImplementedError
