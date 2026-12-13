"""Conditional flow matching (PyTorch).

Training (linear interpolation path):
    x0 ~ N(0, I), x1 = data, t ~ U(0, 1)
    x_t = (1 - t) * x0 + t * x1
    loss = || v_theta(x_t, t, nu) - (x1 - x0) ||^2

Sampling: integrate dx/dt = v_theta(x, t, nu) from t = 0 to 1 (Euler, ~50-100 steps).

Two output parametrisations to compare:
    - "velocity": the network outputs (u, v) directly (2 channels).
    - "stream":   the network outputs psi (1 channel); (u, v) is obtained spectrally,
                  so the samples are divergence-free by construction.
Optional: a divergence penalty added to the loss for the "velocity" model.
"""
import torch
import torch.nn as nn


class SmallUNet(nn.Module):
    """Small 2D U-Net for 32 x 32 fields, conditioned on (t, nu).

    Hint: embed t and log(nu) (e.g. a small MLP or sinusoidal features)
    and add the embedding to the feature maps.
    """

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
