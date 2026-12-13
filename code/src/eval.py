"""Physical checks: divergence and energy spectrum, compared with theory."""
import numpy as np


def divergence(vel):
    """Spectral divergence of vel (shape (2, N, N)); returns an (N, N) field."""
    raise NotImplementedError


def relative_divergence(vel):
    """||div u||_2 / ||grad u||_2: a scale-free measure of the constraint violation."""
    raise NotImplementedError


def energy_spectrum(vel):
    """Shell-averaged energy spectrum E(k), k = 0, 1, ..., N//2.

    E(k) = sum over modes with k - 1/2 <= |k| < k + 1/2 of 0.5 * (|u_hat|^2 + |v_hat|^2),
    with the FFT normalised consistently (state the convention in the report).
    """
    raise NotImplementedError


def theoretical_spectrum_ratio(k, nu, T):
    """Exact ratio E_T(k) / E_0(k) = exp(-2 * nu * k^2 * T) for unsteady Stokes."""
    raise NotImplementedError
