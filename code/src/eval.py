"""Physical checks: divergence and energy spectrum, compared with theory."""
import numpy as np
from src.data import wavenumbers

def divergence(vel):
    """Spectral divergence of vel (shape (2, N, N)); returns an (N, N) field."""
    N = vel.shape[1]
    KX, KY, _ = wavenumbers(N)

    u_hat = np.fft.fft2(vel[0])
    v_hat = np.fft.fft2(vel[1])
    div_hat = 1j * KX *u_hat + 1j *KY *v_hat

    return np.real(np.fft.ifft2(div_hat))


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



