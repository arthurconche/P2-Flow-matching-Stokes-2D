"""Random divergence-free 2D fields and exact unsteady Stokes solver.

Grid: N x N points on [0, 2*pi)^2, periodic.
Wavenumbers: kx, ky from np.fft.fftfreq(N, d=1/N) (integers).

Stream function psi -> velocity:  u = d(psi)/dy,  v = -d(psi)/dx
In Fourier:  u_hat = 1j*ky*psi_hat,  v_hat = -1j*kx*psi_hat
=> 1j*kx*u_hat + 1j*ky*v_hat = 0 exactly (divergence-free by construction).

Unsteady Stokes on a periodic domain: d_t u = nu * Laplacian(u).
Exact solution mode by mode: u_hat(k, T) = u_hat(k, 0) * exp(-nu * |k|^2 * T).
Divergence-free is preserved (each mode is only rescaled).
"""
import numpy as np


def wavenumbers(N):
    """Return KX, KY (shape (N, N)) and K2 = KX**2 + KY**2."""
    raise NotImplementedError


def random_stream_function(N, beta, k_max, rng):
    """Random real stream function psi of shape (N, N).

    Fourier coefficients: complex Gaussian times amplitude |k|^(-beta),
    set to zero for k = 0 and |k| > k_max.
    Hint: draw psi_hat, then take np.real(np.fft.ifft2(psi_hat)) to get a real field.
    """
    raise NotImplementedError


def velocity_from_stream(psi):
    """Return the velocity field of shape (2, N, N) from psi, computed spectrally."""
    raise NotImplementedError


def stokes_evolve(vel, nu, T):
    """Exact solution of d_t u = nu * Laplacian(u) at time T, for vel of shape (2, N, N)."""
    raise NotImplementedError


def make_dataset(n_samples, N, nus, T, beta, k_max, seed=0):
    """Dataset of pairs (u(T), nu).

    For each sample: draw nu in `nus`, a random initial field, evolve it to time T.
    Return fields of shape (n_samples, 2, N, N) and nus of shape (n_samples,).
    """
    raise NotImplementedError
