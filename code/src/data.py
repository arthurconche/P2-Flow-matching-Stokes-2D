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
import pandas as pd

def wavenumbers(N):
    """Return KX, KY (shape (N, N)) and K2 = KX**2 + KY**2."""
    k = np.fft.fftfreq(N, d=1/N)
    KX, KY = np.meshgrid(k,k, indexing="ij")
    K2 = KX**2 + KY**2
    return KX, KY, K2

def random_stream_function(N, beta, k_max, rng):
    """Random real stream function psi of shape (N, N).

    Fourier coefficients: complex Gaussian times amplitude |k|^(-beta),
    set to zero for k = 0 and |k| > k_max.
    Hint: draw psi_hat, then take np.real(np.fft.ifft2(psi_hat)) to get a real field.
    """
    KX, KY, K2 = wavenumbers(N)
    K = np.sqrt(K2)
    mask = (K>=1) & (K<= k_max)
    amp = np.zeros((N,N))
    amp[mask] = K[mask] ** (-beta)
    psi_hat = amp * (rng.standard_normal((N,N)) +1j * rng.standard_normal((N,N)))
    psi = np.real(np.fft.ifft2(psi_hat))
    return psi



def velocity_from_stream(psi):
    """Return the velocity field of shape (2, N, N) from psi, computed spectrally."""
    KX, KY, _ = wavenumbers(psi.shape[0])
    psi_hat = np.fft.fft2(psi)
    u_hat = 1j * KY * psi_hat
    v_hat = -1j * KX * psi_hat
    u = np.real(np.fft.ifft2(u_hat))
    v = np.real(np.fft.ifft2(v_hat))
    return np.stack([u,v])

def stokes_evolve(vel, nu, T):
    """Exact solution of d_t u = nu * Laplacian(u) at time T, for vel of shape (2, N, N)."""
    N = vel.shape[1]
    _, _, K2 = wavenumbers(N)

    damping = np.exp(-nu * K2 * T)
    u_hat = np.fft.fft2(vel[0])
    v_hat = np.fft.fft2(vel[1])

    u_T = np.real(np.fft.ifft2(damping * u_hat))
    v_T = np.real(np.fft.ifft2(damping * v_hat))
    
    return np.stack([u_T, v_T])

def make_dataset(n_samples, N, nus, T, beta, k_max, seed=42):
    """Dataset of pairs (u(T), nu).

    For each sample: draw nu in `nus`, a random initial field, evolve it to time T.
    Return fields of shape (n_samples, 2, N, N) and nus of shape (n_samples,).
    """
    rng = np.random.default_rng(seed=seed)
    nus_drawn, us_T = [], []
    for i in range(n_samples):
        nu = nus[rng.integers(0, len(nus))]
        psi = random_stream_function(N=N, beta=beta, k_max=k_max, rng=rng)
        vel0 = velocity_from_stream(psi)
        velT = stokes_evolve(vel=vel0, nu=nu, T=T)
        nus_drawn.append(nu); us_T.append(velT)

    return np.stack(us_T), np.array(nus_drawn)
