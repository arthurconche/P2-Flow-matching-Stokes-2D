"""Physical checks: divergence and energy spectrum, compared with theory."""
import numpy as np
from src.data import wavenumbers

def divergence(vel):
    """Spectral divergence of vel (shape (2, N, N)); returns an (N, N) field."""
    N = vel.shape[1]
    KX, KY, _ = wavenumbers(N)

    u_hat = np.fft.fft2(vel[0])
    v_hat = np.fft.fft2(vel[1])
    div_hat = 1j * KX *u_hat + 1j *KY * v_hat

    return np.real(np.fft.ifft2(div_hat))


def relative_divergence(vel):
    """||div u||_2 / ||grad u||_2: a scale-free measure of the constraint violation."""
    N = vel.shape[1]
    KX, KY, _ = wavenumbers(N)

    u_hat = np.fft.fft2(vel[0])
    dxu = np.real(np.fft.ifft2(1j * KX * u_hat))
    dyu = np.real(np.fft.ifft2(1j * KY * u_hat))
    v_hat = np.fft.fft2(vel[1])
    dxv = np.real(np.fft.ifft2(1j * KX * v_hat))
    dyv = np.real(np.fft.ifft2(1j * KY * v_hat))
    grad = np.array([[dxu, dxv],[dyu, dyv]])
    div_hat = 1j * KX *u_hat + 1j *KY * v_hat
    div = np.real(np.fft.ifft2(div_hat))

    return np.linalg.norm(div)/ np.linalg.norm(grad)



def energy_spectrum(vel):
    """Shell-averaged energy spectrum E(k), k = 0, 1, ..., N//2.

    E(k) = sum over modes with k - 1/2 <= |k| < k + 1/2 of 0.5 * (|u_hat|^2 + |v_hat|^2),
    with the FFT normalised consistently (state the convention in the report).
    """
    N = vel.shape[1]
    _,_, K2 = wavenumbers(N)
    K = np.sqrt(K2)
    nrj = 1/2 * (np.abs(np.fft.fft2(vel[0]))**2 + np.abs(np.fft.fft2(vel[1]))**2)
    K_round = np.round(K)
    nrjs = np.zeros(N//2 + 1)

    for k in range(N//2+1) :
        nrjs[k] = nrj[K_round==k].sum()
    return nrjs
    


def theoretical_spectrum_ratio(k, nu, T):
    """Exact ratio E_T(k) / E_0(k) = exp(-2 * nu * k^2 * T) for unsteady Stokes."""
    return np.exp(-2 * nu * k**2 *T)

