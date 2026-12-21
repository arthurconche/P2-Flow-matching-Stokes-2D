import sys
from pathlib import Path

CODE_DIR = Path(__file__).resolve().parents[1]
sys.path.append(str(CODE_DIR))

import numpy as np
from src.data import random_stream_function, velocity_from_stream, stokes_evolve, wavenumbers, make_dataset
from src.eval import divergence, energy_spectrum, theoretical_spectrum_ratio, relative_divergence

SEED=42


def test_initial_field_is_divergence_free():
    # draw psi, compute the velocity, check max |div u| is at machine precision
    """A field built from a stream function has zero divergence."""
    N = 32
    x = 2 * np.pi * np.arange(N)/N
    X, Y = np.meshgrid(x,x, indexing="ij")
    psi = np.sin(Y) * np.cos(2*X)
    vel = velocity_from_stream(psi=psi)
    assert np.max(np.abs(divergence(vel=vel))) < 1e-10, "divergence is non zero"

def test_divergence_of_known_field():
    """div(sin x, sin y) = cos x + cos y."""
    N=32
    x = 2 * np.pi * np.arange(N)/N
    X, Y = np.meshgrid(x,x, indexing="ij")
    vel = np.stack([np.sin(X), np.sin(Y)])
    assert np.max(np.abs(divergence(vel) - (np.cos(X) + np.cos(Y)))) < 1e-10

def test_divergence_ongaussian():
    """A random field is divergence-free, has zero mean and no energy outside the band."""
    N, beta, k_max = 32, 2., 8.
    rng = np.random.default_rng(seed=SEED)
    psi = random_stream_function(N=N, beta=beta,k_max=k_max, rng=rng)
    vel = velocity_from_stream(psi)
    assert np.max(np.abs(divergence(vel=vel))) < 1e-10, " divergence is non zero"
    assert abs(psi.mean()) < 1e-10, "mean mode should be zero"
    psi_hat = np.fft.fft2(psi)
    _,_, K2 = wavenumbers(N)
    K = np.sqrt(K2)
    assert np.max(np.abs(psi_hat[(K<1) | (K> k_max)]))<1e-10, "modes outside the band"


def test_stokes_preserves_divergence_free():
    """Stokes evolution keeps the field divergence-free."""
    N, beta, k_max = 32, 2., 8.
    T, nu = .05, 1.
    rng = np.random.default_rng(seed=SEED)
    psi = random_stream_function(N=N, beta = beta, k_max=k_max, rng=rng)
    vel0=velocity_from_stream(psi)

    vel1=stokes_evolve(vel0, nu=nu, T=T)

    assert np.max(np.abs(divergence(vel=vel1))) < 1e-10, "Stokes does not preserve divergence free"


def test_stokes_spectrum_matches_theory():
    # mode by mode: |u_hat_k(T)|^2 / |u_hat_k(0)|^2 == exp(-2 nu |k|^2 T) for every nonzero mode
    # (per shell the law is only approximate: a shell mixes slightly different |k|)
    """Each Fourier mode is damped by exp(-2 nu |k|^2 T)."""
    N, beta, k_max = 32, 2., 8.
    T, nu = .05, 1.
    rng = np.random.default_rng(seed=SEED)
    psi = random_stream_function(N=N, beta = beta, k_max=k_max, rng=rng)
    vel0=velocity_from_stream(psi)
    velT=stokes_evolve(vel0, nu=nu, T=T)
    nrj0=np.abs(np.fft.fft2(vel0[0]))**2 + np.abs(np.fft.fft2(vel0[1]))**2
    nrjT=np.abs(np.fft.fft2(velT[0]))**2 + np.abs(np.fft.fft2(velT[1]))**2

    _, _, K2 = wavenumbers(N=N)
    K = np.sqrt(K2)
    mask = (K>=1) & (K<=k_max)
    ratio = nrjT[mask]/nrj0[mask]
    assert np.allclose(ratio, np.exp(-2 * nu * K2[mask] * T), atol=0), " energy should decay as exp(-2 nu |k|^2 T)"


def test_nu_zero_is_identity():
    """With nu = 0 the field does not change."""
    N, beta, k_max = 32, 2., 8.
    rng = np.random.default_rng(seed=SEED)
    psi = random_stream_function(N=N, beta = beta, k_max=k_max, rng=rng)
    vel0=velocity_from_stream(psi)

    assert np.allclose(stokes_evolve(vel=vel0, nu=0., T=1.), vel0), "nu =0 should not change the field"

def test_make_dataset_form_check():
    """make_dataset returns arrays of shapes (n, 2, N, N) and (n,)."""
    n_samples=10
    N, beta, k_max = 32, 2., 8.
    nus=[0.01, 0.05, 0.1]
    T = 1.
    u_Ts, nus_drawn = make_dataset(n_samples=n_samples, N=N, nus=nus, T=T, beta=beta, k_max=k_max, seed=42)
    assert u_Ts.shape == (n_samples, 2, N, N), "u_Ts is not (2, N, N)"
    assert nus_drawn.shape == (n_samples,), "nus_drawn is not shaped as n_samples"

def test_make_dataset_nus_drawn_in_nus():
    """Every drawn nu belongs to the given list."""
    n_samples=10
    N, beta, k_max = 32, 2., 8.
    nus=(1/100)*np.arange(0,20)
    T = 1.
    _, nus_drawn = make_dataset(n_samples=n_samples, N=N, nus=nus, T=T, beta=beta, k_max=k_max, seed=42)

    assert np.isin(nus_drawn, nus).all(), "nus drawn out of nus"

def test_make_dataset_seed():
    """Same seed gives the same dataset."""
    n_samples=10
    N, beta, k_max = 32, 2., 8.
    nus=(1/100)*np.arange(0,20)
    T = 1.
    us_T, _ = make_dataset(n_samples=n_samples, N=N, nus=nus, T=T, beta=beta, k_max=k_max, seed=42)
    us_T2, _ = make_dataset(n_samples=n_samples, N=N, nus=nus, T=T, beta=beta, k_max=k_max, seed=42)
    us_T3, _ = make_dataset(n_samples=n_samples, N=N, nus=nus, T=T, beta=beta, k_max=k_max, seed=43)

    check0 = np.allclose(us_T, us_T2)
    check1 = not np.allclose(us_T, us_T3)
    assert all([check0, check1]), "Either same seed give differents results or differents seed give same result"


def test_make_dataset_divergence_free():
    """Every field of the dataset is divergence-free."""
    n_samples=10
    N, beta, k_max = 32, 2., 8.
    nus=(1/100)*np.arange(0,20)
    T = 1.
    u_Ts, _ = make_dataset(n_samples=n_samples, N=N, nus=nus, T=T, beta=beta, k_max=k_max, seed=42)
    for i in range(n_samples):
        assert np.max(np.abs(divergence(u_Ts[i]))) < 1e-10, f"Divergence non zero for sample {i}"

def test_energy_spectrum_shape():
    """energy_spectrum returns N//2 + 1 shells."""
    N, beta, k_max = 32, 2., 8.
    rng = np.random.default_rng(seed=SEED)
    psi = random_stream_function(N=N, beta = beta, k_max=k_max, rng=rng)
    vel=velocity_from_stream(psi)
    spectrum = energy_spectrum(vel=vel)
    assert spectrum.shape == (N//2+1, ), "spectrum shape not (N//2+1, )"

def test_energy_spectrum_parseval():
    """The spectrum sums to the total energy (Parseval)."""
    N, beta, k_max = 32, 2., 8.
    rng = np.random.default_rng(seed=SEED)
    psi = random_stream_function(N=N, beta = beta, k_max=k_max, rng=rng)
    vel=velocity_from_stream(psi)
    spectrum = energy_spectrum(vel=vel)
    nrj = 1/2 * (np.abs(np.fft.fft2(vel[0]))**2 + np.abs(np.fft.fft2(vel[1]))**2)

    assert np.allclose(np.sum(spectrum), np.sum(nrj)), "sum of nrj =/= sum of spectrum"

def test_energy_spectrum_unique_wave():
    """A single wave puts all its energy in its own shell."""
    N=32
    lmbda = 3
    x = 2*np.pi * np.arange(N)/N
    X, Y = np.meshgrid(x,x, indexing="ij")
    psi = np.sin(lmbda*X)
    vel=velocity_from_stream(psi)
    spectrum=energy_spectrum(vel=vel)

    assert np.isclose(spectrum[lmbda], np.sum(spectrum)), f"energy not only contained in layer {lmbda}"

def test_relative_divergence_iszero_from_psi():
    """Relative divergence is ~0 for a field built from a stream function."""
    N, beta, k_max = 32, 2., 8.
    rng = np.random.default_rng(seed=SEED)
    psi = random_stream_function(N=N, beta = beta, k_max=k_max, rng=rng)
    vel=velocity_from_stream(psi)

    assert np.abs(relative_divergence(vel=vel)) < 1e-12, "relative divergence is non zero for vel from random stream function"

def test_relative_divergence_known_field():
    """Relative divergence of (sin x, sin y) is 1."""
    N=32
    x = 2*np.pi * np.arange(N)/N
    X, Y = np.meshgrid(x,x, indexing="ij")
    u = np.sin(X)
    v = np.sin(Y)
    vel = np.stack([u,v])
    relative_div = relative_divergence(vel)

    assert np.isclose(relative_div, 1.), "relative divergence steps away from 1"



if __name__ == "__main__":
    test_initial_field_is_divergence_free()
    test_divergence_of_known_field()
    test_divergence_ongaussian()
    test_stokes_preserves_divergence_free()
    test_stokes_spectrum_matches_theory()
    test_nu_zero_is_identity()
    test_make_dataset_form_check()
    test_make_dataset_nus_drawn_in_nus()
    test_make_dataset_seed()
    test_make_dataset_divergence_free()
    test_energy_spectrum_shape()
    test_energy_spectrum_parseval()
    test_energy_spectrum_unique_wave()
    test_relative_divergence_iszero_from_psi()
    test_relative_divergence_known_field()