"""Exp01: sanity check of the data.

Plot a few fields u(0) and u(T) for several nu, and the spectra E_0(k), E_T(k)
against the exact law. Save figures to code/figures/.
"""

import sys
from pathlib import Path

CODE_DIR = Path(__file__).resolve().parents[1]
sys.path.append(str(CODE_DIR))

import numpy as np
import matplotlib.pyplot as plt
from src.data import random_stream_function, velocity_from_stream, stokes_evolve
from src.eval import energy_spectrum, theoretical_spectrum_ratio
from numpy.random import default_rng

N = 64
BETA = 2.
K_MAX = 8
T = 1.
NUS = [0.01, 0.05, 0.2]
SEED = 42
rng = default_rng(seed=SEED)

def compute_fields(N, beta, k_max, nus:list, T, rng):
    """Draw one random field u(0) and evolve it to time T for each nu (dict nu -> field, key 0 = u(0))."""
    psi = random_stream_function(N=N, beta=beta, k_max=k_max, rng=rng)
    vel0 = velocity_from_stream(psi=psi)
    vels = {}
    vels[0] = vel0
    for nu in nus:
        vels[nu] = stokes_evolve(vel=vel0, nu=nu, T=T)
    
    return vels

def plot_fields(vels:dict):
    """Plot the speed |u| with velocity arrows, one panel per entry of vels, on shared scales."""
    _,N,_ = vels[0].shape
    x = 2 * np.pi * np.arange(N)/N
    X, Y = np.meshgrid(x,x, indexing= "ij")
    nus = list(vels)
    fig, ax = plt.subplots(1, len(nus), figsize=(14,5), layout='constrained')
    s = 4 # spacing parameter

    for i, nu in enumerate(nus):
        vel = vels[nu]

        U = np.linalg.norm(vel, axis=0) # ||(u,v)||

        if i == 0 :
            vmax=np.max(U)
            delta = s * 2 * np.pi / N
            scale = vmax/delta


        im = ax[i].imshow(U.T, cmap="viridis", origin="lower", vmin=0, vmax=vmax, extent=[0, 2*np.pi, 0, 2*np.pi])
        
        u, v = vel[0], vel[1]

        ax[i].quiver(X[::s, ::s], Y[::s, ::s], u[::s, ::s], v[::s, ::s],
                     scale=scale, scale_units="xy", angles="xy") # we keep only 1 arrow over s

        ax[i].set_title(f"$\\nu = {nu}$")

    fig.colorbar(im, ax=ax[-1], fraction=0.046)
    ax[0].set_title(f"$t = 0$")
    return fig


def compute_spectra(vels:dict, k_max, T):
    """Shell spectra on k = 1..k_max: E0, measured E_T and theoretical E_T for each nu."""
    nus = [nu for nu in vels if nu != 0]
    ks = np.arange(1,k_max+1)
    E0 = energy_spectrum(vels[0])[ks]
    
    Es_mes=[]
    Es_th=[]

    for nu in nus:
        Es_mes.append(energy_spectrum(vels[nu])[ks])
        Es_th.append(theoretical_spectrum_ratio(k=ks, nu=nu, T=T) * E0)



    return ks, E0, np.array(Es_mes), np.array(Es_th)

def plot_spectrum(ax, ks, E0, E_mes=None, E_th=None):
    """Draw one spectrum panel: E0, and optionally measured and theoretical E_T."""
    if E_mes is None:
        ax.semilogy(ks, E0, "o-", c="black", ms=4, label="$E_0$")
    else:
        ax.semilogy(ks, E0, "-", c="0.75", lw=1.5, label="$E_0$")
        ax.semilogy(ks, E_mes, "o-", c="tab:blue", ms=4, label="measured")
    if E_th is not None:
        ax.semilogy(ks, E_th, "--", c="black", lw=1, label="theory")

    ax.set_xlabel("$k$")
    ax.set_xticks(ks)
    ax.grid(True, which="major", axis="y", alpha=0.3)
    ax.spines[["top", "right"]].set_visible(False)


def plot_spectra(ks, E0, Es_mes, Es_th, nus):
    """One panel for E0, then one panel per nu (measured vs theory)."""
    fig, axes = plt.subplots(1, len(nus) + 1, figsize=(14, 4), sharey=True,
                             layout="constrained")

    plot_spectrum(axes[0], ks, E0)
    axes[0].set_title("$t = 0$")
    axes[0].set_ylabel("$E(k)$")

    for i, nu in enumerate(nus):
        plot_spectrum(axes[i + 1], ks, E0, E_mes=Es_mes[i], E_th=Es_th[i])
        axes[i + 1].set_title(f"$\\nu = {nu}$")

    axes[1].legend(frameon=False)
    return fig


if __name__ == "__main__":
    FIG_DIR = CODE_DIR / "figures"
    FIG_DIR.mkdir(exist_ok=True)

    vels = compute_fields(N=N, beta=BETA, k_max=K_MAX, nus=NUS, T=T, rng=rng)
    fig1a = plot_fields(vels)
    fig1a.savefig(FIG_DIR / "fig01a_random_field.png", dpi=150)
    plt.close(fig1a)

    ks, E0, Es_mes, Es_th = compute_spectra(vels=vels, k_max=K_MAX, T=T)
    fig1b = plot_spectra(ks=ks, E0=E0, Es_mes=Es_mes, Es_th=Es_th, nus=NUS)
    fig1b.savefig(FIG_DIR / "fig01b_spectra.png", dpi=150)
    plt.close(fig1b)
