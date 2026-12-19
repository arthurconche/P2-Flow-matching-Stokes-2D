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
K_MAX = 8.
T = 1.
NUS = [0.01, 0.05, 0.2]
SEED = 42
rng = default_rng(seed=SEED)

def compute_fields(N, beta, k_max, nus:list, T, rng):
    psi = random_stream_function(N=N, beta=beta, k_max=k_max, rng=rng)
    vel0 = velocity_from_stream(psi=psi)
    vels = {}
    vels[0] = vel0
    for nu in nus:
        vels[nu] = stokes_evolve(vel=vel0, nu=nu, T=T)
    
    return vels

def plot_fields(vels:dict):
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


if __name__ == "__main__":
    FIG_DIR = CODE_DIR / "figures"
    FIG_DIR.mkdir(exist_ok=True)

    vels = compute_fields(N=N, beta=BETA, k_max=K_MAX, nus=NUS, T=T, rng=rng)
    fig1a = plot_fields(vels)
    fig1a.savefig(FIG_DIR / "fig01a_random_field.png", dpi=150)
    plt.close(fig1a)
