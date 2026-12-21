# Flow matching for 2D Stokes flows

A small side project I am doing during my M2 (MMAS, Université Paris Cité) to get hands-on with generative models for physical fields. Work in progress, December 2026.

## The idea

I want to train a conditional flow matching model on 2D velocity fields and check whether what it generates still respects the physics of the training data:

- the fields should be divergence-free ($\nabla \cdot u = 0$);
- their energy spectrum should follow the exact decay law of the unsteady Stokes equation;
- and ideally this should still hold for viscosities $\nu$ the model has not seen.

I chose the unsteady Stokes equation, $\partial_t u = \nu \Delta u$ on the periodic square $[0, 2\pi)^2$, on purpose: in Fourier space each mode is just multiplied by $e^{-\nu |k|^2 T}$, so the solver is exact and I know exactly what the model should produce. That makes it easy to tell whether an error comes from the model or from the data.

## What is done so far

**Data.** A random field is built from a stream function $\psi$, with random Fourier coefficients of amplitude $|k|^{-\beta}$ on the band $1 \le |k| \le k_{\max}$. Taking $u = \partial_y \psi$, $v = -\partial_x \psi$ makes it divergence-free by construction. It is then evolved to time $T$ with the exact spectral solver. All derivatives are computed spectrally (FFT).

**Checks.** Unit tests (`code/tests/`) cover the divergence of known fields, the exact decay of each Fourier mode, $\nu = 0$ giving the identity, Parseval for the energy spectrum, and the dataset (shapes, seed, divergence).

**Exp01: sanity check of the data.** One random field ($N = 64$, $\beta = 2$, $k_{\max} = 8$), evolved to $T = 1$ for three viscosities.

![Velocity fields](code/figures/fig01a_random_field.png)

Speed $|u|$ with the velocity arrows, on a common color scale. The small structures disappear first: high wavenumbers are damped much faster.

![Energy spectra](code/figures/fig01b_spectra.png)

Energy per shell $k$ at $t = 0$ (grey) and at $t = T$, measured vs theory $E_0(k)\, e^{-2\nu k^2 T}$. The agreement is good. The small gaps at large $k$ for $\nu = 0.2$ are not a bug: a shell groups modes with $|k|$ between $k - 0.5$ and $k + 0.5$, which do not decay at exactly the same rate, so the per-shell formula is only an approximation (the per-mode law is checked exactly in the tests).

## Next steps

- Conditional flow matching model (small U-Net, conditioned on $t$ and $\nu$), trained on a range of viscosities.
- Measure the divergence and the spectrum of generated fields, inside and outside the training range of $\nu$.
- Compare two ways of enforcing the constraint: generating the stream function (divergence-free by architecture) vs penalising the divergence in the loss.

## Structure

- `code/src/data.py`: random divergence-free fields, exact Stokes solver, dataset
- `code/src/eval.py`: divergence, relative divergence, energy spectrum
- `code/src/models.py`: flow matching (not written yet)
- `code/experiments/`: one script per experiment, figures in `code/figures/`
- `code/tests/`: unit tests

## Run

```
pip install -r requirements.txt
python code/tests/test_data.py
python code/experiments/exp01_data_check.py
```

## Use of AI

I used Claude (Anthropic) as a tutor and reviewer throughout this project.
I wrote the core code myself (`data.py`, `eval.py`, the tests and the Exp01 computations) and derived the exact Stokes solution.
Claude explained concepts I was less familiar with (spectral methods, stream functions), reviewed my code and pointed out bugs, it also wrote parts of the plotting style and the docstrings.
