# Physics-constrained flow matching for 2D Stokes flows

Work in progress (December 2026).

**Question.** Can a conditional generative model (flow matching) produce 2D velocity fields that respect the physics of the data it was trained on: zero divergence and the exact energy spectrum of the unsteady Stokes equation, for viscosities it has seen and for viscosities outside its training range?

**Setting.** Periodic 2D velocity fields $u = (u, v)$ on $[0, 2\pi)^2$, evolved by the unsteady Stokes equation $\partial_t u = \nu \Delta u$, $\nabla \cdot u = 0$. In Fourier, each mode is multiplied by $e^{-\nu |k|^2 T}$: the solver is exact, and the energy spectrum at time $T$ is known in closed form.

**What is measured.**
- Divergence of generated fields (is the constraint learned?).
- Energy spectrum of generated fields against the exact law.
- Interpolation vs extrapolation in $\nu$.
- Constraint by architecture (generate the stream function) vs by loss (penalise the divergence).

## Structure
- `code/src/data.py`: random divergence-free fields and exact Stokes solver
- `code/src/models.py`: conditional flow matching (velocity or stream-function output)
- `code/src/eval.py`: divergence, energy spectrum, comparison with theory
- `code/experiments/`: one script per experiment, figures saved in `code/figures/`
- `code/tests/`: unit tests (divergence-free data, exact solver, spectrum)

## Run
```
pip install -r requirements.txt
pytest code/tests
python code/experiments/exp01_data_check.py
```

## Results
To be filled.
