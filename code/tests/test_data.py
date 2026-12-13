import sys
from pathlib import Path

CODE_DIR = Path(__file__).resolve().parents[1]
sys.path.append(str(CODE_DIR))

import numpy as np
from src.data import random_stream_function, velocity_from_stream, stokes_evolve
from src.eval import divergence, energy_spectrum, theoretical_spectrum_ratio


def test_initial_field_is_divergence_free():
    # draw psi, compute the velocity, check max |div u| is at machine precision
    pass


def test_stokes_preserves_divergence_free():
    pass


def test_stokes_spectrum_matches_theory():
    # E_T(k) / E_0(k) == exp(-2 nu k^2 T) for every shell with nonzero energy
    pass


def test_nu_zero_is_identity():
    pass
