"""Electric double layer potential and the electro-osmotic term of the momentum equation.

The potential is the solution of the Debye-Hueckel (linearised) Poisson-Boltzmann equation,

    (1/(k+r)) d/dr[(k+r) dPsi/dr] = m^2 Psi,   Psi(-h) = xi1,  Psi(h) = xi2,

namely Psi = A I0(m(k+r)) + B K0(m(k+r)) with real modified Bessel functions. Because of the same
relation, the electro-osmotic body force F = d^2/dr^2[(k+r) dPsi/dr] of the momentum equation
integrates in closed form, int F dr = m^2 (k+r) Psi, so the solver needs no quadrature of the
potential.
"""

from __future__ import annotations

import numpy as np
from scipy.special import i0, k0


def _coefficients(h, k, m, xi1, xi2):
    """A and B of Psi = A I0(m(k+r)) + B K0(m(k+r)) from the two wall potentials."""
    a, b = m * (k - h), m * (k + h)
    det = i0(a) * k0(b) - i0(b) * k0(a)
    A = (xi1 * k0(b) - xi2 * k0(a)) / det
    B = (xi2 * i0(a) - xi1 * i0(b)) / det
    return A, B


def psi_edl(r, h, k, m, xi1, xi2):
    """Electric potential Psi(r)."""
    z = m * (k + np.asarray(r, dtype=float))
    A, B = _coefficients(h, k, m, xi1, xi2)
    return A * i0(z) + B * k0(z)


def eo_pressure(r, h, k, m, xi1, xi2):
    """m^2 (k+r) Psi, so that p(r) = sigma k L - U_hs * eo_pressure(r) (the first integral)."""
    r = np.asarray(r, dtype=float)
    return m**2 * (k + r) * psi_edl(r, h, k, m, xi1, xi2)
