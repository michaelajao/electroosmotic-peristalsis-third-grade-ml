"""Electric double layer potential and the electro-osmotic forcing terms.

The potential is the solution of the Debye-Hueckel (linearised) Poisson-Boltzmann equation,

    (1/(k+r)) d/dr[(k+r) dPsi/dr] = m^2 Psi,   Psi(-h) = xi1,  Psi(h) = xi2,

a combination of I0(m(k+r)) and K0(m(k+r)). `psi_edl` and the two forcing terms are written with
Bessel functions of imaginary argument, of which the real part is taken.
"""

from __future__ import annotations

import numpy as np
from scipy.special import iv, yv


def _Y(n, z):
    return yv(n, z)


def _I(n, z):
    return iv(n, z)


def psi_edl(r, h, k, m, xi1, xi2):
    """Electric potential Psi(r), in its I/Y form (real part)."""
    r = np.asarray(r, dtype=float)
    z = m * (k + r)
    zp = (h + k) * m
    zm = (h - k) * m
    num = (_I(0, z) * _Y(0, -1j * zp) - _I(0, zp) * _Y(0, -1j * z)) * xi1 + (
        -_I(0, z) * _Y(0, 1j * zm) + _I(0, zm) * _Y(0, -1j * z)
    ) * xi2
    den = -_I(0, zp) * _Y(0, 1j * zm) + _I(0, zm) * _Y(0, -1j * zp)
    return np.real(num / den)


def wall_forcing_G(r, h, k, m, xi1, xi2):
    """Electro-osmotic term in the compliant-wall condition.

    Algebraically G = m^2 Psi = (1/(k+r)) d/dr[(k+r) Psi'].
    """
    r = np.asarray(r, dtype=float)
    z = m * (k + r)
    zp = (h + k) * m
    zm = (h - k) * m
    num = m**2 * (
        _I(0, zp) * _Y(0, -1j * z) * xi1
        - _I(0, zm) * _Y(0, -1j * z) * xi2
        + _I(0, z) * (-_Y(0, -1j * zp) * xi1 + _Y(0, 1j * zm) * xi2)
    )
    den = _I(0, zp) * _Y(0, 1j * zm) - _I(0, zm) * _Y(0, -1j * zp)
    return np.real(num / den)


def momentum_forcing_F(r, h, k, m, xi1, xi2):
    """Electro-osmotic body force of the momentum equation, F = d^2/dr^2 [(r+k) Psi']."""
    r = np.asarray(r, dtype=float)
    z = m * (k + r)
    zp = (h + k) * m
    zm = (h - k) * m
    a1 = (
        (2 + z**2) * _I(1, z) * _Y(0, -1j * zp)
        + z * _I(2, z) * _Y(0, -1j * zp)
        + _I(0, zp) * (-1j * (2 + z**2) * _Y(1, -1j * z) + z * _Y(2, -1j * z))
    )
    a2 = (
        -(2 + z**2) * _I(1, z) * _Y(0, 1j * zm)
        - z * _I(2, z) * _Y(0, 1j * zm)
        + _I(0, zm) * (1j * (2 + z**2) * _Y(1, -1j * z) - z * _Y(2, -1j * z))
    )
    den = (k + r) * (-_I(0, zp) * _Y(0, 1j * zm) + _I(0, zm) * _Y(0, -1j * zp))
    return np.real(m * (a1 * xi1 + a2 * xi2) / den)
