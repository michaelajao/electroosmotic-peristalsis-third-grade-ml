"""Reference solver for the reduced boundary-value problem across the channel.

The boundary-value problem integrates exactly to nested quadratures plus one
scalar root-find, so no shooting is needed:

* momentum: with q = (r+k)^2 S_rx and p = q'/(r+k), the momentum equation
  reads p' = -U F(r). With the compliant-wall condition at r = -h this
  integrates exactly to p(r) = sigma k L - U m^2 (r+k) Psi(r), so q is known
  up to one constant q0.
* S = psi'' - psi'/(r+k) solves the cubic S + 2 beta S^3 = q/(r+k)^2.
  Since (psi'/(r+k))' = S/(r+k), the no-slip conditions psi'(+-h) = 0 reduce
  to  int_{-h}^{h} S/(r+k) dr = 0,  a monotone equation for q0.
* energy: ((r+k) theta')' = -Br (r+k) S S_rx, integrated twice.
* concentration: L[phi] = -Sc Sr L[theta] with L[f] = f'' + f'/(r+k), so
  phi = (1 + Sc Sr) g(r) - Sc Sr theta, where g = ln((k+h)/(k+r))/ln((k+h)/(k-h)).
"""

from __future__ import annotations

from dataclasses import asdict, dataclass, replace

import numpy as np
from scipy.integrate import cumulative_simpson, simpson
from scipy.optimize import brentq

from .edl import eo_pressure, psi_edl

PI = np.pi


@dataclass(frozen=True)
class Params:
    """Dimensionless parameters. The defaults are the base case of the study (beta aside)."""

    beta: float = 0.1  # third-grade (non-Newtonian) parameter
    k: float = 2.0  # curvature parameter
    U: float = 0.5  # Helmholtz-Smoluchowski velocity U_hs
    m: float = 0.5  # electro-osmotic parameter
    E1: float = 0.1  # wall tension parameter (E1 and E2 enter only as E1 + E2)
    E2: float = 0.07  # wall mass (inertia)
    E3: float = 0.2  # wall damping
    Br: float = 1.5  # Brinkman number
    Sc: float = 1.0  # Schmidt number
    Sr: float = 0.2  # Soret number
    sigma: float = 0.1  # amplitude ratio
    xi1: float = 0.1  # zeta potential, lower wall
    xi2: float = 0.1  # zeta potential, upper wall
    x: float = 0.2  # axial position
    t: float = 0.1  # time

    def with_(self, **kw) -> Params:
        return replace(self, **kw)

    def as_dict(self) -> dict:
        return asdict(self)


@dataclass
class Solution:
    params: Params
    r: np.ndarray
    psi: np.ndarray  # stream function, psi(0) = 0
    u: np.ndarray  # axial velocity  u = psi'
    theta: np.ndarray  # temperature
    phi: np.ndarray  # concentration
    S: np.ndarray  # psi'' - psi'/(r+k)
    Srx: np.ndarray  # third-grade shear stress
    dtheta: np.ndarray  # theta'
    Psi: np.ndarray  # EDL potential
    h: float
    flow_rate: float  # psi(h) - psi(-h)

    def heat_transfer_Z(self) -> float:
        """Z = eta_x * theta'(eta) at the upper wall."""
        p = self.params
        eta_x = 2 * PI * p.sigma * np.cos(2 * PI * (p.x - p.t))
        return float(eta_x * self.dtheta[-1])

    def on_grid(self, eta: np.ndarray) -> dict[str, np.ndarray]:
        """Fields at normalised positions eta = r/h in [-1, 1]."""
        rr = np.asarray(eta) * self.h
        return {
            name: np.interp(rr, self.r, getattr(self, name))
            for name in ("u", "theta", "phi", "psi")
        }


def wall(p: Params) -> tuple[float, float, float]:
    """Wall position h, slope eta_x and the compliant-wall operator L."""
    s = 2 * PI * (p.x - p.t)
    h = 1 + p.sigma * np.sin(s)
    eta_x = 2 * PI * p.sigma * np.cos(s)
    L = (p.E1 + p.E2) * (-8 * PI**3 * np.cos(s)) + p.E3 * (4 * PI**2 * np.sin(s))
    return h, eta_x, L


def invert_stress(T: np.ndarray, beta: float) -> np.ndarray:
    """Real root S of S + 2 beta S^3 = T (unique and increasing for beta >= 0)."""
    T = np.asarray(T, dtype=float)
    if beta <= 0:
        return T.copy()
    a = 2.0 * beta
    # Hyperbolic form of the single real root of S^3 + S/a - T/a = 0. Unlike
    # Cardano's formula it does not cancel catastrophically as beta -> 0.
    c = np.sqrt(3.0 * a)
    S = (2.0 / c) * np.sinh(np.arcsinh(1.5 * c * T) / 3.0)
    for _ in range(2):  # Newton polish
        S = S - (S + a * S**3 - T) / (1 + 3 * a * S**2)
    return S


def _cum(y, r):
    return cumulative_simpson(y, x=r, initial=0.0)


def solve(p: Params, n: int = 2001) -> Solution:
    if not p.k > 1 + abs(p.sigma):
        raise ValueError("curvature parameter k must exceed the wall height")
    h, _, L = wall(p)
    r = np.linspace(-h, h, n)
    rk = r + p.k
    args = (h, p.k, p.m, p.xi1, p.xi2)

    # First integral of the momentum equation with the compliant-wall condition at r = -h. The
    # electro-osmotic term integrates exactly, int_{-h}^r F = m^2[(r+k) Psi(r) - (k-h) Psi(-h)], and
    # its lower limit cancels the wall value, so p(r) = sigma k L - U m^2 (r+k) Psi(r).
    p_r = p.sigma * p.k * L - p.U * eo_pressure(r, *args)
    Q = _cum(rk * p_r, r)

    def S_of(q0):
        return invert_stress((q0 + Q) / rk**2, p.beta)

    def resid(q0):
        return simpson(S_of(q0) / rk, x=r)

    lo, hi = -1.0, 1.0
    while resid(lo) > 0:
        lo *= 2
    while resid(hi) < 0:
        hi *= 2
    q0 = brentq(resid, lo, hi, xtol=1e-14, rtol=1e-14, maxiter=200)

    S = S_of(q0)
    Srx = (q0 + Q) / rk**2
    u = rk * _cum(S / rk, r)
    u[0] = 0.0
    psi = _cum(u, r)
    psi -= np.interp(0.0, r, psi)

    J = _cum(rk * S * Srx, r)
    logratio = np.log((p.k + h) / (p.k - h))
    c1 = (-1.0 + p.Br * simpson(J / rk, x=r)) / logratio
    dtheta = (c1 - p.Br * J) / rk
    theta = 1.0 + _cum(dtheta, r)

    g = np.log((p.k + h) / rk) / logratio
    a = p.Sc * p.Sr
    phi = (1 + a) * g - a * theta

    return Solution(
        params=p,
        r=r,
        psi=psi,
        u=u,
        theta=theta,
        phi=phi,
        S=S,
        Srx=Srx,
        dtheta=dtheta,
        Psi=psi_edl(r, *args),
        h=h,
        flow_rate=float(psi[-1] - psi[0]),
    )
