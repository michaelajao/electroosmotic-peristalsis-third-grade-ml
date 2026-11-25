import numpy as np
import pytest
from scipy.integrate import solve_bvp
from scipy.special import i0, k0

from peristalsis_ml.physics.edl import momentum_forcing_F, psi_edl, wall_forcing_G
from peristalsis_ml.physics.solver import Params, invert_stress, solve, wall


def psi_edl_real(r, h, k, m, xi1, xi2):
    """The electric potential written with real modified Bessel functions I0 and K0."""
    a, b = m * (k - h), m * (k + h)
    z = m * (k + r)
    det = i0(a) * k0(b) - i0(b) * k0(a)
    A = (xi1 * k0(b) - xi2 * k0(a)) / det
    B = (xi2 * i0(a) - xi1 * i0(b)) / det
    return A * i0(z) + B * k0(z)


def collocation_solution(p: Params, r: np.ndarray) -> np.ndarray:
    """Independent solution of the full boundary-value problem as a first-order system with solve_bvp.

    Unknowns: u, q = (r+k)^2 S_rx, p = q'/(r+k), theta, (r+k) theta', phi, (r+k) phi'.
    """
    h, _, L = wall(p)
    args = (h, p.k, p.m, p.xi1, p.xi2)
    p_wall = p.sigma * p.k * L - p.U * (p.k - h) * float(wall_forcing_G(-h, *args))

    def rhs(x, y):
        u, q, pr, _th, w, _ph, v = y
        rk = x + p.k
        Srx = q / rk**2
        S = invert_stress(Srx, p.beta)
        heat = -p.Br * rk * S * Srx
        return np.vstack([S + u / rk, rk * pr, -p.U * momentum_forcing_F(x, *args),
                          w / rk, heat, v / rk, -p.Sc * p.Sr * heat])

    def bc(ya, yb):
        return np.array([ya[0], yb[0], ya[2] - p_wall, ya[3] - 1, yb[3], ya[5] - 1, yb[5]])

    x = np.linspace(-h, h, 201)
    y0 = np.zeros((7, x.size))
    y0[3] = y0[5] = (h - x) / (2 * h)
    res = solve_bvp(rhs, bc, x, y0, tol=1e-9, max_nodes=200000)
    assert res.success, res.message
    return res.sol(r)


@pytest.mark.parametrize("kw", [{"beta": 0.1}, {"beta": 0.7}, {"beta": 0.5, "U": 60.0, "Br": 1.5, "m": 0.5},
                                {"beta": 0.0, "k": 15.0, "U": 20.0, "m": 0.8, "Sr": 0.4}])
def test_agrees_with_collocation_solution(kw):
    p = Params(**kw)
    s = solve(p, n=4001)
    y = collocation_solution(p, s.r)
    for name, row in (("u", 0), ("theta", 3), ("phi", 5)):
        err = np.abs(getattr(s, name) - y[row]).max()
        assert err < 1e-6, (name, err)


def test_boundary_conditions():
    s = solve(Params(beta=0.4, U=-0.5, k=3.0))
    assert abs(s.u[0]) < 1e-10 and abs(s.u[-1]) < 1e-8
    assert s.theta[0] == pytest.approx(1.0) and abs(s.theta[-1]) < 1e-8
    assert s.phi[0] == pytest.approx(1.0) and abs(s.phi[-1]) < 1e-8
    assert abs(np.interp(0.0, s.r, s.psi)) < 1e-12


def test_concentration_without_soret_is_log_profile():
    s = solve(Params(Sr=0.0, beta=0.3))
    p, h = s.params, s.h
    g = np.log((p.k + h) / (s.r + p.k)) / np.log((p.k + h) / (p.k - h))
    assert np.abs(s.phi - g).max() < 1e-12


def test_soret_identity():
    # L[phi + Sc Sr theta] = 0  =>  phi + Sc Sr theta is a log profile
    s = solve(Params(Sr=0.4, Sc=1.3))
    p, h = s.params, s.h
    w = s.phi + p.Sc * p.Sr * s.theta
    g = np.log((p.k + h) / (s.r + p.k)) / np.log((p.k + h) / (p.k - h))
    assert np.abs(w - (1 + p.Sc * p.Sr) * g).max() < 1e-12


def test_cubic_inversion():
    T = np.linspace(-50, 50, 1001)
    for b in (0.0, 1e-6, 0.3, 5.0):
        S = invert_stress(T, b)
        assert np.abs(S + 2 * b * S**3 - T).max() < 1e-9


def test_edl_potential_forms_agree_and_satisfy_ode():
    h, k, m = 1.05, 2.5, 0.8
    r = np.linspace(-h, h, 20001)
    a = psi_edl(r, h, k, m, 0.1, 0.3)
    b = psi_edl_real(r, h, k, m, 0.1, 0.3)
    assert np.abs(a - b).max() < 1e-12
    assert a[0] == pytest.approx(0.1) and a[-1] == pytest.approx(0.3)
    d1 = np.gradient(b, r)
    lhs = np.gradient((k + r) * d1, r) / (k + r)
    assert np.abs(lhs[50:-50] - m**2 * b[50:-50]).max() < 1e-5
    # G = m^2 Psi, F = d^2/dr^2 [(r+k) Psi']
    assert np.allclose(wall_forcing_G(r, h, k, m, 0.1, 0.3), m**2 * b)
    F = momentum_forcing_F(r, h, k, m, 0.1, 0.3)
    d2 = np.gradient(np.gradient((k + r) * d1, r), r)
    rel = np.abs(F[100:-100] - d2[100:-100]) / np.abs(F[100:-100]).max()
    assert rel.max() < 2e-3  # limited by triple finite differencing


def test_grid_convergence():
    p = Params(beta=0.5, U=-20.0)
    a, b = solve(p, n=1001), solve(p, n=4001)
    assert abs(a.u.max() - b.u.max()) < 1e-6
    assert abs(a.theta.max() - b.theta.max()) < 1e-6
