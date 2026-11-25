"""Training data from the reference solver.

Inputs are drawn with a scrambled Sobol sequence over the ranges in `PARAM_RANGES`,
which cover the values of the parametric study. Each sample stores the fields
u, theta, phi on a fixed grid of normalised positions eta = r/h in [-1, 1],
plus scalar quantities of interest. experiments/dataset.py runs it and saves the result.
"""

from __future__ import annotations

import time
from concurrent.futures import ProcessPoolExecutor

import numpy as np
from scipy.stats import qmc

from ..physics.solver import Params, solve

# name: (low, high, scale). "log" samples log-uniformly.
PARAM_RANGES: dict[str, tuple[float, float, str]] = {
    "beta": (0.0, 1.0, "lin"),
    "k": (2.0, 15.0, "log"),  # the two curvature levels of the parametric study are k = 2 and 15
    "U": (-10.0, 60.0, "lin"),
    # m is 0.5 in the parametric figures. Above m ~ 1, at large k and U_hs, the electro-osmotic
    # forcing dominates and theta exceeds 10^3, outside the regime the lubrication model describes.
    "m": (0.25, 1.0, "lin"),
    "E1": (0.04, 0.12, "lin"),
    "E2": (0.02, 0.12, "lin"),
    "E3": (0.001, 0.25, "lin"),
    "Br": (0.5, 2.6, "lin"),
    "Sc": (0.1, 1.6, "lin"),
    "Sr": (0.0, 0.4, "lin"),
}
# The wave phase x - t is held at 0.1 (x = 0.2, t = 0.1), the station of every profile
# in the parametric study. Sweeping it over a full wavelength drives the
# compliant-wall term sigma*L to values where theta exceeds 10^3, far outside the
# lubrication regime the model is meant for.
PHASE = 0.1
NAMES = list(PARAM_RANGES)
N_ETA = 64
ETA = np.linspace(-1.0, 1.0, N_ETA)
SCALARS = ["u_max", "theta_max", "phi_min", "flow_rate", "Z", "wall_shear_lower", "wall_shear_upper"]


def unit_to_params(z: np.ndarray) -> np.ndarray:
    """Map points of the unit cube to physical parameter values."""
    out = np.empty_like(z)
    for j, name in enumerate(NAMES):
        lo, hi, scale = PARAM_RANGES[name]
        if scale == "log":
            out[:, j] = np.exp(np.log(lo) + z[:, j] * (np.log(hi) - np.log(lo)))
        else:
            out[:, j] = lo + z[:, j] * (hi - lo)
    return out


def params_from_row(row: np.ndarray) -> Params:
    d = dict(zip(NAMES, row))
    return Params(x=0.1 + PHASE, t=0.1, **d)


def solve_row(row: np.ndarray):
    p = params_from_row(row)
    try:
        s = solve(p, n=1001)
    except Exception:  # noqa: BLE001 - a failed sample is recorded as NaN
        return np.full((3, N_ETA), np.nan), np.full(len(SCALARS), np.nan)
    f = s.on_grid(ETA)
    fields = np.stack([f["u"], f["theta"], f["phi"]])
    du = np.gradient(s.u, s.r)
    scal = np.array(
        [
            s.u.max(),
            s.theta.max(),
            s.phi.min(),
            s.flow_rate,
            s.heat_transfer_Z(),
            du[0],
            du[-1],
        ]
    )
    return fields, scal


def _work(rows):
    out = [solve_row(r) for r in rows]
    return np.stack([o[0] for o in out]), np.stack([o[1] for o in out])


def generate(n: int, seed: int, workers: int = 8):
    sampler = qmc.Sobol(d=len(NAMES), scramble=True, seed=seed)
    z = sampler.random(n)
    X = unit_to_params(z)
    chunks = np.array_split(X, max(1, workers * 8))
    t0 = time.perf_counter()
    with ProcessPoolExecutor(max_workers=workers) as ex:
        res = list(ex.map(_work, chunks))
    Y = np.concatenate([r[0] for r in res])
    S = np.concatenate([r[1] for r in res])
    return X, z, Y, S, time.perf_counter() - t0
