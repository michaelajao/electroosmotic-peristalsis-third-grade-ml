"""Sobol global sensitivity indices of the scalar quantities.

run: Estimate first-order (Saltelli 2010) and total (Jansen 1999) indices with percentile
     bootstrap intervals, on the scalar surrogate (mean of its seeds) and directly on the reference
     solver with fewer samples.

    python experiments/sensitivity.py run

Settings are in configs/sensitivity.yaml. The inputs are uniform on the unit cube and mapped to
the parameter ranges of peristalsis_ml.data.generate.PARAM_RANGES (k log-uniform). Results go to
results/sensitivity/sobol.json under the keys "surrogate" and "solver".
"""

from __future__ import annotations

import time
from concurrent.futures import ProcessPoolExecutor

import numpy as np
import torch
from scipy.stats import qmc
from utils import RESULTS, config_parser, load_config, run_commands

from peristalsis_ml.data.generate import NAMES, SCALARS, solve_row, unit_to_params
from peristalsis_ml.models.surrogate import build
from peristalsis_ml.results import store


def surrogate_fn(seeds, qidx):
    """f(z) for the scalar surrogate: mean over its seeds of the selected scalars, (q, n)."""
    models = []
    for s in seeds:
        ck = torch.load(RESULTS / f"surrogate/scalar_s{s}.pt", weights_only=False)
        m = build("scalar", n_out=len(SCALARS))
        m.load_state_dict(ck["state"])
        m.eval()
        models.append((m, ck["mu"], ck["sd"]))

    def f(z):  # z: (d, n) on the unit cube
        x = torch.tensor(2 * z.T - 1, dtype=torch.float32)
        with torch.no_grad():
            preds = [m(x).numpy() * sd + mu for m, mu, sd in models]
        return np.mean(preds, 0)[:, qidx].T

    return f


def _solve_chunk(z):
    """Scalars of one chunk of unit-cube points, solved in a worker process."""
    return np.stack([solve_row(r)[1] for r in unit_to_params(z)])


def solver_fn(workers, qidx):
    """f(z) for the reference solver, spread over worker processes, (q, n)."""

    def f(z):
        chunks = np.array_split(z.T, workers * 8)
        with ProcessPoolExecutor(max_workers=workers) as ex:
            S = np.concatenate(list(ex.map(_solve_chunk, chunks)))
        return S[:, qidx].T

    return f


def indices(fA, fB, fAB):
    """Saltelli (2010) first-order and Jansen (1999) total indices, each (q, d).

    fA, fB: (q, n); fAB: (d, q, n), where fAB[i] = f(A with column i taken from B).
    """
    var = np.var(np.concatenate([fA, fB], axis=1), axis=1)  # (q,)
    S1 = np.mean(fB[None] * (fAB - fA[None]), axis=2) / var[None]  # (d, q)
    ST = 0.5 * np.mean((fA[None] - fAB) ** 2, axis=2) / var[None]
    return S1.T, ST.T


def estimate(fn, n: int, seed: int, tag: str, n_boot: int, quantities: list[str]) -> dict:
    """Indices and bootstrap intervals of every quantity from n base samples of fn."""
    d = len(NAMES)
    # A and B are the two halves of one scrambled Sobol sequence in 2d dimensions.
    z = qmc.Sobol(2 * d, scramble=True, seed=seed).random(n)
    A, B = z[:, :d], z[:, d:]
    ABs = []
    for i in range(d):
        Ai = A.copy()
        Ai[:, i] = B[:, i]
        ABs.append(Ai)
    t0 = time.perf_counter()
    Y = fn(np.concatenate([A, B, *ABs]).T)  # (q, (d + 2) n) in one call
    secs = time.perf_counter() - t0
    fA, fB = Y[:, :n], Y[:, n:2 * n]
    fAB = np.stack([Y[:, (2 + i) * n:(3 + i) * n] for i in range(d)])
    S1, ST = indices(fA, fB, fAB)
    # Percentile bootstrap over the n base samples (the rows of A, B and every AB_i together).
    rng = np.random.default_rng(seed + 1)
    bS1, bST = [], []
    for _ in range(n_boot):
        idx = rng.integers(0, n, n)
        s1, st = indices(fA[:, idx], fB[:, idx], fAB[:, :, idx])
        bS1.append(s1)
        bST.append(st)
    bS1, bST = np.array(bS1), np.array(bST)
    out = {"tag": tag, "n_base": n, "n_evals": n * (d + 2), "seconds": secs, "inputs": NAMES,
           "estimators": "S1: Saltelli 2010; ST: Jansen 1999; 95% percentile bootstrap", "n_boot": n_boot}
    for j, q in enumerate(quantities):
        out[q] = {"S1": S1[j].tolist(), "ST": ST[j].tolist(),
                  "S1_ci": np.percentile(bS1[:, j], [2.5, 97.5], axis=0).tolist(),
                  "ST_ci": np.percentile(bST[:, j], [2.5, 97.5], axis=0).tolist()}
    return out


def cmd_run(argv):
    """Indices on the surrogate, then on the solver, and how far the two disagree."""
    args = config_parser("Sobol indices on the surrogate and on the solver.").parse_args(argv)
    cfg = load_config("sensitivity", args.set)
    qs = cfg["quantities"]
    qidx = [SCALARS.index(q) for q in qs]
    sur = estimate(surrogate_fn(cfg["surrogate"]["seeds"], qidx), 2 ** cfg["surrogate"]["log2_n"],
                   cfg["seed"], "surrogate", cfg["n_boot"], qs)
    store("sensitivity/sobol_surrogate.json", sur)
    print("surrogate done", sur["seconds"], flush=True)
    sol = estimate(solver_fn(cfg["solver"]["workers"], qidx), 2 ** cfg["solver"]["log2_n"],
                   cfg["seed"], "solver", cfg["n_boot"], qs)
    store("sensitivity/sobol_solver.json", sol)
    print("solver done", sol["seconds"], flush=True)
    for q in qs:
        a, b = np.array(sur[q]["ST"]), np.array(sol[q]["ST"])
        top = [NAMES[i] for i in np.argsort(-b)[:4]]
        print(f"{q:10s} max|dST| {np.abs(a - b).max():.3f}  top(solver) {top}")


if __name__ == "__main__":
    run_commands({"run": cmd_run}, description=__doc__)
