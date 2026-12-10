"""Sobol global sensitivity indices of the scalar quantities.

run: Estimate first-order (Saltelli 2010), total (Jansen 1999) and selected closed second-order
     indices with percentile bootstrap intervals, on the scalar surrogate (mean of its seeds) and
     directly on the reference solver with fewer samples.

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


def second_order(fA, fB, fABij, S1, i, others):
    """Closed second-order indices S_ij = V[E(Y | mu_i, mu_j)]/V - S_i - S_j, (q, len(others)).

    fABij: (len(others), q, n), where fABij[c] = f(A with columns i and others[c] taken from B).
    """
    var = np.var(np.concatenate([fA, fB], axis=1), axis=1)
    closed = np.mean(fB[None] * (fABij - fA[None]), axis=2) / var[None]  # (pairs, q)
    return (closed - S1[:, i][None] - S1[:, others].T).T


def estimate(fn, n: int, seed: int, tag: str, n_boot: int, quantities: list[str],
             pairs_of: list[str] = ()) -> dict:
    """Indices and bootstrap intervals of every quantity from n base samples of fn.

    pairs_of: parameters whose closed second-order indices with every other parameter are estimated,
    with one extra sample matrix per pair. The extra matrices come after the first-order design, so
    the first-order and total indices do not depend on this choice.
    """
    d = len(NAMES)
    # A and B are the two halves of one scrambled Sobol sequence in 2d dimensions.
    z = qmc.Sobol(2 * d, scramble=True, seed=seed).random(n)
    A, B = z[:, :d], z[:, d:]
    mats = [A, B]
    for i in range(d):
        Ai = A.copy()
        Ai[:, i] = B[:, i]
        mats.append(Ai)
    pairs = []  # (i, others) for each parameter in pairs_of
    for name in pairs_of:
        i = NAMES.index(name)
        others = [j for j in range(d) if j != i]
        for j in others:
            Aij = A.copy()
            Aij[:, [i, j]] = B[:, [i, j]]
            mats.append(Aij)
        pairs.append((i, others))
    t0 = time.perf_counter()
    Y = fn(np.concatenate(mats).T)  # (q, n_matrices n) in one call
    secs = time.perf_counter() - t0
    fA, fB = Y[:, :n], Y[:, n:2 * n]
    fAB = np.stack([Y[:, (2 + i) * n:(3 + i) * n] for i in range(d)])
    blocks, start = [], 2 + d
    for _, others in pairs:
        blocks.append(np.stack([Y[:, (start + c) * n:(start + c + 1) * n] for c in range(len(others))]))
        start += len(others)

    def all_indices(idx):
        s1, st = indices(fA[:, idx], fB[:, idx], fAB[:, :, idx])
        s2 = [second_order(fA[:, idx], fB[:, idx], b[:, :, idx], s1, i, others)
              for (i, others), b in zip(pairs, blocks)]
        return s1, st, s2

    S1, ST, S2 = all_indices(np.arange(n))
    # Percentile bootstrap over the n base samples (the rows of every sample matrix together).
    rng = np.random.default_rng(seed + 1)
    boot = [all_indices(rng.integers(0, n, n)) for _ in range(n_boot)]
    bS1, bST = np.array([b[0] for b in boot]), np.array([b[1] for b in boot])
    out = {"tag": tag, "n_base": n, "n_evals": n * len(mats), "seconds": secs, "inputs": NAMES,
           "estimators": "S1: Saltelli 2010; ST: Jansen 1999; S2: closed index minus S_i and S_j; "
                         "95% percentile bootstrap", "n_boot": n_boot}
    for j, q in enumerate(quantities):
        out[q] = {"S1": S1[j].tolist(), "ST": ST[j].tolist(),
                  "S1_ci": np.percentile(bS1[:, j], [2.5, 97.5], axis=0).tolist(),
                  "ST_ci": np.percentile(bST[:, j], [2.5, 97.5], axis=0).tolist()}
        for p, (i, others) in enumerate(pairs):
            b2 = np.array([b[2][p][j] for b in boot])
            out[q][f"S2_{NAMES[i]}"] = {NAMES[o]: float(S2[p][j, c]) for c, o in enumerate(others)}
            out[q][f"S2_{NAMES[i]}_ci"] = {NAMES[o]: np.percentile(b2[:, c], [2.5, 97.5]).tolist()
                                           for c, o in enumerate(others)}
    return out


def cmd_run(argv):
    """Indices on the surrogate, then on the solver, and how far the two disagree."""
    args = config_parser("Sobol indices on the surrogate and on the solver.").parse_args(argv)
    cfg = load_config("sensitivity", args.set)
    qs = cfg["quantities"]
    qidx = [SCALARS.index(q) for q in qs]
    pairs_of = cfg.get("second_order", [])
    sur = estimate(surrogate_fn(cfg["surrogate"]["seeds"], qidx), 2 ** cfg["surrogate"]["log2_n"],
                   cfg["seed"], "surrogate", cfg["n_boot"], qs, pairs_of)
    store("sensitivity/sobol_surrogate.json", sur)
    print("surrogate done", sur["seconds"], flush=True)
    sol = estimate(solver_fn(cfg["solver"]["workers"], qidx), 2 ** cfg["solver"]["log2_n"],
                   cfg["seed"], "solver", cfg["n_boot"], qs, pairs_of)
    store("sensitivity/sobol_solver.json", sol)
    print("solver done", sol["seconds"], flush=True)
    for q in qs:
        a, b = np.array(sur[q]["ST"]), np.array(sol[q]["ST"])
        top = [NAMES[i] for i in np.argsort(-b)[:4]]
        print(f"{q:10s} max|dST| {np.abs(a - b).max():.3f}  top(solver) {top}")


if __name__ == "__main__":
    run_commands({"run": cmd_run}, description=__doc__)
