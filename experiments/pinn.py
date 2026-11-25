"""Physics-informed networks, trained without solver data and scored against the solver.

cases:      One network per parameter case: two base cases (beta = 0.1 and 0.7 with the default
            parameters), a sweep over beta at k = 2 and 15, and a sweep over U_hs.
parametric: One network over (r/eta, beta, U_hs) at k = 2, scored on a grid of (beta, U_hs).

    python experiments/pinn.py cases
    python experiments/pinn.py parametric                              # focused sampling
    python experiments/pinn.py parametric --set parametric.sampling=uniform

Settings are in configs/pinn.yaml. Results go to results/pinn/: cases.json with predicted and
reference profiles in <case>.npz, and parametric.json (uniform) or parametric_focus.json (focused)
with the scores of every grid point in the matching _grid.csv and the weights in _k2.pt.
"""

from __future__ import annotations

import json
import time

import numpy as np
import pandas as pd
import torch
from utils import FIELDS, RESULTS, config_parser, load_config, run_commands

from peristalsis_ml.models.pinn import Problem, predict, train_parametric, train_pinn
from peristalsis_ml.physics.solver import Params, solve
from peristalsis_ml.results import store

OUT = RESULTS / "pinn"


def rel(a: np.ndarray, b: np.ndarray) -> float:
    """Relative L2 difference of one profile."""
    return float(np.linalg.norm(a - b) / max(np.linalg.norm(b), 1e-14))


def compare(P: np.ndarray, sol, eta: np.ndarray) -> dict:
    """Relative L2 and largest absolute error of each field against a solver solution."""
    f = sol.on_grid(eta)
    return {n: {"relL2": rel(P[:, i], f[n]), "maxabs": float(np.abs(P[:, i] - f[n]).max())}
            for i, n in enumerate(FIELDS)}


def case_list(cc: dict) -> list[tuple[str, Params]]:
    """(tag, parameters) of every single-case run."""
    ref = cc["reference"]
    jobs = [("base", Params(beta=b)) for b in cc["base_betas"]]
    jobs += [("beta", Params(beta=b, k=k, **ref)) for k in cc["beta_sweep_ks"] for b in cc["beta_sweep"]]
    jobs += [("uhs", Params(beta=0.5, k=2.0, **(ref | {"U": U}))) for U in cc["uhs_sweep"]]
    return jobs


def cmd_cases(argv):
    """Train one network per case and score it against the solver."""
    args = config_parser("Train and score the single-case PINNs.").parse_args(argv)
    cfg = load_config("pinn", args.set)
    torch.set_num_threads(cfg["cases"]["threads"])
    eta = np.linspace(-1, 1, cfg["eval_points"])
    OUT.mkdir(parents=True, exist_ok=True)
    rows = []
    for tag, p in case_list(cfg["cases"]):
        t0 = time.perf_counter()
        cc = cfg["cases"]
        model, loss, _ = train_pinn(Problem(p), n_col=cc["n_col"], adam_iters=cc["adam_iters"],
                                    lbfgs_iters=cc["lbfgs_iters"])
        secs = time.perf_counter() - t0
        P = predict(model, eta)
        sol = solve(p, n=cfg["reference_n"])
        # Serial cost of one ordinary solve (1001 points), to set the PINN's training time against.
        t1 = time.perf_counter()
        for _ in range(cfg["timing_repeats"]):
            solve(p, n=1001)
        solver_ms = (time.perf_counter() - t1) / cfg["timing_repeats"] * 1e3
        row = {"tag": tag, "beta": p.beta, "k": p.k, "U": p.U,
               "final_loss": loss, "train_seconds": secs, "solver_ms": solver_ms,
               "vs_solver": compare(P, sol, eta)}
        rows.append(row)
        np.savez(OUT / f"{tag}_k{p.k:g}_b{p.beta:g}_U{p.U:g}.npz", eta=eta, pinn=P,
                 solver=np.stack([sol.on_grid(eta)[n] for n in FIELDS], 1))
        print(json.dumps(row), flush=True)
        store("pinn/cases.json", rows)  # rewritten after every case, so a stopped run keeps its rows


def cmd_parametric(argv):
    """Train the parametric network once and score it over a (beta, U_hs) grid."""
    args = config_parser("Train and score the parametric PINN.").parse_args(argv)
    cfg = load_config("pinn", args.set)
    pc = cfg["parametric"]
    torch.set_num_threads(pc["threads"])
    focus = pc["sampling"] == "focus"
    tag = "parametric_focus" if focus else "parametric"
    opts = {"beta_focus": pc["beta_focus"], "U_curriculum": pc["U_curriculum"]} if focus else {}
    base = Params(beta=0.5, k=2.0, **cfg["cases"]["reference"])
    t0 = time.perf_counter()
    model, _, hist = train_parametric(base, n_col=pc["n_col"], adam_iters=pc["adam_iters"],
                                      lbfgs_iters=pc["lbfgs_iters"], verbose=True, **opts)
    secs = time.perf_counter() - t0
    OUT.mkdir(parents=True, exist_ok=True)
    torch.save(model.state_dict(), OUT / f"{tag}_k2.pt")
    eta = np.linspace(-1, 1, cfg["eval_points"])
    grid = []
    for b in np.linspace(0, 1, pc["grid_betas"]):
        for U in np.linspace(-10, 60, pc["grid_Us"]):
            P = predict(model, eta, beta=float(b), U=float(U))
            sol = solve(base.with_(beta=float(b), U=float(U)), n=cfg["reference_n"])
            grid.append({"beta": float(b), "U": float(U),
                         **{f"relL2_{n}": v["relL2"] for n, v in compare(P, sol, eta).items()}})
    df = pd.DataFrame(grid)
    res = {"train_seconds": secs, "history": hist, "n_eval": len(df), "options": opts,
           **{f"relL2_{n}": {"mean": float(df[f"relL2_{n}"].mean()), "median": float(df[f"relL2_{n}"].median()),
                             "max": float(df[f"relL2_{n}"].max())} for n in FIELDS}}
    df.to_csv(OUT / f"{tag}_grid.csv", index=False)
    store(f"pinn/{tag}.json", res)
    print(json.dumps(res, indent=1))


if __name__ == "__main__":
    run_commands({"cases": cmd_cases, "parametric": cmd_parametric}, description=__doc__)
