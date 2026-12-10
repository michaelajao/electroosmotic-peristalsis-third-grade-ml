"""Train and evaluate the neural surrogates and the classical baselines.

train:     Train one surrogate (pointwise MLP, DeepONet or the scalar MLP) for one seed and score it
           on the independent test set.
baselines: Fit a cubic ridge polynomial and gradient-boosted trees to the scalar quantities.

    python experiments/surrogate.py train --model deeponet --seed 0
    python experiments/surrogate.py train --model mlp --seed 1
    python experiments/surrogate.py train --model scalar --seed 2
    python experiments/surrogate.py train --model deeponet --seed 0 --holdout beta   # extrapolation (also U, beta-low)
    python experiments/surrogate.py baselines

Settings are in configs/surrogate.yaml. Metrics go to results/surrogate/metrics.json under the run
tag (e.g. "deeponet_s0"), the weights to results/surrogate/<tag>.pt and the test predictions of the
field models to results/surrogate/<tag>_test_pred.npy.
"""

from __future__ import annotations

import json
import time

import numpy as np
import torch
from utils import (
    FIELDS,
    RESULTS,
    config_parser,
    device_name,
    load_config,
    load_dataset,
    pick_device,
    r2,
    rel_l2,
    run_commands,
    seed_everything,
)

from peristalsis_ml.data.generate import PHASE
from peristalsis_ml.models.layers import count_parameters
from peristalsis_ml.models.surrogate import build
from peristalsis_ml.results import store

OUT = RESULTS / "surrogate"
SIGMA = 0.1  # wave amplitude ratio of every sample, used to rebuild the wall position


def cpu_state(model) -> dict:
    """Checkpoint as CPU tensors so that CPU-only environments can load it."""
    return {k: v.detach().cpu() for k, v in model.state_dict().items()}


def split(n: int, seed: int, val_frac: float):
    """Random training/validation split of the pool, redrawn for every seed."""
    idx = np.random.default_rng(seed).permutation(n)
    nv = int(val_frac * n)
    return idx[nv:], idx[:nv]


def holdout_mask(Z: np.ndarray, names, which: str, band: float) -> np.ndarray:
    """Samples in the top (or, for "<name>-low", the bottom) of the range of one parameter, which an
    extrapolation run never sees."""
    if which.endswith("-low"):
        return Z[:, list(names).index(which[:-4])] < 1 - band
    return Z[:, list(names).index(which)] > band


def scalars_from_fields(F: np.ndarray, eta: np.ndarray) -> np.ndarray:
    """u_max, theta_max, phi_min and the flow rate computed from profiles on the r/eta grid."""
    h = 1 + SIGMA * np.sin(2 * np.pi * PHASE)  # wall position at the stored wave phase
    u, th, ph = F[..., 0], F[..., 1], F[..., 2]
    q = np.trapezoid(u, eta, axis=1) * h  # the grid is in r/eta, so scale back to r
    return np.stack([u.max(1), th.max(1), ph.min(1), q], 1)


def one_cycle(model, cfg: dict, n_train: int):
    """AdamW with a one-cycle learning-rate schedule over the whole run."""
    opt = torch.optim.AdamW(model.parameters(), lr=cfg["lr"], weight_decay=cfg["weight_decay"])
    steps = cfg["epochs"] * int(np.ceil(n_train / cfg["batch"]))
    sched = torch.optim.lr_scheduler.OneCycleLR(opt, max_lr=cfg["lr"], total_steps=steps, pct_start=cfg["pct_start"])
    return opt, sched


def train_field(name: str, seed: int, holdout: str | None, cfg: dict) -> None:
    """Train the pointwise MLP or the DeepONet on the profiles and score it on the test set."""
    dev, tc = pick_device(cfg["device"]), cfg["field"]
    seed_everything(seed)
    tr, te = load_dataset("train"), load_dataset("test")
    names = list(tr["names"])
    # Inputs are the unit-cube coordinates scaled to [-1, 1]; outputs are (B, N, 3) profiles.
    Xin, Y = 2 * tr["Z"] - 1, np.transpose(tr["Y"], (0, 2, 1))
    Xte, Yte = 2 * te["Z"] - 1, np.transpose(te["Y"], (0, 2, 1))
    if holdout:
        # Train without the band and test only inside it.
        keep = ~holdout_mask(tr["Z"], names, holdout, cfg["holdout_band"])
        Xin, Y = Xin[keep], Y[keep]
        sel = holdout_mask(te["Z"], names, holdout, cfg["holdout_band"])
        Xte, Yte = Xte[sel], Yte[sel]
    itr, iva = split(len(Xin), seed, cfg["val_frac"])
    eta = torch.tensor(tr["eta"], dtype=torch.float32, device=dev)
    # Each field is divided by its training standard deviation, so the three terms weigh equally.
    scale = torch.tensor(Y[itr].reshape(-1, 3).std(0), dtype=torch.float32, device=dev)

    model = build(name).to(dev)
    opt, sched = one_cycle(model, tc, len(itr))
    Xt = torch.tensor(Xin, dtype=torch.float32, device=dev)
    Yt = torch.tensor(Y, dtype=torch.float32, device=dev)

    def evaluate(Xe):
        """Predictions in batches of 1024 parameter vectors, as a NumPy array."""
        model.eval()
        with torch.no_grad():
            P = torch.cat([model(torch.tensor(Xe[i : i + 1024], dtype=torch.float32, device=dev), eta)
                           for i in range(0, len(Xe), 1024)]).cpu().numpy()
        model.train()
        return P

    best, best_state, hist = np.inf, None, []
    t0 = time.perf_counter()
    for ep in range(tc["epochs"]):
        perm = torch.tensor(np.random.permutation(itr), device=dev)
        tot = 0.0
        for i in range(0, len(perm), tc["batch"]):
            b = perm[i : i + tc["batch"]]
            loss = (((model(Xt[b], eta) - Yt[b]) / scale) ** 2).mean()
            opt.zero_grad(set_to_none=True)
            loss.backward()
            opt.step()
            sched.step()
            tot += loss.item() * len(b)
        if (ep + 1) % tc["eval_every"] == 0 or ep == tc["epochs"] - 1:
            # Keep the weights with the lowest mean relative error on the validation cases.
            Pv = evaluate(Xin[iva])
            v = float(np.mean([rel_l2(Pv[..., c], Y[iva][..., c]).mean() for c in range(3)]))
            hist.append((ep + 1, tot / len(itr), v))
            if v < best:
                best, best_state = v, {k: x.clone() for k, x in model.state_dict().items()}
            print(f"ep {ep + 1:4d} train {tot / len(itr):.3e} val relL2 {v:.3e}", flush=True)
    train_secs = time.perf_counter() - t0
    model.load_state_dict(best_state)

    evaluate(Xte[:1024])  # warm-up (CUDA kernels, allocator) before timing
    if dev.type == "cuda":
        torch.cuda.synchronize()
    t1 = time.perf_counter()
    P = evaluate(Xte)
    infer_ms = (time.perf_counter() - t1) / len(Xte) * 1e3
    res = {"model": name, "seed": seed, "holdout": holdout, "n_params": count_parameters(model),
           "n_train": len(itr), "n_val": len(iva), "n_test": len(Xte),
           "train_seconds": train_secs, "inference_ms_per_sample": infer_ms, "device": device_name(dev),
           "epochs": tc["epochs"], "history": hist}
    for c, f in enumerate(FIELDS):
        e = rel_l2(P[..., c], Yte[..., c])
        res[f"relL2_{f}"] = {"mean": float(e.mean()), "median": float(np.median(e)),
                             "p95": float(np.percentile(e, 95)), "max": float(e.max())}
        res[f"maxabs_{f}"] = float(np.abs(P[..., c] - Yte[..., c]).max())
        res[f"R2_{f}"] = r2(P[..., c], Yte[..., c])
    # Scalars recomputed from the predicted profiles, against the same from the solver profiles.
    sp, st = scalars_from_fields(P, tr["eta"]), scalars_from_fields(Yte, tr["eta"])
    for j, q in enumerate(["u_max", "theta_max", "phi_min", "flow_rate"]):
        res[f"R2_{q}"] = r2(sp[:, j], st[:, j])
        res[f"mae_{q}"] = float(np.abs(sp[:, j] - st[:, j]).mean())
    tag = f"{name}_s{seed}" + (f"_holdout-{holdout}" if holdout else "")
    OUT.mkdir(parents=True, exist_ok=True)
    torch.save({"state": cpu_state(model), "model": name}, OUT / f"{tag}.pt")
    np.save(OUT / f"{tag}_test_pred.npy", P.astype(np.float32))
    store(f"surrogate/{tag}.json", res)
    print(json.dumps({k: v for k, v in res.items() if k != "history"}, indent=1))


def train_scalar(seed: int, cfg: dict) -> None:
    """Train the MLP from the parameters to the seven standardised scalar quantities."""
    dev, tc = pick_device(cfg["device"]), cfg["scalar"]
    seed_everything(seed)
    tr, te = load_dataset("train"), load_dataset("test")
    X, S = 2 * tr["Z"] - 1, tr["S"]
    itr, iva = split(len(X), seed, cfg["val_frac"])
    mu, sd = S[itr].mean(0), S[itr].std(0)  # standardise with training statistics only
    model = build("scalar", n_out=S.shape[1]).to(dev)
    opt, sched = one_cycle(model, tc, len(itr))
    Xt = torch.tensor(X, dtype=torch.float32, device=dev)
    St = torch.tensor((S - mu) / sd, dtype=torch.float32, device=dev)
    best, best_state = np.inf, None
    t0 = time.perf_counter()
    for ep in range(tc["epochs"]):
        perm = torch.tensor(np.random.permutation(itr), device=dev)
        for i in range(0, len(perm), tc["batch"]):
            b = perm[i : i + tc["batch"]]
            loss = ((model(Xt[b]) - St[b]) ** 2).mean()
            opt.zero_grad(set_to_none=True)
            loss.backward()
            opt.step()
            sched.step()
        if (ep + 1) % tc["eval_every"] == 0:
            with torch.no_grad():
                v = float(((model(Xt[iva]) - St[iva]) ** 2).mean())
            if v < best:
                best, best_state = v, {k: x.clone() for k, x in model.state_dict().items()}
            print(f"ep {ep + 1} val mse {v:.3e}", flush=True)
    train_secs = time.perf_counter() - t0
    model.load_state_dict(best_state)
    with torch.no_grad():
        P = model(torch.tensor(2 * te["Z"] - 1, dtype=torch.float32, device=dev)).cpu().numpy() * sd + mu
    res = {"model": "scalar_mlp", "seed": seed, "device": device_name(dev), "train_seconds": train_secs}
    for j, q in enumerate(tr["scalars"]):
        res[f"R2_{q}"] = r2(P[:, j], te["S"][:, j])
        res[f"mae_{q}"] = float(np.abs(P[:, j] - te["S"][:, j]).mean())
    OUT.mkdir(parents=True, exist_ok=True)
    torch.save({"state": cpu_state(model), "mu": mu, "sd": sd}, OUT / f"scalar_s{seed}.pt")
    store(f"surrogate/scalar_s{seed}.json", res)
    print(json.dumps(res, indent=1))


def cmd_train(argv):
    """Train one surrogate for one seed."""
    ap = config_parser("Train a surrogate and score it on the test set.")
    ap.add_argument("--model", required=True, choices=["mlp", "deeponet", "scalar"])
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--holdout", choices=["beta", "U", "beta-low"],
                    help="leave the top of this parameter's range out (beta-low: the bottom of beta's range)")
    args = ap.parse_args(argv)
    cfg = load_config("surrogate", args.set)
    torch.set_num_threads(cfg["threads"])
    if args.model == "scalar":
        train_scalar(args.seed, cfg)
    else:
        train_field(args.model, args.seed, args.holdout, cfg)


def cmd_baselines(argv):
    """Cubic ridge polynomial and gradient-boosted trees, one model per scalar quantity."""
    from sklearn.ensemble import HistGradientBoostingRegressor
    from sklearn.linear_model import RidgeCV
    from sklearn.pipeline import make_pipeline
    from sklearn.preprocessing import PolynomialFeatures

    args = config_parser("Fit the classical baselines of the scalar quantities.").parse_args(argv)
    bc = load_config("surrogate", args.set)["baselines"]
    tr, te = load_dataset("train"), load_dataset("test")
    X, Xte = 2 * tr["Z"] - 1, 2 * te["Z"] - 1
    makers = {
        "poly3_ridge": lambda: make_pipeline(PolynomialFeatures(bc["poly_degree"]),
                                             RidgeCV(alphas=np.logspace(*bc["ridge_alphas"]))),
        "gbm": lambda: HistGradientBoostingRegressor(max_iter=bc["gbm_max_iter"],
                                                     learning_rate=bc["gbm_learning_rate"], random_state=0),
    }
    res = {}
    for name, make in makers.items():
        res[name] = {}
        for j, q in enumerate(tr["scalars"]):
            p = make().fit(X, tr["S"][:, j]).predict(Xte)
            res[name][f"R2_{q}"] = r2(p, te["S"][:, j])
            res[name][f"mae_{q}"] = float(np.abs(p - te["S"][:, j]).mean())
        print(name, json.dumps(res[name], indent=1), flush=True)
    store("surrogate/baselines.json", res)


if __name__ == "__main__":
    run_commands({"train": cmd_train, "baselines": cmd_baselines}, description=__doc__)
