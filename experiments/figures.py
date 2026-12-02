"""Figures: the neural-network and sensitivity results from the files in results/, and the U_hs
profiles and the heat-transfer coefficient directly from the reference solver.

all: Draw every figure whose inputs exist and skip the others.

    python experiments/figures.py all

Writes results/figures/ml_*.pdf, uhs_profiles_[a-f].pdf and heat_transfer_[a-e].pdf.
"""

from __future__ import annotations

import numpy as np
import pandas as pd
from utils import (
    FIELDS,
    FIGURE_WIDTH_INCHES,
    OKABE,
    RESULTS,
    apply_plot_style,
    config_parser,
    load_config,
    load_dataset,
    rel_l2,
    run_commands,
    save_figure_pdf,
)

from peristalsis_ml.results import load

W = FIGURE_WIDTH_INCHES
FLAB = {"u": r"$u$", "theta": r"$\theta$", "phi": r"$\phi$"}
PLAB = {"beta": r"$\beta$", "k": r"$k$", "U": r"$U_{hs}$", "m": r"$m$", "E1": r"$E_1$", "E2": r"$E_2$",
        "E3": r"$E_3$", "Br": r"$Br$", "Sc": r"$Sc$", "Sr": r"$Sr$"}
QLAB = {"u_max": r"$u_{\max}$", "theta_max": r"$\theta_{\max}$", "phi_min": r"$\phi_{\min}$",
        "flow_rate": r"$F$", "Z": r"$Z$", "wall_shear_lower": r"$u'(-\eta)$", "wall_shear_upper": r"$u'(\eta)$"}
QOIS = ["u_max", "theta_max", "phi_min", "flow_rate", "Z"]


def need(rel: str):
    """A result by its per-run name (see peristalsis_ml.results); a missing one skips the figure."""
    out = load(rel)
    if out is None:
        raise FileNotFoundError(rel)
    return out


def test_profiles():
    """Solver profiles of the test set as (B, N, 3), and the r/eta grid."""
    te = load_dataset("test")
    return np.transpose(te["Y"], (0, 2, 1)), te["eta"]


def fig_surrogate_errors(plt):
    """Histograms of the per-case relative error of both field surrogates (seed 0)."""
    Y, _ = test_profiles()
    fig, axes = plt.subplots(1, 3, figsize=(W, 2.0), constrained_layout=True)
    for j, (model, lab) in enumerate([("mlp", "Pointwise MLP"), ("deeponet", "DeepONet")]):
        P = np.load(RESULTS / f"surrogate/{model}_s0_test_pred.npy")
        for c in range(3):
            e = rel_l2(P[..., c], Y[..., c])
            axes[c].hist(np.log10(np.maximum(e, 1e-8)), bins=60, histtype="step", color=OKABE[j], label=lab)
    for c, fld in enumerate(FIELDS):
        axes[c].set_xlabel(r"$\log_{10}$ relative $L_2$ error of " + FLAB[fld])
        axes[c].set_ylabel("test samples" if c == 0 else "")
    axes[0].legend(loc="upper right", fontsize=6)  # the histograms peak near the centre
    save_figure_pdf(fig, "ml_surrogate_errors")


def fig_surrogate_profiles(plt):
    """DeepONet predictions for the median, 95th-percentile and worst test cases.

    The three cases come from the random test set, so all ten parameters differ between them; their
    values are printed for the caption.
    """
    Y, eta = test_profiles()
    P = np.load(RESULTS / "surrogate/deeponet_s0_test_pred.npy")
    te = load_dataset("test")
    e = np.mean([rel_l2(P[..., c], Y[..., c]) for c in range(3)], 0)
    order = np.argsort(e)
    picks = [(order[len(order) // 2], "median error"), (order[int(0.95 * len(order))], "95th percentile"),
             (order[-1], "largest error")]
    fig, axes = plt.subplots(1, 3, figsize=(W, 2.1), constrained_layout=True)
    for c, fld in enumerate(FIELDS):
        for i, (idx, lab) in enumerate(picks):
            axes[c].plot(eta, Y[idx, :, c], color=OKABE[i], lw=1.2, label=lab)
            axes[c].plot(eta, P[idx, :, c], color=OKABE[i], lw=0, marker="o", ms=1.8, markevery=3)
        axes[c].set_xlabel(r"$r/\eta$")
        axes[c].set_ylabel(FLAB[fld])
    handles, labels = axes[0].get_legend_handles_labels()
    handles += [plt.Line2D([], [], color="k", lw=1.2), plt.Line2D([], [], color="k", lw=0, marker="o", ms=2)]
    labels += ["solver", "DeepONet"]
    fig.legend(handles, labels, loc="outside upper center", ncol=5, fontsize=6.5)
    save_figure_pdf(fig, "ml_surrogate_profiles")
    for idx, lab in picks:
        print(lab, idx, dict(zip(te["names"], np.round(te["X"][idx], 3).tolist())))


def fig_scalar_parity(plt):
    """Scalar surrogate (mean of three seeds) against the solver on the test set."""
    import torch

    from peristalsis_ml.models.surrogate import build

    te = load_dataset("test")
    snames = list(te["scalars"])
    preds = []
    for s in (0, 1, 2):
        ck = torch.load(RESULTS / f"surrogate/scalar_s{s}.pt", weights_only=False)
        m = build("scalar", n_out=len(snames))
        m.load_state_dict(ck["state"])
        with torch.no_grad():
            preds.append(m(torch.tensor(2 * te["Z"] - 1, dtype=torch.float32)).numpy() * ck["sd"] + ck["mu"])
    P = np.mean(preds, 0)
    fig, axes = plt.subplots(1, 5, figsize=(W, 1.55), constrained_layout=True)
    for a, q in zip(axes, QOIS):
        j = snames.index(q)
        t, p = te["S"][:, j], P[:, j]
        a.plot(t, p, ".", ms=1, color=OKABE[0], alpha=0.4, rasterized=True)
        lo, hi = np.percentile(np.r_[t, p], [0.2, 99.8])  # clip the axes to the bulk of the points
        a.plot([lo, hi], [lo, hi], "k-", lw=0.6)
        a.set_xlim(lo, hi)
        a.set_ylim(lo, hi)
        r2 = 1 - np.sum((p - t) ** 2) / np.sum((t - t.mean()) ** 2)
        a.set_title(f"{QLAB[q]}   $R^2$={r2:.4f}", fontsize=7)
        a.set_xlabel("solver")
        a.tick_params(labelsize=6)
    axes[0].set_ylabel("surrogate")
    save_figure_pdf(fig, "ml_scalar_parity")


def fig_pinn(plt):
    """Single-case PINNs against the solver for four values of beta at k = 2 (top row) and the absolute
    difference |PINN - solver| on a log scale (bottom row). The bottom row leaves out the two walls, where
    the wall conditions hold exactly."""
    need("pinn/cases.json")
    U = load_config("pinn")["cases"]["reference"]["U"]
    fig, axes = plt.subplots(2, 3, figsize=(W, 3.9), sharex=True, constrained_layout=True)
    inner = slice(1, -1)
    for i, b in enumerate([0.0, 0.1, 0.4, 0.7]):
        d = np.load(RESULTS / f"pinn/beta_k2_b{b:g}_U{U:g}.npz")
        for c in range(3):
            axes[0, c].plot(d["eta"], d["solver"][:, c], color=OKABE[i], lw=1.2, label=rf"$\beta={b:g}$")
            axes[0, c].plot(d["eta"][::8], d["pinn"][::8, c], "o", color=OKABE[i], ms=2.2, mfc="none")
            err = np.abs(d["pinn"][inner, c] - d["solver"][inner, c])
            axes[1, c].semilogy(d["eta"][inner], np.maximum(err, 1e-12), color=OKABE[i], lw=0.9,
                                label=rf"$\beta={b:g}$")
    for c, fld in enumerate(FIELDS):
        axes[0, c].set_ylabel(FLAB[fld])
        axes[1, c].set_ylabel("absolute error of " + FLAB[fld])
        axes[1, c].set_xlabel(r"$r/\eta$")
        axes[0, c].legend(loc="upper right" if fld == "phi" else "lower center", fontsize=5.5, handlelength=1.2)
    save_figure_pdf(fig, "ml_pinn_profiles")


def fig_parametric(plt):
    """Error maps of the parametric PINN over (beta, U_hs); the focused run if it exists."""
    tag = "parametric_focus" if (RESULTS / "pinn/parametric_focus_grid.csv").exists() else "parametric"
    df = pd.read_csv(RESULTS / f"pinn/{tag}_grid.csv")
    fig, axes = plt.subplots(1, 3, figsize=(W, 1.9), constrained_layout=True)
    for c, fld in enumerate(FIELDS):
        piv = df.pivot(index="beta", columns="U", values=f"relL2_{fld}")
        im = axes[c].imshow(np.log10(piv.values), origin="lower", aspect="auto", cmap="viridis",
                            extent=[piv.columns.min(), piv.columns.max(), piv.index.min(), piv.index.max()])
        axes[c].set_xlabel(r"$U_{hs}$")
        axes[c].set_ylabel(r"$\beta$" if c == 0 else "")
        axes[c].set_title(r"$\log_{10}$ rel. $L_2$ error, " + FLAB[fld], fontsize=7)
        fig.colorbar(im, ax=axes[c], shrink=0.85)
    save_figure_pdf(fig, "ml_parametric_pinn")


def fig_sobol(plt):
    """Total (bars, bootstrap intervals) and first-order (ticks) indices, solver and surrogate."""
    sur, sol = need("sensitivity/sobol_surrogate.json"), need("sensitivity/sobol_solver.json")
    names = sur["inputs"]
    fig, axes = plt.subplots(1, 5, figsize=(W, 2.3), sharey=True, constrained_layout=True)
    y = np.arange(len(names))
    for a, q in zip(axes, QOIS):
        for off, src, col, lab in [(-0.18, sol, OKABE[1], "solver"), (0.18, sur, OKABE[0], "surrogate")]:
            st = np.clip(src[q]["ST"], 0, None)  # negative estimates of zero indices drawn as 0
            lo, hi = np.array(src[q]["ST_ci"][0]), np.array(src[q]["ST_ci"][1])
            a.barh(y + off, st, height=0.34, color=col, label=lab)
            a.errorbar(st, y + off, xerr=[np.clip(st - lo, 0, None), np.clip(hi - st, 0, None)],
                       fmt="none", ecolor="k", elinewidth=0.5, capsize=1)
            a.plot(np.clip(src[q]["S1"], 0, None), y + off, "|", color="k", ms=4)
        a.set_title(QLAB[q], fontsize=8)
        a.set_xlim(0, 1)
        a.set_xlabel("Sobol index")
    axes[0].set_yticks(y, [PLAB[n] for n in names])
    axes[0].invert_yaxis()
    axes[0].legend(loc="lower right", fontsize=6)
    save_figure_pdf(fig, "ml_sobol")


def fig_uhs_profiles(plt):
    """Velocity, temperature and concentration for several U_hs at k = 15 and k = 2.

    One file per panel (a)-(f), drawn directly with the reference solver at beta = 0.5 and the other
    parameters of configs/pinn.yaml (cases.reference).
    """
    from peristalsis_ml.physics.solver import Params, solve

    base = load_config("pinn")["cases"]["reference"] | {"beta": 0.5}
    Us = (0.5, 15.0, 30.0, 45.0, 60.0)
    styles = ["-", (0, (9, 2.5)), (0, (5, 2)), (0, (2.5, 1.5)), (0, (1, 1.2))]
    colors = {15.0: "#C2185B", 2.0: "#E57373"}
    ylab = {"u": r"velocity $u$", "theta": r"temperature $\theta$", "phi": r"concentration $\phi$"}
    panels = [("a", "u", 15.0), ("b", "u", 2.0), ("c", "theta", 15.0),
              ("d", "theta", 2.0), ("e", "phi", 15.0), ("f", "phi", 2.0)]
    sols = {(k, U): solve(Params(**(base | {"k": k, "U": U})), n=2001) for k in (15.0, 2.0) for U in Us}
    for letter, fld, k in panels:
        fig, ax = plt.subplots(figsize=(3.0, 2.3), constrained_layout=True)
        for U, ls in zip(Us, styles):
            s = sols[(k, U)]
            ax.plot(s.r, getattr(s, fld), color=colors[k], ls=ls, lw=1.1, label=rf"$U_{{hs}}={U:g}$")
        ax.set_xlabel(r"radial coordinate $r$")
        ax.set_ylabel(ylab[fld])
        right = fld == "phi"
        ax.text(0.96 if right else 0.04, 0.95, rf"$k={k:g}$", transform=ax.transAxes,
                ha="right" if right else "left", va="top")
        ax.legend(loc="center right" if right else "lower center", fontsize=6.5, handlelength=2.8)
        save_figure_pdf(fig, f"uhs_profiles_{letter}")


HEAT_BASE = {"beta": 0.5, "k": 2.0, "U": 0.5, "m": 0.5, "E1": 0.1, "E2": 0.07, "E3": 0.2, "Br": 1.5, "Sc": 1.0,
             "Sr": 0.2, "sigma": 0.1, "t": 0.1}
HEAT_PANELS = {  # panel letter -> (parameters changed from HEAT_BASE, legend label) for each curve
    "a": [({"beta": b}, rf"$\beta={b:g}$") for b in (0.0, 0.05, 0.1, 0.2, 0.4)],
    "b": [({"Br": b}, rf"$Br={b:g}$") for b in (0.5, 0.9, 1.4, 1.8, 2.2)],
    "c": [({"U": u}, rf"$U_{{hs}}={u:g}$") for u in (0.5, 5.0, 10.0, 15.0, 20.0)],
    "d": [({"E1": a, "E2": b, "E3": c}, rf"$E_1,E_2,E_3={a:g},{b:g},{c:g}$")
          for a, b, c in ((0.06, 0.06, 0.2), (0.08, 0.06, 0.2), (0.08, 0.08, 0.2), (0.08, 0.08, 0.05))],
    "e": [({"sigma": s}, rf"$\sigma={s:g}$") for s in (0.1, 0.15, 0.2, 0.25, 0.3)],
}


def fig_heat_transfer(plt):
    """Heat-transfer coefficient Z(x) = eta_x * theta'(eta) at the upper wall over one wavelength.

    One file per panel: (a) beta, (b) Br, (c) U_hs, (d) the wall parameters and (e) the wave amplitude sigma,
    each varied about HEAT_BASE.
    """
    from peristalsis_ml.physics.solver import Params, solve

    xs = np.linspace(-0.2, 0.8, 201)
    colors = ["#E53935", "#E6B800", "#1E40FF", "#FB8C00", "#E91EE3"]
    for letter, curves in HEAT_PANELS.items():
        fig, ax = plt.subplots(figsize=(3.0, 2.3), constrained_layout=True)
        for (change, label), color in zip(curves, colors):
            z = [solve(Params(**(HEAT_BASE | change | {"x": float(x)})), n=801).heat_transfer_Z() for x in xs]
            ax.plot(xs, z, color=color, lw=1.3, label=label)
        ax.set_xlim(xs[0], xs[-1])
        ax.set_xlabel(r"axial coordinate $x$")
        ax.set_ylabel(r"heat-transfer coefficient $Z(x)$")
        ax.grid(True, color="0.85", lw=0.4, ls=(0, (4, 3)))
        ax.legend(loc="lower right", fontsize=6.5 if letter != "d" else 5.8, handlelength=1.6)
        save_figure_pdf(fig, f"heat_transfer_{letter}")


def cmd_all(argv):
    """Draw every figure; one whose results are missing is reported and skipped."""
    config_parser("Draw the figures.").parse_args(argv)
    apply_plot_style()
    import matplotlib.pyplot as plt

    for fn in (fig_surrogate_errors, fig_surrogate_profiles, fig_scalar_parity, fig_pinn,
               fig_parametric, fig_sobol, fig_uhs_profiles, fig_heat_transfer):
        try:
            fn(plt)
        except FileNotFoundError as e:
            print("skip", fn.__name__, e)


if __name__ == "__main__":
    run_commands({"all": cmd_all}, description=__doc__)
