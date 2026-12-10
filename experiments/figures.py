"""Figures of the neural-network and sensitivity results, drawn from the files in results/.

all: Draw every figure whose inputs exist and skip the others.

    python experiments/figures.py all

Writes results/figures/ml_*.pdf.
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
    """Histograms of the per-case relative error of both field surrogates (seed 0).

    Both models share the bin edges of each panel, so their step curves can be compared bin by bin.
    """
    from matplotlib.lines import Line2D

    Y, _ = test_profiles()
    models = [("mlp", "Pointwise MLP"), ("deeponet", "DeepONet")]
    logerr = {}
    for model, _lab in models:
        P = np.load(RESULTS / f"surrogate/{model}_s0_test_pred.npy")
        logerr[model] = [np.log10(np.maximum(rel_l2(P[..., c], Y[..., c]), 1e-8)) for c in range(3)]
    fig, axes = plt.subplots(1, 3, figsize=(W, 2.2), constrained_layout=True)
    for c, fld in enumerate(FIELDS):
        both = np.concatenate([logerr[m][c] for m, _ in models])
        bins = np.linspace(both.min(), both.max(), 61)
        for j, (model, lab) in enumerate(models):
            axes[c].hist(logerr[model][c], bins=bins, histtype="step", color=OKABE[j], label=lab)
        axes[c].set_xlabel(r"$\log_{10}$ relative $L_2$ error of " + FLAB[fld])
    axes[0].set_ylabel("test cases")
    handles = [Line2D([], [], color=OKABE[j], label=lab) for j, (_m, lab) in enumerate(models)]
    fig.legend(handles=handles, loc="outside upper center", ncol=2)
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
    from matplotlib.lines import Line2D
    from matplotlib.patches import Patch

    qs = [q for q in QOIS + ["wall_shear_lower", "wall_shear_upper"] if q in sol]
    fig, axes = plt.subplots(1, len(qs), figsize=(W, 2.6), sharey=True, constrained_layout=True)
    y = np.arange(len(names))
    for a, q in zip(axes, qs):
        for off, src, col, lab in [(-0.18, sol, OKABE[1], "solver"), (0.18, sur, OKABE[0], "surrogate")]:
            st = np.clip(src[q]["ST"], 0, None)  # negative estimates of zero indices drawn as 0
            lo, hi = np.array(src[q]["ST_ci"][0]), np.array(src[q]["ST_ci"][1])
            a.barh(y + off, st, height=0.34, color=col, label=lab)
            a.errorbar(st, y + off, xerr=[np.clip(st - lo, 0, None), np.clip(hi - st, 0, None)],
                       fmt="none", ecolor="k", elinewidth=0.5, capsize=1)
            a.plot(np.clip(src[q]["S1"], 0, None), y + off, "|", color="k", ms=4)
        a.set_title(QLAB[q], fontsize=8)
        a.set_xlim(0, 1)
        a.set_xticks([0, 1], ["0", "1"])
    axes[0].set_yticks(y, [PLAB[n] for n in names])
    axes[0].invert_yaxis()
    fig.supxlabel("Sobol index", fontsize=plt.rcParams["axes.labelsize"])
    handles = [Patch(color=OKABE[1], label="total index, solver"), Patch(color=OKABE[0], label="total index, surrogate"),
               Line2D([], [], color="k", marker="|", ls="none", ms=6, label="first-order index")]
    fig.legend(handles=handles, loc="outside upper center", ncol=3)
    save_figure_pdf(fig, "ml_sobol")


def cmd_all(argv):
    """Draw every figure; one whose results are missing is reported and skipped."""
    config_parser("Draw the figures.").parse_args(argv)
    apply_plot_style()
    import matplotlib.pyplot as plt

    for fn in (fig_surrogate_errors, fig_surrogate_profiles, fig_scalar_parity, fig_pinn,
               fig_parametric, fig_sobol):
        try:
            fn(plt)
        except FileNotFoundError as e:
            print("skip", fn.__name__, e)


if __name__ == "__main__":
    run_commands({"all": cmd_all}, description=__doc__)
