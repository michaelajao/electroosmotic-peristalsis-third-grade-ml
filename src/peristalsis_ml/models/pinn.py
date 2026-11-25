"""Physics-informed neural network for the reduced boundary-value problem across the channel.

Unknowns u = psi', theta, phi as functions of eta = r/h in [-1, 1]. Wall conditions are
imposed exactly through the output transform of ``surrogate.hard_bc``; the loss contains
only the equation residuals:

    R1 = (1/k) [ (1/(r+k)) d/dr[(r+k)^2 S_rx] - p(r) ]              (momentum, first integral)
    R2 = theta'' + theta'/(r+k) + Br S S_rx                            (energy)
    R3 = phi'' + phi'/(r+k) + Sc Sr (theta'' + theta'/(r+k))           (concentration)

with S = u' - u/(r+k) and S_rx = S + 2 beta S^3. Integrating the momentum equation once and using the
compliant-wall condition (37) at r = -h gives
p(r) = sigma k L - U_hs [(k - h) G(-h) + int_{-h}^r F ds], with G = m^2 Psi, a known function because
the EDL potential has the closed form (42). p is affine in U_hs, p = a + U_hs b(r), which makes a
parametric PINN over U_hs straightforward. The factor 1/k in R1 keeps the momentum residual on the
scale of the other two.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import torch
from scipy.integrate import cumulative_simpson
from torch import nn

from ..physics.edl import momentum_forcing_F, wall_forcing_G
from ..physics.solver import Params, wall
from .surrogate import hard_bc


def forcing_profile(p: Params, n: int = 4001):
    """Return (r_grid, a, b) with p(r) = a + U b(r) on a fine grid."""
    h, _, L = wall(p)
    r = np.linspace(-h, h, n)
    args = (h, p.k, p.m, p.xi1, p.xi2)
    G0 = float(wall_forcing_G(-h, *args))
    intF = cumulative_simpson(momentum_forcing_F(r, *args), x=r, initial=0.0)
    return r, p.sigma * p.k * L, -((p.k - h) * G0 + intF)


def interp1(x: torch.Tensor, xp: torch.Tensor, fp: torch.Tensor) -> torch.Tensor:
    i = torch.clamp(torch.searchsorted(xp, x.detach()), 1, len(xp) - 1)
    x0, x1 = xp[i - 1], xp[i]
    w = (x - x0) / (x1 - x0)
    return fp[i - 1] * (1 - w) + fp[i] * w


class PINN(nn.Module):
    """Network (eta[, beta_hat, U_hat]) -> (u, theta, phi) with exact wall values."""

    def __init__(self, n_in: int = 1, width: int = 64, depth: int = 4):
        super().__init__()
        layers, d = [], n_in
        for _ in range(depth):
            layers += [nn.Linear(d, width), nn.Tanh()]
            d = width
        layers.append(nn.Linear(d, 3))
        self.net = nn.Sequential(*layers)
        for m in self.net:
            if isinstance(m, nn.Linear):
                nn.init.xavier_normal_(m.weight)
                nn.init.zeros_(m.bias)

    def forward(self, x):
        eta = x[:, :1]
        return hard_bc(self.net(x), eta)


def _d(y, x):
    return torch.autograd.grad(y, x, torch.ones_like(y), create_graph=True)[0]


@dataclass
class Problem:
    """Fixed physical data of one PINN problem. beta and U may be tensors (parametric case)."""

    p: Params

    def __post_init__(self):
        r, a, b = forcing_profile(self.p)
        self.h = float(r[-1])
        self.r_grid = torch.tensor(r)
        self.a = float(a)
        self.b_grid = torch.tensor(b)

    def residuals(self, model, eta, beta=None, U=None, extra=None):
        """eta (N,1) requires grad. beta/U: None (use Params) or (N,1) tensors."""
        p, h = self.p, self.h
        x = eta if extra is None else torch.cat([eta, extra], 1)
        out = model(x)
        u, th, ph = out[:, :1], out[:, 1:2], out[:, 2:3]
        r = h * eta
        rk = r + p.k
        du = _d(u, eta) / h
        dth = _d(th, eta) / h
        dph = _d(ph, eta) / h
        d2th = _d(dth, eta) / h
        d2ph = _d(dph, eta) / h
        beta = p.beta if beta is None else beta
        U = p.U if U is None else U
        S = du - u / rk
        Srx = S + 2 * beta * S**3
        q = rk**2 * Srx
        dq = _d(q, eta) / h
        pr = self.a + U * interp1(r.squeeze(1), self.r_grid, self.b_grid).unsqueeze(1)
        R1 = (dq / rk - pr) / p.k
        Lth = d2th + dth / rk
        R2 = Lth + p.Br * S * Srx
        R3 = d2ph + dph / rk + p.Sc * p.Sr * Lth
        return R1, R2, R3, out


def train_pinn(
    problem: Problem,
    n_col: int = 256,
    adam_iters: int = 4000,
    lbfgs_iters: int = 1500,
    width: int = 64,
    depth: int = 4,
    seed: int = 0,
    verbose: bool = False,
):
    torch.manual_seed(seed)
    torch.set_default_dtype(torch.float64)
    model = PINN(1, width, depth)
    # Chebyshev-Gauss-Lobatto points cluster near the walls where gradients are largest
    k = np.arange(n_col)
    eta = torch.tensor(-np.cos(np.pi * k / (n_col - 1)), requires_grad=True).unsqueeze(1)
    eta = eta.detach().requires_grad_(True)
    hist = []

    def loss_fn():
        R1, R2, R3, _ = problem.residuals(model, eta)
        return (R1**2).mean() + (R2**2).mean() + (R3**2).mean()

    opt = torch.optim.Adam(model.parameters(), lr=2e-3)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, adam_iters, eta_min=1e-5)
    for it in range(adam_iters):
        opt.zero_grad()
        loss = loss_fn()
        loss.backward()
        opt.step()
        sched.step()
        if it % 500 == 0:
            hist.append(("adam", it, loss.item()))
            if verbose:
                print("adam", it, loss.item(), flush=True)
    lb = torch.optim.LBFGS(model.parameters(), lr=1.0, max_iter=lbfgs_iters, history_size=100,
                           tolerance_grad=1e-12, tolerance_change=1e-15, line_search_fn="strong_wolfe")

    def closure():
        lb.zero_grad()
        loss = loss_fn()
        loss.backward()
        return loss

    lb.step(closure)
    final = loss_fn().item()
    hist.append(("lbfgs", lbfgs_iters, final))
    return model, final, hist


def train_parametric(
    p: Params,
    beta_range=(0.0, 1.0),
    U_range=(-10.0, 60.0),
    n_col: int = 4096,
    adam_iters: int = 20000,
    lbfgs_iters: int = 2000,
    width: int = 96,
    depth: int = 5,
    seed: int = 0,
    verbose: bool = False,
    beta_focus: float = 0.0,
    U_curriculum: float = 0.0,
):
    """PINN over (eta, beta, U_hs) for fixed remaining parameters; no solver data used.

    beta_focus: fraction of collocation points whose beta is drawn with density concentrated at the
        lower end of beta_range (beta_hat = 2 v^2 - 1, v uniform), where the cubic stress term vanishes.
    U_curriculum: fraction of the Adam steps over which the sampled U_hs range widens linearly from
        the lower quarter of U_range to the full range (continuation, Krishnapriyan et al. 2021).
    """
    torch.manual_seed(seed)
    torch.set_default_dtype(torch.float64)
    prob = Problem(p)
    model = PINN(3, width, depth)
    g = torch.Generator().manual_seed(seed)
    state = {"it": 0}

    def sample(n):
        z = torch.rand(n, 3, generator=g) * 2 - 1
        eta = torch.sin(0.5 * np.pi * z[:, :1])  # mild clustering towards the walls
        bh, Uh = z[:, 1:2], z[:, 2:3]
        if beta_focus > 0:
            k = int(beta_focus * n)
            v = torch.rand(k, 1, generator=g)
            bh[:k] = 2 * v**2 - 1
        if U_curriculum > 0:
            frac = min(1.0, state["it"] / max(1.0, U_curriculum * adam_iters))
            hi = -1 + 2 * (0.25 + 0.75 * frac)  # top of the sampled U_hat interval
            Uh = -1 + (Uh + 1) / 2 * (hi + 1)
        beta = beta_range[0] + (bh + 1) / 2 * (beta_range[1] - beta_range[0])
        U = U_range[0] + (Uh + 1) / 2 * (U_range[1] - U_range[0])
        return eta.requires_grad_(True), torch.cat([bh, Uh], 1), beta, U

    def loss_on(batch):
        eta, extra, beta, U = batch
        R1, R2, R3, _ = prob.residuals(model, eta, beta, U, extra)
        return (R1**2).mean() + (R2**2).mean() + (R3**2).mean()

    opt = torch.optim.Adam(model.parameters(), lr=2e-3)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, adam_iters, eta_min=1e-5)
    hist = []
    for it in range(adam_iters):
        state["it"] = it
        batch = sample(n_col)  # fresh collocation points every step
        opt.zero_grad()
        loss = loss_on(batch)
        loss.backward()
        opt.step()
        sched.step()
        if it % 500 == 0:
            hist.append(("adam", it, loss.item()))
            if verbose:
                print("adam", it, loss.item(), flush=True)
    state["it"] = adam_iters  # L-BFGS always sees the full U_hs range
    fixed = sample(4 * n_col)
    lb = torch.optim.LBFGS(model.parameters(), lr=1.0, max_iter=lbfgs_iters, history_size=100,
                           tolerance_grad=1e-12, tolerance_change=1e-15, line_search_fn="strong_wolfe")

    def closure():
        lb.zero_grad()
        loss = loss_on(fixed)
        loss.backward()
        return loss

    lb.step(closure)
    hist.append(("lbfgs", lbfgs_iters, loss_on(fixed).item()))
    return model, prob, hist


def predict(model, eta: np.ndarray, beta=None, U=None, beta_range=(0.0, 1.0), U_range=(-10.0, 60.0)):
    e = torch.tensor(eta, dtype=torch.float64).unsqueeze(1)
    if beta is not None:
        bh = 2 * (beta - beta_range[0]) / (beta_range[1] - beta_range[0]) - 1
        Uh = 2 * (U - U_range[0]) / (U_range[1] - U_range[0]) - 1
        e = torch.cat([e, torch.full_like(e, bh), torch.full_like(e, Uh)], 1)
    with torch.no_grad():
        return model(e).numpy()
