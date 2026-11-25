"""Neural surrogates mapping the 10 physical parameters to the profiles u, theta, phi.

Both models output raw values (a_u, a_theta, a_phi) at positions eta = r/h in [-1, 1]
which are turned into fields that satisfy the wall conditions exactly:

    u     = (1 - eta^2) a_u                  (no slip at both walls)
    theta = (1 - eta)/2 + (1 - eta^2) a_th   (theta = 1 at eta = -1, 0 at eta = 1)
    phi   = (1 - eta)/2 + (1 - eta^2) a_ph   (same for phi)

* ``FieldMLP``      pointwise MLP on (params, eta).
* ``ProfileDeepONet`` DeepONet with branch = parameters, trunk = Fourier features of eta,
  followed by the same output transform.
"""

from __future__ import annotations

import torch
from torch import nn

from .layers import MLP, FourierFeatures


def hard_bc(raw: torch.Tensor, eta: torch.Tensor) -> torch.Tensor:
    """raw (..., N, 3), eta (N,) or broadcastable (..., N, 1) -> fields (..., N, 3)."""
    e = eta if eta.dim() > 1 else eta.view(-1, 1)
    bubble = 1.0 - e**2
    lin = 0.5 * (1.0 - e)
    u = bubble * raw[..., 0:1]
    th = lin + bubble * raw[..., 1:2]
    ph = lin + bubble * raw[..., 2:3]
    return torch.cat([u, th, ph], dim=-1)


class FieldMLP(nn.Module):
    def __init__(self, n_params: int = 10, hidden=(256, 256, 256, 256), activation: str = "gelu"):
        super().__init__()
        self.net = MLP(n_params + 1, list(hidden), 3, activation)

    def forward(self, params: torch.Tensor, eta: torch.Tensor) -> torch.Tensor:
        """params (B, P), eta (N,) -> (B, N, 3)."""
        B, N = params.shape[0], eta.shape[0]
        x = torch.cat([params[:, None, :].expand(B, N, -1), eta.view(1, N, 1).expand(B, N, 1)], -1)
        return hard_bc(self.net(x), eta)


class ProfileDeepONet(nn.Module):
    def __init__(
        self,
        n_params: int = 10,
        p: int = 64,
        branch_hidden=(256, 256, 256),
        trunk_hidden=(128, 128),
        n_fourier: int = 16,
        fourier_scale: float = 1.0,
        activation: str = "gelu",
        seed: int = 0,
    ):
        super().__init__()
        self.p = p
        self.branch = MLP(n_params, list(branch_hidden), 3 * p, activation)
        self.ff = FourierFeatures(1, n_fourier, fourier_scale, seed)
        self.trunk = MLP(self.ff.out_dim + 1, list(trunk_hidden), 3 * p, activation)
        self.bias = nn.Parameter(torch.zeros(3))

    def forward(self, params: torch.Tensor, eta: torch.Tensor) -> torch.Tensor:
        B, N = params.shape[0], eta.shape[0]
        e = eta.view(N, 1)
        b = self.branch(params).view(B, 1, 3, self.p)
        t = self.trunk(torch.cat([self.ff(e), e], -1)).view(1, N, 3, self.p)
        raw = (b * t).sum(-1) + self.bias
        return hard_bc(raw, eta)


class ScalarMLP(nn.Module):
    """Parameters -> standardised scalar quantities of interest."""

    def __init__(self, n_params: int = 10, n_out: int = 7, hidden=(256, 256, 256), activation="gelu"):
        super().__init__()
        self.net = MLP(n_params, list(hidden), n_out, activation)

    def forward(self, params):
        return self.net(params)


def build(name: str, **kw) -> nn.Module:
    return {"mlp": FieldMLP, "deeponet": ProfileDeepONet, "scalar": ScalarMLP}[name](**kw)
