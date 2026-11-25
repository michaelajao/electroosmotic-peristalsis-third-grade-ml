import numpy as np
import torch

from peristalsis_ml.models.pinn import PINN, Problem
from peristalsis_ml.models.surrogate import FieldMLP, ProfileDeepONet
from peristalsis_ml.physics.solver import Params, solve


def test_surrogates_satisfy_wall_conditions_exactly():
    torch.manual_seed(0)
    mu = torch.rand(5, 10) * 2 - 1
    eta = torch.linspace(-1, 1, 33)
    for model in (FieldMLP(), ProfileDeepONet()):
        out = model(mu, eta).detach()
        assert torch.allclose(out[:, 0, 0], torch.zeros(5)) and torch.allclose(out[:, -1, 0], torch.zeros(5))
        assert torch.allclose(out[:, 0, 1:], torch.ones(5, 2)) and torch.allclose(out[:, -1, 1:], torch.zeros(5, 2))


def test_pinn_residuals_vanish_on_reference_solution():
    """Feed the solver's solution through the PINN residuals via an interpolating 'model'."""
    torch.set_default_dtype(torch.float64)
    p = Params(beta=0.3, U=10.0, k=3.0)
    s = solve(p, n=20001)
    prob = Problem(p)
    eta_np = s.r / s.h
    cols = [torch.tensor(getattr(s, n)) for n in ("u", "theta", "phi")]
    xp = torch.tensor(eta_np)

    # cubic-free trick: a smooth polynomial fit of high degree reproduces the fields closely
    coefs = [np.polynomial.chebyshev.chebfit(eta_np, c.numpy(), 40) for c in cols]

    class Fit(torch.nn.Module):
        def forward(self, x):
            e = x[:, :1]
            outs = []
            for c in coefs:
                # Clenshaw recurrence in torch so autograd works
                b1 = torch.zeros_like(e)
                b2 = torch.zeros_like(e)
                for ck in c[:0:-1]:
                    b1, b2 = 2 * e * b1 - b2 + ck, b1
                outs.append(e * b1 - b2 + c[0])
            return torch.cat(outs, 1)

    eta = torch.linspace(-0.98, 0.98, 101, dtype=torch.float64).unsqueeze(1).requires_grad_(True)
    R1, R2, R3, _ = prob.residuals(Fit(), eta)
    # The degree-40 fit limits accuracy of the third derivative in R1 (residuals fall steadily with
    # the fit degree: R1 max 9.4, 0.80, 0.72, 0.047 for degree 16, 24, 32, 40), so tolerances are
    # relative to the size of each term rather than near machine precision.
    p_max = float(np.abs(prob.a + p.U * prob.b_grid.numpy()).max())
    scale = float(np.abs(s.Srx).max())
    assert float(R1.detach().abs().max()) < 0.025 * p_max
    assert float(R2.detach().abs().max()) < 1e-3 * p.Br * scale**2
    assert float(R3.detach().abs().max()) < 1e-6
    _ = (PINN, xp)
