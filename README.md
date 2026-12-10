# Electro-osmotic peristalsis of a third-grade fluid with physics-informed and data-driven neural networks

The study considers electro-osmotically assisted peristaltic flow of a third-grade fluid in a curved
channel with compliant walls, with heat transfer, mass transfer and Soret diffusion. Under the
long-wavelength and low-Reynolds-number approximations, the model reduces to a boundary-value problem
across the channel that depends on ten physical parameters. This repository contains three parts.

- **A reference solver.** The reduced problem integrates to nested quadratures and a single scalar root,
  so it is solved without shooting, in about 10 ms per parameter set. It supplies the training and test
  data of the networks and the reference they are scored against.
- **Neural surrogates and physics-informed networks.** A pointwise multilayer perceptron and a deep
  operator network (DeepONet) map the ten parameters and the position across the channel to the
  velocity, temperature and concentration profiles, with every wall condition built into the output.
  They are trained on solver data and tested on unseen parameter combinations and outside the training
  range. A physics-informed neural network with the same exact wall conditions solves the problem
  without data, for single cases and over (beta, U_hs) at once.
- **Global sensitivity analysis.** Sobol first-order and total indices of the main transport quantities,
  and second-order indices of the electro-osmotic parameter m with each of the others, are computed with
  the surrogate and checked directly with the solver.

## Installation

Python 3.11 or later is required. From the repository root:

```bash
python -m pip install -e .
```

The editable install makes the package under `src/` importable. A CUDA GPU speeds up the surrogate
training (install the CUDA build of PyTorch first, for example
`pip install torch --index-url https://download.pytorch.org/whl/cu128`); everything else runs on a CPU.
Generated data go to `data/processed/` and every output to `results/`; neither is tracked.

## Solving one parameter set

`Params` holds the ten physical parameters together with the wave amplitude, the zeta potentials and the
axial position and time; its defaults are the base case of the study. `solve` returns the profiles across
the channel.

```python
from peristalsis_ml.physics.solver import Params, solve

s = solve(Params(beta=0.5, U=15.0))
s.r, s.u, s.theta, s.phi          # position, velocity, temperature, concentration
s.flow_rate, s.heat_transfer_Z()  # flux F and heat-transfer coefficient Z at the wall
```

## Running

Every experiment script takes a command, reads its settings from the matching YAML file in `configs/`,
and accepts dotted `--set key=value` overrides of any setting.

```bash
python experiments/dataset.py generate --split train      # 16 384 solves (Sobol seed 0)
python experiments/dataset.py generate --split test       # 4 096 solves (Sobol seed 1)

python experiments/surrogate.py baselines
for s in 0 1 2; do
  python experiments/surrogate.py train --model scalar   --seed $s
  python experiments/surrogate.py train --model deeponet --seed $s
  python experiments/surrogate.py train --model mlp      --seed $s
done
python experiments/surrogate.py train --model deeponet --seed 0 --holdout beta   # extrapolation
python experiments/surrogate.py train --model deeponet --seed 0 --holdout U
python experiments/surrogate.py train --model deeponet --seed 0 --holdout beta-low

python experiments/pinn.py cases
python experiments/pinn.py parametric --set parametric.sampling=uniform
python experiments/pinn.py parametric                                    # focused sampling

python experiments/sensitivity.py run
python experiments/figures.py all               # results/figures/*.pdf
```

| Configuration | Main settings |
| --- | --- |
| `configs/data.yaml` | number of samples and Sobol seed of each split, worker processes |
| `configs/surrogate.yaml` | epochs, batch size, learning rate and schedule of the field and scalar models, validation share, extrapolation band, baseline settings |
| `configs/pinn.yaml` | collocation points and iterations of the single-case and parametric networks, the cases to run, the sampling strategy and evaluation grid |
| `configs/sensitivity.yaml` | base samples on the surrogate and on the solver, bootstrap resamples, quantities, parameters whose second-order indices are estimated |

## Licence

MIT, see [LICENSE](LICENSE).
