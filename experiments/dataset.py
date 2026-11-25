"""Generate the training and test data with the reference solver.

generate: Solve the reduced problem at Sobol samples of the ten parameters and store the profiles
          and scalar quantities in data/processed/.

    python experiments/dataset.py generate --split train
    python experiments/dataset.py generate --split test
"""

from __future__ import annotations

import numpy as np
from utils import config_parser, dataset_path, load_config, run_commands

from peristalsis_ml.data.generate import ETA, NAMES, SCALARS, generate


def cmd_generate(argv):
    """Solve one split and save the samples whose fields and scalars are all finite."""
    ap = config_parser("Generate a training or test dataset with the reference solver.")
    ap.add_argument("--split", choices=["train", "test"], required=True)
    args = ap.parse_args(argv)
    cfg = load_config("data", args.set)
    spec = cfg[args.split]
    # X: physical parameters, Z: the same points on the unit cube, Y: (u, theta, phi) profiles,
    # S: scalar quantities; secs is the wall-clock time of all solves.
    X, Z, Y, S, secs = generate(spec["n"], spec["seed"], cfg["workers"])
    # A failed solve is stored as NaN; keep only complete samples.
    ok = np.isfinite(Y).all(axis=(1, 2)) & np.isfinite(S).all(axis=1)
    out = dataset_path(args.split)
    out.parent.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(
        out, X=X[ok], Z=Z[ok], Y=Y[ok], S=S[ok], eta=ETA, names=np.array(NAMES),
        scalars=np.array(SCALARS), seconds=secs,
    )
    print(f"{ok.sum()}/{len(ok)} samples ok in {secs:.1f} s ({secs / len(ok) * 1e3:.2f} ms each) -> {out}")


if __name__ == "__main__":
    run_commands({"generate": cmd_generate}, description=__doc__)
