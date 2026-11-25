"""One JSON file per experiment under results/.

    results/surrogate/metrics.json     {run tag: metrics}   e.g. "deeponet_s0", "scalar_s1", "baselines"
    results/sensitivity/sobol.json     {"surrogate": ..., "solver": ...}
    results/pinn/cases.json            list of single-case PINN runs
    results/pinn/parametric.json       the parametric PINN

``load("surrogate/deeponet_s0.json")`` keeps the per-run naming used by the scripts and returns
the matching entry of the combined file (None if absent); ``store`` adds or replaces one entry.
"""

from __future__ import annotations

import json
from pathlib import Path

RESULTS = Path(__file__).resolve().parents[2] / "results"
COMBINED = {
    "surrogate": ("surrogate/metrics.json", lambda name: name),
    "sensitivity": ("sensitivity/sobol.json", lambda name: name.removeprefix("sobol_")),
}


def _locate(rel: str):
    folder, _, fname = rel.partition("/")
    if folder in COMBINED:
        path, key = COMBINED[folder]
        return RESULTS / path, key(fname.removesuffix(".json"))
    return RESULTS / rel, None


def load(rel: str):
    path, key = _locate(rel)
    if not path.exists():
        return None
    data = json.loads(path.read_text())
    return data if key is None else data.get(key)


def store(rel: str, value) -> Path:
    path, key = _locate(rel)
    path.parent.mkdir(parents=True, exist_ok=True)
    if key is None:
        data = value
    else:
        data = json.loads(path.read_text()) if path.exists() else {}
        data[key] = value
    path.write_text(json.dumps(data, indent=1))
    return path
