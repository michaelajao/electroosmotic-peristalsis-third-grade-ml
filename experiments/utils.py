"""Shared helpers of the experiment scripts: paths, configurations, datasets, metrics and figures.

Every experiment script reads its settings from a YAML file in configs/, accepts dotted
``--set key=value`` overrides, and writes only under results/: metrics through
peristalsis_ml.results, model weights and predictions next to them, and figures to
results/figures/.
"""

from __future__ import annotations

import argparse
import copy
import random
import sys
from pathlib import Path

import numpy as np
import yaml

ROOT = Path(__file__).resolve().parents[1]
CONFIGS = ROOT / "configs"
DATA = ROOT / "data" / "processed"
RESULTS = ROOT / "results"
FIGURES = RESULTS / "figures"
PLOT_STYLE = CONFIGS / "plots.mplstyle"
FIGURE_WIDTH_INCHES = 135 / 25.4  # the 135 mm text width of the figures
# Okabe-Ito palette, safe for colour-blind readers; the same order is used in every figure.
OKABE = ["#0072B2", "#D55E00", "#009E73", "#CC79A7", "#E69F00", "#56B4E9", "#F0E442", "#000000"]
FIELDS = ("u", "theta", "phi")

# The package lives under src/. An editable install (pip install -e .) makes it importable;
# adding src/ to the path as well lets the scripts run from a plain checkout.
if str(ROOT / "src") not in sys.path:
    sys.path.insert(0, str(ROOT / "src"))


# ---------------------------------------------------------------------------------------------
# commands and configurations
# ---------------------------------------------------------------------------------------------


def run_commands(commands: dict, *, description: str, argv=None) -> None:
    """Dispatch a command, leaving its options and --help to its own parser."""
    parser = argparse.ArgumentParser(description=description)
    parser.add_argument("command", choices=commands)
    # REMAINDER keeps every option after the command name for that command's own parser.
    parser.add_argument("args", nargs=argparse.REMAINDER, help="options for the selected command")
    args = parser.parse_args(argv)
    commands[args.command](args.args)


def deep_update(base: dict, over: dict) -> dict:
    """Recursively merge override dictionaries into a deep copy of base."""
    out = copy.deepcopy(base)
    for k, v in (over or {}).items():
        # Nested dicts are merged key by key; any other value replaces the default.
        out[k] = deep_update(out[k], v) if isinstance(v, dict) and isinstance(out.get(k), dict) else v
    return out


def apply_overrides(cfg: dict, sets: list[str]) -> dict:
    """Apply ``--set train.epochs=50 model=deeponet`` style overrides to a nested config."""
    for s in sets or []:
        key, val = s.split("=", 1)
        node = cfg
        parts = key.split(".")
        # Walk (and create) the nested dicts named by the dotted key, then set the last part.
        for p in parts[:-1]:
            node = node.setdefault(p, {})
        node[parts[-1]] = yaml.safe_load(val)  # YAML parses numbers, booleans and lists
    return cfg


def load_config(name: str, sets: list[str] | None = None) -> dict:
    """configs/<name>.yaml with the dotted overrides applied."""
    cfg = yaml.safe_load((CONFIGS / f"{name}.yaml").read_text(encoding="utf-8"))
    return apply_overrides(cfg, sets)


def config_parser(description: str) -> argparse.ArgumentParser:
    """Parser shared by every command: a --set list of dotted overrides."""
    ap = argparse.ArgumentParser(description=description)
    ap.add_argument("--set", nargs="*", default=[], help="dotted overrides, e.g. field.epochs=50")
    return ap


# ---------------------------------------------------------------------------------------------
# data, randomness and devices
# ---------------------------------------------------------------------------------------------


def dataset_path(split: str) -> Path:
    """data/processed/train.npz (training pool) or data/processed/test.npz."""
    return DATA / f"{split}.npz"


def load_dataset(split: str) -> dict:
    """All arrays of one generated dataset, read into memory."""
    d = np.load(dataset_path(split), allow_pickle=True)
    return {k: d[k] for k in d.files}


def seed_everything(seed: int) -> None:
    """Seed Python, NumPy and PyTorch; this does not enforce deterministic kernels."""
    import torch

    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)


def pick_device(name: str = "auto"):
    """Resolve 'auto' to CUDA if available, else the CPU; return other names unchanged."""
    import torch

    if name == "auto":
        name = "cuda" if torch.cuda.is_available() else "cpu"
    return torch.device(name)


def device_name(device) -> str:
    """Readable name of the device a run used, stored with its metrics."""
    import torch

    if device.type == "cuda":
        return torch.cuda.get_device_name(0)
    return f"CPU ({torch.get_num_threads()} threads)"


# ---------------------------------------------------------------------------------------------
# metrics
# ---------------------------------------------------------------------------------------------


def rel_l2(pred: np.ndarray, true: np.ndarray) -> np.ndarray:
    """Relative L2 error of each profile, (B, N) -> (B,)."""
    return np.linalg.norm(pred - true, axis=1) / np.maximum(np.linalg.norm(true, axis=1), 1e-12)


def r2(pred: np.ndarray, true: np.ndarray) -> float:
    """Coefficient of determination of a set of predictions."""
    return float(1.0 - np.sum((pred - true) ** 2) / np.sum((true - true.mean()) ** 2))


# ---------------------------------------------------------------------------------------------
# figures
# ---------------------------------------------------------------------------------------------


def apply_plot_style() -> None:
    """Use the shared journal style (embedded fonts, 135 mm width) for every figure."""
    import matplotlib

    matplotlib.use("Agg")
    from matplotlib import style

    style.use(str(PLOT_STYLE))


def save_figure_pdf(fig, name: str) -> Path:
    """Write results/figures/<name>.pdf and close the figure."""
    import matplotlib.pyplot as plt

    FIGURES.mkdir(parents=True, exist_ok=True)
    path = FIGURES / f"{name}.pdf"
    fig.savefig(path)
    plt.close(fig)
    print("wrote", path.relative_to(ROOT) if path.is_relative_to(ROOT) else path)
    return path
