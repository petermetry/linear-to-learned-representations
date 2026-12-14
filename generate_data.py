#!/usr/bin/env python3
"""Regenerate this homework's fixed data and preview; no learner is implemented.

Run from any directory: python generate_data.py [--output-dir PATH]
The default output directory is the directory containing this script.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import os
from pathlib import Path
import platform
import tempfile

import numpy as np

os.environ.setdefault("MPLCONFIGDIR", str(Path(tempfile.gettempdir()) / "ml-homework-matplotlib"))
os.environ.setdefault("XDG_CACHE_HOME", str(Path(tempfile.gettempdir()) / "ml-homework-cache"))
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

plt.rcParams.update({"font.family": "DejaVu Serif", "font.size": 9,
                     "axes.spines.top": False, "axes.spines.right": False})
BLUE, RED = "#18559b", "#af2d2d"
PDF_METADATA = {"Creator": "Machine Learning practical homework data generator",
                "CreationDate": None, "ModDate": None}


def save_archives(output_dir, archives, specification, documentation):
    data_dir = output_dir / "data"
    data_dir.mkdir(parents=True, exist_ok=True)
    files = {}
    for filename, arrays in archives.items():
        for key, array in arrays.items():
            if array.dtype.kind not in "fiu":
                raise TypeError(f"Non-numeric array {filename}:{key}")
            if not np.isfinite(array).all():
                raise ValueError(f"Non-finite array {filename}:{key}")
        path = data_dir / filename
        np.savez_compressed(path, **arrays)
        files[filename] = {
            "sha256": hashlib.sha256(path.read_bytes()).hexdigest(),
            "arrays": {key: {"shape": list(value.shape), "dtype": str(value.dtype)}
                       for key, value in arrays.items()},
        }
    versions = {"python": platform.python_version(), "numpy": np.__version__,
                "matplotlib": matplotlib.__version__}
    if "sklearn" in globals():
        versions["scikit_learn"] = sklearn.__version__
    manifest = {"format_version": 1, "generation": specification,
                "generator": "generate_data.py", "versions": versions, "files": files}
    (data_dir / "manifest.json").write_text(json.dumps(manifest, indent=2) + "\n")
    (data_dir / "DATASET.md").write_text(documentation)


def arguments():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output-dir", type=Path, default=Path(__file__).resolve().parent)
    return parser.parse_args()



SIZES = {"train": 6000, "val": 2000, "test": 1000}
SEEDS = {"linear": 1101, "xor": 1102, "circles": 1103}


def sample_linear(rng, n):
    accepted = []
    count = 0
    while count < n:
        candidates = rng.uniform(-1.0, 1.0, size=(max(2 * (n - count), 64), 2))
        score = candidates[:, 0] + 0.6 * candidates[:, 1] - 0.15
        kept = candidates[np.abs(score) >= 0.2]
        accepted.append(kept)
        count += len(kept)
    X = np.concatenate(accepted, axis=0)[:n]
    y = (X[:, 0] + 0.6 * X[:, 1] - 0.15 > 0).astype(np.int64)
    return X, y


def sample_xor(rng, n):
    centers = 0.8 * (2 * rng.integers(0, 2, size=(n, 2)) - 1)
    X = centers + rng.normal(0.0, 0.25, size=(n, 2))
    # XOR: opposite signs produce label 1 before the random label flips.
    y = (centers[:, 0] * centers[:, 1] < 0).astype(np.int64)
    y ^= (rng.random(n) < 0.1).astype(np.int64)
    return X, y


def sample_circles(rng, n):
    y = rng.integers(0, 2, size=n, dtype=np.int64)
    angle = rng.uniform(0.0, 2 * np.pi, size=n)
    lower = np.where(y == 0, 0.2, 1.1)
    radius = lower + 0.6 * rng.random(n)
    X = np.column_stack((radius * np.cos(angle), radius * np.sin(angle)))
    X += rng.normal(0.0, 0.05, size=(n, 2))
    y ^= (rng.random(n) < 0.05).astype(np.int64)
    return X, y


def make_archives():
    archives = {}
    for name, sampler in [("linear", sample_linear), ("xor", sample_xor),
                          ("circles", sample_circles)]:
        rng = np.random.default_rng(SEEDS[name])
        arrays = {}
        for split, n in SIZES.items():
            X, y = sampler(rng, n)
            arrays[f"X_{split}"] = X.astype(np.float64)
            arrays[f"y_{split}"] = y.astype(np.int64)
        archives[f"{name}.npz"] = arrays
    return archives


def preview(output_dir, archives):
    assets = output_dir / "assets"
    assets.mkdir(parents=True, exist_ok=True)
    fig, axes = plt.subplots(1, 3, figsize=(8.1, 2.7), constrained_layout=True)
    for ax, name, title in zip(axes, SEEDS, ["Linear", "Noisy XOR", "Noisy circles"]):
        d = archives[f"{name}.npz"]
        for label, color in [(0, BLUE), (1, RED)]:
            rows = d["y_train"] == label
            ax.scatter(d["X_train"][rows, 0], d["X_train"][rows, 1],
                       s=8, alpha=0.55, color=color, linewidths=0, label=f"class {label}")
        ax.set(title=title, xlabel=r"$x_1$", ylabel=r"$x_2$")
        ax.set_aspect("equal", adjustable="box")
    axes[0].legend(loc="upper right", frameon=True, fontsize=7)
    fig.savefig(assets / "dataset-preview.pdf", metadata=PDF_METADATA)
    plt.close(fig)


DOCUMENTATION = """# Classification datasets

The supplied archives are `linear.npz`, `xor.npz`, and `circles.npz`. Each contains
`X_train`, `y_train`, `X_val`, `y_val`, `X_test`, and `y_test`.

Each archive has 6,000 training examples, 2,000 validation examples, and 1,000 test
examples. Feature arrays have shape `(n, 2)` and dtype `float64`, with one example
per row. Label arrays have shape `(n,)` and dtype `int64`, with values in `{0, 1}`.
Class counts need not be exactly balanced.

The arrays are raw inputs. Fit standardization on training data only, and apply
the resulting transformation to validation/test data. For a handcrafted feature
map, first construct the requested features from the raw coordinates, then fit
the standardizer on the mapped training data. A constant feature uses scale 1.

The test split is supplied for reproducibility but must remain unused until all
choices are frozen. The preview shows training examples only.

Load with `d = np.load('data/linear.npz', allow_pickle=False)`.
Run `python load_data.py` to validate the supplied archives. Run
`python generate_data.py --output-dir regenerated` to regenerate a separate copy.
The manifest records array shapes, dtypes, and SHA256 hashes, together with the
seeds and software versions used for reproducibility.
"""


def main():
    output_dir = arguments().output_dir.resolve()
    archives = make_archives()
    specification = {"kind": "synthetic_binary_classification", "seeds": SEEDS,
                     "split_sizes": SIZES, "feature_dimension": 2,
                     "linear": "uniform[-1,1]^2 conditioned on abs(x1+0.6*x2-0.15)>=0.2; positive score is class1",
                     "xor": "four equiprobable (+/-0.8,+/-0.8) centers; coordinate_noise_sd=0.25; class1=opposite signs; label_flip_probability=0.1",
                     "circles": "class0 radiusU(0.2,0.8),class1 radiusU(1.1,1.7),classes equiprobable,angleU(0,2pi),coordinate_noise_sd=0.05,label_flip_probability=0.05",
                     "rng": "numpy.random.default_rng, fresh sequential draws for train/val/test"}
    save_archives(output_dir, archives, specification, DOCUMENTATION)
    preview(output_dir, archives)
    print(f"Generated {len(archives)} datasets and the training-data preview in {output_dir}")


if __name__ == "__main__":
    main()
