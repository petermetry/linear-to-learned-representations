#!/usr/bin/env python3
"""Load and validate the supplied datasets. No preprocessing or training is done.

Run `python load_data.py` to inspect all supplied files, or pass archive paths.
In your own code: `from load_data import load_archive`.
"""
from __future__ import annotations

import argparse
from pathlib import Path
import numpy as np

EXPECTED = {
    'linear.npz': ((6000, 2000, 1000), 2),
    'xor.npz': ((6000, 2000, 1000), 2),
    'circles.npz': ((6000, 2000, 1000), 2),
}
TASK = 'binary'


def load_archive(path):
    """Return independent numeric arrays, rejecting missing or malformed splits."""
    path = Path(path)
    if path.name not in EXPECTED:
        raise ValueError(f"Expected one of {list(EXPECTED)}, received {path.name}")
    with np.load(path, allow_pickle=False) as archive:
        data = {key: archive[key].copy() for key in archive.files}
    sizes, dimension = EXPECTED[path.name]
    for split, n in zip(("train", "val", "test"), sizes):
        X, y = data[f"X_{split}"], data[f"y_{split}"]
        if X.shape != (n, dimension) or y.shape != (n,):
            raise ValueError(f"Unexpected {split} shapes: {X.shape}, {y.shape}")
        if X.dtype != np.float64:
            raise TypeError(f"Expected float64 features, received {X.dtype}")
        if not np.isfinite(X).all() or not np.isfinite(y).all():
            raise ValueError(f"Non-finite values in {split}")
        if TASK in ("binary", "digits"):
            expected_labels = [0, 1] if TASK == "binary" else list(range(10))
            if y.dtype != np.int64 or not np.isin(y, expected_labels).all():
                raise ValueError(f"Invalid {split} class labels")
        elif y.dtype != np.float64:
            raise TypeError(f"Expected float64 responses, received {y.dtype}")
    if TASK == "digits":
        ids = np.concatenate([data[f"source_indices_{s}"] for s in ("train", "val", "test")])
        if not np.array_equal(np.sort(ids), np.arange(1797)):
            raise ValueError("Source indices do not form a disjoint partition")
        if not np.array_equal(data["image_shape"], [8, 8]):
            raise ValueError("Unexpected image shape")
        for split in ("train", "val", "test"):
            X = data[f"X_{split}"]
            if X.min() < 0 or X.max() > 16 or not np.equal(X, np.floor(X)).all():
                raise ValueError("Unexpected raw pixel values")
    return data


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("archives", nargs="*", type=Path)
    args = parser.parse_args()
    paths = args.archives or [Path(__file__).resolve().parent / "data" / name for name in EXPECTED]
    for path in paths:
        data = load_archive(path)
        print(path.name)
        for split in ("train", "val", "test"):
            X, y = data[f"X_{split}"], data[f"y_{split}"]
            suffix = ""
            if TASK in ("binary", "digits"):
                labels, counts = np.unique(y, return_counts=True)
                suffix = f"; class counts={dict(zip(labels.tolist(), counts.tolist()))}"
            print(f"  {split}: X{X.shape} {X.dtype}, y{y.shape} {y.dtype}{suffix}")
    print("All requested archives passed format checks. No model was fitted.")


if __name__ == "__main__":
    main()
