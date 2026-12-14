"""Reference quantities that help interpret the results; none is used for selection.

* The generating ("reference") rule of each dataset, read off generate_data.py.
  For xor this is exactly the Bayes rule; for circles it is the circle midway between
  the class radii, which is Bayes-optimal up to a negligible shift; for linear it is
  the noiseless labelling rule.
* An exhaustive sweep over half-planes gives (up to a 0.5 degree direction grid) the
  smallest 0-1 error that any affine rule attains on a sample.
Population values are Monte Carlo estimates on fresh draws from the supplied
samplers with seeds that differ from the dataset seeds. No supplied split is used.
"""
from __future__ import annotations

import numpy as np

MC_SEEDS = {"linear": 9101, "xor": 9102, "circles": 9103}
MC_SIZE = 200_000
CIRCLE_REFERENCE_RADIUS = 0.95


def reference_rule(name: str, X: np.ndarray) -> np.ndarray:
    if name == "linear":
        return (X[:, 0] + 0.6 * X[:, 1] - 0.15 > 0).astype(np.int64)
    if name == "xor":
        return (X[:, 0] * X[:, 1] < 0).astype(np.int64)
    if name == "circles":
        return (np.hypot(X[:, 0], X[:, 1]) > CIRCLE_REFERENCE_RADIUS).astype(np.int64)
    raise ValueError(name)


def best_halfplane_error(X: np.ndarray, y: np.ndarray, n_angles: int = 720) -> dict:
    """min over directions u and offsets t of the error of 1{u^T x > t} (0-1 loss).

    For each direction the optimal offset is found exactly by sorting the projections.
    Directions cover [0, 2 pi), so both orientations of every line are included.
    """
    n = len(y)
    best = (np.inf, None, None)
    for a in np.linspace(0.0, 2 * np.pi, n_angles, endpoint=False):
        s = X @ np.array([np.cos(a), np.sin(a)])
        order = np.argsort(s, kind="stable")
        ys, ss = y[order], s[order]
        ones_before = np.concatenate(([0], np.cumsum(ys)))            # predicted 0, true 1
        zeros_after = (n - np.sum(ys)) - np.concatenate(([0], np.cumsum(1 - ys)))  # pred 1, true 0
        errors = ones_before + zeros_after
        # A split may only fall between distinct projection values.
        valid = np.ones(n + 1, dtype=bool)
        valid[1:n] = ss[1:] > ss[:-1]
        errors = np.where(valid, errors, n + 1)
        k = int(np.argmin(errors))
        if errors[k] < best[0]:
            t = -np.inf if k == 0 else (np.inf if k == n else 0.5 * (ss[k - 1] + ss[k]))
            best = (int(errors[k]), float(a), float(t))
    return {"error": best[0] / n, "mistakes": best[0], "angle_rad": best[1], "offset": best[2],
            "n_angles": n_angles}


def monte_carlo_references(samplers: dict) -> dict:
    out = {}
    for name, sampler in samplers.items():
        rng = np.random.default_rng(MC_SEEDS[name])
        X, y = sampler(rng, MC_SIZE)
        ref_err = float(np.mean(reference_rule(name, X) != y))
        half = best_halfplane_error(X, y, n_angles=360)
        out[name] = {"mc_seed": MC_SEEDS[name], "mc_size": MC_SIZE,
                     "reference_rule_error": ref_err,
                     "reference_rule_se": float(np.sqrt(ref_err * (1 - ref_err) / MC_SIZE)),
                     "best_halfplane_error": half["error"], "best_halfplane": half,
                     "majority_class_error": float(min(y.mean(), 1 - y.mean()))}
    return out


def hoeffding_halfwidth(n: int, delta: float = 0.05) -> float:
    """Two-sided Chernoff-Hoeffding half-width for one fixed classifier (Week 1)."""
    return float(np.sqrt(np.log(2.0 / delta) / (2.0 * n)))
