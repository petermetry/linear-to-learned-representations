"""Section 4 implementation checks, run before any experiment is interpreted."""
from __future__ import annotations

import numpy as np

from .models import InputPipeline, LogisticRegression, ReLUNetwork

SPLIT_SIZES = {"train": 6000, "val": 2000, "test": 1000}


def check_data_format(archives: dict) -> dict:
    """Shapes, finiteness and label values of every split (format only, no fitting)."""
    out = {}
    for name, data in archives.items():
        info = {}
        for split, n in SPLIT_SIZES.items():
            X, y = data[f"X_{split}"], data[f"y_{split}"]
            info[split] = {
                "X_shape": list(X.shape), "y_shape": list(y.shape),
                "shape_ok": X.shape == (n, 2) and y.shape == (n,),
                "X_finite": bool(np.isfinite(X).all()),
                "labels_in_0_1": bool(np.isin(y, [0, 1]).all()),
                "class_counts": {int(k): int(v) for k, v in zip(*np.unique(y, return_counts=True))},
            }
        info["all_ok"] = all(v["shape_ok"] and v["X_finite"] and v["labels_in_0_1"]
                             for v in info.values())
        out[name] = info
    return out


def check_standardization(X_train_raw: np.ndarray, feature_map: str) -> dict:
    pipe = InputPipeline.fit(feature_map, X_train_raw)
    U = pipe(X_train_raw)
    return {
        "feature_map": feature_map,
        "fitted_mean": pipe.standardizer.mean.tolist(),
        "fitted_scale": pipe.standardizer.scale.tolist(),
        "max_abs_mean_after": float(np.max(np.abs(U.mean(axis=0)))),
        "max_abs_std_minus_1_after": float(np.max(np.abs(U.std(axis=0, ddof=0) - 1.0))),
    }


def _random_params(model, rng):
    if isinstance(model, LogisticRegression):
        return {"W": rng.normal(size=(1, model.d)), "b": rng.normal(size=1)}
    params = model.init_params(seed=int(rng.integers(1_000_000)))
    params["b1"] = rng.normal(scale=0.5, size=model.h)   # nonzero biases test those paths
    params["b2"] = rng.normal(scale=0.5, size=1)
    return params


def check_vectorized_vs_single(model, params, X, n_examples=5) -> dict:
    p_vec = model.predict_proba(params, X[:n_examples])
    p_single = np.array([model.predict_proba_single(params, X[i]) for i in range(n_examples)])
    return {"n_examples": n_examples, "p_vectorized": p_vec.tolist(),
            "p_single": p_single.tolist(),
            "max_abs_diff": float(np.max(np.abs(p_vec - p_single)))}


def check_gradient(model, params, X, y, lam, eps=1e-6) -> dict:
    """Shapes of every gradient, plus central finite differences on every coordinate."""
    _, _, _, grads = model.loss_and_grad(params, X, y, lam)
    shapes = {k: {"param": list(params[k].shape), "grad": list(grads[k].shape),
                  "match": params[k].shape == grads[k].shape} for k in params}
    max_abs, max_rel = 0.0, 0.0
    for key in params:
        for idx in np.ndindex(params[key].shape):
            plus = {k: v.copy() for k, v in params.items()}
            minus = {k: v.copy() for k, v in params.items()}
            plus[key][idx] += eps
            minus[key][idx] -= eps
            numeric = (model.loss_and_grad(plus, X, y, lam)[0]
                       - model.loss_and_grad(minus, X, y, lam)[0]) / (2 * eps)
            analytic = grads[key][idx]
            diff = abs(numeric - analytic)
            max_abs = max(max_abs, diff)
            max_rel = max(max_rel, diff / max(1e-8, abs(numeric) + abs(analytic)))
    return {"shapes": shapes, "all_shapes_match": all(s["match"] for s in shapes.values()),
            "n_parameters": int(sum(v.size for v in params.values())),
            "finite_difference_eps": eps, "max_abs_error": max_abs,
            "max_relative_error": max_rel}


def check_init(model: ReLUNetwork, seed: int) -> dict:
    """Same seed gives identical initialization; draws have the prescribed scale."""
    a, b = model.init_params(seed), model.init_params(seed)
    return {"same_seed_identical": all(np.array_equal(a[k], b[k]) for k in a),
            "biases_zero": bool(np.all(a["b1"] == 0) and np.all(a["b2"] == 0)),
            "W1_shape": list(a["W1"].shape), "W2_shape": list(a["W2"].shape)}


def init_scale_check(d=2, h=16, n_draws=20000) -> dict:
    """Empirical variances of the initialization over many seeds (should be 2/d, 1/h)."""
    model = ReLUNetwork(d, h)
    w1 = np.concatenate([model.init_params(s)["W1"].ravel() for s in range(n_draws // (h * d) + 1)])
    w2 = np.concatenate([model.init_params(s)["W2"].ravel() for s in range(n_draws // h + 1)])
    return {"W1_var": float(w1.var()), "W1_target": 2.0 / d,
            "W2_var": float(w2.var()), "W2_target": 1.0 / h}


def logistic_smoothness_constant(X: np.ndarray, lam: float) -> float:
    """L = lambda_max((1/n) sum x~ x~^T) / 4 + 2 lam, with x~ = (x, 1) (bias included).

    The Hessian of the objective is (1/n) sum p(1-p) x~ x~^T + 2 lam diag(1,...,1,0)
    and p(1-p) <= 1/4, so this L is a valid global smoothness constant.
    """
    Xt = np.column_stack((X, np.ones(len(X))))
    return float(np.linalg.eigvalsh(Xt.T @ Xt / len(X)).max() / 4.0 + 2.0 * lam)


def run_all_checks(archives: dict, train_sets: dict, seed: int = 12345) -> dict:
    """Run every check that Section 2 of the report describes."""
    rng = np.random.default_rng(seed)
    out = {"data_format": check_data_format(archives), "standardization": {}, "models": {}}
    for name, (X_raw, y) in train_sets.items():
        maps = ["identity"] + ([name] if name in ("xor", "circles") else [])
        out["standardization"][name] = [check_standardization(X_raw, fm) for fm in maps]
    X_raw, y = train_sets["xor"]
    for fm, d in (("identity", 2), ("xor", 3)):
        X = InputPipeline.fit(fm, X_raw)(X_raw)
        for model in (LogisticRegression(d), ReLUNetwork(d, 2), ReLUNetwork(d, 16)):
            label = f"{model.name}_h{getattr(model, 'h', 0)}_{fm}"
            params = _random_params(model, rng)
            out["models"][label] = {
                "vectorized_vs_single": check_vectorized_vs_single(model, params, X),
                "gradient_lam_0": check_gradient(model, params, X, y, 0.0),
                "gradient_lam_1e-2": check_gradient(model, params, X, y, 1e-2),
            }
    out["network_init"] = {"seed0_h16": check_init(ReLUNetwork(2, 16), 0),
                           "scale": init_scale_check()}
    zero = LogisticRegression(2)
    X = InputPipeline.fit("identity", X_raw)(X_raw)
    out["logistic_zero_init_loss"] = {"value": zero.loss_and_grad(zero.init_params(), X, y, 0.0)[0],
                                      "log2": float(np.log(2.0))}
    return out
