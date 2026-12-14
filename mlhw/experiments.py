"""Experiments A, B and C: training grids, validation-only selection, test evaluation."""
from __future__ import annotations

import time
import warnings
from pathlib import Path

import numpy as np
from sklearn.svm import SVC

from .models import (InputPipeline, LogisticRegression, ReLUNetwork, bce_from_scores,
                     classification_error, predict_labels_from_proba)
from .training import gradient_descent, gradient_descent_timing_only

# Fixed protocol (homework Section 5). Nothing here is tuned on any result.
DATASETS = ("linear", "xor", "circles")
MAPPED_DATASETS = ("xor", "circles")
N_UPDATES = 1000
RECORD_EVERY = 1                 # diagnostics at every update (>= every ten required)
LOGISTIC = {"lambdas": (0.0, 1e-3, 1e-2), "lr": 0.1}
NETWORK = {"widths": (2, 16), "lambdas": (0.0, 1e-3), "lr": 0.05, "seeds": (0, 1, 2)}
SVM = {"Cs": (0.1, 1.0, 10.0)}
TIMING_REPEATS = 3
# Dataset for the Experiment C training curves, fixed before any test result
# was computed (see PREDICTIONS.md).
CURVE_DATASET = "xor"


def load_splits(data_dir: Path, name: str, splits=("train", "val")) -> dict:
    """Load only the requested splits, so the test arrays stay unread until needed."""
    out = {}
    with np.load(Path(data_dir) / f"{name}.npz", allow_pickle=False) as archive:
        for split in splits:
            out[f"X_{split}"] = archive[f"X_{split}"].copy()
            out[f"y_{split}"] = archive[f"y_{split}"].copy()
    return out


# Single runs
def _final_metrics(model, params, X, y, lam):
    z = model.scores(params, X)
    p = model.predict_proba(params, X)
    y_hat = predict_labels_from_proba(p)
    ce = bce_from_scores(z, y)
    return {"error": classification_error(y_hat, y), "mistakes": int(np.sum(y_hat != y)),
            "ce": ce, "objective": ce + lam * model.penalty(params)}


def train_handwritten(model, init_params, pipeline, data, lam, lr, meta):
    """Train one configuration/seed and time it twice (with/without diagnostics)."""
    X, y = pipeline(data["X_train"]), data["y_train"]
    Xv, yv = pipeline(data["X_val"]), data["y_val"]
    result = gradient_descent(model, init_params, X, y, lam, lr, N_UPDATES, Xv, yv,
                              record_every=RECORD_EVERY)
    params = result["params"]
    times, identical = [], True
    if result["status"] == "finished":
        for _ in range(TIMING_REPEATS):
            p_timing, elapsed = gradient_descent_timing_only(model, init_params, X, y, lam, lr,
                                                             N_UPDATES)
            times.append(elapsed)
            identical &= all(np.array_equal(p_timing[k], params[k]) for k in params)
    run = dict(meta)
    run.update({
        "lambda": lam, "lr": lr, "n_updates": N_UPDATES, "status": result["status"],
        "failed_at_update": result["failed_at_update"],
        "updates_completed": result["updates_completed"],
        "time_with_diagnostics_s": result["time_with_diagnostics_s"],
        "time_train_only_s": float(np.median(times)) if times else None,
        "time_train_only_repeats_s": times,
        "timing_run_params_identical": bool(identical) if times else None,
        "history": result["history"], "params": params, "pipeline": pipeline, "model_obj": model,
    })
    if result["status"] == "finished":
        tr = _final_metrics(model, params, X, y, lam)
        va = _final_metrics(model, params, Xv, yv, lam)
        run.update({"train_error": tr["error"], "train_mistakes": tr["mistakes"],
                    "train_ce": tr["ce"], "train_objective": tr["objective"],
                    "val_error": va["error"], "val_mistakes": va["mistakes"], "val_ce": va["ce"],
                    "final_grad_norm": float(result["history"]["grad_norm"][-1]),
                    "weight_sq_norm": model.penalty(params)})
        if isinstance(model, ReLUNetwork):
            run["dead_units_train"] = model.dead_units(params, X)
    return run


def run_logistic_grid(name, data, feature_map="identity"):
    pipeline = InputPipeline.fit(feature_map, data["X_train"])
    model = LogisticRegression(pipeline(data["X_train"][:1]).shape[1])
    kind = "logistic" if feature_map == "identity" else "logistic_mapped"
    return [train_handwritten(model, model.init_params(), pipeline, data, lam, LOGISTIC["lr"],
                              {"dataset": name, "model": kind, "feature_map": feature_map,
                               "h": None, "seed": None, "C": None})
            for lam in LOGISTIC["lambdas"]]


def run_network_grid(name, data):
    pipeline = InputPipeline.fit("identity", data["X_train"])
    runs = []
    for h in NETWORK["widths"]:
        for lam in NETWORK["lambdas"]:
            for seed in NETWORK["seeds"]:
                model = ReLUNetwork(2, h)
                runs.append(train_handwritten(model, model.init_params(seed), pipeline, data, lam,
                                              NETWORK["lr"],
                                              {"dataset": name, "model": "network",
                                               "feature_map": "identity", "h": h, "seed": seed,
                                               "C": None}))
    return runs


def run_svm_grid(name, data):
    pipeline = InputPipeline.fit("identity", data["X_train"])
    X, y = pipeline(data["X_train"]), data["y_train"]
    Xv, yv = pipeline(data["X_val"]), data["y_val"]
    runs = []
    for C in SVM["Cs"]:
        times, svc, caught = [], None, []
        for _ in range(TIMING_REPEATS):
            with warnings.catch_warnings(record=True) as w:
                warnings.simplefilter("always")
                start = time.perf_counter()
                svc = SVC(kernel="linear", C=C).fit(X, y)
                times.append(time.perf_counter() - start)
            caught = [str(m.message) for m in w]
        yh, yvh = svc.predict(X), svc.predict(Xv)
        runs.append({
            "dataset": name, "model": "svm", "feature_map": "identity", "h": None, "seed": None,
            "C": C, "lambda": None, "status": "finished", "solver_warnings": caught,
            "train_error": classification_error(yh, y), "train_mistakes": int(np.sum(yh != y)),
            "val_error": classification_error(yvh, yv), "val_mistakes": int(np.sum(yvh != yv)),
            "time_fit_s": float(np.median(times)), "time_fit_repeats_s": times,
            "n_support": svc.n_support_.tolist(), "coef": svc.coef_.ravel().tolist(),
            "intercept": float(svc.intercept_[0]), "svc": svc, "pipeline": pipeline,
        })
    return runs


# Validation-only selection rules (Section 5.1, items 3-4)
def select_logistic(runs):
    """Smallest final validation error; ties -> larger lambda."""
    eligible = [r for r in runs if r["status"] == "finished"]
    if not eligible:
        return None
    best = min(eligible, key=lambda r: (r["val_mistakes"], -r["lambda"]))
    return {"lambda": best["lambda"], "val_error": best["val_error"],
            "rule": "min final val error; tie -> larger lambda",
            "tied_candidates": [r["lambda"] for r in eligible
                                if r["val_mistakes"] == best["val_mistakes"]]}


def select_svm(runs):
    """Smallest validation error; ties -> smaller C."""
    best = min(runs, key=lambda r: (r["val_mistakes"], r["C"]))
    return {"C": best["C"], "val_error": best["val_error"],
            "rule": "min val error; tie -> smaller C",
            "tied_candidates": [r["C"] for r in runs if r["val_mistakes"] == best["val_mistakes"]]}


def network_config_summary(runs):
    """Per (h, lambda): eligibility and mean final validation error over the seeds."""
    summary = []
    for h in NETWORK["widths"]:
        for lam in NETWORK["lambdas"]:
            group = [r for r in runs if r["h"] == h and r["lambda"] == lam]
            finished = [r for r in group if r["status"] == "finished"]
            eligible = len(finished) == len(NETWORK["seeds"])
            entry = {"h": h, "lambda": lam, "eligible": eligible,
                     "n_finished": len(finished), "n_required": len(NETWORK["seeds"])}
            if eligible:
                errs = np.array([r["val_error"] for r in finished])
                entry.update({"val_mistakes_sum": int(sum(r["val_mistakes"] for r in finished)),
                              "val_error_mean": float(errs.mean()),
                              "val_error_sd": float(errs.std(ddof=1)),
                              "val_error_per_seed": errs.tolist()})
            summary.append(entry)
    return summary


def select_network(runs):
    """Smallest mean validation error over seeds; ties -> smaller h, then larger lambda."""
    summary = network_config_summary(runs)
    eligible = [s for s in summary if s["eligible"]]
    if not eligible:
        return {"selected": False, "reason": "no configuration finished all required runs"}
    # Comparing summed mistake counts over the same three seeds is exactly the
    # same as comparing means, without floating-point ties.
    best = min(eligible, key=lambda s: (s["val_mistakes_sum"], s["h"], -s["lambda"]))
    return {"selected": True, "h": best["h"], "lambda": best["lambda"],
            "val_error_mean": best["val_error_mean"],
            "rule": "min mean val error over seeds 0,1,2; tie -> smaller h, then larger lambda",
            "tied_candidates": [(s["h"], s["lambda"]) for s in eligible
                                if s["val_mistakes_sum"] == best["val_mistakes_sum"]]}


# Experiment C helpers
def evaluate_handwritten(run, splits: dict) -> dict:
    out = {}
    for split, (X_raw, y) in splits.items():
        X = run["pipeline"](X_raw)
        m = _final_metrics(run["model_obj"], run["params"], X, y, run["lambda"])
        out[split] = {"error": m["error"], "mistakes": m["mistakes"], "ce": m["ce"], "n": len(y)}
    return out


def evaluate_svm(run, splits: dict) -> dict:
    out = {}
    for split, (X_raw, y) in splits.items():
        y_hat = run["svc"].predict(run["pipeline"](X_raw))
        out[split] = {"error": classification_error(y_hat, y),
                      "mistakes": int(np.sum(y_hat != y)), "ce": None, "n": len(y)}
    return out


def objective_vs_error_steps(history) -> dict:
    """How often a decrease of the optimized objective came with a rise in error."""
    obj = history["train_objective"]
    err = history["train_error"]
    d_obj, d_err = np.diff(obj), np.diff(err)
    return {"n_steps": int(len(d_obj)),
            "objective_increases": int(np.sum(d_obj > 0)),
            "objective_increases_above_1e-12": int(np.sum(d_obj > 1e-12)),
            "max_objective_increase": float(max(0.0, d_obj.max())),
            "objective_down_error_up": int(np.sum((d_obj < 0) & (d_err > 0))),
            "train_error_increases": int(np.sum(d_err > 0)),
            "val_error_increases": int(np.sum(np.diff(history["val_error"]) > 0))}
