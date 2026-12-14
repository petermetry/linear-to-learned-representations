"""Full-gradient descent with per-update diagnostics and nonfinite-run handling."""
from __future__ import annotations

import time

import numpy as np

from .models import bce_from_scores, classification_error, predict_labels_from_proba, sigmoid

HISTORY_FIELDS = (
    "train_objective",   # regularized training objective (what GD minimizes)
    "train_ce",          # unregularized mean training cross-entropy
    "val_ce",            # unregularized mean validation cross-entropy
    "train_error",       # training classification error
    "val_error",         # validation classification error
    "grad_norm",         # Euclidean norm of the full gradient (all parameters)
    "weight_sq_norm",    # sum of squared weights (biases excluded)
)


def _all_finite(objective: float, grads: dict) -> bool:
    return bool(np.isfinite(objective)) and all(np.all(np.isfinite(g)) for g in grads.values())


def gradient_descent(model, params: dict, X: np.ndarray, y: np.ndarray, lam: float,
                     lr: float, n_updates: int, X_val: np.ndarray, y_val: np.ndarray,
                     record_every: int = 1):
    """Run exactly `n_updates` full-gradient updates and keep the last iterate.

    Diagnostics are recorded at iterate 0 (initialization) and every `record_every`
    updates, always including the final iterate. Training-set quantities come for
    free from the forward pass that the gradient needs anyway; validation metrics
    need one extra forward pass on the validation split. They never influence the
    updates. If the objective or any gradient becomes nonfinite, the run stops,
    the diagnostics recorded so far are kept, and the failure is reported.
    """
    params = {k: v.copy() for k, v in params.items()}
    steps = [t for t in range(n_updates + 1) if t % record_every == 0 or t == n_updates]
    history = {"step": np.array(steps, dtype=np.int64)}
    for field in HISTORY_FIELDS:
        history[field] = np.full(len(steps), np.nan)
    row = 0
    status, failed_at = "finished", None
    start = time.perf_counter()
    for t in range(n_updates + 1):
        objective, ce, p_train, grads = model.loss_and_grad(params, X, y, lam)
        if not _all_finite(objective, grads):
            status, failed_at = "failed_nonfinite", t
            break
        if row < len(steps) and steps[row] == t:
            z_val = model.scores(params, X_val)
            p_val = sigmoid(z_val)
            history["train_objective"][row] = objective
            history["train_ce"][row] = ce
            history["val_ce"][row] = bce_from_scores(z_val, y_val)
            history["train_error"][row] = classification_error(predict_labels_from_proba(p_train), y)
            history["val_error"][row] = classification_error(predict_labels_from_proba(p_val), y_val)
            history["grad_norm"][row] = float(np.sqrt(sum(np.sum(g ** 2) for g in grads.values())))
            history["weight_sq_norm"][row] = model.penalty(params)
            row += 1
        if t == n_updates:
            break
        for key in params:                      # simultaneous update of all parameters
            params[key] = params[key] - lr * grads[key]
    elapsed = time.perf_counter() - start
    return {
        "params": params,
        "history": history,
        "status": status,
        "failed_at_update": failed_at,
        "updates_completed": (n_updates if status == "finished" else failed_at),
        "time_with_diagnostics_s": elapsed,
    }


def gradient_descent_timing_only(model, params: dict, X: np.ndarray, y: np.ndarray,
                                 lam: float, lr: float, n_updates: int):
    """Identical updates without any diagnostic evaluation, for wall-clock timing.

    The finiteness check is kept so the arithmetic path is exactly that of
    `gradient_descent`; the returned parameters are compared bitwise with it.
    """
    params = {k: v.copy() for k, v in params.items()}
    start = time.perf_counter()
    for _ in range(n_updates):
        objective, _, _, grads = model.loss_and_grad(params, X, y, lam)
        if not _all_finite(objective, grads):
            break
        for key in params:
            params[key] = params[key] - lr * grads[key]
    return params, time.perf_counter() - start
