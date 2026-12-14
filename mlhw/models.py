"""Preprocessing, feature maps and the two hand-written probability models.

Everything here is plain NumPy. Gradients are derived by hand:

* Logistic regression is the depth-1 network of the Week 7 notes:
  z = W x + b with W of shape (1, d) and b of shape (1,).
* The ReLU network has one hidden layer of width h:
  z1 = W1 x + b1, a1 = ReLU(z1), z2 = W2 a1 + b2, p = sigmoid(z2),
  with W1 (h, d), b1 (h,), W2 (1, h), b2 (1,). ReLU'(0) = 0.

Both models minimize
    F(theta) = (1/n) sum_i BCE(z_i, y_i) + lam * (sum of squared weights),
where biases are not penalized and BCE uses the natural logarithm.
"""
from __future__ import annotations

from dataclasses import dataclass

import numpy as np


# Preprocessing
@dataclass
class Standardizer:
    """Coordinate-wise standardization fitted on training data only."""

    mean: np.ndarray
    scale: np.ndarray

    @classmethod
    def fit(cls, X_train: np.ndarray) -> "Standardizer":
        X_train = np.asarray(X_train, dtype=np.float64)
        mean = X_train.mean(axis=0)
        scale = X_train.std(axis=0, ddof=0)
        scale = np.where(scale == 0.0, 1.0, scale)  # constant coordinate -> scale 1
        return cls(mean=mean, scale=scale)

    def transform(self, X: np.ndarray) -> np.ndarray:
        return (np.asarray(X, dtype=np.float64) - self.mean) / self.scale

    def to_dict(self) -> dict:
        return {"mean": self.mean.tolist(), "scale": self.scale.tolist()}


def phi_identity(X: np.ndarray) -> np.ndarray:
    return np.asarray(X, dtype=np.float64).copy()


def phi_xor(X: np.ndarray) -> np.ndarray:
    X = np.asarray(X, dtype=np.float64)
    return np.column_stack((X[:, 0], X[:, 1], X[:, 0] * X[:, 1]))


def phi_circles(X: np.ndarray) -> np.ndarray:
    X = np.asarray(X, dtype=np.float64)
    return np.column_stack((X[:, 0], X[:, 1], X[:, 0] ** 2 + X[:, 1] ** 2))


FEATURE_MAPS = {"identity": phi_identity, "xor": phi_xor, "circles": phi_circles}


@dataclass
class InputPipeline:
    """Raw coordinates -> feature map -> fitted standardizer.

    The pipeline is stored with every trained model, so predictions on new inputs
    and on plotting grids use exactly the training-set transformation.
    """

    feature_map: str
    standardizer: Standardizer

    @classmethod
    def fit(cls, feature_map: str, X_train_raw: np.ndarray) -> "InputPipeline":
        mapped = FEATURE_MAPS[feature_map](X_train_raw)
        return cls(feature_map=feature_map, standardizer=Standardizer.fit(mapped))

    def __call__(self, X_raw: np.ndarray) -> np.ndarray:
        return self.standardizer.transform(FEATURE_MAPS[self.feature_map](X_raw))

    def to_dict(self) -> dict:
        return {"feature_map": self.feature_map, **self.standardizer.to_dict()}


# Numerically stable primitives
def sigmoid(z: np.ndarray) -> np.ndarray:
    """Stable logistic function: no overflow for large |z|."""
    z = np.asarray(z, dtype=np.float64)
    out = np.empty_like(z)
    pos = z >= 0
    out[pos] = 1.0 / (1.0 + np.exp(-z[pos]))
    ez = np.exp(z[~pos])
    out[~pos] = ez / (1.0 + ez)
    return out


def bce_from_scores(z: np.ndarray, y: np.ndarray) -> float:
    """Mean binary cross-entropy (natural log) computed from scores z.

    Uses log(1 + e^z) - y z = max(z, 0) - y z + log(1 + e^{-|z|}) (Week 7, Sec. 3.3).
    """
    z = np.asarray(z, dtype=np.float64)
    return float(np.mean(np.maximum(z, 0.0) - y * z + np.log1p(np.exp(-np.abs(z)))))


def predict_labels_from_proba(p: np.ndarray) -> np.ndarray:
    """Prediction rule of the homework: y_hat = 1{p_hat >= 1/2}."""
    return (p >= 0.5).astype(np.int64)


def classification_error(y_hat: np.ndarray, y: np.ndarray) -> float:
    return float(np.mean(y_hat != y))


def relu(z: np.ndarray) -> np.ndarray:
    return np.maximum(z, 0.0)


def relu_derivative(z: np.ndarray) -> np.ndarray:
    """ReLU'(z) with the convention ReLU'(0) = 0."""
    return (z > 0).astype(np.float64)


# Models
class LogisticRegression:
    """Affine score z = W x + b followed by a sigmoid."""

    name = "logistic"
    weight_keys = ("W",)

    def __init__(self, d: int):
        self.d = d

    def init_params(self) -> dict:
        # Homework table: all parameters initialized at zero.
        return {"W": np.zeros((1, self.d)), "b": np.zeros(1)}

    def scores(self, params: dict, X: np.ndarray) -> np.ndarray:
        return X @ params["W"][0] + params["b"][0]

    def predict_proba(self, params: dict, X: np.ndarray) -> np.ndarray:
        return sigmoid(self.scores(params, X))

    def penalty(self, params: dict) -> float:
        return float(np.sum(params["W"] ** 2))

    def loss_and_grad(self, params: dict, X: np.ndarray, y: np.ndarray, lam: float):
        """Return (objective, unregularized CE, probabilities, gradient dict)."""
        n = X.shape[0]
        z = self.scores(params, X)
        p = sigmoid(z)
        ce = bce_from_scores(z, y)
        objective = ce + lam * self.penalty(params)
        delta = (p - y) / n                       # dF/dz_i, already divided by n
        grads = {
            "W": (delta @ X)[None, :] + 2.0 * lam * params["W"],
            "b": np.array([delta.sum()]),
        }
        return objective, ce, p, grads

    def predict_proba_single(self, params: dict, x: np.ndarray) -> float:
        """Separate, loop-based evaluation for one example (implementation check)."""
        s = params["b"][0]
        for j in range(self.d):
            s += params["W"][0, j] * x[j]
        return 1.0 / (1.0 + np.exp(-s)) if s >= 0 else np.exp(s) / (1.0 + np.exp(s))


class ReLUNetwork:
    """One hidden ReLU layer of width h and a sigmoid output unit."""

    name = "network"
    weight_keys = ("W1", "W2")

    def __init__(self, d: int, h: int):
        self.d = d
        self.h = h

    def init_params(self, seed: int) -> dict:
        """Section 3 initialization, re-run from scratch for every (h, lambda, seed).

        W1 entries ~ N(0, 2/d) are drawn first, then W2 entries ~ N(0, 1/h); the
        variances are passed to NumPy as standard deviations sqrt(2/d), sqrt(1/h).
        """
        rng = np.random.default_rng(seed)
        W1 = rng.normal(0.0, np.sqrt(2.0 / self.d), size=(self.h, self.d))
        W2 = rng.normal(0.0, np.sqrt(1.0 / self.h), size=(1, self.h))
        return {"W1": W1, "b1": np.zeros(self.h), "W2": W2, "b2": np.zeros(1)}

    def forward(self, params: dict, X: np.ndarray):
        Z1 = X @ params["W1"].T + params["b1"]          # (n, h)
        A1 = relu(Z1)                                    # (n, h)
        z2 = A1 @ params["W2"][0] + params["b2"][0]      # (n,)
        return Z1, A1, z2

    def scores(self, params: dict, X: np.ndarray) -> np.ndarray:
        return self.forward(params, X)[2]

    def predict_proba(self, params: dict, X: np.ndarray) -> np.ndarray:
        return sigmoid(self.scores(params, X))

    def penalty(self, params: dict) -> float:
        return float(np.sum(params["W1"] ** 2) + np.sum(params["W2"] ** 2))

    def loss_and_grad(self, params: dict, X: np.ndarray, y: np.ndarray, lam: float):
        """Forward pass plus backpropagation (Week 7, Proposition 4.1)."""
        n = X.shape[0]
        Z1, A1, z2 = self.forward(params, X)
        p = sigmoid(z2)
        ce = bce_from_scores(z2, y)
        objective = ce + lam * self.penalty(params)
        delta2 = (p - y) / n                                       # (n,)   dF/dz2_i
        delta1 = np.outer(delta2, params["W2"][0]) * relu_derivative(Z1)  # (n, h)
        grads = {
            "W1": delta1.T @ X + 2.0 * lam * params["W1"],          # (h, d)
            "b1": delta1.sum(axis=0),                               # (h,)
            "W2": (delta2 @ A1)[None, :] + 2.0 * lam * params["W2"],  # (1, h)
            "b2": np.array([delta2.sum()]),                         # (1,)
        }
        return objective, ce, p, grads

    def predict_proba_single(self, params: dict, x: np.ndarray) -> float:
        """Separate, loop-based evaluation for one example (implementation check)."""
        s = params["b2"][0]
        for k in range(self.h):
            pre = params["b1"][k]
            for j in range(self.d):
                pre += params["W1"][k, j] * x[j]
            s += params["W2"][0, k] * (pre if pre > 0 else 0.0)
        return 1.0 / (1.0 + np.exp(-s)) if s >= 0 else np.exp(s) / (1.0 + np.exp(s))

    def dead_units(self, params: dict, X: np.ndarray) -> int:
        """Hidden units whose preactivation is <= 0 on every row of X."""
        Z1 = X @ params["W1"].T + params["b1"]
        return int(np.sum(np.all(Z1 <= 0.0, axis=0)))


def params_to_lists(params: dict) -> dict:
    return {k: np.asarray(v).tolist() for k, v in params.items()}
