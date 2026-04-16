"""
models.py
----------
Thin wrappers around scikit-learn estimators used throughout the project.

Model family: Logistic Regression
  - Simple enough to extract / inject weights (coef_ + intercept_)
    which is exactly what FedAvg needs.
  - Acts as both the local client model and the global server model.

Also provides a small MLPClassifier for the centralized baseline comparison.
"""

import numpy as np
from sklearn.linear_model import LogisticRegression
from sklearn.neural_network import MLPClassifier
from sklearn.base import clone


# ── defaults ──────────────────────────────────────────────────────────────────

LR_KWARGS = dict(
    max_iter=500,
    solver="lbfgs",
    random_state=42,
    C=1.0,
    warm_start=True,   # lets us resume from injected weights
)

MLP_KWARGS = dict(
    hidden_layer_sizes=(64, 32),
    activation="relu",
    max_iter=500,
    random_state=42,
    early_stopping=True,
    validation_fraction=0.1,
)


# ── helpers ───────────────────────────────────────────────────────────────────

def make_lr() -> LogisticRegression:
    return LogisticRegression(**LR_KWARGS)


def make_mlp() -> MLPClassifier:
    return MLPClassifier(**MLP_KWARGS)


def get_weights(model: LogisticRegression) -> tuple[np.ndarray, np.ndarray]:
    """Extract (coef_, intercept_) from a fitted LR model."""
    return model.coef_.copy(), model.intercept_.copy()


def set_weights(
    model: LogisticRegression,
    coef: np.ndarray,
    intercept: np.ndarray,
) -> LogisticRegression:
    """
    Inject averaged weights into an LR model.
    We fit on a tiny dummy dataset first so sklearn initialises
    all internal attributes, then overwrite the learned weights.
    """
    model.coef_      = coef.copy()
    model.intercept_ = intercept.copy()
    model.classes_   = np.array([0, 1])
    model.n_features_in_ = coef.shape[1]
    return model


def train_local(
    model: LogisticRegression,
    X: np.ndarray,
    y: np.ndarray,
) -> LogisticRegression:
    """Fit model on (X, y) and return it."""
    model.fit(X, y)
    return model
