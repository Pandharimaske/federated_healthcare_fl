"""
federated.py
-------------
FedAvg simulation using scikit-learn Logistic Regression.

Algorithm (McMahan et al. 2017):
  1. Server initialises a global model.
  2. For each communication round r:
       a. Each hospital receives the current global weights.
       b. Each hospital fine-tunes its local model for E local epochs.
       c. Hospitals send (coef_, intercept_) back to the server.
       d. Server computes weighted average of weights
          (weight ∝ number of local samples).
       e. Global model is updated.
  3. After R rounds, return global model + per-round history.
"""

import numpy as np
from sklearn.linear_model import LogisticRegression
from models import make_lr, get_weights, set_weights, train_local
from evaluate import compute_metrics


# ── core FedAvg ───────────────────────────────────────────────────────────────

def fedavg(
    shards: list[tuple[np.ndarray, np.ndarray]],
    X_test: np.ndarray,
    y_test: np.ndarray,
    n_rounds: int = 20,
    n_features: int = 13,
    verbose: bool = True,
) -> dict:
    """
    Run FedAvg for n_rounds.

    Parameters
    ----------
    shards    : list of (X_train, y_train) per hospital
    X_test    : global held-out test features
    y_test    : global held-out test labels
    n_rounds  : number of FL communication rounds
    n_features: number of input features (needed to init weights)
    verbose   : print per-round accuracy

    Returns
    -------
    dict with keys:
      global_model      : final aggregated LogisticRegression
      round_metrics     : list of metric dicts, one per round
      local_models      : list of final local models (one per hospital)
      local_metrics     : list of metric dicts for each local model
                          (evaluated on global test set)
    """
    n_hospitals = len(shards)

    # ── initialise global weights to zero ────────────────────────────────────
    global_coef      = np.zeros((1, n_features))
    global_intercept = np.zeros(1)

    round_metrics = []

    # ── local model instances (persistent across rounds for warm_start) ───────
    local_models = [make_lr() for _ in range(n_hospitals)]

    for r in range(1, n_rounds + 1):
        local_coefs      = []
        local_intercepts = []
        sample_counts    = []

        for h_idx, (X_h, y_h) in enumerate(shards):
            model = local_models[h_idx]

            # inject current global weights before local training
            # (skip first round — no valid weights yet for warm start)
            if r > 1:
                set_weights(model, global_coef, global_intercept)

            # local training
            train_local(model, X_h, y_h)

            c, i = get_weights(model)
            local_coefs.append(c)
            local_intercepts.append(i)
            sample_counts.append(len(y_h))

        # ── weighted aggregation ──────────────────────────────────────────────
        total_samples = sum(sample_counts)
        global_coef = sum(
            (n / total_samples) * c
            for n, c in zip(sample_counts, local_coefs)
        )
        global_intercept = sum(
            (n / total_samples) * i
            for n, i in zip(sample_counts, local_intercepts)
        )

        # ── build a scorable global model ─────────────────────────────────────
        global_model = make_lr()
        # fit on a tiny dummy so sklearn sets internal state
        dummy_X = np.zeros((2, n_features))
        dummy_y = np.array([0, 1])
        global_model.fit(dummy_X, dummy_y)
        set_weights(global_model, global_coef, global_intercept)

        metrics = compute_metrics(global_model, X_test, y_test)
        metrics["round"] = r
        round_metrics.append(metrics)

        if verbose:
            print(f"  Round {r:>2}/{n_rounds}  |  "
                  f"acc={metrics['accuracy']:.4f}  "
                  f"f1={metrics['f1']:.4f}")

    # ── evaluate final local models on global test set ────────────────────────
    local_metrics = []
    for h_idx, (X_h, y_h) in enumerate(shards):
        m = compute_metrics(local_models[h_idx], X_test, y_test)
        m["hospital"] = f"Hospital-{h_idx + 1}"
        m["n_samples"] = len(y_h)
        local_metrics.append(m)

    return dict(
        global_model=global_model,
        round_metrics=round_metrics,
        local_models=local_models,
        local_metrics=local_metrics,
    )
