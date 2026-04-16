"""
evaluate.py
------------
Unified metrics computation and pretty-printing for all model types.
"""

import numpy as np
from sklearn.metrics import (
    accuracy_score,
    precision_score,
    recall_score,
    f1_score,
    confusion_matrix,
    classification_report,
)


def compute_metrics(model, X: np.ndarray, y: np.ndarray) -> dict:
    """
    Compute standard classification metrics.
    Returns a flat dict — easy to drop into a DataFrame.
    """
    y_pred = model.predict(X)
    return dict(
        accuracy  = accuracy_score(y, y_pred),
        precision = precision_score(y, y_pred, zero_division=0),
        recall    = recall_score(y, y_pred, zero_division=0),
        f1        = f1_score(y, y_pred, zero_division=0),
        cm        = confusion_matrix(y, y_pred),
    )


def print_metrics(label: str, metrics: dict) -> None:
    print(f"\n{'─'*50}")
    print(f"  {label}")
    print(f"{'─'*50}")
    print(f"  Accuracy  : {metrics['accuracy']:.4f}")
    print(f"  Precision : {metrics['precision']:.4f}")
    print(f"  Recall    : {metrics['recall']:.4f}")
    print(f"  F1-Score  : {metrics['f1']:.4f}")
    print(f"  Confusion matrix:\n{metrics['cm']}")


def summarise_results(results: dict) -> None:
    """Print a formatted comparison table."""
    rows = [
        ("Centralized Baseline (LR)",  results["baseline_lr"]),
        ("Centralized Baseline (MLP)", results["baseline_mlp"]),
    ]
    for m in results["iid"]["local_metrics"]:
        rows.append((f"Local – {m['hospital']} (IID)", m))
    rows.append(("Global FedAvg – IID",     results["iid"]["round_metrics"][-1]))
    for m in results["noniid"]["local_metrics"]:
        rows.append((f"Local – {m['hospital']} (non-IID)", m))
    rows.append(("Global FedAvg – non-IID", results["noniid"]["round_metrics"][-1]))

    header = f"{'Model':<42} {'Acc':>6} {'Prec':>6} {'Rec':>6} {'F1':>6}"
    print("\n" + "=" * len(header))
    print(header)
    print("=" * len(header))
    for label, m in rows:
        print(f"{label:<42} {m['accuracy']:>6.4f} {m['precision']:>6.4f} "
              f"{m['recall']:>6.4f} {m['f1']:>6.4f}")
    print("=" * len(header))
