"""
main.py
--------
Entry point. Runs the full pipeline end-to-end:
  1. Data preparation
  2. Centralized baseline (LR + MLP)
  3. FedAvg – IID shards
  4. FedAvg – non-IID shards
  5. Print summary table
  6. Generate all plots
"""

import numpy as np

from data_pipeline import load_and_prepare
from models import make_lr, make_mlp, train_local
from federated import fedavg
from evaluate import compute_metrics, summarise_results
from visualize import generate_all_plots


N_ROUNDS   = 20
N_HOSPITALS = 4


def main():
    print("=" * 60)
    print("  Federated Healthcare — Local vs Global Comparative Study")
    print("=" * 60)

    # ── Phase 0: data ─────────────────────────────────────────────
    data = load_and_prepare(n_hospitals=N_HOSPITALS)
    X_train = data["X_train_full"]
    X_test  = data["X_test"]
    y_train = data["y_train_full"]
    y_test  = data["y_test"]
    n_features = X_train.shape[1]

    # ── Phase 1: centralized baseline ─────────────────────────────
    print("\n[baseline] Training centralized Logistic Regression …")
    lr = make_lr()
    lr.fit(X_train, y_train)
    baseline_lr = compute_metrics(lr, X_test, y_test)
    print(f"  LR  acc={baseline_lr['accuracy']:.4f}  f1={baseline_lr['f1']:.4f}")

    print("[baseline] Training centralized MLP …")
    mlp = make_mlp()
    mlp.fit(X_train, y_train)
    baseline_mlp = compute_metrics(mlp, X_test, y_test)
    print(f"  MLP acc={baseline_mlp['accuracy']:.4f}  f1={baseline_mlp['f1']:.4f}")

    # ── Phase 2A/2B: FedAvg on IID shards ─────────────────────────
    print(f"\n[fedavg] Running FedAvg — IID shards ({N_ROUNDS} rounds) …")
    iid_results = fedavg(
        shards=data["iid_shards"],
        X_test=X_test,
        y_test=y_test,
        n_rounds=N_ROUNDS,
        n_features=n_features,
    )

    # ── Phase 2A/2B: FedAvg on non-IID shards ─────────────────────
    print(f"\n[fedavg] Running FedAvg — non-IID shards ({N_ROUNDS} rounds) …")
    noniid_results = fedavg(
        shards=data["noniid_shards"],
        X_test=X_test,
        y_test=y_test,
        n_rounds=N_ROUNDS,
        n_features=n_features,
    )

    # ── Phase 3: summary table ─────────────────────────────────────
    results = dict(
        baseline_lr=baseline_lr,
        baseline_mlp=baseline_mlp,
        baseline_model_lr=lr,
        iid=iid_results,
        noniid=noniid_results,
    )
    summarise_results(results)

    # ── Phase 4: visualizations ────────────────────────────────────
    generate_all_plots(results, X_test, y_test)

    print("\n✓ Done. Check the plots/ folder for all charts.")


if __name__ == "__main__":
    main()
