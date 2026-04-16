"""
visualize.py
-------------
All plots for the comparative study report.

Generates:
  1. grouped_bar_chart.png       — acc/prec/recall/F1 across all models
  2. hospital_accuracy.png       — per-hospital accuracy (IID vs non-IID)
  3. convergence_curve.png       — FedAvg accuracy over rounds (IID vs non-IID)
  4. confusion_matrices.png      — 2×2 grids for baseline, IID global, non-IID global
  5. iid_vs_noniid_f1.png        — F1 comparison local vs global, both distributions
"""

import os
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import matplotlib.gridspec as gridspec
import seaborn as sns
from sklearn.metrics import ConfusionMatrixDisplay

PLOTS_DIR = os.path.join(os.path.dirname(__file__), "plots")
os.makedirs(PLOTS_DIR, exist_ok=True)

# ── style ─────────────────────────────────────────────────────────────────────
PALETTE   = ["#185FA5", "#1D9E75", "#BA7517", "#A32D2D", "#534AB7", "#993C1D"]
BG        = "#F8F8F8"
GRID_COLOR = "#E0E0E0"

def _setup():
    plt.rcParams.update({
        "figure.facecolor": BG,
        "axes.facecolor":   BG,
        "axes.grid":        True,
        "grid.color":       GRID_COLOR,
        "grid.linewidth":   0.6,
        "font.family":      "DejaVu Sans",
        "axes.spines.top":   False,
        "axes.spines.right": False,
        "axes.titlesize":   13,
        "axes.labelsize":   11,
        "xtick.labelsize":  9,
        "ytick.labelsize":  9,
        "legend.fontsize":  9,
    })


# ── 1. grouped bar chart ──────────────────────────────────────────────────────

def plot_grouped_bar(results: dict) -> None:
    _setup()
    metrics_keys = ["accuracy", "precision", "recall", "f1"]
    labels = [
        "Baseline\n(LR)", "Baseline\n(MLP)",
        "FedAvg\nIID", "FedAvg\nnon-IID",
        "Local avg\nIID", "Local avg\nnon-IID",
    ]

    def avg_local(local_metrics):
        return {k: np.mean([m[k] for m in local_metrics]) for k in metrics_keys}

    rows = [
        results["baseline_lr"],
        results["baseline_mlp"],
        results["iid"]["round_metrics"][-1],
        results["noniid"]["round_metrics"][-1],
        avg_local(results["iid"]["local_metrics"]),
        avg_local(results["noniid"]["local_metrics"]),
    ]

    x   = np.arange(len(metrics_keys))
    w   = 0.12
    fig, ax = plt.subplots(figsize=(11, 5))
    for i, (label, row) in enumerate(zip(labels, rows)):
        vals = [row[k] for k in metrics_keys]
        offset = (i - len(rows) / 2 + 0.5) * w
        bars = ax.bar(x + offset, vals, w, label=label,
                      color=PALETTE[i % len(PALETTE)], alpha=0.88)
        for bar in bars:
            h = bar.get_height()
            ax.text(bar.get_x() + bar.get_width() / 2, h + 0.005,
                    f"{h:.2f}", ha="center", va="bottom", fontsize=6.5)

    ax.set_xticks(x)
    ax.set_xticklabels(["Accuracy", "Precision", "Recall", "F1-Score"])
    ax.set_ylim(0, 1.12)
    ax.set_ylabel("Score")
    ax.set_title("Model Comparison — Centralized vs Local vs Federated (FedAvg)")
    ax.legend(ncol=3, loc="upper right", framealpha=0.6)
    fig.tight_layout()
    path = os.path.join(PLOTS_DIR, "grouped_bar_chart.png")
    fig.savefig(path, dpi=150)
    plt.close(fig)
    print(f"[plot] Saved: {path}")


# ── 2. per-hospital accuracy ──────────────────────────────────────────────────

def plot_hospital_accuracy(results: dict) -> None:
    _setup()
    iid_lm    = results["iid"]["local_metrics"]
    noniid_lm = results["noniid"]["local_metrics"]
    hosp_labels = [m["hospital"] for m in iid_lm]
    iid_accs    = [m["accuracy"] for m in iid_lm]
    noniid_accs = [m["accuracy"] for m in noniid_lm]
    global_iid    = results["iid"]["round_metrics"][-1]["accuracy"]
    global_noniid = results["noniid"]["round_metrics"][-1]["accuracy"]

    x = np.arange(len(hosp_labels))
    w = 0.3
    fig, ax = plt.subplots(figsize=(8, 5))
    ax.bar(x - w/2, iid_accs,    w, label="Local (IID)",     color=PALETTE[0], alpha=0.85)
    ax.bar(x + w/2, noniid_accs, w, label="Local (non-IID)", color=PALETTE[2], alpha=0.85)
    ax.axhline(global_iid,    color=PALETTE[0], lw=1.8, ls="--",
               label=f"FedAvg IID ({global_iid:.3f})")
    ax.axhline(global_noniid, color=PALETTE[2], lw=1.8, ls="--",
               label=f"FedAvg non-IID ({global_noniid:.3f})")

    ax.set_xticks(x)
    ax.set_xticklabels(hosp_labels)
    ax.set_ylim(0, 1.05)
    ax.set_ylabel("Accuracy on global test set")
    ax.set_title("Per-Hospital Local Accuracy vs Global FedAvg")
    ax.legend(framealpha=0.6)
    fig.tight_layout()
    path = os.path.join(PLOTS_DIR, "hospital_accuracy.png")
    fig.savefig(path, dpi=150)
    plt.close(fig)
    print(f"[plot] Saved: {path}")


# ── 3. convergence curve ──────────────────────────────────────────────────────

def plot_convergence(results: dict) -> None:
    _setup()
    iid_rounds    = results["iid"]["round_metrics"]
    noniid_rounds = results["noniid"]["round_metrics"]
    rounds = [m["round"] for m in iid_rounds]

    fig, axes = plt.subplots(1, 2, figsize=(12, 4), sharey=False)
    for ax, metric, ylabel in zip(axes, ["accuracy", "f1"], ["Accuracy", "F1-Score"]):
        ax.plot(rounds, [m[metric] for m in iid_rounds],
                color=PALETTE[0], lw=2, marker="o", ms=4, label="IID")
        ax.plot(rounds, [m[metric] for m in noniid_rounds],
                color=PALETTE[2], lw=2, marker="s", ms=4, label="non-IID")
        ax.set_xlabel("Communication Round")
        ax.set_ylabel(ylabel)
        ax.set_title(f"FedAvg Convergence — {ylabel}")
        ax.legend()

    fig.suptitle("Federated Averaging Convergence Curves", fontsize=13, y=1.01)
    fig.tight_layout()
    path = os.path.join(PLOTS_DIR, "convergence_curve.png")
    fig.savefig(path, dpi=150, bbox_inches="tight")
    plt.close(fig)
    print(f"[plot] Saved: {path}")


# ── 4. confusion matrices ─────────────────────────────────────────────────────

def plot_confusion_matrices(results: dict, X_test: np.ndarray, y_test: np.ndarray) -> None:
    _setup()
    models_to_plot = [
        ("Centralized Baseline (LR)",  results["baseline_model_lr"]),
        ("FedAvg Global — IID",        results["iid"]["global_model"]),
        ("FedAvg Global — non-IID",    results["noniid"]["global_model"]),
    ]

    fig, axes = plt.subplots(1, 3, figsize=(13, 4))
    for ax, (title, model) in zip(axes, models_to_plot):
        y_pred = model.predict(X_test)
        from sklearn.metrics import confusion_matrix
        cm = confusion_matrix(y_test, y_pred)
        sns.heatmap(
            cm, annot=True, fmt="d", ax=ax,
            cmap="Blues", cbar=False,
            xticklabels=["No Disease", "Disease"],
            yticklabels=["No Disease", "Disease"],
            linewidths=0.5, linecolor=GRID_COLOR,
        )
        ax.set_title(title, fontsize=10)
        ax.set_xlabel("Predicted")
        ax.set_ylabel("Actual")

    fig.suptitle("Confusion Matrices", fontsize=13)
    fig.tight_layout()
    path = os.path.join(PLOTS_DIR, "confusion_matrices.png")
    fig.savefig(path, dpi=150)
    plt.close(fig)
    print(f"[plot] Saved: {path}")


# ── 5. IID vs non-IID F1 per hospital ────────────────────────────────────────

def plot_iid_vs_noniid_f1(results: dict) -> None:
    _setup()
    iid_lm    = results["iid"]["local_metrics"]
    noniid_lm = results["noniid"]["local_metrics"]
    labels    = [m["hospital"] for m in iid_lm]
    iid_f1    = [m["f1"] for m in iid_lm]
    noniid_f1 = [m["f1"] for m in noniid_lm]
    global_iid_f1    = results["iid"]["round_metrics"][-1]["f1"]
    global_noniid_f1 = results["noniid"]["round_metrics"][-1]["f1"]

    x = np.arange(len(labels))
    w = 0.3
    fig, ax = plt.subplots(figsize=(8, 5))
    ax.bar(x - w/2, iid_f1,    w, label="Local (IID)",     color=PALETTE[1], alpha=0.85)
    ax.bar(x + w/2, noniid_f1, w, label="Local (non-IID)", color=PALETTE[3], alpha=0.85)
    ax.axhline(global_iid_f1,    color=PALETTE[1], lw=1.8, ls="--",
               label=f"FedAvg IID F1 ({global_iid_f1:.3f})")
    ax.axhline(global_noniid_f1, color=PALETTE[3], lw=1.8, ls="--",
               label=f"FedAvg non-IID F1 ({global_noniid_f1:.3f})")

    ax.set_xticks(x)
    ax.set_xticklabels(labels)
    ax.set_ylim(0, 1.05)
    ax.set_ylabel("F1-Score on global test set")
    ax.set_title("F1-Score: Local vs Global FedAvg — IID vs non-IID Distribution")
    ax.legend(framealpha=0.6)
    fig.tight_layout()
    path = os.path.join(PLOTS_DIR, "iid_vs_noniid_f1.png")
    fig.savefig(path, dpi=150)
    plt.close(fig)
    print(f"[plot] Saved: {path}")


# ── public API ────────────────────────────────────────────────────────────────

def generate_all_plots(results: dict, X_test: np.ndarray, y_test: np.ndarray) -> None:
    print("\n[plots] Generating all visualizations …")
    plot_grouped_bar(results)
    plot_hospital_accuracy(results)
    plot_convergence(results)
    plot_confusion_matrices(results, X_test, y_test)
    plot_iid_vs_noniid_f1(results)
    print(f"[plots] All plots saved to: {PLOTS_DIR}\n")
