"""Evaluation helpers: metrics, confusion matrix plots, and result files."""

from __future__ import annotations

import json

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
from sklearn.metrics import (  # noqa: E402
    accuracy_score,
    classification_report,
    confusion_matrix,
    f1_score,
    precision_score,
    recall_score,
)

from .config import LABELS, RESULTS_DIR, ensure_dirs  # noqa: E402


def compute_metrics(y_true, y_pred) -> dict:
    y_true, y_pred = np.asarray(y_true), np.asarray(y_pred)
    return {
        "accuracy": accuracy_score(y_true, y_pred),
        "precision_macro": precision_score(y_true, y_pred, average="macro", zero_division=0),
        "recall_macro": recall_score(y_true, y_pred, average="macro", zero_division=0),
        "f1_macro": f1_score(y_true, y_pred, average="macro", zero_division=0),
        "precision_sexist": precision_score(y_true, y_pred, pos_label=1, zero_division=0),
        "recall_sexist": recall_score(y_true, y_pred, pos_label=1, zero_division=0),
        "f1_sexist": f1_score(y_true, y_pred, pos_label=1, zero_division=0),
        "confusion_matrix": confusion_matrix(y_true, y_pred, labels=[0, 1]).tolist(),
    }


def plot_confusion_matrix(cm, title: str, path) -> None:
    cm = np.asarray(cm)
    row_pct = cm / cm.sum(axis=1, keepdims=True)
    fig, ax = plt.subplots(figsize=(4.6, 4.0), dpi=150)
    ax.imshow(row_pct, cmap="Blues", vmin=0, vmax=1)
    for i in range(2):
        for j in range(2):
            ink = "white" if row_pct[i, j] > 0.55 else "#191919"
            ax.text(j, i, f"{cm[i, j]:,}\n{row_pct[i, j]:.1%}", ha="center", va="center",
                    color=ink, fontsize=11)
    ax.set_xticks([0, 1], LABELS)
    ax.set_yticks([0, 1], LABELS)
    ax.set_xlabel("Predicted")
    ax.set_ylabel("Actual")
    ax.set_title(title, fontsize=11)
    for s in ax.spines.values():
        s.set_visible(False)
    fig.tight_layout()
    fig.savefig(path)
    plt.close(fig)


def save_results(model_name: str, slug: str, y_true, y_pred, extra: dict | None = None) -> dict:
    """Print, plot and persist test-set results for one model."""
    ensure_dirs()
    m = compute_metrics(y_true, y_pred)
    m["model"] = model_name
    if extra:
        m.update(extra)
    print(f"\n=== {model_name} - test set ===")
    print(classification_report(y_true, y_pred, target_names=LABELS, digits=4))
    print("Confusion matrix [rows = actual, cols = predicted]:\n", np.asarray(m["confusion_matrix"]))
    plot_confusion_matrix(m["confusion_matrix"], f"{model_name} (test set)",
                          RESULTS_DIR / f"confusion_matrix_{slug}.png")
    (RESULTS_DIR / f"metrics_{slug}.json").write_text(json.dumps(m, indent=2))
    return m
