"""Collect every model's test metrics into one table and chart.

python -m src.compare
"""

from __future__ import annotations

import json

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402

from .config import MODEL_COLORS, RESULTS_DIR  # noqa: E402

ORDER = [("tfidf_logreg", "TF-IDF + LogReg"), ("bilstm", "BiLSTM"), ("distilbert", "DistilBERT")]
METRICS = [("accuracy", "Accuracy"), ("precision_macro", "Precision"),
           ("recall_macro", "Recall"), ("f1_macro", "Macro F1"), ("f1_sexist", "F1 (sexist)")]


def main() -> None:
    rows = []
    for slug, name in ORDER:
        p = RESULTS_DIR / f"metrics_{slug}.json"
        if p.exists():
            rows.append(json.loads(p.read_text()))
        else:
            print(f"(skipping {name}: {p.name} not found - train it first)")
    if not rows:
        raise SystemExit("No results found.")

    table = pd.DataFrame(
        [{"Model": r["model"], **{lbl: round(r[k], 4) for k, lbl in METRICS},
          "Train time (min)": round(r.get("train_time_sec", float("nan")) / 60, 1)} for r in rows]
    )
    print(table.to_string(index=False))
    table.to_csv(RESULTS_DIR / "comparison.csv", index=False)
    header = "| " + " | ".join(table.columns) + " |\n|" + "---|" * len(table.columns) + "\n"
    body = "".join("| " + " | ".join(str(v) for v in row) + " |\n" for row in table.values)
    (RESULTS_DIR / "comparison.md").write_text(header + body)

    # Grouped bars: metric groups on x, one bar per model (fixed colour per model).
    fig, ax = plt.subplots(figsize=(8, 3.6), dpi=150)
    n = len(rows)
    width = 0.8 / n
    x = np.arange(len(METRICS))
    for i, r in enumerate(rows):
        vals = [r[k] for k, _ in METRICS]
        pos = x - 0.4 + width * (i + 0.5)
        ax.bar(pos, vals, width=width - 0.02, color=MODEL_COLORS[r["model"]], label=r["model"])
        for xp, v in zip(pos, vals):
            ax.text(xp, v + 0.01, f"{v:.2f}", ha="center", fontsize=7, color="#191919")
    ax.set_xticks(x, [lbl for _, lbl in METRICS])
    ax.set_ylim(0, 1.05)
    ax.set_ylabel("score (test set)", color="#666666")
    ax.set_title("Model comparison on the EDOS test set (4,000 posts)", loc="left", fontsize=11)
    ax.legend(frameon=False, ncol=n, loc="upper left", bbox_to_anchor=(0, -0.1))
    for s in ("top", "right"):
        ax.spines[s].set_visible(False)
    ax.grid(axis="y", color="#eeeeee")
    ax.set_axisbelow(True)
    fig.tight_layout()
    fig.savefig(RESULTS_DIR / "model_comparison.png")
    plt.close(fig)
    print(f"Wrote comparison.csv, comparison.md and model_comparison.png to {RESULTS_DIR}")


if __name__ == "__main__":
    main()
