"""Exploratory data analysis: class balance, categories, post lengths.

python -m src.eda
"""

from __future__ import annotations

import json

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import pandas as pd  # noqa: E402

from .config import DATA_FILE, RESULTS_DIR, ensure_dirs  # noqa: E402
from .data import download  # noqa: E402

BLUE, ORANGE, INK, MUTED = "#257de0", "#f47230", "#191919", "#666666"


def _style(ax):
    for s in ("top", "right"):
        ax.spines[s].set_visible(False)
    ax.spines["left"].set_color("#cccccc")
    ax.spines["bottom"].set_color("#cccccc")
    ax.tick_params(colors=MUTED)
    ax.grid(axis="x", color="#eeeeee")
    ax.set_axisbelow(True)


def main() -> None:
    ensure_dirs()
    download()
    df = pd.read_csv(DATA_FILE)
    df["n_words"] = df.text.str.split().str.len()

    split_tab = pd.crosstab(df.split, df.label_sexist).loc[["train", "dev", "test"]]
    cats = df[df.label_sexist == "sexist"].label_category.value_counts()
    summary = {
        "rows": len(df),
        "splits": split_tab.to_dict(orient="index"),
        "sexist_share": float((df.label_sexist == "sexist").mean()),
        "categories": cats.to_dict(),
        "words_mean": float(df.n_words.mean()),
        "words_median": float(df.n_words.median()),
        "words_max": int(df.n_words.max()),
    }
    (RESULTS_DIR / "eda_summary.json").write_text(json.dumps(summary, indent=2))
    print(json.dumps(summary, indent=2))

    # 1. Class balance per split (grouped horizontal bars, 2 series).
    fig, ax = plt.subplots(figsize=(6.4, 2.8), dpi=150)
    y = range(len(split_tab))
    h = 0.38
    ax.barh([i - h / 2 for i in y], split_tab["not sexist"], height=h - 0.02, color=BLUE,
            label="not sexist")
    ax.barh([i + h / 2 for i in y], split_tab["sexist"], height=h - 0.02, color=ORANGE,
            label="sexist")
    for i, (ns, s) in enumerate(zip(split_tab["not sexist"], split_tab["sexist"])):
        ax.text(ns + 80, i - h / 2, f"{ns:,}", va="center", fontsize=8, color=INK)
        ax.text(s + 80, i + h / 2, f"{s:,}", va="center", fontsize=8, color=INK)
    ax.set_yticks(list(y), split_tab.index)
    ax.invert_yaxis()
    ax.set_xlabel("posts", color=MUTED)
    ax.set_title("EDOS: label balance per official split", loc="left", fontsize=11, color=INK)
    ax.legend(frameon=False, loc="lower right")
    _style(ax)
    fig.tight_layout()
    fig.savefig(RESULTS_DIR / "eda_class_balance.png")
    plt.close(fig)

    # 2. Fine-grained categories among sexist posts (single series, no legend).
    fig, ax = plt.subplots(figsize=(6.4, 2.6), dpi=150)
    ax.barh(cats.index, cats.values, color=BLUE, height=0.6)
    for i, v in enumerate(cats.values):
        ax.text(v + 20, i, f"{v:,}", va="center", fontsize=8, color=INK)
    ax.invert_yaxis()
    ax.set_xlabel("sexist posts", color=MUTED)
    ax.set_title("Categories of sexist posts (Task B labels)", loc="left", fontsize=11, color=INK)
    _style(ax)
    fig.tight_layout()
    fig.savefig(RESULTS_DIR / "eda_categories.png")
    plt.close(fig)

    # 3. Post length distribution.
    fig, ax = plt.subplots(figsize=(6.4, 2.6), dpi=150)
    ax.hist(df.n_words, bins=29, color=BLUE, edgecolor="white", linewidth=1)
    ax.set_xlabel("words per post", color=MUTED)
    ax.set_ylabel("posts", color=MUTED)
    ax.set_title("Post length (words)", loc="left", fontsize=11, color=INK)
    _style(ax)
    ax.grid(axis="y", color="#eeeeee")
    ax.grid(axis="x", visible=False)
    fig.tight_layout()
    fig.savefig(RESULTS_DIR / "eda_lengths.png")
    plt.close(fig)
    print(f"Figures written to {RESULTS_DIR}")


if __name__ == "__main__":
    main()
