"""Shared paths, constants and helpers for the EDOS sexism-detection project."""

from __future__ import annotations

import os
import random
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parent.parent
DATA_DIR = ROOT / "data"
RAW_DIR = DATA_DIR / "raw"
RESULTS_DIR = ROOT / "results"
MODELS_DIR = ROOT / "models"

DATA_FILE = RAW_DIR / "edos_labelled_aggregated.csv"

# Official source (SemEval-2023 Task 10, Rewire) and the Hugging Face mirror.
# Both serve byte-identical files; the git blob SHA-1 below is checked after download.
DATA_URLS = [
    "https://raw.githubusercontent.com/rewire-online/edos/main/data/edos_labelled_aggregated.csv",
    "https://huggingface.co/datasets/bhavberi/Sexism-Prediction/resolve/main/edos_labelled_aggregated.csv",
]
DATA_GIT_BLOB_SHA1 = "2406aca19a733083098562a9f69c7c545120b868"

LABELS = ["not sexist", "sexist"]  # index 0 = not sexist, 1 = sexist
SEED = 42

# Chart colours (validated categorical slots 1-3, see README).
MODEL_COLORS = {"TF-IDF + LogReg": "#257de0", "BiLSTM": "#f47230", "DistilBERT": "#00b894"}


def set_seed(seed: int = SEED) -> None:
    """Make runs repeatable (as far as CPU kernels allow)."""
    random.seed(seed)
    np.random.seed(seed)
    os.environ["PYTHONHASHSEED"] = str(seed)
    try:
        import torch

        torch.manual_seed(seed)
        torch.cuda.manual_seed_all(seed)
    except ImportError:
        pass


def ensure_dirs() -> None:
    for d in (RAW_DIR, RESULTS_DIR, MODELS_DIR):
        d.mkdir(parents=True, exist_ok=True)
