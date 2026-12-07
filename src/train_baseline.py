"""Baseline: TF-IDF (word 1-2 grams + char 2-5 grams) + logistic regression.

python -m src.train_baseline

The fitted model is stored as plain JSON + .npz (no pickle/joblib), so loading it
can never execute code.
"""

from __future__ import annotations

import json
import time

import numpy as np
from scipy.sparse import hstack
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import f1_score

from .config import MODELS_DIR, SEED, ensure_dirs, set_seed
from .data import load_splits
from .metrics import save_results


def build_vectorizers():
    word = TfidfVectorizer(lowercase=True, ngram_range=(1, 2), min_df=2, max_features=50_000,
                           sublinear_tf=True)
    char = TfidfVectorizer(lowercase=True, analyzer="char_wb", ngram_range=(2, 5), min_df=3,
                           max_features=100_000, sublinear_tf=True)
    return word, char


def main() -> None:
    set_seed()
    ensure_dirs()
    splits = load_splits()
    tr, dev, te = splits["train"], splits["dev"], splits["test"]

    t0 = time.time()
    word, char = build_vectorizers()
    x_tr = hstack([word.fit_transform(tr.text), char.fit_transform(tr.text)]).tocsr()
    feats = lambda s: hstack([word.transform(s.text), char.transform(s.text)]).tocsr()  # noqa: E731
    x_dev, x_te = feats(dev), feats(te)

    # Pick the regularisation strength C on the dev set.
    best_c, best_f1, best = None, -1.0, None
    for c in (0.5, 1.0, 2.0, 4.0, 8.0):
        clf = LogisticRegression(C=c, class_weight="balanced", max_iter=2000, random_state=SEED)
        clf.fit(x_tr, tr.label)
        f1 = f1_score(dev.label, clf.predict(x_dev), average="macro")
        print(f"C={c:<4} dev macro-F1={f1:.4f}")
        if f1 > best_f1:
            best_c, best_f1, best = c, f1, clf
    train_time = time.time() - t0
    print(f"Best C={best_c} (dev macro-F1={best_f1:.4f}); total fit time {train_time:.1f}s")

    pred = best.predict(x_te)
    save_results("TF-IDF + LogReg", "tfidf_logreg", te.label, pred,
                 {"dev_f1_macro": best_f1, "train_time_sec": train_time, "best_C": best_c,
                  "n_features": int(x_tr.shape[1])})

    # Safe persistence: vocabularies + idf + coefficients, no pickle.
    out = MODELS_DIR / "tfidf_logreg"
    out.mkdir(parents=True, exist_ok=True)
    for name, vec in (("word", word), ("char", char)):
        vocab = {k: int(v) for k, v in vec.vocabulary_.items()}
        (out / f"{name}_vocab.json").write_text(json.dumps(vocab))
    np.savez(out / "weights.npz", word_idf=word.idf_, char_idf=char.idf_,
             coef=best.coef_, intercept=best.intercept_)
    print(f"Saved model to {out}")


if __name__ == "__main__":
    main()
