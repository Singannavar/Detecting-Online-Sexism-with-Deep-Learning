"""Classify new text with the fine-tuned DistilBERT model.

python -m src.predict "Women can't drive" "I love this recipe"
"""

from __future__ import annotations

import argparse

import torch
from transformers import AutoModelForSequenceClassification, AutoTokenizer

from .config import LABELS, MODELS_DIR
from .data import clean_text


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("texts", nargs="+", help="one or more posts to classify")
    ap.add_argument("--model-dir", default=str(MODELS_DIR / "distilbert"))
    args = ap.parse_args()

    tok = AutoTokenizer.from_pretrained(args.model_dir)
    model = AutoModelForSequenceClassification.from_pretrained(args.model_dir, use_safetensors=True)
    model.eval()
    batch = tok([clean_text(t) for t in args.texts], truncation=True, max_length=128,
                padding=True, return_tensors="pt")
    with torch.no_grad():
        probs = model(**batch).logits.softmax(-1)
    for text, p in zip(args.texts, probs):
        i = int(p.argmax())
        print(f"{LABELS[i]:>10s}  (p={p[i]:.3f})  {text}")


if __name__ == "__main__":
    main()
