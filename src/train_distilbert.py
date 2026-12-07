"""Main model: fine-tuned DistilBERT (distilbert-base-uncased) for binary sexism detection.

python -m src.train_distilbert                 # full run (CPU: roughly 1-2 h; GPU/Colab: ~5 min)
python -m src.train_distilbert --quick         # 3,000-example smoke test for slow machines

Security notes: the pretrained checkpoint is pinned to an exact Hub commit and loaded from
safetensors only; the fine-tuned model is saved with save_pretrained (safetensors).
"""

from __future__ import annotations

import argparse
import json
import time

import numpy as np
import torch
from sklearn.metrics import f1_score
from torch import nn
from torch.utils.data import DataLoader
from transformers import (
    AutoModelForSequenceClassification,
    AutoTokenizer,
    get_linear_schedule_with_warmup,
)

from .config import LABELS, MODELS_DIR, RESULTS_DIR, SEED, ensure_dirs, set_seed
from .data import load_splits
from .metrics import save_results

MODEL_NAME = "distilbert/distilbert-base-uncased"
MODEL_REVISION = "12040accade4e8a0f71eabdb258fecc2e7e948be"  # pinned Hub commit


def make_loader(tokenizer, df, batch_size, max_len, shuffle):
    enc = tokenizer(list(df.text), truncation=True, max_length=max_len)
    items = [
        {"input_ids": ids, "attention_mask": am, "labels": int(y)}
        for ids, am, y in zip(enc["input_ids"], enc["attention_mask"], df.label)
    ]

    def collate(batch):  # dynamic padding: pad to the longest item in the batch only
        width = max(len(b["input_ids"]) for b in batch)
        pad = tokenizer.pad_token_id
        ids = torch.tensor([b["input_ids"] + [pad] * (width - len(b["input_ids"])) for b in batch])
        am = torch.tensor([b["attention_mask"] + [0] * (width - len(b["attention_mask"]))
                           for b in batch])
        return ids, am, torch.tensor([b["labels"] for b in batch])

    gen = torch.Generator().manual_seed(SEED)
    return DataLoader(items, batch_size=batch_size, shuffle=shuffle, collate_fn=collate,
                      generator=gen)


@torch.no_grad()
def predict(model, loader, device):
    model.eval()
    preds = []
    for ids, am, _ in loader:
        logits = model(input_ids=ids.to(device), attention_mask=am.to(device)).logits
        preds.append(logits.argmax(-1).cpu())
    return torch.cat(preds).numpy()


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--epochs", type=int, default=3)
    ap.add_argument("--batch-size", type=int, default=32)
    ap.add_argument("--lr", type=float, default=3e-5)
    ap.add_argument("--max-len", type=int, default=128)
    ap.add_argument("--train-limit", type=int, default=0,
                    help="use only the first N training rows (0 = all)")
    ap.add_argument("--quick", action="store_true", help="shortcut for --train-limit 3000 --epochs 2")
    ap.add_argument("--threads", type=int, default=0, help="CPU threads for torch (0 = default)")
    args = ap.parse_args()
    if args.quick:
        args.train_limit, args.epochs = 3000, 2
    if args.threads:
        torch.set_num_threads(args.threads)

    set_seed()
    ensure_dirs()
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"Device: {device}  (torch threads: {torch.get_num_threads()})")

    splits = load_splits()
    tr, dev, te = splits["train"], splits["dev"], splits["test"]
    if args.train_limit:
        tr = tr.sample(n=min(args.train_limit, len(tr)), random_state=SEED).reset_index(drop=True)
    print(f"Train rows: {len(tr):,}")

    tokenizer = AutoTokenizer.from_pretrained(MODEL_NAME, revision=MODEL_REVISION)
    model = AutoModelForSequenceClassification.from_pretrained(
        MODEL_NAME, revision=MODEL_REVISION, use_safetensors=True, num_labels=2,
        id2label=dict(enumerate(LABELS)), label2id={l: i for i, l in enumerate(LABELS)},
    ).to(device)
    n_params = sum(p.numel() for p in model.parameters())

    train_dl = make_loader(tokenizer, tr, args.batch_size, args.max_len, True)
    dev_dl = make_loader(tokenizer, dev, 64, args.max_len, False)
    test_dl = make_loader(tokenizer, te, 64, args.max_len, False)

    counts = np.bincount(tr.label, minlength=2)
    weights = torch.tensor(len(tr) / (2 * counts), dtype=torch.float, device=device)
    loss_fn = nn.CrossEntropyLoss(weight=weights)
    opt = torch.optim.AdamW(model.parameters(), lr=args.lr, weight_decay=0.01)
    steps = len(train_dl) * args.epochs
    sched = get_linear_schedule_with_warmup(opt, int(0.1 * steps), steps)
    use_amp = device.type == "cuda"
    scaler = torch.amp.GradScaler("cuda", enabled=use_amp)

    out = MODELS_DIR / "distilbert"
    history, best_f1 = [], -1.0
    t0 = time.time()
    for epoch in range(1, args.epochs + 1):
        model.train()
        total, t_ep = 0.0, time.time()
        for step, (ids, am, y) in enumerate(train_dl, 1):
            ids, am, y = ids.to(device), am.to(device), y.to(device)
            opt.zero_grad()
            with torch.autocast(device_type=device.type, enabled=use_amp):
                logits = model(input_ids=ids, attention_mask=am).logits
                loss = loss_fn(logits.float(), y)
            scaler.scale(loss).backward()
            scaler.unscale_(opt)
            nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            scaler.step(opt)
            scaler.update()
            sched.step()
            total += loss.item() * len(y)
            if step % 50 == 0 or step == len(train_dl):
                el = time.time() - t_ep
                print(f"  epoch {epoch} step {step}/{len(train_dl)}  loss={loss.item():.4f}  "
                      f"elapsed {el / 60:.1f} min, eta {el / step * (len(train_dl) - step) / 60:.1f} min",
                      flush=True)
        train_loss = total / len(tr)
        dev_f1 = f1_score(dev.label, predict(model, dev_dl, device), average="macro")
        history.append({"epoch": epoch, "train_loss": train_loss, "dev_f1_macro": dev_f1})
        print(f"epoch {epoch}  train_loss={train_loss:.4f}  dev macro-F1={dev_f1:.4f}", flush=True)
        if dev_f1 > best_f1:  # keep the best epoch on dev
            best_f1 = dev_f1
            model.save_pretrained(out)  # writes model.safetensors
            tokenizer.save_pretrained(out)
    train_time = time.time() - t0

    best = AutoModelForSequenceClassification.from_pretrained(out, use_safetensors=True).to(device)
    pred = predict(best, test_dl, device)
    save_results("DistilBERT", "distilbert", te.label, pred,
                 {"dev_f1_macro": best_f1, "train_time_sec": train_time, "n_params": n_params,
                  "epochs_run": len(history), "train_rows": len(tr), "device": str(device)})
    (RESULTS_DIR / "history_distilbert.json").write_text(json.dumps(history, indent=2))
    print(f"Saved best model to {out}")


if __name__ == "__main__":
    main()
