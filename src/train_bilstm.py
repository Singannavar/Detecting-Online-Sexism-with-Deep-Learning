"""Deep-learning baseline: a 2-layer bidirectional LSTM trained from scratch.

python -m src.train_bilstm [--epochs 10]

Weights are saved with safetensors and the vocabulary as JSON (no pickle).
"""

from __future__ import annotations

import argparse
import json
import re
import time
from collections import Counter

import numpy as np
import torch
from safetensors.torch import save_file
from sklearn.metrics import f1_score
from torch import nn
from torch.utils.data import DataLoader, Dataset

from .config import MODELS_DIR, RESULTS_DIR, ensure_dirs, set_seed
from .data import load_splits
from .metrics import save_results

TOKEN_RE = re.compile(r"[a-z0-9']+|[^\sa-z0-9]")
PAD, UNK = 0, 1
MAX_LEN = 80


def tokenize(text: str) -> list[str]:
    return TOKEN_RE.findall(text.lower())


def build_vocab(texts, min_freq: int = 2) -> dict[str, int]:
    counts = Counter(tok for t in texts for tok in tokenize(t))
    vocab = {"<pad>": PAD, "<unk>": UNK}
    for tok, c in counts.most_common():
        if c >= min_freq:
            vocab[tok] = len(vocab)
    return vocab


class TextDataset(Dataset):
    def __init__(self, texts, labels, vocab):
        self.ids = [[vocab.get(t, UNK) for t in tokenize(x)][:MAX_LEN] or [UNK] for x in texts]
        self.labels = list(labels)

    def __len__(self):
        return len(self.labels)

    def __getitem__(self, i):
        return self.ids[i], self.labels[i]


def collate(batch):
    lengths = torch.tensor([len(ids) for ids, _ in batch])
    x = torch.full((len(batch), int(lengths.max())), PAD, dtype=torch.long)
    for i, (ids, _) in enumerate(batch):
        x[i, : len(ids)] = torch.tensor(ids)
    y = torch.tensor([lab for _, lab in batch])
    return x, lengths, y


class BiLSTMClassifier(nn.Module):
    """Embedding -> 2-layer BiLSTM -> [max-pool ; mean-pool] -> dropout -> linear."""

    def __init__(self, vocab_size: int, emb_dim: int = 200, hidden: int = 128,
                 layers: int = 2, dropout: float = 0.4, n_classes: int = 2):
        super().__init__()
        self.emb = nn.Embedding(vocab_size, emb_dim, padding_idx=PAD)
        self.emb_drop = nn.Dropout(0.25)
        self.lstm = nn.LSTM(emb_dim, hidden, num_layers=layers, batch_first=True,
                            bidirectional=True, dropout=dropout if layers > 1 else 0.0)
        self.drop = nn.Dropout(dropout)
        self.fc = nn.Linear(4 * hidden, n_classes)

    def forward(self, x, lengths):
        e = self.emb_drop(self.emb(x))
        packed = nn.utils.rnn.pack_padded_sequence(e, lengths.cpu(), batch_first=True,
                                                   enforce_sorted=False)
        out, _ = self.lstm(packed)
        out, _ = nn.utils.rnn.pad_packed_sequence(out, batch_first=True)
        mask = (x[:, : out.size(1)] != PAD).unsqueeze(-1)
        max_pool = out.masked_fill(~mask, -1e4).max(dim=1).values
        mean_pool = (out * mask).sum(1) / mask.sum(1).clamp(min=1)
        return self.fc(self.drop(torch.cat([max_pool, mean_pool], dim=1)))


@torch.no_grad()
def predict(model, loader, device):
    model.eval()
    preds = []
    for x, lengths, _ in loader:
        preds.append(model(x.to(device), lengths).argmax(1).cpu())
    return torch.cat(preds).numpy()


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--epochs", type=int, default=10)
    ap.add_argument("--batch-size", type=int, default=64)
    ap.add_argument("--lr", type=float, default=2e-3)
    ap.add_argument("--patience", type=int, default=3)
    args = ap.parse_args()

    set_seed()
    ensure_dirs()
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"Device: {device}")
    splits = load_splits()
    tr, dev, te = splits["train"], splits["dev"], splits["test"]

    vocab = build_vocab(tr.text)
    print(f"Vocabulary size: {len(vocab):,}")
    mk = lambda df, shuffle: DataLoader(TextDataset(df.text, df.label, vocab),  # noqa: E731
                                        batch_size=args.batch_size, shuffle=shuffle,
                                        collate_fn=collate)
    train_dl, dev_dl, test_dl = mk(tr, True), mk(dev, False), mk(te, False)

    model = BiLSTMClassifier(len(vocab)).to(device)
    n_params = sum(p.numel() for p in model.parameters())
    print(f"Parameters: {n_params:,}")

    counts = np.bincount(tr.label, minlength=2)
    weights = torch.tensor(len(tr) / (2 * counts), dtype=torch.float, device=device)
    loss_fn = nn.CrossEntropyLoss(weight=weights)
    opt = torch.optim.Adam(model.parameters(), lr=args.lr, weight_decay=1e-6)

    history, best_f1, best_state, bad = [], -1.0, None, 0
    t0 = time.time()
    for epoch in range(1, args.epochs + 1):
        model.train()
        total = 0.0
        for x, lengths, y in train_dl:
            x, y = x.to(device), y.to(device)
            opt.zero_grad()
            loss = loss_fn(model(x, lengths), y)
            loss.backward()
            nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            opt.step()
            total += loss.item() * len(y)
        train_loss = total / len(tr)
        dev_f1 = f1_score(dev.label, predict(model, dev_dl, device), average="macro")
        history.append({"epoch": epoch, "train_loss": train_loss, "dev_f1_macro": dev_f1})
        print(f"epoch {epoch:2d}  train_loss={train_loss:.4f}  dev macro-F1={dev_f1:.4f}")
        if dev_f1 > best_f1:
            best_f1, bad = dev_f1, 0
            best_state = {k: v.detach().cpu().clone() for k, v in model.state_dict().items()}
        else:
            bad += 1
            if bad >= args.patience:
                print("Early stopping.")
                break
    train_time = time.time() - t0

    model.load_state_dict(best_state)
    pred = predict(model, test_dl, device)
    save_results("BiLSTM", "bilstm", te.label, pred,
                 {"dev_f1_macro": best_f1, "train_time_sec": train_time, "n_params": n_params,
                  "epochs_run": len(history)})
    (RESULTS_DIR / "history_bilstm.json").write_text(json.dumps(history, indent=2))

    out = MODELS_DIR / "bilstm"
    out.mkdir(parents=True, exist_ok=True)
    save_file(best_state, str(out / "model.safetensors"))
    (out / "vocab.json").write_text(json.dumps(vocab))
    print(f"Saved model to {out}")


if __name__ == "__main__":
    main()
