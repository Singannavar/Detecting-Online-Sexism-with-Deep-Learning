"""Download, verify, clean and split the EDOS dataset.

Run directly to download the data:  python -m src.data
"""

from __future__ import annotations

import hashlib
import re
import urllib.request

import pandas as pd

from .config import DATA_FILE, DATA_GIT_BLOB_SHA1, DATA_URLS, ensure_dirs

_USER_RE = re.compile(r"\[USER\]")
_URL_RE = re.compile(r"\[URL\]|https?://\S+")
_WS_RE = re.compile(r"\s+")


def git_blob_sha1(data: bytes) -> str:
    """SHA-1 the way git hashes a file, so it can be compared with the GitHub blob id."""
    header = f"blob {len(data)}\0".encode()
    return hashlib.sha1(header + data).hexdigest()


def download(force: bool = False) -> None:
    """Fetch the CSV from the official repo, falling back to the HF mirror, and verify it."""
    ensure_dirs()
    if DATA_FILE.exists() and not force:
        if git_blob_sha1(DATA_FILE.read_bytes()) == DATA_GIT_BLOB_SHA1:
            print(f"Dataset already present and verified: {DATA_FILE}")
            return
        print("Existing file failed the checksum; downloading again.")

    last_err: Exception | None = None
    for url in DATA_URLS:
        try:
            print(f"Downloading {url}")
            req = urllib.request.Request(url, headers={"User-Agent": "edos-student-project"})
            with urllib.request.urlopen(req, timeout=60) as resp:
                data = resp.read()
            digest = git_blob_sha1(data)
            if digest != DATA_GIT_BLOB_SHA1:
                raise ValueError(f"checksum mismatch ({digest})")
            DATA_FILE.write_bytes(data)
            print(f"Saved and verified {len(data):,} bytes -> {DATA_FILE}")
            return
        except Exception as err:  # try the next mirror
            print(f"  failed: {err}")
            last_err = err
    raise RuntimeError(f"Could not download the EDOS dataset: {last_err}")


def clean_text(text: str) -> str:
    """Light normalisation. Transformers get this text too, so keep it minimal."""
    text = _USER_RE.sub("@user", str(text))
    text = _URL_RE.sub("http", text)
    return _WS_RE.sub(" ", text).strip()


def load_splits() -> dict[str, pd.DataFrame]:
    """Return the official train / dev / test splits with `text` and integer `label` columns."""
    if not DATA_FILE.exists():
        download()
    df = pd.read_csv(DATA_FILE)
    df["text"] = df["text"].map(clean_text)
    df["label"] = (df["label_sexist"] == "sexist").astype(int)
    return {s: df[df["split"] == s].reset_index(drop=True) for s in ("train", "dev", "test")}


if __name__ == "__main__":
    download()
    for name, part in load_splits().items():
        print(f"{name:5s} {len(part):6,d} rows, {part['label'].mean():.1%} sexist")
