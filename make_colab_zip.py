"""Build edos_project.zip for uploading to Google Colab.

python make_colab_zip.py

Windows' built-in zip tools (Compress-Archive in Windows PowerShell 5.1) can store paths with
backslashes, which Linux/Colab does not treat as folders. This script always writes
forward-slash paths and includes only what Colab needs.
"""

from __future__ import annotations

import zipfile
from pathlib import Path

ROOT = Path(__file__).resolve().parent
OUT = ROOT / "edos_project.zip"
INCLUDE_DIRS = ["src", "notebooks"]
INCLUDE_FILES = ["requirements.txt", "requirements-colab.txt", "README.md", "how_to_run.md"]
SKIP_PARTS = {"__pycache__", ".ipynb_checkpoints"}


def main() -> None:
    files = [ROOT / f for f in INCLUDE_FILES if (ROOT / f).is_file()]
    for d in INCLUDE_DIRS:
        files += [p for p in sorted((ROOT / d).rglob("*"))
                  if p.is_file() and not SKIP_PARTS & set(p.parts) and p.suffix != ".pyc"]
    if not (ROOT / "src" / "__init__.py").is_file():
        raise SystemExit("src/__init__.py not found - run this from the project folder.")

    with zipfile.ZipFile(OUT, "w", zipfile.ZIP_DEFLATED) as z:
        for p in files:
            z.write(p, p.relative_to(ROOT).as_posix())  # as_posix() -> forward slashes
    print(f"Wrote {OUT} with {len(files)} files:")
    for p in files:
        print("  ", p.relative_to(ROOT).as_posix())


if __name__ == "__main__":
    main()
