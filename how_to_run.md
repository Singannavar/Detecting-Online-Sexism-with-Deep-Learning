# How to run the project

There are two ways to run it:

- **Option A: Google Colab (recommended).** Free GPU, DistilBERT trains in about 5 minutes.
- **Option B: your Windows PC (CPU).** Works without a GPU; the baseline and BiLSTM are quick,
  but DistilBERT takes 1 to 2 hours on a CPU.

Either way, every script writes its outputs to `results/` and `models/` inside the project
folder, which is where the README expects them.

---

## Option A: train on Google Colab

### A1. Make the upload zip (on your PC)

Open PowerShell in the `DL` folder (in File Explorer, type `powershell` in the address bar and
press Enter) and run:

```powershell
python make_colab_zip.py
```

It creates `edos_project.zip` in the `DL` folder and lists the 15 files inside it (`src/`,
`notebooks/`, `requirements.txt`, `requirements-colab.txt` and the two .md files). It leaves out `.venv`, `data` and
`models`, which are large and not needed.

Use this script rather than **Compress to ZIP file** or `Compress-Archive`. Windows' own zip
tools can store folder paths with backslashes (`src\data.py`), and Colab then cannot find the
`src` folder. The script always writes paths Colab understands. (The notebook can also repair
backslash paths, but the script is the reliable way.)

### A2. Open the notebook in Colab

1. Go to https://colab.research.google.com and choose **File > Upload notebook**.
2. Upload `notebooks/colab_train.ipynb`.
3. Choose **Runtime > Change runtime type > T4 GPU**, then **Save**.

### A3. Run the cells in order

| Cell | What it does | Time on T4 |
|---|---|---|
| 1. Upload the project | asks for `edos_project.zip` and unzips it | under 1 min |
| 2. Install dependencies | installs only the pinned Hugging Face packages from `requirements-colab.txt`; Colab's own PyTorch, NumPy, pandas and scikit-learn are kept | under 1 min |
| 3. Dataset + EDA | downloads EDOS, checks its checksum, makes the dataset figures | under 1 min |
| 4. Train | TF-IDF baseline, BiLSTM, then DistilBERT | about 1 + 2 + 5 min |
| 5. Compare + predict | builds the comparison table/chart and classifies two example posts | under 1 min |
| 6. Download | zips `results/` and `models/` into `edos_outputs.zip` and downloads it | 1 min |

Use **Runtime > Run all** if you prefer to run everything at once (you will still be asked to
pick the zip file in cell 1).

Cell 2 may print a pip warning that `datasets` requires an older `huggingface-hub`. This is
harmless, because the project does not use `datasets`. Carry on as long as the cell prints
`CUDA available: True`.

### A4. Copy the outputs back to your PC

1. Unzip `edos_outputs.zip`. It contains a `results` folder and a `models` folder.
2. Copy both folders into your `DL` folder and choose **Replace the files in the destination**.

```powershell
Expand-Archive -Path $HOME\Downloads\edos_outputs.zip -DestinationPath C:\Users\singa\Downloads\DL -Force
```

3. Open `results/comparison.md` and the `results/metrics_*.json` files and copy the numbers into
   the `<<...>>` placeholders in `README.md` (sections 9, 10 and 14). The images in the README
   point to `results/` and will show up automatically.

---

## Option B: run on your Windows PC

### B1. Requirements

- Windows 10/11 with **Python 3.12** (3.11 also works). Check with:

```powershell
py -3.12 --version
```

- About 3 GB of free disk space (PyTorch, the DistilBERT model and the dataset).
- An internet connection for the first run.

### B2. Create a virtual environment and install packages

Open PowerShell in the `DL` folder (in File Explorer, type `powershell` in the address bar and
press Enter).

```powershell
py -3.12 -m venv .venv
```

```powershell
.\.venv\Scripts\Activate.ps1
```

If PowerShell refuses to run the activation script, allow local scripts for your user once and
try again:

```powershell
Set-ExecutionPolicy -Scope CurrentUser -ExecutionPolicy RemoteSigned
```

Then install the pinned packages (the extra index gives the small CPU-only PyTorch build):

```powershell
python -m pip install --upgrade pip
```

```powershell
pip install -r requirements.txt --extra-index-url https://download.pytorch.org/whl/cpu
```

If you have an NVIDIA GPU, use `https://download.pytorch.org/whl/cu126` instead of `.../cpu`.

### B3. Download and check the dataset

```powershell
python -m src.data
```

Expected output: `Saved and verified 3,846,925 bytes`, followed by the row count of each
split (train 14,000, dev 2,000, test 4,000).

### B4. Explore the data (optional, for the report)

```powershell
python -m src.eda
```

Creates `results/eda_summary.json` and three figures (`eda_class_balance.png`,
`eda_categories.png`, `eda_lengths.png`).

### B5. Train and test the models

Run them in this order. Each prints a classification report and confusion matrix, and saves
its metrics, plot and model.

```powershell
python -m src.train_baseline
```

About 1 minute.

```powershell
python -m src.train_bilstm
```

About 10 minutes on a CPU. Options: `--epochs 10 --batch-size 64 --lr 0.002 --patience 3`.

```powershell
python -m src.train_distilbert
```

1 to 2 hours on a CPU. Progress and an ETA are printed every 50 steps. Options:

| Option | Default | Meaning |
|---|---|---|
| `--epochs` | 3 | training epochs (the best one on dev is kept) |
| `--batch-size` | 32 | training batch size; lower it if you run out of memory |
| `--lr` | 3e-5 | learning rate |
| `--max-len` | 128 | maximum tokens per post |
| `--train-limit N` | 0 (all) | train on only N random training posts |
| `--quick` | off | shortcut for `--train-limit 3000 --epochs 2` (about 15 min on CPU, lower accuracy) |
| `--threads N` | auto | number of CPU threads for PyTorch |

Use `--quick` only to check that everything works; report the numbers from a full run.

### B6. Compare the models

```powershell
python -m src.compare
```

Creates `results/comparison.csv`, `results/comparison.md` and `results/model_comparison.png`.
It skips any model that has not been trained yet.

### B7. Try the model on your own text

```powershell
python -m src.predict "Women are too emotional to be leaders" "The match last night was brilliant"
```

Prints the predicted label and its probability for each post. This needs a trained DistilBERT in
`models/distilbert` (from Colab or a local run).

---

## Troubleshooting

| Problem | Fix |
|---|---|
| `ModuleNotFoundError: No module named 'src'` | Run commands from the `DL` folder, with `python -m src.<script>` (not `python src/<script>.py`). |
| `No module named torch` | The virtual environment is not active. Run `.\.venv\Scripts\Activate.ps1` first. |
| Dataset download fails | Check your internet connection and run `python -m src.data` again; it tries the official GitHub file and then the Hugging Face mirror. |
| `checksum mismatch` | The download was corrupted or altered. Delete `data/raw/edos_labelled_aggregated.csv` and run `python -m src.data` again. |
| Out of memory while training DistilBERT | Add `--batch-size 16` (or 8). |
| DistilBERT is too slow on CPU | Use the Colab notebook (Option A). |
| Colab says `CUDA available: False` | Set **Runtime > Change runtime type > T4 GPU** and run the notebook again. |
| Colab cell 1 says `No src/ folder found in the zip` | Make the zip with `python make_colab_zip.py`, then in Colab choose **Runtime > Restart session** and run cell 1 again with the new zip. The error lists the files it did find. |
| Colab says `No module named 'src'` | The notebook lost its working folder, for example after a runtime restart. Use the latest `colab_train.ipynb`: every cell now moves into the project folder by itself. In an older copy, run `%cd /content/edos_project` and then re-run the failed cell. If a cell says `Project files not found`, the runtime was reset and its files are gone, so run the notebook again from cell 1. |
| Hugging Face prints a warning that some weights are newly initialised | Expected: the classification head is new and gets trained by the script. |

## Security notes

- No account, API key or token is needed for any step, and none should be added to the files.
- Only install packages from `requirements.txt`; the versions are pinned.
- Models are saved and loaded as safetensors, JSON and NumPy files, never as pickle. Do not load
  model files from people you do not trust with other tools that use pickle.
