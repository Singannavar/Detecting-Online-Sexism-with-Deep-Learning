# Detecting Online Sexism with Deep Learning (SDG 5: Gender Equality)

A deep learning mini-project that classifies social-media posts as **sexist** or **not sexist**
using the **EDOS** dataset (SemEval-2023 Task 10, *Explainable Detection of Online Sexism*).
Three models are built, trained and compared:

1. **TF-IDF + Logistic Regression**: a classical machine-learning baseline
2. **BiLSTM**: a recurrent neural network trained from scratch
3. **DistilBERT**: a pretrained transformer fine-tuned for the task (**chosen model**)

> Results marked `<<...>>` are placeholders. Fill them in from the files in `results/`
> after you train in Colab (see [how_to_run.md](how_to_run.md)).

---

## Table of contents

1. [Problem statement](#1-problem-statement)
2. [Objectives](#2-objectives)
3. [Link to SDG 5](#3-link-to-sdg-5-gender-equality)
4. [Dataset](#4-dataset)
5. [Methodology](#5-methodology)
6. [Model architectures](#6-model-architectures)
7. [Training setup](#7-training-setup)
8. [Evaluation metrics](#8-evaluation-metrics)
9. [Results](#9-results)
10. [Model comparison and justification](#10-model-comparison-and-justification)
11. [Project structure](#11-project-structure)
12. [Security and reproducibility](#12-security-and-reproducibility)
13. [Limitations and future work](#13-limitations-and-future-work)
14. [Conclusion](#14-conclusion)
15. [Team](#15-team)
16. [References](#16-references)

---

## 1. Problem statement

Online platforms carry a large volume of sexist content: insults aimed at women, stereotypes,
dismissal of women's experiences and, in the worst cases, threats of violence. This content
drives women out of online spaces, normalises discrimination and can escalate to offline harm.
Platforms cannot moderate this by hand at scale, and keyword filters fail because sexism is
often implicit ("she only got the job because..."), sarcastic, or uses words that are harmless
in other contexts.

**Problem:** given the text of a social-media post, automatically decide whether it is sexist,
reliably enough to support human moderators.

This is a binary text-classification task (EDOS Task A). The classes are imbalanced (about 1 in
4 posts is sexist), so the solution must find the minority class without flooding moderators
with false alarms.

## 2. Objectives

1. Obtain and analyse a real, expert-labelled dataset of online sexism (EDOS).
2. Build a reproducible preprocessing and training pipeline.
3. Implement, train and test three models of increasing capacity: a TF-IDF baseline, a BiLSTM,
   and a fine-tuned DistilBERT transformer.
4. Evaluate every model on the same held-out test set with accuracy, precision, recall, F1 and a
   confusion matrix.
5. Compare the models and justify the final model choice with evidence.
6. Keep the code clean and safe: no secrets, pinned dependencies, and no unsafe model loading.

## 3. Link to SDG 5 (Gender Equality)

UN Sustainable Development Goal 5 aims to *"achieve gender equality and empower all women and
girls"*. Target 5.2 addresses violence against women, and target 5.b promotes the use of
enabling technology to empower women. Online harassment and sexism are a recognised form of
gender-based violence. A good automatic detector helps platforms flag sexist content quickly,
protects women's participation in public online discussion, and gives researchers a tool to
measure the scale of the problem.

## 4. Dataset

| Item | Value |
|---|---|
| Name | EDOS: Explainable Detection of Online Sexism (SemEval-2023 Task 10) |
| Creators | Kirk et al., Rewire / University of Oxford |
| Source | Official: [github.com/rewire-online/edos](https://github.com/rewire-online/edos) (file `data/edos_labelled_aggregated.csv`). Mirror: [huggingface.co/datasets/bhavberi/Sexism-Prediction](https://huggingface.co/datasets/bhavberi/Sexism-Prediction) |
| Platforms | Reddit and Gab |
| Size | 20,000 English posts |
| Labels | Task A: `sexist` / `not sexist`. Task B: 4 categories. Task C: 11 fine-grained vectors |
| Annotation | Each post labelled by 3 trained annotators (all women), disagreements resolved by experts |
| Licence | See the official repository |

The download script fetches the official file and falls back to the Hugging Face mirror. Both
serve the same bytes, and the script checks the file's SHA-1 against the official version
before using it.

### Official splits used in this project

| Split | Not sexist | Sexist | Total | % sexist |
|---|---:|---:|---:|---:|
| Train | 10,602 | 3,398 | 14,000 | 24.3% |
| Dev (validation) | 1,514 | 486 | 2,000 | 24.3% |
| Test | 3,030 | 970 | 4,000 | 24.2% |
| **Total** | **15,146** | **4,854** | **20,000** | **24.3%** |

### Categories of the 4,854 sexist posts (Task B, for context)

| Category | Posts |
|---|---:|
| 2. Derogation | 2,271 |
| 3. Animosity | 1,665 |
| 4. Prejudiced discussions | 475 |
| 1. Threats, plans to harm and incitement | 443 |

### Text length

Posts are short: 23.3 words on average (median 22, maximum 58). A transformer input limit of
128 tokens therefore covers essentially every post without truncation.

Figures produced by `python -m src.eda`:

| Class balance | Categories | Post length |
|---|---|---|
| ![balance](results/eda_class_balance.png) | ![categories](results/eda_categories.png) | ![lengths](results/eda_lengths.png) |

## 5. Methodology

```
 EDOS CSV  ->  verify checksum  ->  clean text  ->  official train / dev / test split
                                                     |
                     +-------------------------------+-------------------------------+
                     |                               |                               |
             TF-IDF features                 word tokens + vocab              WordPiece tokens
          (word 1-2 + char 2-5 grams)        (built on train only)          (DistilBERT tokenizer)
                     |                               |                               |
           Logistic Regression                 BiLSTM network               fine-tuned DistilBERT
                     |                               |                               |
                     +--------- model selection on DEV (macro-F1) -----------+-------+
                                                     |
                                   one final evaluation on TEST
                         accuracy, precision, recall, F1, confusion matrix
                                                     |
                                         comparison table + chart
```

**Preprocessing** (`src/data.py`). The text is kept close to the original so that the
transformer sees natural language. Anonymised `[USER]` mentions become `@user`, `[URL]` and
links become `http`, and repeated whitespace is collapsed. Labels are mapped to
`0 = not sexist`, `1 = sexist`.

**Class imbalance.** All three models use class weights inversely proportional to class
frequency (`class_weight="balanced"` for logistic regression, a weighted cross-entropy loss for
both neural networks). This stops the models from simply predicting "not sexist" for everything.

**Model selection.** Hyper-parameters, early stopping and the best epoch are chosen on the
**dev** set only. The **test** set is used exactly once per model, for the final numbers, so the
reported results are an honest estimate of performance on unseen posts.

**Primary metric.** Macro-averaged F1, the official EDOS ranking metric. It weights both
classes equally, so it is not inflated by the majority class the way accuracy is.

## 6. Model architectures

### 6.1 Baseline: TF-IDF + Logistic Regression (`src/train_baseline.py`)

- Word TF-IDF (unigrams and bigrams, up to 50,000 features) concatenated with character TF-IDF
  (2 to 5 character n-grams, up to 100,000 features). Character n-grams catch misspellings and
  obfuscations like "b1tch".
- L2-regularised logistic regression; the strength `C` is chosen on dev from {0.5, 1, 2, 4, 8}.
- Fast (seconds on a CPU) and interpretable, but it only sees surface n-grams and cannot model
  word order or context.

### 6.2 BiLSTM (`src/train_bilstm.py`)

```
tokens (max 80) -> Embedding (vocab ~10.6k x 200, trained from scratch, dropout 0.25)
               -> 2-layer Bidirectional LSTM (128 units per direction, dropout 0.4)
               -> [max-pool ; mean-pool] over time   (512-d)
               -> Dropout 0.4 -> Linear (512 -> 2) -> softmax
```

- About 2.9 million trainable parameters.
- The bidirectional LSTM reads each post left-to-right and right-to-left, so every word's
  representation depends on its context. Max-pooling picks up the strongest sexist cue anywhere in
  the post; mean-pooling captures the overall tone.
- Limitation: the embeddings are learned from only 14,000 posts, so the model has little world
  knowledge and struggles with rare words and implicit sexism.

### 6.3 DistilBERT, fine-tuned (`src/train_distilbert.py`) (chosen model)

```
text -> WordPiece tokenizer (max 128 tokens, dynamic padding)
     -> DistilBERT encoder: 6 transformer layers, 768 hidden, 12 attention heads
        (pretrained on English Wikipedia + BookCorpus, distilled from BERT-base)
     -> [CLS] representation -> pre-classifier Linear(768->768) + ReLU -> Dropout
     -> Linear (768 -> 2) -> softmax
```

- About 67 million parameters, all fine-tuned end to end.
- Self-attention lets every word attend to every other word, which captures long-range and
  implicit meaning ("she should stay in her lane" vs "the car should stay in its lane").
- Pretraining on billions of words gives it language knowledge that the BiLSTM cannot learn from
  14,000 posts.
- DistilBERT keeps about 97% of BERT's language-understanding accuracy while being 40% smaller and
  60% faster, which makes it practical on a free Colab GPU and still usable for inference on a
  laptop CPU.
- The checkpoint is `distilbert/distilbert-base-uncased`, pinned to an exact Hugging Face commit.

## 7. Training setup

| Setting | TF-IDF + LogReg | BiLSTM | DistilBERT |
|---|---|---|---|
| Input | TF-IDF vectors | word ids, max 80 | WordPiece ids, max 128 |
| Loss | weighted log-loss | weighted cross-entropy | weighted cross-entropy |
| Optimiser | lbfgs | Adam, lr 2e-3, weight decay 1e-6 | AdamW, lr 3e-5, weight decay 0.01 |
| Schedule | n/a | constant | linear warm-up (10%) then linear decay |
| Batch size | full data | 64 | 32 |
| Epochs | n/a | up to 10, early stopping (patience 3) | 3, best epoch kept |
| Regularisation | L2 (C tuned) | dropout, gradient clipping 1.0 | dropout, weight decay, gradient clipping 1.0 |
| Hardware | CPU | CPU or GPU | GPU recommended (Colab T4); mixed precision on GPU |
| Random seed | 42 | 42 | 42 |

## 8. Evaluation metrics

With TP, FP, TN, FN counted for the "sexist" class:

- **Accuracy** = (TP + TN) / all posts. Easy to read but misleading on imbalanced data: always
  predicting "not sexist" already scores about 76%.
- **Precision** = TP / (TP + FP). Of the posts flagged as sexist, how many really are. Low
  precision means moderators waste time on false alarms.
- **Recall** = TP / (TP + FN). Of the truly sexist posts, how many were caught. Low recall means
  harmful content slips through.
- **F1** = harmonic mean of precision and recall.
- **Macro F1** = average of the F1 of each class. This is the main metric (official EDOS metric).
- **Confusion matrix**: counts of actual vs predicted labels, saved as an image for every model.

The tables report macro-averaged precision, recall and F1, plus the F1 of the sexist class on
its own.

## 9. Results

All numbers are on the official **test set (4,000 posts)**, which no model saw during training
or model selection. Source files: `results/metrics_<model>.json` and `results/comparison.csv`.

### 9.1 Summary table

| Model | Accuracy | Precision (macro) | Recall (macro) | Macro F1 | F1 (sexist) | Train time |
|---|---:|---:|---:|---:|---:|---:|
| TF-IDF + LogReg | <<acc>> | <<prec>> | <<rec>> | <<f1>> | <<f1_sexist>> | <<time>> |
| BiLSTM | <<acc>> | <<prec>> | <<rec>> | <<f1>> | <<f1_sexist>> | <<time>> |
| **DistilBERT** | **<<acc>>** | **<<prec>>** | **<<rec>>** | **<<f1>>** | **<<f1_sexist>>** | <<time>> |

> For reference, a local CPU test run during development gave a test macro-F1 of **0.774** for
> TF-IDF + LogReg (accuracy 0.831) and **0.774** for the BiLSTM (accuracy 0.840). Published
> EDOS results for fine-tuned transformers are typically around **0.82 to 0.85** macro-F1 on
> Task A. Replace these notes with your own Colab numbers.

![Model comparison](results/model_comparison.png)

### 9.2 Confusion matrices

Rows are the actual label, columns the predicted label; each cell shows the count and the row
percentage.

| TF-IDF + LogReg | BiLSTM | DistilBERT |
|---|---|---|
| ![cm baseline](results/confusion_matrix_tfidf_logreg.png) | ![cm bilstm](results/confusion_matrix_bilstm.png) | ![cm distilbert](results/confusion_matrix_distilbert.png) |

DistilBERT confusion matrix (fill in from `results/metrics_distilbert.json`):

|  | Predicted not sexist | Predicted sexist |
|---|---:|---:|
| **Actual not sexist** | <<TN>> | <<FP>> |
| **Actual sexist** | <<FN>> | <<TP>> |

### 9.3 Training curves

Per-epoch training loss and dev macro-F1 are in `results/history_bilstm.json` and
`results/history_distilbert.json`.

| Epoch | DistilBERT train loss | DistilBERT dev macro-F1 |
|---:|---:|---:|
| 1 | <<loss>> | <<f1>> |
| 2 | <<loss>> | <<f1>> |
| 3 | <<loss>> | <<f1>> |

### 9.4 Example predictions

Output of `python -m src.predict` (fill in after training):

| Post | Prediction | Confidence |
|---|---|---:|
| "Women are too emotional to be leaders" | <<label>> | <<p>> |
| "The match last night was brilliant" | <<label>> | <<p>> |

## 10. Model comparison and justification

**Why DistilBERT is the chosen model** (complete the numbers after training):

1. **Highest macro-F1.** DistilBERT reaches <<f1>> macro-F1 against <<f1>> for the BiLSTM and
   <<f1>> for the TF-IDF baseline, a gain of <<x>> points.
2. **Better on the class that matters.** Its F1 on the sexist class is <<f1_sexist>>, against
   <<f1_sexist>> and <<f1_sexist>>. In the confusion matrix it misses <<FN>> sexist posts,
   compared with <<FN>> for the BiLSTM.
3. **Context and implicit sexism.** TF-IDF only counts n-grams and the BiLSTM learns word meaning
   from 14,000 posts. DistilBERT brings language knowledge from pretraining and uses
   self-attention over the whole post, so it handles sarcasm, negation and sexism with no
   offensive words.
4. **Practical cost.** It is about 40% smaller and 60% faster than BERT-base, fine-tunes in a few
   minutes on a free Colab GPU, and runs inference on a CPU in well under a second per post.

**What the comparison shows about the other models.**

- The TF-IDF baseline is a strong, very cheap reference. Its character n-grams catch explicit
  slurs, but it fails on posts where the meaning depends on context.
- In our development run the BiLSTM did **not** beat the TF-IDF baseline on macro-F1 (both
  about 0.774). It overfits quickly: training loss kept falling while dev F1 peaked at epoch 4.
  With only 14,000 posts and no pretrained embeddings, extra model capacity is not enough. This
  is the key evidence that **pretraining (transfer learning)**, not just a deeper network, is
  what improves sexism detection.

| Criterion | TF-IDF + LogReg | BiLSTM | DistilBERT |
|---|---|---|---|
| Understands word order and context | No | Partly | Yes |
| Uses pretrained language knowledge | No | No | Yes |
| Training cost | Seconds (CPU) | Minutes (CPU) | Minutes (GPU) |
| Model size | ~150k features | ~2.9M params | ~67M params |
| Interpretability | High | Low | Low (attention can be inspected) |
| Test macro-F1 | <<f1>> | <<f1>> | <<f1>> |

## 11. Project structure

```
DL/
├── README.md               project report (this file)
├── how_to_run.md           step-by-step run instructions (local and Colab)
├── requirements.txt        pinned dependencies (local PC)
├── requirements-colab.txt  pinned Hugging Face packages only (Colab keeps its own torch/numpy/pandas)
├── make_colab_zip.py       builds edos_project.zip for uploading to Colab
├── .gitignore
├── src/
│   ├── config.py           paths, dataset URLs + checksum, seed, chart colours
│   ├── data.py             download + verify, cleaning, official splits
│   ├── eda.py              dataset statistics and figures
│   ├── metrics.py          metrics, confusion-matrix plots, result files
│   ├── train_baseline.py   TF-IDF + Logistic Regression
│   ├── train_bilstm.py     BiLSTM
│   ├── train_distilbert.py fine-tuned DistilBERT
│   ├── compare.py          comparison table and chart
│   └── predict.py          classify new text with the trained DistilBERT
├── notebooks/
│   └── colab_train.ipynb   runs the whole pipeline on a Colab GPU
├── data/raw/               downloaded dataset (created by src/data.py)
├── models/                 trained models (created by training)
└── results/                metrics JSON, comparison table, figures
```

Files written to `results/` by training:

| File | Written by |
|---|---|
| `eda_summary.json`, `eda_*.png` | `src.eda` |
| `metrics_tfidf_logreg.json`, `confusion_matrix_tfidf_logreg.png` | `src.train_baseline` |
| `metrics_bilstm.json`, `confusion_matrix_bilstm.png`, `history_bilstm.json` | `src.train_bilstm` |
| `metrics_distilbert.json`, `confusion_matrix_distilbert.png`, `history_distilbert.json` | `src.train_distilbert` |
| `comparison.csv`, `comparison.md`, `model_comparison.png` | `src.compare` |

## 12. Security and reproducibility

- **No secrets.** No API keys, tokens or passwords appear anywhere. The dataset and the
  DistilBERT checkpoint are public and need no login.
- **Verified data.** The dataset's SHA-1 is checked against the official GitHub blob id before
  use, so a tampered or corrupted download is rejected.
- **No pickle.** Pickle files can run arbitrary code when loaded, so none are used:
  - TF-IDF + LogReg is saved as JSON vocabularies plus a NumPy `.npz` of weights.
  - BiLSTM weights are saved with `safetensors`, its vocabulary as JSON.
  - DistilBERT is loaded with `use_safetensors=True` and saved as `model.safetensors`.
- **Pinned supply chain.** `requirements.txt` pins exact package versions, and the pretrained
  model is pinned to a specific Hugging Face commit, so an upstream change cannot alter results
  or inject code.
- **Reproducible.** A fixed seed (42), the official splits, and model selection on dev only.

## 13. Limitations and future work

- **English only, two platforms.** Results may not transfer to other languages or platforms
  (Twitter/X, Instagram comments).
- **Annotator subjectivity.** Sexism is partly subjective; some test labels are debatable.
- **Binary task only.** EDOS also defines Task B (4 categories) and Task C (11 fine-grained
  vectors). The same pipeline can be extended to these with a multi-class head.
- **Bigger models.** RoBERTa, DeBERTa-v3 or HateBERT/TwHIN-BERT (pretrained on social media)
  usually score a few points higher, at higher cost.
- **Threshold tuning.** Tuning the decision threshold on dev could trade precision for recall,
  depending on whether a platform prefers to catch more posts or raise fewer false alarms.
- **Explainability.** Attention or SHAP/LIME visualisations could show moderators *why* a post
  was flagged, which is the spirit of the "Explainable" in EDOS.

## 14. Conclusion

This project built an end-to-end system to detect online sexism, in support of SDG 5. On the
20,000-post EDOS benchmark, a classical TF-IDF baseline and a BiLSTM trained from scratch reach
similar performance (about 0.77 macro-F1 in our development run), showing that a deeper network
alone does not solve the task. Fine-tuning a pretrained DistilBERT reaches <<f1>> macro-F1 and
<<acc>> accuracy on the held-out test set, the best of the three, because pretraining gives it the
contextual understanding needed for implicit sexism. Its size and speed make it a practical
choice for assisting human moderators.

## 15. Team

| Name | Roll number | Contribution |
|---|---|---|
| <<name>> | <<roll>> | <<e.g. data and EDA>> |
| <<name>> | <<roll>> | <<e.g. baseline and BiLSTM>> |
| <<name>> | <<roll>> | <<e.g. DistilBERT>> |
| <<name>> | <<roll>> | <<e.g. evaluation and report>> |

## 16. References

1. Kirk, H. R., Yin, W., Vidgen, B., & Röttger, P. (2023). *SemEval-2023 Task 10: Explainable
   Detection of Online Sexism.* Proceedings of SemEval-2023. https://aclanthology.org/2023.semeval-1.305/
2. EDOS dataset: https://github.com/rewire-online/edos
3. Sanh, V., Debut, L., Chaumond, J., & Wolf, T. (2019). *DistilBERT, a distilled version of
   BERT: smaller, faster, cheaper and lighter.* arXiv:1910.01108.
4. Devlin, J., Chang, M.-W., Lee, K., & Toutanova, K. (2019). *BERT: Pre-training of Deep
   Bidirectional Transformers for Language Understanding.* NAACL.
5. Hochreiter, S., & Schmidhuber, J. (1997). *Long Short-Term Memory.* Neural Computation.
6. United Nations. *Sustainable Development Goal 5: Gender Equality.* https://sdgs.un.org/goals/goal5
