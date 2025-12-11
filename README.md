# Imbalanced Credit Card Fraud Detection with Tabular Deep Learning

This repository accompanies the presentation **“Imbalanced Credit Card Fraud Detection with Tabular Deep Learning”**.  
It implements a compact MLP with imbalance-aware training and compares against strong non‑DL baselines (Logistic Regression, Random Forest, XGBoost).  
The pipeline uses a **chronological split** to avoid time leakage, supports **threshold tuning** on the PR curve, and applies optional **probability calibration** (Platt/Isotonic).

---

## Dataset
- **Kaggle Credit Card Fraud (2013)**, 284,807 transactions, 492 frauds (≈0.172% positives).  
  Link: https://www.kaggle.com/mlg-ulb/creditcardfraud  
- Place the downloaded `creditcard.csv` under `data/` (or pass `--data_csv` to scripts).

> The demo does **not** require the Kaggle file; it runs on `demo/sample_transactions.csv` to verify end‑to‑end behavior.

---

## Environment Setup

```bash
python -m venv .venv
.\.venv\Scripts\Activate.ps1

pip install -r requirements.txt

pip install pytorch-tabnet

```
### Get the dataset automatically 

```bash
# 1) Ensure credentials exist at ~/.kaggle/kaggle.json or env vars KAGGLE_USERNAME/KAGGLE_KEY
# 2) Install deps (already in requirements.txt)
pip install -r requirements.txt
# 3) Run the downloader
python scripts/download_kaggle.py
# 4) Verify
dir .\data\creditcard.csv
```

---

## Project Structure
```
├── README.md
├── requirements.txt
├── src/
│   ├── main.py        # Train/eval entry
│   ├── utils.py       # Data, metrics, splits, calibration helpers
│   ├── model.py       # MLP, losses
│   ├── config.py      # Centralized hyperparameters
├── data/
│   └── creditcard.csv (put here, optional for training)
├── checkpoints/       # Saved model weights/checkpoints
├── demo/
│   ├── demo.py        # Minimal runnable demo
│   └── sample_transactions.csv  # Toy inputs for demo
└── results/           # Metrics, predictions, figs
```

---

## How to Run (Training on Kaggle Data)

```bash
# Train MLP with weighted BCE, then evaluate on test set
python -m src.main --mode train_mlp --data_csv data/creditcard.csv

# Evaluate the saved checkpoint (if already trained)
python -m src.main --mode eval --data_csv data/creditcard.csv --ckpt checkpoints/mlp.pt

# Train non‑DL baselines and XGBoost
python -m src.main --mode train_baselines --data_csv data/creditcard.csv

python -m src.main --mode train_tabnet --data_csv data/creditcard.csv
```
Artifacts (metrics, curves, predictions) will be written under `results/`.

---

## Demo

The demo loads a tiny pre-generated sample CSV and a pre-trained checkpoint **if present**.
If `checkpoints/mlp.pt` is missing, the demo initializes the model and still produces probability scores.


```bash
python -m demo.demo
```

Outputs:
- `results/demo_predictions.csv`: predicted probabilities and ground-truth labels for the test split.
- `results/demo_readme.txt`: a brief log of the run (paths, checkpoint status, metrics summary).
- `results/demo_metrics.json`: AUC metrics for the test split.

---

## Expected Output

After training on Kaggle data you should see metrics printed like:

```
ROC-AUC: 0.97+
PR-AUC : 0.80+
Recall@Precision=0.90: ~0.65–0.75 (varies by run)
```

Exact values depend on random seed, class weighting, loss, and calibration.

---

## Pre‑trained Model

the link here:

 **Pre‑trained MLP:** https://drive.google.com/file/d/1kH_ftpUVEp2SuiZ8GioAx-W0VjIzjadl/view?usp=drive_link
The demo will automatically load `checkpoints/mlp.pt` if present locally.

---

## Reproducibility & Hyperparameters

- Central config lives in `src/config.py`.  
- Key choices: AdamW (lr=1e-3), batch size 4096, epochs 30 with early stopping (patience 5), weighted BCE or focal loss (γ=2), optional Platt scaling.
- Chronological split: first 70% train, next 10% val, final 20% test by ascending `Time`.

To reproduce, set a fixed `--seed` (default 42) and run the same commands.

---

## Acknowledgments

- Dataset: **Kaggle — Credit Card Fraud Detection (2013)**  
- Implementations use **PyTorch**, **scikit‑learn**, and **XGBoost**.
- Platt/Isotonic calibration adapted from standard scikit‑learn recipes.






