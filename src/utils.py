from __future__ import annotations
import json
from dataclasses import dataclass
from typing import Tuple, Dict, Any
import numpy as np
import pandas as pd
from sklearn.preprocessing import StandardScaler
from sklearn.metrics import roc_auc_score, average_precision_score, precision_recall_curve
from sklearn.linear_model import LogisticRegression
from sklearn.calibration import CalibratedClassifierCV

# ---------- Data ----------

FEATURES = [f"V{i}" for i in range(1, 29)] + ["Amount", "Time"]
TARGET = "Class"

@dataclass
class Split:
    X_train: np.ndarray
    y_train: np.ndarray
    X_val: np.ndarray
    y_val: np.ndarray
    X_test: np.ndarray
    y_test: np.ndarray
    scaler: StandardScaler

def load_creditcard_csv(path: str) -> pd.DataFrame:
    df = pd.read_csv(path)
    # Remove exact duplicates if any
    df = df.drop_duplicates()
    return df

def chronological_split(df: pd.DataFrame, train_frac=0.7, val_frac=0.1) -> Tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame]:
    df = df.sort_values(by="Time").reset_index(drop=True)
    n = len(df)
    n_train = int(n * train_frac)
    n_val = int(n * (train_frac + val_frac))
    train = df.iloc[:n_train]
    val = df.iloc[n_train:n_val]
    test = df.iloc[n_val:]
    return train, val, test

def prepare_arrays(train: pd.DataFrame, val: pd.DataFrame, test: pd.DataFrame) -> Split:
    # Standardize Amount; scale all features
    scaler = StandardScaler()
    X_train = scaler.fit_transform(train[FEATURES])
    X_val = scaler.transform(val[FEATURES])
    X_test = scaler.transform(test[FEATURES])
    y_train = train[TARGET].astype(np.float32).values
    y_val = val[TARGET].astype(np.float32).values
    y_test = test[TARGET].astype(np.float32).values
    return Split(X_train, y_train, X_val, y_val, X_test, y_test, scaler)

# ---------- Metrics & Thresholding ----------

def pr_threshold_at_precision(y_true: np.ndarray, prob: np.ndarray, precision_target=0.90) -> Tuple[float, Dict[str, float]]:
    prec, rec, thr = precision_recall_curve(y_true, prob)
    # precision_recall_curve returns last precision=1 for threshold=None; align lengths
    thr = np.append(thr, 1.0)
    mask = prec >= precision_target
    if not np.any(mask):
        # fallback to best F1
        f1 = 2 * prec * rec / (prec + rec + 1e-12)
        i = np.nanargmax(f1)
    else:
        i = np.argmax(rec[mask])
        # map back to original index
        idxs = np.where(mask)[0]
        i = idxs[np.argmax(rec[mask])]
    threshold = thr[i]
    return float(threshold), {
        "precision": float(prec[i]),
        "recall": float(rec[i]),
    }

def compute_metrics(y_true: np.ndarray, prob: np.ndarray) -> Dict[str, float]:
    return {
        "roc_auc": float(roc_auc_score(y_true, prob)),
        "pr_auc": float(average_precision_score(y_true, prob)),
    }

# ---------- Calibration ----------

def platt_scaling_fit(val_logits: np.ndarray, y_val: np.ndarray) -> Any:
    lr = LogisticRegression(max_iter=1000)
    val_logits = val_logits.reshape(-1, 1)
    lr.fit(val_logits, y_val.astype(int))
    return lr

def platt_scaling_apply(lr: Any, logits: np.ndarray) -> np.ndarray:
    return lr.predict_proba(logits.reshape(-1,1))[:,1]

def isotonic_fit(val_prob: np.ndarray, y_val: np.ndarray) -> Any:
    # Use a dummy base estimator with probabilities
    class ProbWrapper:
        def fit(self, X, y): pass
        def predict_proba(self, X): return np.c_[1-X, X]
    iso = CalibratedClassifierCV(ProbWrapper(), method="isotonic", cv="prefit")
    # Fake fit by providing the probabilities as "decision function"
    # CalibratedClassifierCV expects base estimator to be already fit; using wrapper
    iso.fit(val_prob.reshape(-1,1), y_val.astype(int))
    return iso

def isotonic_apply(iso: Any, prob: np.ndarray) -> np.ndarray:
    return iso.predict_proba(prob.reshape(-1,1))[:,1]

# ---------- JSON helpers ----------
def save_json(path: str, obj: Dict[str, Any]):
    with open(path, "w") as f:
        json.dump(obj, f, indent=2)
