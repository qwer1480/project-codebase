# demo/demo.py
import os
import json
import warnings
from typing import Dict, Any

import numpy as np
import pandas as pd
import torch
from sklearn.model_selection import StratifiedShuffleSplit

# Project modules
from src.model import MLP
from src.utils import FEATURES, TARGET, prepare_arrays, compute_metrics
from src.config import Config


def stratified_60_20_20(df: pd.DataFrame, random_state: int = 42):
    """
    Stratified split to ensure each split contains both classes.
    This avoids undefined metrics when the test set has only one class.
    """
    y = df[TARGET].values

    # First: carve out 20% as test
    sss1 = StratifiedShuffleSplit(n_splits=1, test_size=0.20, random_state=random_state)
    idx_trainval, idx_test = next(sss1.split(df, y))
    df_trainval, df_test = df.iloc[idx_trainval], df.iloc[idx_test]
    y_trainval = y[idx_trainval]

    # Second: from trainval, carve out 25% as val (i.e., 20% of total)
    sss2 = StratifiedShuffleSplit(n_splits=1, test_size=0.25, random_state=random_state)
    idx_tr, idx_val = next(sss2.split(df_trainval, y_trainval))
    df_train = df_trainval.iloc[idx_tr]
    df_val = df_trainval.iloc[idx_val]

    return df_train, df_val, df_test


def safe_compute_metrics(y_true: np.ndarray, prob: np.ndarray) -> Dict[str, Any]:
    """
    Guard against one-class test sets.
    If only one class exists, return None-like metrics with a descriptive note.
    """
    if np.min(y_true) == np.max(y_true):
        return {
            "roc_auc": None,
            "pr_auc": None,
            "note": "Test set contains only one class; ROC-AUC/PR-AUC are undefined."
        }
    return compute_metrics(y_true, prob)


def load_checkpoint_if_any(model: torch.nn.Module, ckpt_path: str, device: torch.device) -> bool:
    """
    Load pretrained weights from checkpoints/mlp.pt if present.
    Supports two formats:
      (1) {'state_dict': ...}
      (2) raw state_dict
    Returns True if loaded successfully, else False.
    """
    if not os.path.exists(ckpt_path):
        print(f"[Demo] Checkpoint not found: {ckpt_path}. Using randomly initialized model.")
        return False

    print(f"[Demo] Loading checkpoint: {ckpt_path}")
    ckpt = torch.load(ckpt_path, map_location=device)
    state_dict = ckpt.get("state_dict", ckpt) if isinstance(ckpt, dict) else ckpt

    missing, unexpected = model.load_state_dict(state_dict, strict=False)
    if missing or unexpected:
        print(f"[Demo] Warning - missing keys: {missing}, unexpected keys: {unexpected}")
    return True


def main():
    warnings.filterwarnings("ignore")  # hide noisy warnings for a clean demo log

    # Resolve important paths
    base_dir = os.path.dirname(os.path.abspath(__file__))      # demo/
    root_dir = os.path.dirname(base_dir)                       # project root
    csv_path = os.path.join(base_dir, "sample_transactions.csv")
    ckpt_path = os.path.join(root_dir, "checkpoints", "mlp.pt")
    results_dir = os.path.join(root_dir, "results")
    os.makedirs(results_dir, exist_ok=True)

    # Load config
    cfg = Config()

    # Load demo CSV
    if not os.path.exists(csv_path):
        raise FileNotFoundError(
            f"Cannot find demo CSV at {csv_path}. "
            f"Please ensure 'demo/sample_transactions.csv' exists."
        )
    df = pd.read_csv(csv_path)

    # Stratified split 60/20/20
    train, val, test = stratified_60_20_20(df, random_state=42)

    # Prepare arrays (uses FEATURES/TARGET internally)
    split = prepare_arrays(train, val, test)

    # Device
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    # Model
    model = MLP(
        in_dim=split.X_train.shape[1],
        hidden=cfg.hidden_dims,
        dropout=cfg.dropout
    ).to(device)
    ckpt_loaded = load_checkpoint_if_any(model, ckpt_path, device)
    model.eval()

    # Inference on test
    Xt = torch.tensor(split.X_test, dtype=torch.float32, device=device)
    with torch.no_grad():
        prob = torch.sigmoid(model(Xt)).cpu().numpy().reshape(-1)

    # Metrics with safety guard
    metrics = safe_compute_metrics(split.y_test, prob)

    # Save outputs
    out_csv = os.path.join(results_dir, "demo_predictions.csv")
    pd.DataFrame({"prob": prob, "y_true": split.y_test.astype(int)}).to_csv(out_csv, index=False)

    out_metrics = os.path.join(results_dir, "demo_metrics.json")
    with open(out_metrics, "w", encoding="utf-8") as f:
        json.dump(metrics, f, indent=2)

    out_readme = os.path.join(results_dir, "demo_readme.txt")
    with open(out_readme, "w", encoding="utf-8") as f:
        f.write(
            "Demo script\n"
            "-----------\n"
            f"- CSV: {os.path.relpath(csv_path, root_dir)}\n"
            f"- Checkpoint: {os.path.relpath(ckpt_path, root_dir)} "
            f"({'loaded' if ckpt_loaded else 'missing'})\n"
            f"- Output CSV: {os.path.relpath(out_csv, root_dir)}\n"
            f"- Metrics JSON: {os.path.relpath(out_metrics, root_dir)}\n\n"
        )
        f.write("Metrics:\n")
        f.write(json.dumps(metrics, indent=2))
        f.write("\n")

    print("[Demo] Wrote:", os.path.relpath(out_csv, root_dir))
    print("[Demo] Wrote:", os.path.relpath(out_metrics, root_dir))
    print("[Demo] Wrote:", os.path.relpath(out_readme, root_dir))
    print("[Demo] Toy metrics:", json.dumps(metrics, indent=2))


if __name__ == "__main__":
    main()

