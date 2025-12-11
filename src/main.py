import argparse, os, json
import numpy as np
import torch
from torch.utils.data import TensorDataset, DataLoader
import torch.nn as nn
from tqdm import tqdm

from .model import MLP, FocalLoss
from .utils import (load_creditcard_csv, chronological_split, prepare_arrays,
                    compute_metrics, pr_threshold_at_precision,
                    platt_scaling_fit, platt_scaling_apply,
                    isotonic_fit, isotonic_apply, save_json)
from .config import Config

# Baselines
from sklearn.linear_model import LogisticRegression
from sklearn.ensemble import RandomForestClassifier
from xgboost import XGBClassifier
from sklearn.metrics import precision_recall_curve

def set_seed(seed: int = 42):
    import random, os
    random.seed(seed); np.random.seed(seed); torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)

def make_dataloader(X, y, batch_size, shuffle=False):
    X = torch.tensor(X, dtype=torch.float32)
    y = torch.tensor(y, dtype=torch.float32)
    ds = TensorDataset(X, y)
    return DataLoader(ds, batch_size=batch_size, shuffle=shuffle, num_workers=0)

def train_epoch(model, loader, optimizer, criterion, device):
    model.train()
    total = 0.0
    for xb, yb in loader:
        xb, yb = xb.to(device), yb.to(device)
        optimizer.zero_grad()
        logits = model(xb)
        loss = criterion(logits, yb)
        loss.backward()
        optimizer.step()
        total += loss.item() * xb.size(0)
    return total / len(loader.dataset)

def eval_probs(model, loader, device):
    model.eval()
    probs, logits_all, ys = [], [], []
    with torch.no_grad():
        for xb, yb in loader:
            xb = xb.to(device)
            lg = model(xb)
            pr = torch.sigmoid(lg).cpu().numpy()
            probs.append(pr)
            logits_all.append(lg.cpu().numpy())
            ys.append(yb.numpy())
    return np.concatenate(probs), np.concatenate(logits_all), np.concatenate(ys)

def train_mlp(args):
    cfg = Config()
    set_seed(cfg.seed)
    os.makedirs("results", exist_ok=True); os.makedirs("checkpoints", exist_ok=True)

    df = load_creditcard_csv(args.data_csv)
    train, val, test = chronological_split(df, cfg.train_frac, cfg.val_frac)
    split = prepare_arrays(train, val, test)

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    model = MLP(in_dim=split.X_train.shape[1], hidden=cfg.hidden_dims, dropout=cfg.dropout).to(device)

    # Imbalance handling: class weights
    pos = (split.y_train == 1).sum()
    neg = (split.y_train == 0).sum()
    w_pos = neg / (pos + 1e-8)
    w_neg = 1.0
    if cfg.loss == "weighted_bce":
        def crit(logits, targets):
            weights = torch.where(targets==1, torch.tensor(w_pos, device=logits.device), torch.tensor(w_neg, device=logits.device))
            return nn.functional.binary_cross_entropy_with_logits(logits, targets, weight=weights)
    else:
        crit_mod = FocalLoss(gamma=cfg.gamma)
        def crit(logits, targets):
            return crit_mod(logits, targets)

    train_loader = make_dataloader(split.X_train, split.y_train, cfg.batch_size, shuffle=True)
    val_loader = make_dataloader(split.X_val, split.y_val, cfg.batch_size)
    test_loader = make_dataloader(split.X_test, split.y_test, cfg.batch_size)

    opt = torch.optim.AdamW(model.parameters(), lr=cfg.lr, weight_decay=cfg.weight_decay)

    best_val = -np.inf
    best_path = "checkpoints/mlp.pt"
    patience = cfg.patience
    for epoch in range(cfg.epochs):
        tr_loss = train_epoch(model, train_loader, opt, crit, device)
        val_prob, val_logits, yv = eval_probs(model, val_loader, device)
        val_metrics = compute_metrics(yv, val_prob)
        score = val_metrics["pr_auc"]  # early stop on PR-AUC
        print(f"Epoch {epoch+1}/{cfg.epochs} | train_loss={tr_loss:.4f} | val_pr_auc={val_metrics['pr_auc']:.4f} | val_roc_auc={val_metrics['roc_auc']:.4f}")
        if score > best_val:
            best_val = score
            torch.save({"state_dict": model.state_dict(),
                        "scaler_mean": split.scaler.mean_.tolist(),
                        "scaler_scale": split.scaler.scale_.tolist()}, best_path)
            wait = 0
        else:
            wait = locals().get("wait", 0) + 1
        if wait >= patience:
            print("Early stopping.")
            break

    # Reload best
    ckpt = torch.load(best_path, map_location="cpu")
    model.load_state_dict(ckpt["state_dict"])

    # Recompute loaders because scaler needed at inference time; save scaler artifacts
    scaler_info = {"mean": ckpt["scaler_mean"], "scale": ckpt["scaler_scale"]}
    os.makedirs("results", exist_ok=True)
    with open("results/scaler.json", "w") as f: json.dump(scaler_info, f, indent=2)

    # Calibration on validation set (optional)
    val_prob, val_logits, yv = eval_probs(model, val_loader, device)
    cal = None
    cfg_cal = cfg.calibrate
    if cfg_cal == "platt":
        cal = ("platt", platt_scaling_fit(val_logits, yv))
    elif cfg_cal == "isotonic":
        cal = ("isotonic", isotonic_fit(val_prob, yv))

    # Evaluate on test
    test_prob, test_logits, yt = eval_probs(model, test_loader, device)
    if cal is not None:
        if cal[0] == "platt":
            test_prob = platt_scaling_apply(cal[1], test_logits)
        else:
            test_prob = isotonic_apply(cal[1], test_prob)

    metrics = compute_metrics(yt, test_prob)
    thr, op = pr_threshold_at_precision(yt, test_prob, precision_target=cfg.precision_target)
    metrics.update({f"recall_at_p{int(cfg.precision_target*100)}": op["recall"], "operating_precision": op["precision"], "threshold": thr})
    save_json("results/mlp_metrics.json", metrics)
    print("Test metrics:", json.dumps(metrics, indent=2))

def train_baselines(args):
    from .utils import prepare_arrays, compute_metrics, pr_threshold_at_precision
    cfg = Config(); set_seed(cfg.seed)
    df = load_creditcard_csv(args.data_csv)
    train, val, test = chronological_split(df, cfg.train_frac, cfg.val_frac)
    split = prepare_arrays(train, val, test)

    Xtr, ytr = split.X_train, split.y_train
    Xv,  yv  = split.X_val,   split.y_val
    Xte, yte = split.X_test,  split.y_test

    os.makedirs("results", exist_ok=True)
    results = {}

    def add_recall_at_p90(name, clf, val_proba, test_proba):

        thr, _ = pr_threshold_at_precision(yv, val_proba, precision_target=0.90)
        from sklearn.metrics import precision_recall_curve

        yhat = (test_proba >= thr).astype(int)

        prec, rec, thr_all = precision_recall_curve(yte, test_proba)


        import numpy as np
        idx = np.argmin(np.abs(np.append(thr_all, 1.0) - thr))
        return thr, float(rec[idx]), float(prec[idx])

    # Logistic
    lr = LogisticRegression(max_iter=1000, class_weight="balanced")
    lr.fit(Xtr, ytr)
    p_v = lr.predict_proba(Xv)[:,1]; p_t = lr.predict_proba(Xte)[:,1]
    m = compute_metrics(yte, p_t)
    thr, r_p90, p_op = add_recall_at_p90("logistic", lr, p_v, p_t)
    m.update({"recall_at_p90": r_p90, "operating_precision": p_op, "threshold": thr})
    results["logistic"] = m

    # Random Forest
    rf = RandomForestClassifier(n_estimators=300, n_jobs=-1, class_weight="balanced")
    rf.fit(Xtr, ytr)
    p_v = rf.predict_proba(Xv)[:,1]; p_t = rf.predict_proba(Xte)[:,1]
    m = compute_metrics(yte, p_t)
    thr, r_p90, p_op = add_recall_at_p90("random_forest", rf, p_v, p_t)
    m.update({"recall_at_p90": r_p90, "operating_precision": p_op, "threshold": thr})
    results["random_forest"] = m

    # XGBoost
    xgb = XGBClassifier(
        n_estimators=600, max_depth=5, learning_rate=0.05,
        subsample=0.8, colsample_bytree=0.8, reg_lambda=1.0,
        n_jobs=-1, objective="binary:logistic", eval_metric="aucpr",
        tree_method="hist", scale_pos_weight=(ytr==0).sum()/max((ytr==1).sum(),1)
    )
    xgb.fit(Xtr, ytr)
    p_v = xgb.predict_proba(Xv)[:,1]; p_t = xgb.predict_proba(Xte)[:,1]
    m = compute_metrics(yte, p_t)
    thr, r_p90, p_op = add_recall_at_p90("xgboost", xgb, p_v, p_t)
    m.update({"recall_at_p90": r_p90, "operating_precision": p_op, "threshold": thr})
    results["xgboost"] = m

    with open("results/baselines.json", "w") as f:
        json.dump(results, f, indent=2)
    print(json.dumps(results, indent=2))

def train_tabnet(args):
    """
    Train TabNet on the same chronological split as the MLP and compute:
      - ROC-AUC and PR-AUC
      - Recall@Precision=0.90 (choose threshold on validation set -> report on test set)
      - Optional class-weighting (pos_weight) to handle class imbalance
    Output: results/tabnet_metrics.json
    """
    from pytorch_tabnet.tab_model import TabNetClassifier
    from .config import Config
    from .utils import (
        load_creditcard_csv,
        chronological_split,
        prepare_arrays,
        compute_metrics,
        pr_threshold_at_precision,
        save_json,
    )
    import numpy as np
    import torch, json, os

    cfg = Config()

    # Set random seed for reproducibility
    def set_seed(seed: int = 42):
        import random

        random.seed(seed)
        np.random.seed(seed)
        torch.manual_seed(seed)
        if torch.cuda.is_available():
            torch.cuda.manual_seed_all(seed)

    set_seed(cfg.seed)

    os.makedirs("results", exist_ok=True)
    df = load_creditcard_csv(args.data_csv)
    train, val, test = chronological_split(df, cfg.train_frac, cfg.val_frac)
    # Reuse standardized features from the existing preprocessing pipeline
    split = prepare_arrays(train, val, test)

    Xtr, ytr = split.X_train, split.y_train
    Xv, yv = split.X_val, split.y_val
    Xte, yte = split.X_test, split.y_test

    # Imbalance handling: pos_weight = neg / pos, for BCEWithLogitsLoss
    pos = (ytr == 1).sum()
    neg = (ytr == 0).sum()
    w_neg = 1.0
    w_pos = neg / max(pos, 1)

    class_weights_tensor = torch.tensor([w_neg, w_pos], dtype=torch.float32)

    loss_fn = torch.nn.CrossEntropyLoss(weight=class_weights_tensor)

    class_weights_dict = {0: float(w_neg), 1: float(w_pos)}

    # TabNet hyperparameters (a compact but stable configuration)
    clf = TabNetClassifier(
        n_d=32,
        n_a=32,
        n_steps=5,
        gamma=1.5,
        n_independent=2,
        n_shared=2,
        lambda_sparse=1e-4,
        optimizer_fn=torch.optim.AdamW,
        optimizer_params=dict(lr=cfg.lr, weight_decay=cfg.weight_decay),
        mask_type="entmax",  # alternatively, "sparsemax"
        scheduler_params={"step_size": 10, "gamma": 0.9},
        scheduler_fn=torch.optim.lr_scheduler.StepLR,
        verbose=10,
        device_name="cuda" if torch.cuda.is_available() else "cpu",

    )

    # TabNet expects numpy arrays; labels must be 0/1
    ytr_i = ytr.astype(int)
    yv_i = yv.astype(int)
    yte_i = yte.astype(int)

    # Early stopping and evaluation based on validation PR-AUC
    clf.fit(
        X_train=Xtr,
        y_train=ytr_i,
        eval_set=[(Xv, yv_i)],
        eval_name=["val"],
        eval_metric=["auc"],  # use PR-AUC as the early-stopping metric
        max_epochs=cfg.epochs,
        patience=cfg.patience,
        batch_size=2048,  # TabNet usually benefits from large batches
        virtual_batch_size=256,
        loss_fn=loss_fn,
    )

    # Predicted probabilities (take the positive-class probability)
    val_proba = clf.predict_proba(Xv)[:, 1]
    test_proba = clf.predict_proba(Xte)[:, 1]

    # On the validation set, choose the threshold that achieves target precision (≈0.90)
    thr, op_val = pr_threshold_at_precision(
        yv, val_proba, precision_target=cfg.precision_target
    )

    # Apply that threshold to the test set and compute final metrics
    metrics = compute_metrics(yte, test_proba)

    from sklearn.metrics import precision_recall_curve

    prec, rec, thr_all = precision_recall_curve(yte, test_proba)
    # Find the closest threshold index to the chosen operating threshold
    idx = np.argmin(np.abs(np.append(thr_all, 1.0) - thr))
    metrics.update(
        {
            "threshold": float(thr),
            "operating_precision": float(prec[idx]),
            "recall_at_p90": float(rec[idx]),
        }
    )

    save_json("results/tabnet_metrics.json", metrics)
    print("TabNet test metrics:", json.dumps(metrics, indent=2))


def evaluate(args):
    # Simple evaluator that loads a saved MLP and reports test metrics
    cfg = Config()
    set_seed(cfg.seed)
    df = load_creditcard_csv(args.data_csv)
    train, val, test = chronological_split(df, cfg.train_frac, cfg.val_frac)
    from .utils import prepare_arrays
    split = prepare_arrays(train, val, test)

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    model = MLP(in_dim=split.X_train.shape[1], hidden=cfg.hidden_dims, dropout=cfg.dropout).to(device)

    ckpt = torch.load(args.ckpt, map_location="cpu")
    model.load_state_dict(ckpt["state_dict"])
    test_loader = DataLoader(torch.utils.data.TensorDataset(torch.tensor(split.X_test, dtype=torch.float32),
                                                            torch.tensor(split.y_test, dtype=torch.float32)),
                             batch_size=cfg.batch_size, shuffle=False)
    prob, logits, y = eval_probs(model, test_loader, device)
    metrics = compute_metrics(y, prob)
    print(json.dumps(metrics, indent=2))

def parse_args():
    ap = argparse.ArgumentParser()
    ap.add_argument("--mode", choices=["train_mlp", "train_baselines", "eval","train_tabnet"], required=True)
    ap.add_argument("--data_csv", type=str, default="data/creditcard.csv")
    ap.add_argument("--ckpt", type=str, default="checkpoints/mlp.pt")
    return ap.parse_args()

if __name__ == "__main__":
    args = parse_args()
    if args.mode == "train_mlp":
        train_mlp(args)
    elif args.mode == "train_baselines":
        train_baselines(args)
    elif args.mode == "train_tabnet":
        train_tabnet(args)
    else:
        evaluate(args)
