# ===============================
# LIGHTGBM TRAINING — CORRECTED FINAL
# Leakage-free 5-fold stratified CV
# + final retraining on all training samples
# ===============================

import os
import zipfile
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt

from sklearn.model_selection import StratifiedKFold
from sklearn.preprocessing import StandardScaler
from sklearn.metrics import (
    accuracy_score, recall_score, precision_score, f1_score,
    roc_auc_score, roc_curve, confusion_matrix, matthews_corrcoef
)
from joblib import dump
import lightgbm as lgb


RANDOM_STATE = 42
N_SPLITS = 5


def load_data(file_path):
    data = pd.read_csv(file_path)
    X = data.iloc[:, 1:-1].values
    y = data.iloc[:, -1].values.astype(int)
    return X, y


def build_model():
    return lgb.LGBMClassifier(
        n_estimators=200,
        max_depth=-1,
        learning_rate=0.05,
        subsample=0.8,
        subsample_freq=1,       # activates row subsampling
        colsample_bytree=0.8,
        random_state=RANDOM_STATE,
        n_jobs=-1,
        verbosity=-1
    )


def evaluate_metrics(y_true, y_prob):
    y_pred = (y_prob >= 0.5).astype(int)

    acc = accuracy_score(y_true, y_pred)
    pr = precision_score(y_true, y_pred, zero_division=0)
    sn = recall_score(y_true, y_pred, zero_division=0)
    f1 = f1_score(y_true, y_pred, zero_division=0)
    auc = roc_auc_score(y_true, y_prob)

    tn, fp, fn, tp = confusion_matrix(y_true, y_pred, labels=[0, 1]).ravel()
    sp = tn / (tn + fp) if (tn + fp) else 0.0
    mcc = matthews_corrcoef(y_true, y_pred)

    return {
        "Acc": acc, "Pr": pr, "Sn": sn, "Sp": sp,
        "F1": f1, "MCC": mcc, "AUC": auc
    }


def main(file_path):
    base = os.path.splitext(os.path.basename(file_path))[0]

    X, y = load_data(file_path)

    skf = StratifiedKFold(
        n_splits=N_SPLITS,
        shuffle=True,
        random_state=RANDOM_STATE
    )

    fold_results = []
    plt.figure(figsize=(8, 6))

    for fold, (train_idx, val_idx) in enumerate(skf.split(X, y), start=1):
        X_train, X_val = X[train_idx], X[val_idx]
        y_train, y_val = y[train_idx], y[val_idx]

        # Kept for consistency with your existing ML pipeline.
        # Crucially, the scaler is fit ONLY on this fold's training data.
        fold_scaler = StandardScaler()
        X_train_scaled = fold_scaler.fit_transform(X_train)
        X_val_scaled = fold_scaler.transform(X_val)

        model = build_model()
        model.fit(X_train_scaled, y_train)

        y_prob = model.predict_proba(X_val_scaled)[:, 1]
        metrics = evaluate_metrics(y_val, y_prob)
        metrics["Fold"] = fold
        fold_results.append(metrics)

        fpr, tpr, _ = roc_curve(y_val, y_prob)
        plt.plot(fpr, tpr, label=f"Fold {fold} (AUC={metrics['AUC']:.3f})")

        print(
            f"Fold {fold}: "
            f"Acc={metrics['Acc']:.4f}, Pr={metrics['Pr']:.4f}, "
            f"Sn={metrics['Sn']:.4f}, Sp={metrics['Sp']:.4f}, "
            f"F1={metrics['F1']:.4f}, MCC={metrics['MCC']:.4f}, "
            f"AUC={metrics['AUC']:.4f}"
        )

    plt.plot([0, 1], [0, 1], "--", color="gray")
    plt.xlabel("False Positive Rate")
    plt.ylabel("True Positive Rate")
    plt.title("5-Fold ROC Curve (LightGBM)")
    plt.legend()
    roc_path = f"{base}_LightGBM_CV_ROC.png"
    plt.tight_layout()
    plt.savefig(roc_path, dpi=300)
    plt.close()

    folds_df = pd.DataFrame(fold_results)
    fold_csv = f"{base}_LightGBM_CV_folds.csv"
    folds_df.to_csv(fold_csv, index=False)

    metric_cols = ["Acc", "Pr", "Sn", "Sp", "F1", "MCC", "AUC"]
    summary = {}
    for metric in metric_cols:
        summary[f"{metric}_mean"] = folds_df[metric].mean()
        summary[f"{metric}_std"] = folds_df[metric].std(ddof=1)

    summary_df = pd.DataFrame([summary])
    summary_csv = f"{base}_LightGBM_CV_summary.csv"
    summary_df.to_csv(summary_csv, index=False)

    print("\n===== 5-FOLD STRATIFIED CV SUMMARY =====")
    for metric in metric_cols:
        print(
            f"{metric}: "
            f"{summary[f'{metric}_mean']:.4f} +/- "
            f"{summary[f'{metric}_std']:.4f}"
        )

    # ---------------------------------------------------
    # FINAL MODEL: fit scaler + model on ALL training data
    # ---------------------------------------------------
    final_scaler = StandardScaler()
    X_all_scaled = final_scaler.fit_transform(X)

    final_model = build_model()
    final_model.fit(X_all_scaled, y)

    scaler_path = f"{base}_scaler.joblib"
    model_path = f"{base}_LightGBM.txt"

    dump(final_scaler, scaler_path)
    final_model.booster_.save_model(model_path)

    zip_name = f"LightGBM_{base}_corrected_outputs.zip"
    with zipfile.ZipFile(zip_name, "w") as z:
        for fname in [
            scaler_path, model_path, fold_csv,
            summary_csv, roc_path
        ]:
            z.write(fname)

    print("\nFinal LightGBM retrained on ALL training samples.")
    print(f"Saved scaler: {scaler_path}")
    print(f"Saved model : {model_path}")
    print(f"Outputs     : {zip_name}")


if __name__ == "__main__":
    file_path = "/kaggle/input/combine-csvs/combine_training.csv"
    main(file_path)
