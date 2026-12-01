# ===============================
# XGBOOST TESTING — CORRECTED FINAL
# Evaluates only the final model trained
# on all training samples
# ===============================

import os
import zipfile
import pandas as pd
import matplotlib.pyplot as plt

from sklearn.metrics import (
    accuracy_score, recall_score, precision_score, f1_score,
    roc_auc_score, roc_curve, confusion_matrix, matthews_corrcoef
)
from joblib import load
import xgboost as xgb


def load_and_evaluate(test_file):
    base = os.path.splitext(os.path.basename(test_file))[0]
    train_base = base.replace("testing", "training").replace("test", "train")

    test = pd.read_csv(test_file)
    X_test = test.iloc[:, 1:-1].values
    y_test = test.iloc[:, -1].values.astype(int)

    scaler = load(f"{train_base}_scaler.joblib")

    model = xgb.XGBClassifier()
    model.load_model(f"{train_base}_XGBoost.json")

    X_test_scaled = scaler.transform(X_test)

    y_prob = model.predict_proba(X_test_scaled)[:, 1]
    y_pred = (y_prob >= 0.5).astype(int)

    acc = accuracy_score(y_test, y_pred)
    pr = precision_score(y_test, y_pred, zero_division=0)
    sn = recall_score(y_test, y_pred, zero_division=0)
    f1 = f1_score(y_test, y_pred, zero_division=0)
    auc = roc_auc_score(y_test, y_prob)

    tn, fp, fn, tp = confusion_matrix(
        y_test, y_pred, labels=[0, 1]
    ).ravel()
    sp = tn / (tn + fp) if (tn + fp) else 0.0
    mcc = matthews_corrcoef(y_test, y_pred)

    results = pd.DataFrame([{
        "Acc": acc, "Pr": pr, "Sn": sn, "Sp": sp,
        "F1": f1, "MCC": mcc, "AUC": auc,
        "TN": tn, "FP": fp, "FN": fn, "TP": tp
    }])

    results_csv = f"{base}_XGBoost_test_results.csv"
    results.to_csv(results_csv, index=False)

    # ROC
    fpr, tpr, _ = roc_curve(y_test, y_prob)
    roc_path = f"{base}_XGBoost_ROC.png"

    plt.figure(figsize=(8, 6))
    plt.plot(fpr, tpr, label=f"XGBoost (AUC={auc:.4f})")
    plt.plot([0, 1], [0, 1], "--", color="gray")
    plt.xlabel("False Positive Rate")
    plt.ylabel("True Positive Rate")
    plt.title("ROC Curve (XGBoost - Independent Test)")
    plt.legend()
    plt.tight_layout()
    plt.savefig(roc_path, dpi=300)
    plt.close()

    # Confusion matrix
    cm_path = f"{base}_XGBoost_CM.png"
    cm = confusion_matrix(y_test, y_pred, labels=[0, 1])

    plt.figure(figsize=(6, 6))
    plt.imshow(cm, cmap="Blues")
    plt.title("Confusion Matrix (XGBoost - Independent Test)")
    plt.colorbar()
    plt.xticks([0, 1], ["Predicted 0", "Predicted 1"])
    plt.yticks([0, 1], ["Actual 0", "Actual 1"])

    for i in range(2):
        for j in range(2):
            plt.text(j, i, cm[i, j], ha="center", va="center")

    plt.xlabel("Predicted Label")
    plt.ylabel("True Label")
    plt.tight_layout()
    plt.savefig(cm_path, dpi=300)
    plt.close()

    zip_name = f"XGBoost_{base}_corrected_testing.zip"
    with zipfile.ZipFile(zip_name, "w") as z:
        z.write(results_csv)
        z.write(roc_path)
        z.write(cm_path)

    print("\n===== XGBOOST INDEPENDENT TEST PERFORMANCE =====")
    print(results.to_string(index=False))
    print(f"\nSaved: {zip_name}")


if __name__ == "__main__":
    test_file_path = "/kaggle/input/combine-csvs/combine_testing.csv"
    load_and_evaluate(test_file_path)
