# ============================================================
# CNN INDEPENDENT TESTING — multi-descriptor version
# ============================================================
#
# Companion to cnn_train_multidescriptor.py. Same fixes as your frozen
# BFD testing script (explicit TRAIN_OUTPUT_DIR, no scan-and-guess,
# cross-session safe), generalized to any of the three descriptors by
# changing DESCRIPTOR + TEST_FILE_PATH + TRAIN_OUTPUT_DIR together.
# ============================================================

import os
import zipfile

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns
import tensorflow as tf

from joblib import load
from sklearn.metrics import (
    accuracy_score, recall_score, precision_score, f1_score,
    roc_auc_score, roc_curve, precision_recall_curve,
    average_precision_score, confusion_matrix, matthews_corrcoef
)
from tensorflow.keras.models import model_from_json

# ============================================================
# CONFIG — edit these three together for each descriptor's test run
# ============================================================
DESCRIPTOR = "ESM2"   # one of: "BFD", "U50", "ESM2", "PROTBERT" -- must match the run
                      # you're testing

TEST_FILE_PATHS = {
    "BFD":  "/kaggle/input/datasets/hammadxsadiq/all-three-descriptor-training-and-testing-csvs/ProtT5_BFD_embeddings_testing.csv",
    "U50":  "/kaggle/input/datasets/hammadxsadiq/all-three-descriptor-training-and-testing-csvs/ProtT5_U50_embeddings_testing.csv",
    "PROTBERT":  "/kaggle/input/datasets/hammadxsadiq/protbert-final/ProtBERT_embeddings_testing.csv",
    "ESM2": "/kaggle/input/datasets/hammadxsadiq/all-three-descriptor-training-and-testing-csvs/ESM2_embeddings_testing.csv",
}
TEST_FILE_PATH = TEST_FILE_PATHS[DESCRIPTOR]

# Set this to the EXACT output_dir the training script printed at the end
# of its run for THIS descriptor, e.g.
# "/kaggle/working/ProtT5_BFD_embeddings_training"
# "/kaggle/working/ProtT5_U50_embeddings_training"
# "/kaggle/working/ESM2_embeddings_training"
TRAIN_OUTPUT_DIR = "/kaggle/working/ESM2_embeddings_training"

CLASS_LABELS = ["Non-FRP", "FRP"]  # must match the training script


def set_global_determinism(seed=42):
    os.environ["PYTHONHASHSEED"] = str(seed)
    os.environ["TF_DETERMINISTIC_OPS"] = "1"
    np.random.seed(seed)
    tf.random.set_seed(seed)


set_global_determinism(42)


def resolve_cnn_files(train_output_dir):
    scaler_path = os.path.join(train_output_dir, "final_scaler.joblib")
    architecture_path = os.path.join(train_output_dir, "final_CNN_arch.json")
    weights_path = os.path.join(train_output_dir, "final_CNN.weights.h5")

    missing = [p for p in [scaler_path, architecture_path, weights_path] if not os.path.exists(p)]
    if missing:
        raise FileNotFoundError(
            "The following expected training artifacts were not found:\n"
            + "\n".join(f"  - {p}" for p in missing)
            + f"\n\nCheck that TRAIN_OUTPUT_DIR is correct for DESCRIPTOR="
              f"\"{DESCRIPTOR}\": {train_output_dir}\n"
              "If training ran in a different Kaggle session, attach that "
              "notebook's output as an input dataset and point TRAIN_OUTPUT_DIR "
              "at the attached path instead of /kaggle/working."
        )

    print("Found training artifacts:")
    print(f"  Scaler       : {scaler_path}")
    print(f"  Architecture : {architecture_path}")
    print(f"  Weights      : {weights_path}")
    return scaler_path, architecture_path, weights_path


def load_test_data(test_file_path):
    data = pd.read_csv(test_file_path)
    X_test = data.iloc[:, 1:-1].values.astype(np.float32)
    y_test = data.iloc[:, -1].values.astype(int)
    return X_test, y_test


def calculate_metrics(y_true, y_pred_prob, threshold=0.5):
    y_pred = (y_pred_prob >= threshold).astype(int)
    cm = confusion_matrix(y_true, y_pred, labels=[0, 1])
    tn, fp, fn, tp = cm.ravel()

    return {
        "Acc": accuracy_score(y_true, y_pred),
        "Pr": precision_score(y_true, y_pred, zero_division=0),
        "Sn": recall_score(y_true, y_pred, zero_division=0),
        "Sp": tn / (tn + fp) if (tn + fp) > 0 else 0.0,
        "F1": f1_score(y_true, y_pred, zero_division=0),
        "MCC": matthews_corrcoef(y_true, y_pred),
        "AUC": roc_auc_score(y_true, y_pred_prob),
        "AP": average_precision_score(y_true, y_pred_prob),
        "TN": tn, "FP": fp, "FN": fn, "TP": tp,
    }


def save_confusion_matrix(y_true, y_pred, output_path, normalized=False):
    cm = confusion_matrix(y_true, y_pred, labels=[0, 1])
    if normalized:
        row_sums = cm.sum(axis=1, keepdims=True)
        cm_plot = np.divide(cm.astype(float), row_sums,
                             out=np.zeros_like(cm.astype(float)), where=row_sums != 0)
        fmt = ".2f"
    else:
        cm_plot, fmt = cm, "d"

    plt.figure(figsize=(7, 6))
    sns.heatmap(cm_plot, annot=True, fmt=fmt, cmap="Blues", square=True,
                linewidths=1.5, linecolor="white", cbar=True,
                xticklabels=CLASS_LABELS, yticklabels=CLASS_LABELS,
                annot_kws={"size": 16, "weight": "bold"})
    plt.xlabel("Predicted Class", fontsize=13)
    plt.ylabel("Actual Class", fontsize=13)
    plt.title(f"{('Normalized ' if normalized else '')}Confusion Matrix - CNN ({DESCRIPTOR})",
               fontsize=14, fontweight="bold")
    plt.tight_layout()
    plt.savefig(output_path, dpi=600, bbox_inches="tight")
    plt.close()


def save_roc_curve(y_true, y_prob, output_path):
    fpr, tpr, _ = roc_curve(y_true, y_prob)
    auc = roc_auc_score(y_true, y_prob)
    plt.figure(figsize=(8, 7))
    plt.plot(fpr, tpr, linewidth=2.5, label=f"CNN (AUC = {auc:.4f})")
    plt.plot([0, 1], [0, 1], linestyle="--", linewidth=1.5, label="Random classifier")
    plt.xlabel("False Positive Rate", fontsize=13)
    plt.ylabel("True Positive Rate", fontsize=13)
    plt.title(f"CNN Independent Test ROC Curve ({DESCRIPTOR})", fontsize=14, fontweight="bold")
    plt.legend(loc="lower right", fontsize=11)
    plt.grid(alpha=0.25)
    plt.xlim(0, 1); plt.ylim(0, 1.02)
    plt.tight_layout()
    plt.savefig(output_path, dpi=600, bbox_inches="tight")
    plt.close()


def save_pr_curve(y_true, y_prob, output_path):
    precision, recall, _ = precision_recall_curve(y_true, y_prob)
    ap = average_precision_score(y_true, y_prob)
    plt.figure(figsize=(8, 7))
    plt.plot(recall, precision, linewidth=2.5, label=f"CNN (AP = {ap:.4f})")
    plt.xlabel("Recall", fontsize=13)
    plt.ylabel("Precision", fontsize=13)
    plt.title(f"CNN Independent Test Precision-Recall Curve ({DESCRIPTOR})", fontsize=14, fontweight="bold")
    plt.legend(loc="lower left", fontsize=11)
    plt.grid(alpha=0.25)
    plt.xlim(0, 1); plt.ylim(0, 1.02)
    plt.tight_layout()
    plt.savefig(output_path, dpi=600, bbox_inches="tight")
    plt.close()


def test_cnn(test_file_path, train_output_dir):
    print("\n" + "=" * 70)
    print(f"CNN INDEPENDENT TESTING — DESCRIPTOR: {DESCRIPTOR}")
    print("=" * 70)

    scaler_path, architecture_path, weights_path = resolve_cnn_files(train_output_dir)

    test_base_name = os.path.splitext(os.path.basename(test_file_path))[0]
    output_dir = os.path.join(train_output_dir, f"{test_base_name}_CNN_testing")
    os.makedirs(output_dir, exist_ok=True)

    print("\nLoading independent test dataset...")
    X_test, y_test = load_test_data(test_file_path)
    print(f"Test samples  : {X_test.shape[0]}")
    print(f"Test features : {X_test.shape[1]}")
    print(f"Class 0       : {np.sum(y_test == 0)}")
    print(f"Class 1       : {np.sum(y_test == 1)}")

    print("\nLoading training scaler...")
    scaler = load(scaler_path)
    X_test_scaled = scaler.transform(X_test)
    X_test_scaled = X_test_scaled.reshape(*X_test_scaled.shape, 1)

    print("Loading CNN architecture...")
    with open(architecture_path, "r") as f:
        model = model_from_json(f.read())

    print("Loading CNN weights...")
    model.load_weights(weights_path)
    model.compile(optimizer="adam", loss="binary_crossentropy", metrics=["accuracy"])

    print("\nGenerating predictions...")
    y_pred_prob = model.predict(X_test_scaled, verbose=0).flatten()
    y_pred = (y_pred_prob >= 0.5).astype(int)

    print("\nCalculating test metrics...")
    metrics = calculate_metrics(y_test, y_pred_prob, threshold=0.5)

    pd.DataFrame([{k: metrics[k] for k in ["Acc", "Pr", "Sn", "Sp", "F1", "MCC", "AUC"]}]).to_csv(
        os.path.join(output_dir, f"{test_base_name}_CNN_test_results.csv"), index=False)

    pd.DataFrame({
        "True_Label": y_test, "Predicted_Probability": y_pred_prob, "Predicted_Label": y_pred
    }).to_csv(os.path.join(output_dir, f"{test_base_name}_CNN_predictions.csv"), index=False)

    pd.DataFrame(
        [[metrics["TN"], metrics["FP"]], [metrics["FN"], metrics["TP"]]],
        index=[f"Actual {CLASS_LABELS[0]}", f"Actual {CLASS_LABELS[1]}"],
        columns=[f"Predicted {CLASS_LABELS[0]}", f"Predicted {CLASS_LABELS[1]}"],
    ).to_csv(os.path.join(output_dir, f"{test_base_name}_CNN_confusion_matrix.csv"))

    save_confusion_matrix(y_test, y_pred, os.path.join(output_dir, f"{test_base_name}_CNN_ConfusionMatrix.png"), False)
    save_confusion_matrix(y_test, y_pred, os.path.join(output_dir, f"{test_base_name}_CNN_NormalizedConfusionMatrix.png"), True)
    save_roc_curve(y_test, y_pred_prob, os.path.join(output_dir, f"{test_base_name}_CNN_ROC.png"))
    save_pr_curve(y_test, y_pred_prob, os.path.join(output_dir, f"{test_base_name}_CNN_PrecisionRecall.png"))

    print(f"\n{'=' * 70}\nCNN INDEPENDENT TEST PERFORMANCE — {DESCRIPTOR}\n{'=' * 70}")
    print(f"Accuracy    : {metrics['Acc']:.4f}")
    print(f"Precision   : {metrics['Pr']:.4f}")
    print(f"Sensitivity : {metrics['Sn']:.4f}")
    print(f"Specificity : {metrics['Sp']:.4f}")
    print(f"F1-score    : {metrics['F1']:.4f}")
    print(f"MCC         : {metrics['MCC']:.4f}")
    print(f"AUC         : {metrics['AUC']:.4f}")
    print(f"\nConfusion Matrix: TN={metrics['TN']} FP={metrics['FP']} FN={metrics['FN']} TP={metrics['TP']}")

    zip_filename = os.path.join(train_output_dir, f"{test_base_name}_CNN_testing.zip")
    with zipfile.ZipFile(zip_filename, "w", compression=zipfile.ZIP_DEFLATED) as zipf:
        for root, _, files in os.walk(output_dir):
            for file in files:
                full_path = os.path.join(root, file)
                zipf.write(full_path, arcname=os.path.relpath(full_path, output_dir))

    print(f"\n{'=' * 70}\nCNN TESTING COMPLETE — {DESCRIPTOR}\n{'=' * 70}")
    print(f"Output directory:\n{output_dir}")
    print(f"\nZIP file:\n{zip_filename}")

    print(f"\nReminder for your thesis write-up ({DESCRIPTOR}):")
    print("  Compare THIS test result against OOF_aggregated_results.csv")
    print("  from the matching training run -- that's the fair, leakage-free")
    print("  validation number to report alongside this independent test.")

    return metrics


if __name__ == "__main__":
    test_cnn(TEST_FILE_PATH, TRAIN_OUTPUT_DIR)
