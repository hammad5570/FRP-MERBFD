# ============================================================
# THESIS-GRADE CNN TRAINING PIPELINE — multi-descriptor version
# ============================================================
#
# Same frozen protocol as your BFD script, generalized to run on any of
# your three descriptor sets (ProtT5-BFD, ProtT5-U50, ESM2) by changing
# ONE line: DESCRIPTOR below. Nothing else needs to change per-run.
#
# Protocol (identical across all three descriptors -- this is what makes
# a fair comparison possible):
# 1. Outer 5-fold Stratified CV
# 2. Inner 10% validation split
# 3. Scaler fitted only on inner-training data
# 4. EarlyStopping + ReduceLROnPlateau on inner validation set
# 5. Outer fold used only for unbiased evaluation
# 6. OOF predictions collected -> use OOF_aggregated_results.csv as your
#    "clean" validation number to compare against the independent test set
# 7. Mean +/- SD reported across 5 folds
# 8. Median optimal epoch selected
# 9. Final scaler fitted on 100% training data
# 10. Final CNN trained on 100% training data
# 11. Final model saved for independent testing
#
# CNN architecture, scaler, and cross-validation strategy are all
# officially available TensorFlow/Keras and scikit-learn components
# (Conv1D, BatchNormalization, MaxPooling1D, Dense, Dropout, Adam,
# StandardScaler, StratifiedKFold, StratifiedShuffleSplit); the specific
# architecture and nested-CV protocol assembled from them are this
# study's design, not a pre-built official model.
# ============================================================

import os
import random
import zipfile

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns
import tensorflow as tf

from joblib import dump
from sklearn.model_selection import StratifiedKFold, StratifiedShuffleSplit
from sklearn.preprocessing import StandardScaler
from sklearn.metrics import (
    accuracy_score, recall_score, precision_score, f1_score,
    roc_auc_score, roc_curve, precision_recall_curve,
    average_precision_score, confusion_matrix, matthews_corrcoef
)
from tensorflow.keras.layers import (
    Input, Conv1D, MaxPooling1D, Flatten, Dense, Dropout, BatchNormalization
)
from tensorflow.keras.models import Model
from tensorflow.keras.callbacks import EarlyStopping, ReduceLROnPlateau

# ============================================================
# CONFIG — change ONLY this to switch descriptors
# ============================================================
DESCRIPTOR = "ESM2"   # one of: "BFD", "U50", "ESM2", "PROTBERT"

# Map each descriptor to its training CSV. Edit these three paths once to
# match where your three training CSVs actually live, then just flip
# DESCRIPTOR above for each run -- everything else is automatic.
DATASET_PATHS = {
    "BFD":  "/kaggle/input/datasets/hammadxsadiq/all-three-descriptor-training-and-testing-csvs/ProtT5_BFD_embeddings_training.csv",
    "U50":  "/kaggle/input/datasets/hammadxsadiq/all-three-descriptor-training-and-testing-csvs/ProtT5_U50_embeddings_training.csv",
    "PROTBERT":  "/kaggle/input/datasets/hammadxsadiq/protbert-final/ProtBERT_embeddings_training.csv",
    "ESM2": "/kaggle/input/datasets/hammadxsadiq/all-three-descriptor-training-and-testing-csvs/ESM2_embeddings_training.csv",
}
DATASET_PATH = DATASET_PATHS[DESCRIPTOR]

SEED = 42
N_FOLDS = 5
INNER_VALIDATION_SIZE = 0.10
MAX_EPOCHS = 100
BATCH_SIZE = 32
LEARNING_RATE = 0.001
EARLY_STOPPING_PATIENCE = 10
LR_PATIENCE = 5
MIN_LEARNING_RATE = 1e-6

CLASS_LABELS = ["Non-FRP", "FRP"]  # same across all three descriptors


def set_global_determinism(seed=42):
    os.environ["PYTHONHASHSEED"] = str(seed)
    os.environ["TF_DETERMINISTIC_OPS"] = "1"
    random.seed(seed)
    np.random.seed(seed)
    tf.random.set_seed(seed)


set_global_determinism(SEED)


def load_data(file_path):
    data = pd.read_csv(file_path)
    X = data.iloc[:, 1:-1].values.astype(np.float32)
    y = data.iloc[:, -1].values.astype(int)
    return X, y


def build_cnn(input_shape):
    inputs = Input(shape=input_shape, name="CNN_Input")

    x = Conv1D(64, 3, padding="same", activation="relu", name="Conv1D_Block1")(inputs)
    x = BatchNormalization(name="BatchNorm_Block1")(x)
    x = MaxPooling1D(2, name="MaxPool_Block1")(x)

    x = Conv1D(128, 3, padding="same", activation="relu", name="Conv1D_Block2")(x)
    x = BatchNormalization(name="BatchNorm_Block2")(x)
    x = MaxPooling1D(2, name="MaxPool_Block2")(x)

    x = Flatten(name="Flatten")(x)
    x = Dense(64, activation="relu", name="Dense_64")(x)
    x = Dropout(0.5, name="Dropout")(x)
    outputs = Dense(1, activation="sigmoid", name="Output")(x)

    model = Model(inputs, outputs, name="CNN")
    model.compile(
        optimizer=tf.keras.optimizers.Adam(learning_rate=LEARNING_RATE),
        loss="binary_crossentropy",
        metrics=["accuracy"],
    )
    return model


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
        row_sum = cm.sum(axis=1, keepdims=True)
        cm_plot = np.divide(cm.astype(float), row_sum,
                             out=np.zeros_like(cm.astype(float)), where=row_sum != 0)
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


def save_roc_curves(fold_roc_data, output_path):
    plt.figure(figsize=(8, 7))
    for fold, fpr, tpr, auc in fold_roc_data:
        plt.plot(fpr, tpr, linewidth=1.8, label=f"Fold {fold} (AUC = {auc:.4f})")
    plt.plot([0, 1], [0, 1], linestyle="--", linewidth=1.5, label="Random Classifier")
    plt.xlabel("False Positive Rate", fontsize=13)
    plt.ylabel("True Positive Rate", fontsize=13)
    plt.title(f"5-Fold Cross-Validation ROC Curves - CNN ({DESCRIPTOR})", fontsize=14, fontweight="bold")
    plt.legend(loc="lower right", fontsize=9)
    plt.grid(alpha=0.25)
    plt.xlim(0, 1); plt.ylim(0, 1.02)
    plt.tight_layout()
    plt.savefig(output_path, dpi=600, bbox_inches="tight")
    plt.close()


def save_pr_curves(fold_pr_data, output_path):
    plt.figure(figsize=(8, 7))
    for fold, recall, precision, ap in fold_pr_data:
        plt.plot(recall, precision, linewidth=1.8, label=f"Fold {fold} (AP = {ap:.4f})")
    plt.xlabel("Recall", fontsize=13)
    plt.ylabel("Precision", fontsize=13)
    plt.title(f"5-Fold Cross-Validation Precision-Recall Curves - CNN ({DESCRIPTOR})", fontsize=14, fontweight="bold")
    plt.legend(loc="lower left", fontsize=9)
    plt.grid(alpha=0.25)
    plt.xlim(0, 1); plt.ylim(0, 1.02)
    plt.tight_layout()
    plt.savefig(output_path, dpi=600, bbox_inches="tight")
    plt.close()


def save_loss_curves(histories, output_path):
    plt.figure(figsize=(9, 6))
    for fold, history in enumerate(histories, start=1):
        plt.plot(history["loss"], linewidth=1.3, label=f"Fold {fold} Training")
        plt.plot(history["val_loss"], linestyle="--", linewidth=1.3, label=f"Fold {fold} Validation")
    plt.xlabel("Epoch", fontsize=13)
    plt.ylabel("Binary Cross-Entropy Loss", fontsize=13)
    plt.title(f"CNN Training and Validation Loss ({DESCRIPTOR})", fontsize=14, fontweight="bold")
    plt.legend(fontsize=8, ncol=2)
    plt.grid(alpha=0.25)
    plt.tight_layout()
    plt.savefig(output_path, dpi=600, bbox_inches="tight")
    plt.close()


def run_cnn_pipeline(file_path):
    base_name = os.path.splitext(os.path.basename(file_path))[0]
    output_dir = os.path.join("/kaggle/working", base_name)
    os.makedirs(output_dir, exist_ok=True)

    X, y = load_data(file_path)

    print("\n" + "=" * 70)
    print(f"THESIS-GRADE CNN TRAINING — DESCRIPTOR: {DESCRIPTOR}")
    print("=" * 70)
    print(f"Dataset path : {file_path}")
    print(f"Dataset      : {base_name}")
    print(f"Samples      : {X.shape[0]}")
    print(f"Features     : {X.shape[1]}")
    print(f"Class 0      : {np.sum(y == 0)}")
    print(f"Class 1      : {np.sum(y == 1)}")
    print(f"Output folder: {output_dir}")
    print("=" * 70)

    kfold = StratifiedKFold(n_splits=N_FOLDS, shuffle=True, random_state=SEED)

    fold_results, histories, fold_roc_data, fold_pr_data, best_epochs = [], [], [], [], []
    oof_predictions = np.zeros(len(y), dtype=np.float32)

    for fold_idx, (outer_train_idx, outer_test_idx) in enumerate(kfold.split(X, y), start=1):
        print(f"\n{'-' * 70}\nOUTER FOLD {fold_idx}/{N_FOLDS}\n{'-' * 70}")

        X_outer_train, y_outer_train = X[outer_train_idx], y[outer_train_idx]
        X_outer_test, y_outer_test = X[outer_test_idx], y[outer_test_idx]

        inner_split = StratifiedShuffleSplit(
            n_splits=1, test_size=INNER_VALIDATION_SIZE, random_state=SEED + fold_idx
        )
        inner_train_idx, val_idx = next(inner_split.split(X_outer_train, y_outer_train))

        X_train_raw, y_train = X_outer_train[inner_train_idx], y_outer_train[inner_train_idx]
        X_val_raw, y_val = X_outer_train[val_idx], y_outer_train[val_idx]

        scaler = StandardScaler()
        X_train_scaled = scaler.fit_transform(X_train_raw)
        X_val_scaled = scaler.transform(X_val_raw)
        X_outer_test_scaled = scaler.transform(X_outer_test)

        X_train_scaled = X_train_scaled.reshape(*X_train_scaled.shape, 1)
        X_val_scaled = X_val_scaled.reshape(*X_val_scaled.shape, 1)
        X_outer_test_scaled = X_outer_test_scaled.reshape(*X_outer_test_scaled.shape, 1)

        tf.keras.backend.clear_session()
        set_global_determinism(SEED + fold_idx)

        model = build_cnn((X_train_scaled.shape[1], 1))

        early_stop = EarlyStopping(monitor="val_loss", patience=EARLY_STOPPING_PATIENCE,
                                    restore_best_weights=True, mode="min", verbose=0)
        reduce_lr = ReduceLROnPlateau(monitor="val_loss", factor=0.2, patience=LR_PATIENCE,
                                       min_lr=MIN_LEARNING_RATE, mode="min", verbose=0)

        history = model.fit(
            X_train_scaled, y_train,
            validation_data=(X_val_scaled, y_val),
            epochs=MAX_EPOCHS, batch_size=BATCH_SIZE, shuffle=True,
            callbacks=[early_stop, reduce_lr], verbose=0,
        )
        histories.append(history.history)

        best_epoch = int(np.argmin(history.history["val_loss"]) + 1)
        best_epochs.append(best_epoch)

        y_pred_prob = model.predict(X_outer_test_scaled, verbose=0).flatten()
        oof_predictions[outer_test_idx] = y_pred_prob

        metrics = calculate_metrics(y_outer_test, y_pred_prob)
        metrics["Fold"] = fold_idx
        metrics["Best_Epoch"] = best_epoch
        fold_results.append(metrics)

        fpr, tpr, _ = roc_curve(y_outer_test, y_pred_prob)
        fold_roc_data.append((fold_idx, fpr, tpr, metrics["AUC"]))

        precision_curve, recall_curve, _ = precision_recall_curve(y_outer_test, y_pred_prob)
        fold_pr_data.append((fold_idx, recall_curve, precision_curve, metrics["AP"]))

        print(f"Best Epoch : {best_epoch}")
        print(f"Accuracy   : {metrics['Acc']:.4f}")
        print(f"Sensitivity: {metrics['Sn']:.4f}")
        print(f"Specificity: {metrics['Sp']:.4f}")
        print(f"MCC        : {metrics['MCC']:.4f}")
        print(f"AUC        : {metrics['AUC']:.4f}")

    fold_df = pd.DataFrame(fold_results)
    fold_df.to_csv(os.path.join(output_dir, "CNN_5Fold_PerFold_results.csv"), index=False)

    metrics_for_summary = ["Acc", "Pr", "Sn", "Sp", "F1", "MCC", "AUC", "AP"]
    summary = {}
    for m in metrics_for_summary:
        summary[f"{m}_Mean"] = fold_df[m].mean()
        summary[f"{m}_Std"] = fold_df[m].std(ddof=1)
    pd.DataFrame([summary]).to_csv(os.path.join(output_dir, "5fold_CNN_results.csv"), index=False)

    oof_pred_labels = (oof_predictions >= 0.5).astype(int)
    pd.DataFrame({
        "True_Label": y, "Predicted_Probability": oof_predictions, "Predicted_Label": oof_pred_labels
    }).to_csv(os.path.join(output_dir, "OOF_predictions.csv"), index=False)

    oof_metrics = calculate_metrics(y, oof_predictions)
    pd.DataFrame([{k: oof_metrics[k] for k in metrics_for_summary}]).to_csv(
        os.path.join(output_dir, "OOF_aggregated_results.csv"), index=False)

    save_confusion_matrix(y, oof_pred_labels, os.path.join(output_dir, "CNN_ConfusionMatrix.png"), False)
    save_confusion_matrix(y, oof_pred_labels, os.path.join(output_dir, "CNN_NormalizedConfusionMatrix.png"), True)
    save_roc_curves(fold_roc_data, os.path.join(output_dir, "CNN_ROC_5Fold.png"))
    save_pr_curves(fold_pr_data, os.path.join(output_dir, "CNN_PR_5Fold.png"))
    save_loss_curves(histories, os.path.join(output_dir, "CNN_Loss_Curves.png"))

    median_optimal_epoch = int(np.median(best_epochs))
    print(f"\n{'=' * 70}\nFINAL DEPLOYMENT MODEL\n{'=' * 70}")
    print(f"Best epochs across folds: {best_epochs}")
    print(f"Median optimal epochs   : {median_optimal_epoch}")

    final_scaler = StandardScaler()
    X_full_scaled = final_scaler.fit_transform(X)
    dump(final_scaler, os.path.join(output_dir, "final_scaler.joblib"))
    X_full_scaled = X_full_scaled.reshape(*X_full_scaled.shape, 1)

    tf.keras.backend.clear_session()
    set_global_determinism(SEED)
    final_model = build_cnn((X_full_scaled.shape[1], 1))
    final_model.fit(X_full_scaled, y, epochs=median_optimal_epoch,
                     batch_size=BATCH_SIZE, shuffle=True, verbose=1)

    with open(os.path.join(output_dir, "final_CNN_arch.json"), "w") as f:
        f.write(final_model.to_json())
    final_model.save_weights(os.path.join(output_dir, "final_CNN.weights.h5"))

    pd.DataFrame([{
        "Descriptor": DESCRIPTOR, "Dataset": base_name, "Dataset_Path": file_path,
        "Samples": X.shape[0], "Features": X.shape[1],
        "CV_Folds": N_FOLDS, "Inner_Validation_Size": INNER_VALIDATION_SIZE,
        "Maximum_Epochs": MAX_EPOCHS, "Median_Optimal_Epochs": median_optimal_epoch,
        "Batch_Size": BATCH_SIZE, "Learning_Rate": LEARNING_RATE, "Seed": SEED,
    }]).to_csv(os.path.join(output_dir, "CNN_deployment_information.csv"), index=False)

    print(f"\n{'=' * 70}\n5-FOLD CNN RESULTS — {DESCRIPTOR}\n{'=' * 70}")
    for m in metrics_for_summary:
        print(f"{m:4s}: {summary[f'{m}_Mean']:.4f} +/- {summary[f'{m}_Std']:.4f}")

    zip_path = os.path.join("/kaggle/working", f"{base_name}_CNN_outputs.zip")
    with zipfile.ZipFile(zip_path, "w", compression=zipfile.ZIP_DEFLATED) as zipf:
        for root, _, files in os.walk(output_dir):
            for file in files:
                full_path = os.path.join(root, file)
                zipf.write(full_path, arcname=os.path.relpath(full_path, output_dir))

    print(f"\n{'=' * 70}\nCNN TRAINING COMPLETE — {DESCRIPTOR}\n{'=' * 70}")
    print(f"Output folder:\n{output_dir}")
    print(f"\nZIP archive:\n{zip_path}")
    print(f"\n>>> For your testing script, set DESCRIPTOR = \"{DESCRIPTOR}\" and")
    print(f">>> TRAIN_OUTPUT_DIR = \"{output_dir}\"")

    return summary, output_dir


if __name__ == "__main__":
    run_cnn_pipeline(DATASET_PATH)
