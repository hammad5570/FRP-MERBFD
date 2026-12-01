# ============================================================
# MER-CNN INDEPENDENT TESTING
# FINAL MATCHING TESTING PIPELINE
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
    accuracy_score,
    recall_score,
    precision_score,
    f1_score,
    roc_auc_score,
    roc_curve,
    precision_recall_curve,
    average_precision_score,
    confusion_matrix,
    matthews_corrcoef
)

from tensorflow.keras.models import model_from_json


# ============================================================
# CONFIG
# ============================================================

DESCRIPTOR = "PROTBERT"
# Options:
#   "BFD"
#   "U50"
#   "PROTBERT"
#   "ESM2"


TEST_FILE_PATHS = {

    "BFD":
        "/kaggle/input/datasets/hammadxsadiq/all-three-descriptor-training-and-testing-csvs/ProtT5_BFD_embeddings_testing.csv",

    "U50":
        "/kaggle/input/datasets/hammadxsadiq/all-three-descriptor-training-and-testing-csvs/ProtT5_U50_embeddings_testing.csv",

    "PROTBERT":
        "/kaggle/input/datasets/hammadxsadiq/protbert-final/ProtBERT_embeddings_testing.csv",

    "ESM2":
        "/kaggle/input/datasets/hammadxsadiq/all-three-descriptor-training-and-testing-csvs/ESM2_embeddings_testing.csv"
}


EXPECTED_DIMENSIONS = {

    "BFD": 1024,

    "U50": 1024,

    "PROTBERT": 1024,

    "ESM2": 1280
}


TEST_FILE_PATH = TEST_FILE_PATHS[
    DESCRIPTOR
]


# ============================================================
# MUST MATCH TRAINING OUTPUT
# ============================================================

TRAIN_OUTPUT_DIR = (
     "/kaggle/working/ProtBERT_embeddings_training_MER_CNN"
)


CLASS_LABELS = [
    "Non-FRP",
    "FRP"
]


# ============================================================
# ARTIFACTS
# ============================================================

SCALER_PATH = os.path.join(
    TRAIN_OUTPUT_DIR,
    "final_mer_cnn_scaler.joblib"
)


ARCHITECTURE_PATH = os.path.join(
    TRAIN_OUTPUT_DIR,
    "final_MER_CNN_arch.json"
)


WEIGHTS_PATH = os.path.join(
    TRAIN_OUTPUT_DIR,
    "final_MER_CNN.weights.h5"
)


# ============================================================
# REPRODUCIBILITY
# ============================================================

def set_global_determinism(seed=42):

    os.environ["PYTHONHASHSEED"] = str(seed)

    os.environ["TF_DETERMINISTIC_OPS"] = "1"

    np.random.seed(seed)

    tf.random.set_seed(seed)


set_global_determinism(
    42
)


# ============================================================
# LOAD TEST DATA
# ============================================================

def load_test_data(
    file_path
):

    if not os.path.isfile(
        file_path
    ):

        raise FileNotFoundError(
            f"Independent test dataset was not found:\n"
            f"{file_path}"
        )


    data = pd.read_csv(
        file_path
    )


    if data.shape[1] < 3:

        raise ValueError(
            "Test dataset must contain at least "
            "Sequence_ID, feature columns and Label."
        )


    X_test = data.iloc[
        :,
        1:-1
    ].values.astype(
        np.float32
    )


    y_test = data.iloc[
        :,
        -1
    ].values.astype(
        int
    )


    expected_dim = EXPECTED_DIMENSIONS[
        DESCRIPTOR
    ]


    if X_test.shape[1] != expected_dim:

        raise ValueError(

            f"{DESCRIPTOR} expects "
            f"{expected_dim} features, "
            f"but the test dataset contains "
            f"{X_test.shape[1]}."
        )


    if not np.isfinite(
        X_test
    ).all():

        raise ValueError(
            "Test feature matrix contains "
            "NaN or infinite values."
        )


    if not set(
        np.unique(y_test)
    ).issubset({0, 1}):

        raise ValueError(
            "Test labels must contain only 0 and 1."
        )


    return X_test, y_test, data


# ============================================================
# METRICS
# ============================================================

def calculate_metrics(
    y_true,
    y_pred_prob,
    threshold=0.5
):

    y_pred = (
        y_pred_prob >= threshold
    ).astype(int)


    cm = confusion_matrix(
        y_true,
        y_pred,
        labels=[0, 1]
    )


    tn, fp, fn, tp = cm.ravel()


    return {

        "Acc":
            accuracy_score(
                y_true,
                y_pred
            ),

        "Pr":
            precision_score(
                y_true,
                y_pred,
                zero_division=0
            ),

        "Sn":
            recall_score(
                y_true,
                y_pred,
                zero_division=0
            ),

        "Sp":
            (
                tn / (tn + fp)
                if (tn + fp) > 0
                else 0.0
            ),

        "F1":
            f1_score(
                y_true,
                y_pred,
                zero_division=0
            ),

        "MCC":
            matthews_corrcoef(
                y_true,
                y_pred
            ),

        "AUC":
            roc_auc_score(
                y_true,
                y_pred_prob
            ),

        "AP":
            average_precision_score(
                y_true,
                y_pred_prob
            ),

        "TN":
            tn,

        "FP":
            fp,

        "FN":
            fn,

        "TP":
            tp
    }


# ============================================================
# CONFUSION MATRIX
# ============================================================

def save_confusion_matrix(
    y_true,
    y_pred,
    output_path,
    normalized=False
):

    cm = confusion_matrix(
        y_true,
        y_pred,
        labels=[0, 1]
    )


    if normalized:

        row_sum = cm.sum(
            axis=1,
            keepdims=True
        )


        cm_plot = np.divide(

            cm.astype(float),

            row_sum,

            out=np.zeros_like(
                cm.astype(float)
            ),

            where=row_sum != 0
        )


        fmt = ".2f"


    else:

        cm_plot = cm

        fmt = "d"


    plt.figure(
        figsize=(7, 6)
    )


    sns.heatmap(

        cm_plot,

        annot=True,

        fmt=fmt,

        cmap="Blues",

        square=True,

        linewidths=1.5,

        linecolor="white",

        cbar=True,

        xticklabels=CLASS_LABELS,

        yticklabels=CLASS_LABELS
    )


    plt.xlabel(
        "Predicted Class",
        fontsize=13
    )


    plt.ylabel(
        "Actual Class",
        fontsize=13
    )


    plt.title(

        f"{'Normalized ' if normalized else ''}"
        f"Confusion Matrix - "
        f"MER-CNN ({DESCRIPTOR})",

        fontsize=14,

        fontweight="bold"
    )


    plt.tight_layout()


    plt.savefig(

        output_path,

        dpi=600,

        bbox_inches="tight"
    )


    plt.close()


# ============================================================
# ROC
# ============================================================

def save_roc_curve(
    y_true,
    y_prob,
    output_path
):

    fpr, tpr, _ = roc_curve(
        y_true,
        y_prob
    )


    auc_value = roc_auc_score(
        y_true,
        y_prob
    )


    plt.figure(
        figsize=(8, 7)
    )


    plt.plot(

        fpr,

        tpr,

        linewidth=2.5,

        label=(
            f"MER-CNN "
            f"(AUC = {auc_value:.4f})"
        )
    )


    plt.plot(

        [0, 1],

        [0, 1],

        linestyle="--",

        linewidth=1.5,

        label="Random Classifier"
    )


    plt.xlabel(
        "False Positive Rate",
        fontsize=13
    )


    plt.ylabel(
        "True Positive Rate",
        fontsize=13
    )


    plt.title(

        f"MER-CNN Independent Test "
        f"ROC Curve ({DESCRIPTOR})",

        fontsize=14,

        fontweight="bold"
    )


    plt.legend(
        loc="lower right"
    )


    plt.grid(
        alpha=0.25
    )


    plt.xlim(
        0,
        1
    )


    plt.ylim(
        0,
        1.02
    )


    plt.tight_layout()


    plt.savefig(

        output_path,

        dpi=600,

        bbox_inches="tight"
    )


    plt.close()


# ============================================================
# PR
# ============================================================

def save_pr_curve(
    y_true,
    y_prob,
    output_path
):

    precision, recall, _ = (
        precision_recall_curve(
            y_true,
            y_prob
        )
    )


    ap_value = average_precision_score(
        y_true,
        y_prob
    )


    plt.figure(
        figsize=(8, 7)
    )


    plt.plot(

        recall,

        precision,

        linewidth=2.5,

        label=(
            f"MER-CNN "
            f"(AP = {ap_value:.4f})"
        )
    )


    plt.xlabel(
        "Recall",
        fontsize=13
    )


    plt.ylabel(
        "Precision",
        fontsize=13
    )


    plt.title(

        f"MER-CNN Independent Test "
        f"Precision-Recall Curve ({DESCRIPTOR})",

        fontsize=14,

        fontweight="bold"
    )


    plt.legend(
        loc="lower left"
    )


    plt.grid(
        alpha=0.25
    )


    plt.xlim(
        0,
        1
    )


    plt.ylim(
        0,
        1.02
    )


    plt.tight_layout()


    plt.savefig(

        output_path,

        dpi=600,

        bbox_inches="tight"
    )


    plt.close()


# ============================================================
# MAIN TESTING FUNCTION
# ============================================================

def test_mercnn():

    print(
        "\n" + "=" * 70
    )


    print(
        f"MER-CNN INDEPENDENT TESTING — "
        f"DESCRIPTOR: {DESCRIPTOR}"
    )


    print(
        "=" * 70
    )


    # --------------------------------------------------------
    # Verify exact artifacts
    # --------------------------------------------------------

    for label, path in [

        (
            "Scaler",
            SCALER_PATH
        ),

        (
            "Architecture",
            ARCHITECTURE_PATH
        ),

        (
            "Weights",
            WEIGHTS_PATH
        )
    ]:

        if not os.path.isfile(
            path
        ):

            raise FileNotFoundError(

                f"{label} file not found:\n"
                f"{path}"
            )


    print(
        "Found training artifacts:"
    )


    print(
        f"  Scaler       : "
        f"{SCALER_PATH}"
    )


    print(
        f"  Architecture : "
        f"{ARCHITECTURE_PATH}"
    )


    print(
        f"  Weights      : "
        f"{WEIGHTS_PATH}"
    )


    # --------------------------------------------------------
    # Load test data
    # --------------------------------------------------------

    print(
        "\nLoading independent test dataset..."
    )


    X_test, y_test, test_df = (
        load_test_data(
            TEST_FILE_PATH
        )
    )


    print(
        f"Test samples  : "
        f"{X_test.shape[0]}"
    )


    print(
        f"Test features : "
        f"{X_test.shape[1]}"
    )


    print(
        f"Class 0       : "
        f"{np.sum(y_test == 0)}"
    )


    print(
        f"Class 1       : "
        f"{np.sum(y_test == 1)}"
    )


    # --------------------------------------------------------
    # Load training scaler
    # --------------------------------------------------------

    print(
        "\nLoading final training scaler..."
    )


    scaler = load(
        SCALER_PATH
    )


    # IMPORTANT:
    # Only transform.
    # Never fit on the independent test data.

    X_test_scaled = scaler.transform(
        X_test
    )


    X_test_scaled = X_test_scaled.reshape(
        X_test_scaled.shape[0],
        X_test_scaled.shape[1],
        1
    )


    # --------------------------------------------------------
    # Load model architecture
    # --------------------------------------------------------

    print(
        "Loading MER-CNN architecture..."
    )


    with open(
        ARCHITECTURE_PATH,
        "r"
    ) as f:

        model_json = f.read()


    model = model_from_json(
        model_json
    )


    # --------------------------------------------------------
    # Load weights
    # --------------------------------------------------------

    print(
        "Loading MER-CNN weights..."
    )


    model.load_weights(
        WEIGHTS_PATH
    )


    # --------------------------------------------------------
    # Prediction
    # --------------------------------------------------------

    print(
        "\nGenerating predictions..."
    )


    y_pred_prob = model.predict(
        X_test_scaled,
        verbose=0
    ).flatten()


    y_pred = (
        y_pred_prob >= 0.5
    ).astype(int)


    # --------------------------------------------------------
    # Metrics
    # --------------------------------------------------------

    metrics = calculate_metrics(
        y_test,
        y_pred_prob
    )


    # --------------------------------------------------------
    # Output directory
    # --------------------------------------------------------

    test_base_name = os.path.splitext(
        os.path.basename(
            TEST_FILE_PATH
        )
    )[0]


    output_dir = os.path.join(

        TRAIN_OUTPUT_DIR,

        f"{test_base_name}_MER_CNN_testing"
    )


    os.makedirs(
        output_dir,
        exist_ok=True
    )


    # ========================================================
    # SAVE RESULTS
    # ========================================================

    pd.DataFrame([
        {

            "Descriptor":
                DESCRIPTOR,

            "Model":
                "MER-CNN",

            "Acc":
                metrics["Acc"],

            "Pr":
                metrics["Pr"],

            "Sn":
                metrics["Sn"],

            "Sp":
                metrics["Sp"],

            "F1":
                metrics["F1"],

            "MCC":
                metrics["MCC"],

            "AUC":
                metrics["AUC"],

            "AP":
                metrics["AP"],

            "TN":
                metrics["TN"],

            "FP":
                metrics["FP"],

            "FN":
                metrics["FN"],

            "TP":
                metrics["TP"]
        }

    ]).to_csv(

        os.path.join(
            output_dir,
            f"{test_base_name}_MERCNN_test_results.csv"
        ),

        index=False
    )


    # ========================================================
    # SAVE PREDICTIONS
    # ========================================================

    pd.DataFrame({

        "True_Label":
            y_test,

        "Predicted_Probability":
            y_pred_prob,

        "Predicted_Label":
            y_pred

    }).to_csv(

        os.path.join(
            output_dir,
            f"{test_base_name}_MERCNN_predictions.csv"
        ),

        index=False
    )


    # ========================================================
    # SAVE CONFUSION MATRIX CSV
    # ========================================================

    pd.DataFrame(

        [
            [
                metrics["TN"],
                metrics["FP"]
            ],

            [
                metrics["FN"],
                metrics["TP"]
            ]
        ],

        index=[
            "Actual Non-FRP",
            "Actual FRP"
        ],

        columns=[
            "Predicted Non-FRP",
            "Predicted FRP"
        ]

    ).to_csv(

        os.path.join(
            output_dir,
            f"{test_base_name}_MERCNN_confusion_matrix.csv"
        )
    )


    # ========================================================
    # FIGURES
    # ========================================================

    save_confusion_matrix(

        y_test,

        y_pred,

        os.path.join(
            output_dir,
            f"{test_base_name}_MERCNN_ConfusionMatrix.png"
        ),

        normalized=False
    )


    save_confusion_matrix(

        y_test,

        y_pred,

        os.path.join(
            output_dir,
            f"{test_base_name}_MERCNN_NormalizedConfusionMatrix.png"
        ),

        normalized=True
    )


    save_roc_curve(

        y_test,

        y_pred_prob,

        os.path.join(
            output_dir,
            f"{test_base_name}_MERCNN_ROC.png"
        )
    )


    save_pr_curve(

        y_test,

        y_pred_prob,

        os.path.join(
            output_dir,
            f"{test_base_name}_MERCNN_PrecisionRecall.png"
        )
    )


    # ========================================================
    # PRINT RESULTS
    # ========================================================

    print(
        f"\n{'=' * 70}"
    )


    print(
        f"MER-CNN INDEPENDENT TEST PERFORMANCE — "
        f"{DESCRIPTOR}"
    )


    print(
        f"{'=' * 70}"
    )


    print(
        f"Accuracy    : "
        f"{metrics['Acc']:.4f}"
    )


    print(
        f"Precision   : "
        f"{metrics['Pr']:.4f}"
    )


    print(
        f"Sensitivity : "
        f"{metrics['Sn']:.4f}"
    )


    print(
        f"Specificity : "
        f"{metrics['Sp']:.4f}"
    )


    print(
        f"F1-score    : "
        f"{metrics['F1']:.4f}"
    )


    print(
        f"MCC         : "
        f"{metrics['MCC']:.4f}"
    )


    print(
        f"AUC         : "
        f"{metrics['AUC']:.4f}"
    )


    print(
        f"AP          : "
        f"{metrics['AP']:.4f}"
    )


    print(
        "\nConfusion Matrix:"
    )


    print(
        f"TN={metrics['TN']} "
        f"FP={metrics['FP']} "
        f"FN={metrics['FN']} "
        f"TP={metrics['TP']}"
    )


    # ========================================================
    # ZIP
    # ========================================================

    zip_path = os.path.join(

        TRAIN_OUTPUT_DIR,

        f"{test_base_name}_MERCNN_testing.zip"
    )


    with zipfile.ZipFile(

        zip_path,

        "w",

        compression=zipfile.ZIP_DEFLATED

    ) as zipf:


        for root, _, files in os.walk(
            output_dir
        ):

            for file in files:

                full_path = os.path.join(
                    root,
                    file
                )


                zipf.write(

                    full_path,

                    arcname=os.path.relpath(
                        full_path,
                        output_dir
                    )
                )


    print(
        f"\n{'=' * 70}"
    )


    print(
        "MER-CNN TESTING COMPLETE"
    )


    print(
        f"{'=' * 70}"
    )


    print(
        f"Output directory:\n"
        f"{output_dir}"
    )


    print(
        f"\nZIP file:\n"
        f"{zip_path}"
    )


    return metrics


# ============================================================
# RUN
# ============================================================

if __name__ == "__main__":

    test_mercnn()