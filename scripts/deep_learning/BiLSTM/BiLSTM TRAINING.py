# ============================================================
# THESIS-GRADE BiLSTM TRAINING PIPELINE
# ============================================================
#
# Supported descriptors:
#   BFD       -> 1024 features
#   U50       -> 1024 features
#   PROTBERT  -> 1024 features
#   ESM2      -> 1280 features
#
# Experimental protocol matches the locked CNN:
#   1. Outer 5-fold Stratified CV
#   2. Inner 10% validation split
#   3. StandardScaler fitted ONLY on inner-training data
#   4. EarlyStopping + ReduceLROnPlateau
#   5. Outer fold used only for unbiased evaluation
#   6. OOF predictions collected
#   7. Mean +/- SD across 5 folds
#   8. Median optimal epoch selected
#   9. Final scaler fitted on all training data
#  10. Final BiLSTM trained on all training data
#  11. Final scaler + architecture + weights saved
#
# BiLSTM architecture:
#
#   Input (F, 1)
#        |
#   BiLSTM(64, return_sequences=True)
#        |
#   Dropout(0.30)
#        |
#   BiLSTM(32)
#        |
#   Dropout(0.30)
#        |
#   Dense(64, ReLU)
#        |
#   Dropout(0.50)
#        |
#   Sigmoid
#
# Note:
# The embedding dimensions are arranged as timesteps for the
# recurrent classifier. The BiLSTM therefore models dependencies
# across the ordered embedding coordinates, not raw amino-acid
# residues.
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

from sklearn.model_selection import (
    StratifiedKFold,
    StratifiedShuffleSplit
)
from sklearn.preprocessing import StandardScaler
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

from tensorflow.keras.layers import (
    Input,
    Bidirectional,
    LSTM,
    Dense,
    Dropout
)

from tensorflow.keras.models import Model

from tensorflow.keras.callbacks import (
    EarlyStopping,
    ReduceLROnPlateau
)


# ============================================================
# CONFIGURATION
# ============================================================

DESCRIPTOR = "U50"
# Options:
#   "BFD"
#   "U50"
#   "PROTBERT"
#   "ESM2"


DATASET_PATHS = {

    "BFD":
        "/kaggle/input/datasets/hammadxsadiq/all-three-descriptor-training-and-testing-csvs/ProtT5_BFD_embeddings_training.csv",

    "U50":
        "/kaggle/input/datasets/hammadxsadiq/all-three-descriptor-training-and-testing-csvs/ProtT5_U50_embeddings_training.csv",

    "PROTBERT":
        "/kaggle/input/datasets/hammadxsadiq/protbert-final/ProtBERT_embeddings_training.csv",

    "ESM2":
        "/kaggle/input/datasets/hammadxsadiq/all-three-descriptor-training-and-testing-csvs/ESM2_embeddings_training.csv"
}

EXPECTED_DIMENSIONS = {
    "BFD": 1024,
    "U50": 1024,
    "PROTBERT": 1024,
    "ESM2": 1280
}

DATASET_PATH = DATASET_PATHS[DESCRIPTOR]


# ============================================================
# TRAINING PARAMETERS
# Matches locked CNN protocol
# ============================================================

SEED = 42

N_FOLDS = 5
INNER_VALIDATION_SIZE = 0.10

MAX_EPOCHS = 100
BATCH_SIZE = 32

LEARNING_RATE = 0.001

EARLY_STOPPING_PATIENCE = 10
LR_PATIENCE = 5
MIN_LEARNING_RATE = 1e-6

LSTM_UNITS_1 = 64
LSTM_UNITS_2 = 32

LSTM_DROPOUT = 0.30
CLASSIFIER_DROPOUT = 0.50
DENSE_UNITS = 64

CLASS_LABELS = [
    "Non-FRP",
    "FRP"
]


# ============================================================
# REPRODUCIBILITY
# ============================================================

def set_global_determinism(seed=42):

    os.environ["PYTHONHASHSEED"] = str(seed)
    os.environ["TF_DETERMINISTIC_OPS"] = "1"

    random.seed(seed)
    np.random.seed(seed)
    tf.random.set_seed(seed)


set_global_determinism(SEED)


# ============================================================
# DATA LOADING
# ============================================================

def load_data(file_path):

    if not os.path.isfile(file_path):
        raise FileNotFoundError(
            f"Training dataset was not found:\n{file_path}"
        )

    data = pd.read_csv(file_path)

    if data.shape[1] < 3:
        raise ValueError(
            "Dataset must contain Sequence_ID, "
            "feature columns, and Label."
        )

    # First column  -> Sequence_ID
    # Middle columns -> descriptor features
    # Last column   -> Label

    X = data.iloc[:, 1:-1].values.astype(np.float32)
    y = data.iloc[:, -1].values.astype(int)

    if X.shape[0] != len(y):
        raise ValueError(
            "Number of samples and labels do not match."
        )

    if not np.isfinite(X).all():
        raise ValueError(
            "Feature matrix contains NaN or infinite values."
        )

    if not set(np.unique(y)).issubset({0, 1}):
        raise ValueError(
            "Labels must contain only 0 and 1."
        )

    expected_dim = EXPECTED_DIMENSIONS[DESCRIPTOR]

    if X.shape[1] != expected_dim:
        raise ValueError(
            f"\nDescriptor mismatch detected.\n"
            f"DESCRIPTOR = {DESCRIPTOR}\n"
            f"Expected dimensions = {expected_dim}\n"
            f"Actual dimensions   = {X.shape[1]}\n\n"
            f"Check that the correct embedding CSV is being used."
        )

    return X, y


# ============================================================
# BiLSTM ARCHITECTURE
# ============================================================

def build_bilstm(input_shape):

    inputs = Input(
        shape=input_shape,
        name="BiLSTM_Input"
    )

    # --------------------------------------------------------
    # First bidirectional LSTM
    # --------------------------------------------------------

    x = Bidirectional(
        LSTM(
            LSTM_UNITS_1,
            return_sequences=True,
            dropout=0.0,
            recurrent_dropout=0.0
        ),
        name="BiLSTM_64"
    )(inputs)

    x = Dropout(
        LSTM_DROPOUT,
        name="BiLSTM_Dropout_1"
    )(x)

    # --------------------------------------------------------
    # Second bidirectional LSTM
    # --------------------------------------------------------

    x = Bidirectional(
        LSTM(
            LSTM_UNITS_2,
            return_sequences=False,
            dropout=0.0,
            recurrent_dropout=0.0
        ),
        name="BiLSTM_32"
    )(x)

    x = Dropout(
        LSTM_DROPOUT,
        name="BiLSTM_Dropout_2"
    )(x)

    # --------------------------------------------------------
    # Classification head
    # --------------------------------------------------------

    x = Dense(
        DENSE_UNITS,
        activation="relu",
        name="Dense_64"
    )(x)

    x = Dropout(
        CLASSIFIER_DROPOUT,
        name="Classifier_Dropout"
    )(x)

    outputs = Dense(
        1,
        activation="sigmoid",
        name="Output"
    )(x)

    model = Model(
        inputs=inputs,
        outputs=outputs,
        name="BiLSTM"
    )

    model.compile(
        optimizer=tf.keras.optimizers.Adam(
            learning_rate=LEARNING_RATE
        ),
        loss="binary_crossentropy",
        metrics=["accuracy"]
    )

    return model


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

    specificity = (
        tn / (tn + fp)
        if (tn + fp) > 0
        else 0.0
    )

    return {
        "Acc": accuracy_score(
            y_true,
            y_pred
        ),

        "Pr": precision_score(
            y_true,
            y_pred,
            zero_division=0
        ),

        "Sn": recall_score(
            y_true,
            y_pred,
            zero_division=0
        ),

        "Sp": specificity,

        "F1": f1_score(
            y_true,
            y_pred,
            zero_division=0
        ),

        "MCC": matthews_corrcoef(
            y_true,
            y_pred
        ),

        "AUC": roc_auc_score(
            y_true,
            y_pred_prob
        ),

        "AP": average_precision_score(
            y_true,
            y_pred_prob
        ),

        "TN": tn,
        "FP": fp,
        "FN": fn,
        "TP": tp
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
        yticklabels=CLASS_LABELS,
        annot_kws={
            "size": 16,
            "weight": "bold"
        }
    )

    plt.xlabel(
        "Predicted Class",
        fontsize=13
    )

    plt.ylabel(
        "Actual Class",
        fontsize=13
    )

    title_prefix = (
        "Normalized "
        if normalized
        else ""
    )

    plt.title(
        f"{title_prefix}"
        f"Confusion Matrix - "
        f"BiLSTM ({DESCRIPTOR})",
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
# ROC CURVES
# ============================================================

def save_roc_curves(
    fold_roc_data,
    output_path
):

    plt.figure(
        figsize=(8, 7)
    )

    for fold, fpr, tpr, auc_value in fold_roc_data:

        plt.plot(
            fpr,
            tpr,
            linewidth=1.8,
            label=(
                f"Fold {fold} "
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
        f"5-Fold Cross-Validation ROC Curves - "
        f"BiLSTM ({DESCRIPTOR})",
        fontsize=14,
        fontweight="bold"
    )

    plt.legend(
        loc="lower right",
        fontsize=9
    )

    plt.grid(alpha=0.25)

    plt.xlim(0, 1)
    plt.ylim(0, 1.02)

    plt.tight_layout()

    plt.savefig(
        output_path,
        dpi=600,
        bbox_inches="tight"
    )

    plt.close()


# ============================================================
# PR CURVES
# ============================================================

def save_pr_curves(
    fold_pr_data,
    output_path
):

    plt.figure(
        figsize=(8, 7)
    )

    for fold, recall, precision, ap in fold_pr_data:

        plt.plot(
            recall,
            precision,
            linewidth=1.8,
            label=(
                f"Fold {fold} "
                f"(AP = {ap:.4f})"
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
        f"5-Fold Cross-Validation "
        f"Precision-Recall Curves - "
        f"BiLSTM ({DESCRIPTOR})",
        fontsize=14,
        fontweight="bold"
    )

    plt.legend(
        loc="lower left",
        fontsize=9
    )

    plt.grid(alpha=0.25)

    plt.xlim(0, 1)
    plt.ylim(0, 1.02)

    plt.tight_layout()

    plt.savefig(
        output_path,
        dpi=600,
        bbox_inches="tight"
    )

    plt.close()


# ============================================================
# LOSS CURVES
# ============================================================

def save_loss_curves(
    histories,
    output_path
):

    plt.figure(
        figsize=(9, 6)
    )

    for fold, history in enumerate(
        histories,
        start=1
    ):

        plt.plot(
            history["loss"],
            linewidth=1.3,
            label=f"Fold {fold} Training"
        )

        plt.plot(
            history["val_loss"],
            linestyle="--",
            linewidth=1.3,
            label=f"Fold {fold} Validation"
        )

    plt.xlabel(
        "Epoch",
        fontsize=13
    )

    plt.ylabel(
        "Binary Cross-Entropy Loss",
        fontsize=13
    )

    plt.title(
        f"BiLSTM Training and Validation Loss "
        f"({DESCRIPTOR})",
        fontsize=14,
        fontweight="bold"
    )

    plt.legend(
        fontsize=8,
        ncol=2
    )

    plt.grid(alpha=0.25)

    plt.tight_layout()

    plt.savefig(
        output_path,
        dpi=600,
        bbox_inches="tight"
    )

    plt.close()


# ============================================================
# MAIN TRAINING PIPELINE
# ============================================================

def run_bilstm_pipeline(
    file_path
):

    base_name = os.path.splitext(
        os.path.basename(file_path)
    )[0]

    output_dir = os.path.join(
        "/kaggle/working",
        f"{base_name}_BiLSTM"
    )

    os.makedirs(
        output_dir,
        exist_ok=True
    )

    X, y = load_data(
        file_path
    )

    print("\n" + "=" * 70)
    print(
        f"BiLSTM TRAINING — DESCRIPTOR: "
        f"{DESCRIPTOR}"
    )
    print("=" * 70)

    print(
        f"Dataset path : {file_path}"
    )

    print(
        f"Samples      : {X.shape[0]}"
    )

    print(
        f"Features     : {X.shape[1]}"
    )

    print(
        f"Class 0      : {np.sum(y == 0)}"
    )

    print(
        f"Class 1      : {np.sum(y == 1)}"
    )

    print(
        f"Output folder: {output_dir}"
    )

    print("=" * 70)

    # ========================================================
    # OUTER 5-FOLD CV
    # ========================================================

    kfold = StratifiedKFold(
        n_splits=N_FOLDS,
        shuffle=True,
        random_state=SEED
    )

    fold_results = []
    histories = []
    fold_roc_data = []
    fold_pr_data = []
    best_epochs = []

    oof_predictions = np.zeros(
        len(y),
        dtype=np.float32
    )

    # ========================================================
    # FOLD LOOP
    # ========================================================

    for (
        fold_idx,
        (
            outer_train_idx,
            outer_test_idx
        )
    ) in enumerate(
        kfold.split(X, y),
        start=1
    ):

        print(
            f"\n{'-' * 70}"
        )

        print(
            f"OUTER FOLD "
            f"{fold_idx}/{N_FOLDS}"
        )

        print(
            f"{'-' * 70}"
        )

        X_outer_train = X[
            outer_train_idx
        ]

        y_outer_train = y[
            outer_train_idx
        ]

        X_outer_test = X[
            outer_test_idx
        ]

        y_outer_test = y[
            outer_test_idx
        ]

        # ----------------------------------------------------
        # Inner validation split
        # ----------------------------------------------------

        inner_split = StratifiedShuffleSplit(
            n_splits=1,
            test_size=INNER_VALIDATION_SIZE,
            random_state=SEED + fold_idx
        )

        inner_train_idx, val_idx = next(
            inner_split.split(
                X_outer_train,
                y_outer_train
            )
        )

        X_train_raw = X_outer_train[
            inner_train_idx
        ]

        y_train = y_outer_train[
            inner_train_idx
        ]

        X_val_raw = X_outer_train[
            val_idx
        ]

        y_val = y_outer_train[
            val_idx
        ]

        # ----------------------------------------------------
        # Fold-specific StandardScaler
        # ----------------------------------------------------

        scaler = StandardScaler()

        X_train_scaled = scaler.fit_transform(
            X_train_raw
        )

        X_val_scaled = scaler.transform(
            X_val_raw
        )

        X_outer_test_scaled = scaler.transform(
            X_outer_test
        )

        # ----------------------------------------------------
        # BiLSTM input:
        # (samples, feature_dimensions, 1)
        # ----------------------------------------------------

        X_train_scaled = X_train_scaled.reshape(
            X_train_scaled.shape[0],
            X_train_scaled.shape[1],
            1
        )

        X_val_scaled = X_val_scaled.reshape(
            X_val_scaled.shape[0],
            X_val_scaled.shape[1],
            1
        )

        X_outer_test_scaled = X_outer_test_scaled.reshape(
            X_outer_test_scaled.shape[0],
            X_outer_test_scaled.shape[1],
            1
        )

        # ----------------------------------------------------
        # Reset TensorFlow
        # ----------------------------------------------------

        tf.keras.backend.clear_session()

        set_global_determinism(
            SEED + fold_idx
        )

        model = build_bilstm(
            (
                X_train_scaled.shape[1],
                1
            )
        )

        # ----------------------------------------------------
        # Callbacks
        # Same as locked CNN
        # ----------------------------------------------------

        early_stop = EarlyStopping(
            monitor="val_loss",
            patience=EARLY_STOPPING_PATIENCE,
            restore_best_weights=True,
            mode="min",
            verbose=0
        )

        reduce_lr = ReduceLROnPlateau(
            monitor="val_loss",
            factor=0.2,
            patience=LR_PATIENCE,
            min_lr=MIN_LEARNING_RATE,
            mode="min",
            verbose=0
        )

        # ----------------------------------------------------
        # Training
        # ----------------------------------------------------

        history = model.fit(
            X_train_scaled,
            y_train,
            validation_data=(
                X_val_scaled,
                y_val
            ),
            epochs=MAX_EPOCHS,
            batch_size=BATCH_SIZE,
            shuffle=True,
            callbacks=[
                early_stop,
                reduce_lr
            ],
            verbose=0
        )

        histories.append(
            history.history
        )

        # ----------------------------------------------------
        # Best epoch based on validation loss
        # ----------------------------------------------------

        best_epoch = int(
            np.argmin(
                history.history["val_loss"]
            ) + 1
        )

        best_epochs.append(
            best_epoch
        )

        # ----------------------------------------------------
        # Outer-test prediction
        # ----------------------------------------------------

        y_pred_prob = model.predict(
            X_outer_test_scaled,
            verbose=0
        ).flatten()

        oof_predictions[
            outer_test_idx
        ] = y_pred_prob

        # ----------------------------------------------------
        # Metrics
        # ----------------------------------------------------

        metrics = calculate_metrics(
            y_outer_test,
            y_pred_prob
        )

        metrics["Fold"] = fold_idx
        metrics["Best_Epoch"] = best_epoch

        fold_results.append(
            metrics
        )

        # ----------------------------------------------------
        # ROC
        # ----------------------------------------------------

        fpr, tpr, _ = roc_curve(
            y_outer_test,
            y_pred_prob
        )

        fold_roc_data.append(
            (
                fold_idx,
                fpr,
                tpr,
                metrics["AUC"]
            )
        )

        # ----------------------------------------------------
        # PR
        # ----------------------------------------------------

        precision_curve, recall_curve, _ = (
            precision_recall_curve(
                y_outer_test,
                y_pred_prob
            )
        )

        fold_pr_data.append(
            (
                fold_idx,
                recall_curve,
                precision_curve,
                metrics["AP"]
            )
        )

        # ----------------------------------------------------
        # Fold report
        # ----------------------------------------------------

        print(
            f"Best Epoch : {best_epoch}"
        )

        print(
            f"Accuracy   : {metrics['Acc']:.4f}"
        )

        print(
            f"Precision  : {metrics['Pr']:.4f}"
        )

        print(
            f"Sensitivity: {metrics['Sn']:.4f}"
        )

        print(
            f"Specificity: {metrics['Sp']:.4f}"
        )

        print(
            f"F1-score   : {metrics['F1']:.4f}"
        )

        print(
            f"MCC        : {metrics['MCC']:.4f}"
        )

        print(
            f"AUC        : {metrics['AUC']:.4f}"
        )

    # ========================================================
    # SAVE PER-FOLD RESULTS
    # ========================================================

    fold_df = pd.DataFrame(
        fold_results
    )

    fold_df.to_csv(
        os.path.join(
            output_dir,
            "BiLSTM_5Fold_PerFold_results.csv"
        ),
        index=False
    )

    # ========================================================
    # MEAN + SD
    # ========================================================

    metrics_for_summary = [
        "Acc",
        "Pr",
        "Sn",
        "Sp",
        "F1",
        "MCC",
        "AUC",
        "AP"
    ]

    summary = {}

    for metric in metrics_for_summary:

        summary[
            f"{metric}_Mean"
        ] = fold_df[metric].mean()

        summary[
            f"{metric}_Std"
        ] = fold_df[metric].std(
            ddof=1
        )

    pd.DataFrame(
        [summary]
    ).to_csv(
        os.path.join(
            output_dir,
            "5fold_BiLSTM_results.csv"
        ),
        index=False
    )

    # ========================================================
    # OOF PREDICTIONS
    # ========================================================

    oof_pred_labels = (
        oof_predictions >= 0.5
    ).astype(int)

    pd.DataFrame({
        "True_Label": y,
        "Predicted_Probability": oof_predictions,
        "Predicted_Label": oof_pred_labels
    }).to_csv(
        os.path.join(
            output_dir,
            "OOF_predictions.csv"
        ),
        index=False
    )

    # ========================================================
    # OOF AGGREGATED RESULTS
    # ========================================================

    oof_metrics = calculate_metrics(
        y,
        oof_predictions
    )

    pd.DataFrame([
        {
            metric: oof_metrics[metric]
            for metric in metrics_for_summary
        }
    ]).to_csv(
        os.path.join(
            output_dir,
            "OOF_aggregated_results.csv"
        ),
        index=False
    )

    # ========================================================
    # FIGURES
    # ========================================================

    save_confusion_matrix(
        y,
        oof_pred_labels,
        os.path.join(
            output_dir,
            "BiLSTM_ConfusionMatrix.png"
        ),
        normalized=False
    )

    save_confusion_matrix(
        y,
        oof_pred_labels,
        os.path.join(
            output_dir,
            "BiLSTM_NormalizedConfusionMatrix.png"
        ),
        normalized=True
    )

    save_roc_curves(
        fold_roc_data,
        os.path.join(
            output_dir,
            "BiLSTM_ROC_5Fold.png"
        )
    )

    save_pr_curves(
        fold_pr_data,
        os.path.join(
            output_dir,
            "BiLSTM_PR_5Fold.png"
        )
    )

    save_loss_curves(
        histories,
        os.path.join(
            output_dir,
            "BiLSTM_Loss_Curves.png"
        )
    )

    # ========================================================
    # MEDIAN OPTIMAL EPOCH
    # ========================================================

    median_optimal_epoch = int(
        np.median(best_epochs)
    )

    print(
        f"\n{'=' * 70}"
    )

    print(
        "FINAL DEPLOYMENT MODEL"
    )

    print(
        f"{'=' * 70}"
    )

    print(
        f"Best epochs across folds: "
        f"{best_epochs}"
    )

    print(
        f"Median optimal epochs   : "
        f"{median_optimal_epoch}"
    )

    # ========================================================
    # FINAL SCALER
    # ========================================================

    final_scaler = StandardScaler()

    X_full_scaled = final_scaler.fit_transform(
        X
    )

    final_scaler_path = os.path.join(
        output_dir,
        "final_bilstm_scaler.joblib"
    )

    dump(
        final_scaler,
        final_scaler_path
    )

    X_full_scaled = X_full_scaled.reshape(
        X_full_scaled.shape[0],
        X_full_scaled.shape[1],
        1
    )

    # ========================================================
    # FINAL BiLSTM MODEL
    # ========================================================

    tf.keras.backend.clear_session()

    set_global_determinism(
        SEED
    )

    final_model = build_bilstm(
        (
            X_full_scaled.shape[1],
            1
        )
    )

    final_model.fit(
        X_full_scaled,
        y,
        epochs=median_optimal_epoch,
        batch_size=BATCH_SIZE,
        shuffle=True,
        verbose=1
    )

    # ========================================================
    # SAVE ARCHITECTURE
    # ========================================================

    architecture_path = os.path.join(
        output_dir,
        "final_BiLSTM_arch.json"
    )

    with open(
        architecture_path,
        "w"
    ) as f:

        f.write(
            final_model.to_json()
        )

    # ========================================================
    # SAVE WEIGHTS
    # ========================================================

    weights_path = os.path.join(
        output_dir,
        "final_BiLSTM.weights.h5"
    )

    final_model.save_weights(
        weights_path
    )

    # ========================================================
    # DEPLOYMENT INFORMATION
    # ========================================================

    pd.DataFrame([{

        "Descriptor": DESCRIPTOR,
        "Model": "BiLSTM",
        "Dataset": base_name,
        "Dataset_Path": file_path,
        "Samples": X.shape[0],
        "Features": X.shape[1],
        "LSTM_Units_1": LSTM_UNITS_1,
        "LSTM_Units_2": LSTM_UNITS_2,
        "LSTM_Dropout": LSTM_DROPOUT,
        "Dense_Units": DENSE_UNITS,
        "Classifier_Dropout": CLASSIFIER_DROPOUT,
        "CV_Folds": N_FOLDS,
        "Inner_Validation_Size": INNER_VALIDATION_SIZE,
        "Maximum_Epochs": MAX_EPOCHS,
        "Median_Optimal_Epochs": median_optimal_epoch,
        "Batch_Size": BATCH_SIZE,
        "Learning_Rate": LEARNING_RATE,
        "Seed": SEED

    }]).to_csv(
        os.path.join(
            output_dir,
            "BiLSTM_deployment_information.csv"
        ),
        index=False
    )

    # ========================================================
    # FINAL CV RESULTS
    # ========================================================

    print(
        f"\n{'=' * 70}"
    )

    print(
        f"5-FOLD BiLSTM RESULTS — "
        f"{DESCRIPTOR}"
    )

    print(
        f"{'=' * 70}"
    )

    for metric in metrics_for_summary:

        print(
            f"{metric:4s}: "
            f"{summary[f'{metric}_Mean']:.4f} "
            f"+/- "
            f"{summary[f'{metric}_Std']:.4f}"
        )

    # ========================================================
    # OOF RESULTS
    # ========================================================

    print(
        f"\n{'=' * 70}"
    )

    print(
        f"OOF AGGREGATED RESULTS — "
        f"{DESCRIPTOR}"
    )

    print(
        f"{'=' * 70}"
    )

    for metric in metrics_for_summary:

        print(
            f"{metric:4s}: "
            f"{oof_metrics[metric]:.4f}"
        )

    # ========================================================
    # ZIP OUTPUTS
    # ========================================================

    zip_path = os.path.join(
        "/kaggle/working",
        f"{base_name}_BiLSTM_outputs.zip"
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

    # ========================================================
    # COMPLETE
    # ========================================================

    print(
        f"\n{'=' * 70}"
    )

    print(
        f"BiLSTM TRAINING COMPLETE — "
        f"{DESCRIPTOR}"
    )

    print(
        f"{'=' * 70}"
    )

    print(
        f"Output folder:\n{output_dir}"
    )

    print(
        f"\nZIP archive:\n{zip_path}"
    )

    print(
        f"\nFinal scaler:\n{final_scaler_path}"
    )

    print(
        f"\nFinal architecture:\n{architecture_path}"
    )

    print(
        f"\nFinal weights:\n{weights_path}"
    )

    print(
        "\nFor independent testing:"
    )

    print(
        f'DESCRIPTOR = "{DESCRIPTOR}"'
    )

    print(
        f'TRAIN_OUTPUT_DIR = "{output_dir}"'
    )

    return summary, output_dir


# ============================================================
# RUN
# ============================================================

if __name__ == "__main__":

    run_bilstm_pipeline(
        DATASET_PATH
    )