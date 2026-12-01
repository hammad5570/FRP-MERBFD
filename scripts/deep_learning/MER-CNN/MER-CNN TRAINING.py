# ============================================================
# THESIS-GRADE MER-CNN TRAINING PIPELINE
# Multiheaded Ensemble Residual CNN
#
# Controlled architectural extension of the locked CNN baseline.
#
# Supported descriptors:
#   BFD      -> 1024
#   U50      -> 1024
#   PROTBERT -> 1024
#   ESM2     -> 1280
#
# Experimental protocol IDENTICAL to locked CNN:
#   1. Outer 5-fold Stratified CV
#   2. Inner 10% validation split
#   3. StandardScaler fitted ONLY on inner-training data
#   4. EarlyStopping + ReduceLROnPlateau
#   5. Outer fold used only for evaluation
#   6. OOF predictions
#   7. Mean +/- SD across five folds
#   8. Median optimal epoch
#   9. Final scaler fitted on all training data
#  10. Final MER-CNN trained on all training data
#  11. Final scaler + architecture + weights saved
#
# MER-CNN architecture:
#   Three parallel CNN heads:
#       k=3, k=5, k=7
#   -> concatenation
#   -> residual fusion block
#   -> MaxPooling
#   -> Flatten
#   -> Dense(64)
#   -> Dropout(0.5)
#   -> Sigmoid
#
# This is a study-specific MER-CNN implementation built from
# standard TensorFlow/Keras layers. It is NOT claimed to be
# an official built-in TensorFlow/Keras MER-CNN model.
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
    Conv1D,
    MaxPooling1D,
    Flatten,
    Dense,
    Dropout,
    BatchNormalization,
    Activation,
    Add,
    Concatenate
)

from tensorflow.keras.models import Model

from tensorflow.keras.callbacks import (
    EarlyStopping,
    ReduceLROnPlateau
)


# ============================================================
# CONFIG
# ============================================================

DESCRIPTOR = "PROTBERT"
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


DATASET_PATH = DATASET_PATHS[
    DESCRIPTOR
]


# ============================================================
# FIXED EXPERIMENTAL PARAMETERS
# Same as locked CNN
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

DROPOUT_RATE = 0.5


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


set_global_determinism(
    SEED
)


# ============================================================
# LOAD DATA
# ============================================================

def load_data(file_path):

    if not os.path.isfile(file_path):

        raise FileNotFoundError(
            f"Training dataset was not found:\n"
            f"{file_path}"
        )


    data = pd.read_csv(
        file_path
    )


    if data.shape[1] < 3:

        raise ValueError(
            "Dataset must contain at least "
            "Sequence_ID, feature columns, and Label."
        )


    # First column  = Sequence_ID
    # Middle columns = features
    # Last column   = Label

    X = data.iloc[
        :,
        1:-1
    ].values.astype(
        np.float32
    )


    y = data.iloc[
        :,
        -1
    ].values.astype(
        int
    )


    if X.shape[0] != len(y):

        raise ValueError(
            "Number of samples and labels do not match."
        )


    if not np.isfinite(X).all():

        raise ValueError(
            "Feature matrix contains NaN or infinite values."
        )


    if not set(
        np.unique(y)
    ).issubset({0, 1}):

        raise ValueError(
            "Labels must contain only 0 and 1."
        )


    expected_dim = EXPECTED_DIMENSIONS[
        DESCRIPTOR
    ]


    if X.shape[1] != expected_dim:

        raise ValueError(

            f"{DESCRIPTOR} expects "
            f"{expected_dim} features, "
            f"but the dataset contains "
            f"{X.shape[1]}."
        )


    return X, y


# ============================================================
# RESIDUAL FUSION BLOCK
# ============================================================

def residual_fusion_block(
    inputs,
    filters=128
):

    # --------------------------------------------------------
    # Shortcut branch
    # --------------------------------------------------------

    shortcut = Conv1D(
        filters=filters,
        kernel_size=1,
        padding="same",
        use_bias=False,
        name="Residual_Shortcut"
    )(inputs)


    shortcut = BatchNormalization(
        name="Residual_Shortcut_BN"
    )(shortcut)


    # --------------------------------------------------------
    # Main residual branch
    # --------------------------------------------------------

    x = Conv1D(
        filters=filters,
        kernel_size=3,
        padding="same",
        activation=None,
        use_bias=False,
        name="Residual_Conv1"
    )(inputs)


    x = BatchNormalization(
        name="Residual_BN1"
    )(x)


    x = Activation(
        "relu",
        name="Residual_ReLU1"
    )(x)


    x = Conv1D(
        filters=filters,
        kernel_size=3,
        padding="same",
        activation=None,
        use_bias=False,
        name="Residual_Conv2"
    )(x)


    x = BatchNormalization(
        name="Residual_BN2"
    )(x)


    # --------------------------------------------------------
    # Residual addition
    # --------------------------------------------------------

    x = Add(
        name="Residual_Add"
    )([
        shortcut,
        x
    ])


    x = Activation(
        "relu",
        name="Residual_Output"
    )(x)


    return x


# ============================================================
# MER-CNN ARCHITECTURE
# ============================================================

def build_mercnn(
    input_shape
):

    inputs = Input(
        shape=input_shape,
        name="MERCNN_Input"
    )


    # ========================================================
    # HEAD 1
    # ========================================================

    head_3 = Conv1D(
        64,
        kernel_size=3,
        padding="same",
        activation="relu",
        name="Head_K3_Conv"
    )(inputs)


    head_3 = BatchNormalization(
        name="Head_K3_BN"
    )(head_3)


    head_3 = MaxPooling1D(
        pool_size=2,
        name="Head_K3_Pool"
    )(head_3)


    # ========================================================
    # HEAD 2
    # ========================================================

    head_5 = Conv1D(
        64,
        kernel_size=5,
        padding="same",
        activation="relu",
        name="Head_K5_Conv"
    )(inputs)


    head_5 = BatchNormalization(
        name="Head_K5_BN"
    )(head_5)


    head_5 = MaxPooling1D(
        pool_size=2,
        name="Head_K5_Pool"
    )(head_5)


    # ========================================================
    # HEAD 3
    # ========================================================

    head_7 = Conv1D(
        64,
        kernel_size=7,
        padding="same",
        activation="relu",
        name="Head_K7_Conv"
    )(inputs)


    head_7 = BatchNormalization(
        name="Head_K7_BN"
    )(head_7)


    head_7 = MaxPooling1D(
        pool_size=2,
        name="Head_K7_Pool"
    )(head_7)


    # ========================================================
    # MULTI-HEAD ENSEMBLE FUSION
    # ========================================================

    merged = Concatenate(
        axis=-1,
        name="MultiHead_Concatenation"
    )([
        head_3,
        head_5,
        head_7
    ])


    # ========================================================
    # RESIDUAL FUSION BLOCK
    # ========================================================

    fused = residual_fusion_block(
        merged,
        filters=128
    )


    # ========================================================
    # MATCH THE LOCKED CNN BACKBONE
    # ========================================================

    fused = MaxPooling1D(
        pool_size=2,
        name="Fusion_MaxPool"
    )(fused)


    fused = Flatten(
        name="Flatten"
    )(fused)


    fused = Dense(
        64,
        activation="relu",
        name="Dense_64"
    )(fused)


    fused = Dropout(
        DROPOUT_RATE,
        name="Dropout"
    )(fused)


    outputs = Dense(
        1,
        activation="sigmoid",
        name="Output"
    )(fused)


    # ========================================================
    # MODEL
    # ========================================================

    model = Model(
        inputs=inputs,
        outputs=outputs,
        name="MER_CNN"
    )


    # ========================================================
    # COMPILATION
    # Same optimizer as locked CNN
    # ========================================================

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
# ROC CURVES
# ============================================================

def save_roc_curves(
    fold_roc_data,
    output_path
):

    plt.figure(
        figsize=(8, 7)
    )


    for (
        fold,
        fpr,
        tpr,
        auc
    ) in fold_roc_data:

        plt.plot(
            fpr,
            tpr,
            linewidth=1.8,
            label=(
                f"Fold {fold} "
                f"(AUC = {auc:.4f})"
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
        f"5-Fold Cross-Validation ROC "
        f"Curves - MER-CNN ({DESCRIPTOR})",
        fontsize=14,
        fontweight="bold"
    )


    plt.legend(
        loc="lower right",
        fontsize=9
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
# PR CURVES
# ============================================================

def save_pr_curves(
    fold_pr_data,
    output_path
):

    plt.figure(
        figsize=(8, 7)
    )


    for (
        fold,
        recall,
        precision,
        ap
    ) in fold_pr_data:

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
        f"MER-CNN ({DESCRIPTOR})",
        fontsize=14,
        fontweight="bold"
    )


    plt.legend(
        loc="lower left",
        fontsize=9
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
            label=(
                f"Fold {fold} Training"
            )
        )


        plt.plot(
            history["val_loss"],
            linestyle="--",
            linewidth=1.3,
            label=(
                f"Fold {fold} Validation"
            )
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
        f"MER-CNN Training and Validation "
        f"Loss ({DESCRIPTOR})",
        fontsize=14,
        fontweight="bold"
    )


    plt.legend(
        fontsize=8,
        ncol=2
    )


    plt.grid(
        alpha=0.25
    )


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

def run_mercnn_pipeline(
    file_path
):

    base_name = os.path.splitext(
        os.path.basename(file_path)
    )[0]


    output_dir = os.path.join(
        "/kaggle/working",
        f"{base_name}_MER_CNN"
    )


    os.makedirs(
        output_dir,
        exist_ok=True
    )


    # --------------------------------------------------------
    # Load data
    # --------------------------------------------------------

    X, y = load_data(
        file_path
    )


    print(
        "\n" + "=" * 70
    )


    print(
        f"MER-CNN TRAINING — "
        f"DESCRIPTOR: {DESCRIPTOR}"
    )


    print(
        "=" * 70
    )


    print(
        f"Dataset path : {file_path}"
    )


    print(
        f"Dataset      : {base_name}"
    )


    print(
        f"Samples      : {X.shape[0]}"
    )


    print(
        f"Features     : {X.shape[1]}"
    )


    print(
        f"Class 0      : "
        f"{np.sum(y == 0)}"
    )


    print(
        f"Class 1      : "
        f"{np.sum(y == 1)}"
    )


    print(
        f"Output folder: {output_dir}"
    )


    print(
        "Head configs : "
        "[(3,64), (5,64), (7,64)]"
    )


    print(
        "=" * 70
    )


    # ========================================================
    # STRATIFIED 5-FOLD CV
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
    # OUTER FOLDS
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
        # Inner validation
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
        # Fold-specific scaling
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
        # Conv1D shape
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


        # ----------------------------------------------------
        # Build MER-CNN
        # ----------------------------------------------------

        model = build_mercnn(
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
        # Train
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
        # Best epoch
        # ----------------------------------------------------

        best_epoch = int(
            np.argmin(
                history.history[
                    "val_loss"
                ]
            ) + 1
        )


        best_epochs.append(
            best_epoch
        )


        # ----------------------------------------------------
        # Outer fold prediction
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
        # Console results
        # ----------------------------------------------------

        print(
            f"Best Epoch : "
            f"{best_epoch}"
        )


        print(
            f"Accuracy   : "
            f"{metrics['Acc']:.4f}"
        )


        print(
            f"Precision  : "
            f"{metrics['Pr']:.4f}"
        )


        print(
            f"Sensitivity: "
            f"{metrics['Sn']:.4f}"
        )


        print(
            f"Specificity: "
            f"{metrics['Sp']:.4f}"
        )


        print(
            f"F1-score   : "
            f"{metrics['F1']:.4f}"
        )


        print(
            f"MCC        : "
            f"{metrics['MCC']:.4f}"
        )


        print(
            f"AUC        : "
            f"{metrics['AUC']:.4f}"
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
            "MERCNN_5Fold_PerFold_results.csv"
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
        ] = fold_df[
            metric
        ].mean()


        summary[
            f"{metric}_Std"
        ] = fold_df[
            metric
        ].std(
            ddof=1
        )


    pd.DataFrame(
        [summary]
    ).to_csv(
        os.path.join(
            output_dir,
            "5fold_MERCNN_results.csv"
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

        "True_Label":
            y,

        "Predicted_Probability":
            oof_predictions,

        "Predicted_Label":
            oof_pred_labels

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
            metric:
                oof_metrics[metric]

            for metric
            in metrics_for_summary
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
            "MERCNN_ConfusionMatrix.png"
        ),

        normalized=False
    )


    save_confusion_matrix(

        y,

        oof_pred_labels,

        os.path.join(
            output_dir,
            "MERCNN_NormalizedConfusionMatrix.png"
        ),

        normalized=True
    )


    save_roc_curves(

        fold_roc_data,

        os.path.join(
            output_dir,
            "MERCNN_ROC_5Fold.png"
        )
    )


    save_pr_curves(

        fold_pr_data,

        os.path.join(
            output_dir,
            "MERCNN_PR_5Fold.png"
        )
    )


    save_loss_curves(

        histories,

        os.path.join(
            output_dir,
            "MERCNN_Loss_Curves.png"
        )
    )


    # ========================================================
    # MEDIAN OPTIMAL EPOCH
    # ========================================================

    median_optimal_epoch = int(
        np.median(
            best_epochs
        )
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


    X_full_scaled = (
        final_scaler.fit_transform(
            X
        )
    )


    final_scaler_path = os.path.join(
        output_dir,
        "final_mer_cnn_scaler.joblib"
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
    # FINAL MODEL
    # ========================================================

    tf.keras.backend.clear_session()


    set_global_determinism(
        SEED
    )


    final_model = build_mercnn(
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
        "final_MER_CNN_arch.json"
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
        "final_MER_CNN.weights.h5"
    )


    final_model.save_weights(
        weights_path
    )


    # ========================================================
    # DEPLOYMENT INFORMATION
    # ========================================================

    pd.DataFrame([
        {

            "Descriptor":
                DESCRIPTOR,

            "Model":
                "MER-CNN",

            "Dataset":
                base_name,

            "Dataset_Path":
                file_path,

            "Samples":
                X.shape[0],

            "Features":
                X.shape[1],

            "Head_Kernels":
                "3,5,7",

            "Head_Filters":
                64,

            "Fusion_Filters":
                128,

            "Dense_Units":
                64,

            "Dropout":
                DROPOUT_RATE,

            "CV_Folds":
                N_FOLDS,

            "Inner_Validation_Size":
                INNER_VALIDATION_SIZE,

            "Maximum_Epochs":
                MAX_EPOCHS,

            "Median_Optimal_Epochs":
                median_optimal_epoch,

            "Batch_Size":
                BATCH_SIZE,

            "Learning_Rate":
                LEARNING_RATE,

            "Seed":
                SEED
        }

    ]).to_csv(

        os.path.join(
            output_dir,
            "MERCNN_deployment_information.csv"
        ),

        index=False
    )


    # ========================================================
    # FINAL RESULTS
    # ========================================================

    print(
        f"\n{'=' * 70}"
    )


    print(
        f"5-FOLD MER-CNN RESULTS — "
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
    # ZIP OUTPUT
    # ========================================================

    zip_path = os.path.join(

        "/kaggle/working",

        f"{base_name}_MER_CNN_outputs.zip"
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
        f"MER-CNN TRAINING COMPLETE — "
        f"{DESCRIPTOR}"
    )


    print(
        f"{'=' * 70}"
    )


    print(
        f"Output folder:\n"
        f"{output_dir}"
    )


    print(
        f"\nZIP archive:\n"
        f"{zip_path}"
    )


    print(
        "\nFinal artifacts:"
    )


    print(
        f"Scaler:\n"
        f"{final_scaler_path}"
    )


    print(
        f"Architecture:\n"
        f"{architecture_path}"
    )


    print(
        f"Weights:\n"
        f"{weights_path}"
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

    run_mercnn_pipeline(
        DATASET_PATH
    )