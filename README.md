# FRP-MERBFD: Ferroptosis-Related Protein Prediction Using ProtT5-BFD Embeddings and a Multiheaded Ensemble Residual CNN

## 1. Overview

FRP-MERBFD is a deep learning-based framework for the computational prediction of ferroptosis-related proteins (FRPs) using pretrained protein language model (PLM) embeddings.

This study investigates four frozen PLM representations: ESM-2, ProtBERT, ProtT5-BFD, and ProtT5-XL-UniRef50. These representations are evaluated using three deep learning classifiers (BiLSTM, CNN, and MER-CNN) and three conventional machine learning classifiers (SVM, LightGBM, and XGBoost).

The proposed FRP-MERBFD configuration combines ProtT5-BFD embeddings with a Multiheaded Ensemble Residual Convolutional Neural Network (MER-CNN).

The pretrained PLMs are used as frozen feature extractors. Residue-level representations are converted into fixed-length protein descriptors through model-specific preprocessing, special-token handling, and mean pooling.

## 2. Dataset and Provenance

The study uses the benchmark dataset introduced in the FRP-XGBoost study.

| Dataset partition | Positive FRPs | Benchmark-negative proteins | Total |
|---|---:|---:|---:|
| Training/development set | 919 | 919 | 1,838 |
| Independent test set | 230 | 230 | 460 |
| **Total** | **1,149** | **1,149** | **2,298** |

- Positive FRPs were derived from FerrDb V2, with their corresponding protein sequences obtained from UniProtKB, as described in the original benchmark study.
- The negative class consists of housekeeping-gene-associated proteins. These are referred to as **benchmark-negative proteins** and should not be interpreted as experimentally confirmed non-FRPs.
- The 90% sequence-identity CD-HIT filtering and predefined training/test partition were inherited from the original benchmark. They were not repeated in this study.
- The inherited 90% sequence-identity threshold does not guarantee strict homology separation between the training and independent test sets.

**Original benchmark repository:**  
https://github.com/linli5417/FRP-XGBoost

**Source article:**  
Lin et al. (2024). *FRP-XGBoost: Identification of ferroptosis-related proteins based on multi-view features*. International Journal of Biological Macromolecules, 262, 130180.  
https://doi.org/10.1016/j.ijbiomac.2024.130180

**Dataset redistribution note:** The original benchmark is available through the source repository. However, a clear reuse licence was not visible in the upstream repository when this README was prepared. Redistribution of the original FASTA files should therefore be subject to confirmation of the applicable permissions or terms. Where redistribution is not permitted, users should obtain the benchmark from its original source.

## 3. Protein Language Model Embeddings

Four pretrained protein language models were investigated.

| Protein language model | Hugging Face model identifier | Embedding dimension |
|---|---|---:|
| ESM-2 | `facebook/esm2_t33_650M_UR50D` | 1280 |
| ProtBERT | `Rostlab/prot_bert` | 1024 |
| ProtT5-BFD | `Rostlab/prot_t5_xl_bfd` | 1024 |
| ProtT5-XL-UniRef50 | `Rostlab/prot_t5_xl_uniref50` | 1024 |

All PLMs were used as frozen feature extractors without fine-tuning. Protein sequences were processed using model-specific preprocessing and special-token handling. Fixed-length descriptors were generated through mean pooling of residue representations.

Each embedding representation was evaluated separately with the selected classification models.

Pretrained model checkpoints are not included in this repository. They can be obtained from the corresponding Hugging Face model repositories listed above.

## 4. Classification Models

### 4.1 Deep Learning Models

- Bidirectional Long Short-Term Memory (BiLSTM)
- Convolutional Neural Network (CNN)
- Multiheaded Ensemble Residual CNN (MER-CNN)

### 4.2 Conventional Machine Learning Models

- Support Vector Machine (SVM)
- Light Gradient Boosting Machine (LightGBM)
- Extreme Gradient Boosting (XGBoost)

## 5. Repository Structure

```text
FRP-MERBFD/
│
├── README.md
│
├── data/
│   ├── benchmark/
│   └── processed/
│       └── embeddings/
│
├── scripts/
│   ├── embedding_extraction/
│   ├── deep_learning/
│   └── conventional_ml/
│
├── results/
│   ├── DL/
│   │   ├── BiLSTM/
│   │   │   ├── ESM2/
│   │   │   ├── ProtBERT/
│   │   │   ├── ProtT5_BFD/
│   │   │   └── ProtT5_UniRef50/
│   │   ├── CNN/
│   │   │   ├── ESM2/
│   │   │   ├── ProtBERT/
│   │   │   ├── ProtT5_BFD/
│   │   │   └── ProtT5_UniRef50/
│   │   └── MER_CNN/
│   │       ├── ESM2/
│   │       ├── ProtBERT/
│   │       ├── ProtT5_BFD/
│   │       └── ProtT5_UniRef50/
│   │
│   └── ML/
│       ├── SVM/
│       │   ├── ESM2/
│       │   ├── ProtBERT/
│       │   ├── ProtT5_BFD/
│       │   └── ProtT5_UniRef50/
│       ├── LightGBM/
│       │   ├── ESM2/
│       │   ├── ProtBERT/
│       │   ├── ProtT5_BFD/
│       │   └── ProtT5_UniRef50/
│       └── XGBoost/
│           ├── ESM2/
│           ├── ProtBERT/
│           ├── ProtT5_BFD/
│           └── ProtT5_UniRef50/
│
├── figures/
│
└── environment/
    ├── requirements.txt
    └── kaggle_environment.txt
```

Each classifier/embedding result directory contains the available experimental outputs, such as cross-validation and independent-test result tables, confusion matrices, ROC curves, plots, and analysis CSV files.

The `figures/` directory contains the publication figures associated with the study.

## 6. Computational Workflow

The overall computational workflow consists of the following steps:

1. Obtain the benchmark FASTA files from the original FRP-XGBoost source, subject to the applicable terms.
2. Extract protein representations independently using ESM-2, ProtBERT, ProtT5-BFD, and ProtT5-XL-UniRef50.
3. Save the generated fixed-length descriptors in `data/processed/embeddings/`.
4. Train and evaluate BiLSTM, CNN, and MER-CNN using the deep learning scripts.
5. Train and evaluate SVM, LightGBM, and XGBoost using the conventional machine learning scripts.
6. Organize classifier- and embedding-specific experimental outputs under `results/DL/` and `results/ML/`.
7. Store the final publication figures in `figures/`.

## 7. Evaluation Protocol

The deep learning experiments employed five-fold stratified cross-validation on the training/development dataset.

Within each outer training fold, a separate 10% validation subset was used for training control. Feature scaling was fitted using the inner-training subset only. The independent test set was excluded from model fitting, feature scaling, early stopping, learning-rate scheduling, and epoch determination during cross-validation.

Following cross-validation, the final model was trained using the full development dataset, with the median best epoch across the outer folds.

The independent test set was subsequently used to evaluate the trained configurations. The FRP-MERBFD configuration (ProtT5-BFD + MER-CNN) was identified following the comparison of independent-test results. Consequently, its reported test performance should be interpreted with consideration of this post-comparison model selection.

The following metrics were used for performance evaluation:

- Accuracy
- Precision
- Sensitivity
- Specificity
- F1-score
- Matthews Correlation Coefficient (MCC)
- Area Under the Receiver Operating Characteristic Curve (ROC-AUC)

## 8. Important Model Implementation Details

The neural network classifiers receive fixed-length, mean-pooled PLM descriptors rather than residue-level sequences. These descriptors are reshaped for the downstream CNN and BiLSTM architectures.

Therefore, convolutional kernel widths operate over positions in the embedding-coordinate vector, not directly over amino-acid residues. Similarly, the BiLSTM processes embedding coordinates as pseudo-time steps. These operations should not be interpreted as directly identifying contiguous amino-acid sequence motifs or local structural patterns.

In MER-CNN, the term "multiheaded" refers to parallel convolutional branches integrated within one jointly trained network. The term "ensemble" does not refer to voting among independently trained classifiers.

## 9. Reported FRP-MERBFD Independent-Test Performance

The proposed ProtT5-BFD + MER-CNN configuration achieved the following results on the independent test set:

| Evaluation metric | Result |
|---|---:|
| Accuracy | 96.09% |
| Precision | 94.17% |
| Sensitivity | 98.26% |
| Specificity | 93.91% |
| F1-score | 96.17% |
| MCC | 0.923 |
| ROC-AUC | 0.9945 |

These results describe performance on the adopted benchmark split. They do not establish performance across every possible non-FRP protein population. Computational predictions are intended to support candidate prioritization and do not replace experimental validation.

## 10. Software and Computational Environment

The experiments were conducted using Kaggle Notebooks.

The recorded Kaggle environment information is:

| Component | Version/information |
|---|---|
| Platform | Kaggle Notebook |
| Python | 3.12.13 |
| Operating system | Linux x86_64, glibc 2.35 |
| PyTorch | 2.10.0+cu128 |
| Transformers | 5.0.0 |
| TensorFlow | 2.20.0 |
| Keras | 3.13.2 |
| NumPy | 2.0.2 |
| pandas | 2.3.3 |
| SciPy | 1.16.3 |
| scikit-learn | 1.6.1 |
| XGBoost | 3.2.0 |
| LightGBM | 4.6.0 |

The complete recorded package list is provided in `environment/requirements.txt`. Additional Kaggle runtime information is available in `environment/kaggle_environment.txt`.

The PyTorch version recorded in the environment uses the CUDA 12.8 build. Installation on other systems may require selecting a compatible PyTorch and CUDA configuration.

## 11. Reproducibility and Execution Notes

The repository provides study-specific embedding extraction scripts, classification model implementations, processed data where redistribution is permitted, and available experimental results.

The archived scripts were originally developed and executed in Kaggle Notebook environments. Some scripts may contain machine-specific paths, including `/kaggle/input/` and `/kaggle/working/`. These paths must be updated to match the user's local or cloud environment before execution.

The listed package versions represent the recorded Kaggle environment. Successful execution on another system may require compatible package, CUDA, GPU-memory, and path configurations.

Pretrained PLM checkpoints are not distributed with this repository and must be obtained from their respective model sources.

## 12. Data Availability

The benchmark dataset used in this study was adopted from the FRP-XGBoost resource and can be accessed through its original repository:

https://github.com/linli5417/FRP-XGBoost

Study-specific embedding extraction scripts, model implementations, processed data, and experimental results are provided in this repository, subject to applicable dataset redistribution terms.

For the associated manuscript, the following Data Availability statement may be used after the repository has been made public and its contents have been verified:

"The benchmark dataset used in this study was adopted from Lin et al. (2024) and is available at https://github.com/linli5417/FRP-XGBoost. Study-specific processing scripts, derived data, and analysis outputs are available at [INSERT PUBLIC FRP-MERBFD REPOSITORY URL]."

Replace the placeholder with the final public repository URL before manuscript submission.

##