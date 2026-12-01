"""
============================================================
FINAL ProtBERT EMBEDDING EXTRACTION + LABELING PIPELINE
============================================================

Model:
    Rostlab/prot_bert

Purpose:
    Generate one 1024-dimensional ProtBERT descriptor for
    every protein sequence in a FASTA file.

Method:
    1. Read FASTA sequences and headers.
    2. Convert sequences to uppercase.
    3. Replace U, Z, O and B with X.
    4. Insert spaces between amino-acid residues.
    5. Tokenize using the ProtBERT tokenizer.
    6. Extract encoder last_hidden_state.
    7. Remove [CLS] and [SEP].
    8. Mean-pool ONLY the amino-acid residue embeddings.
    9. Generate 1024-dimensional protein representations.
   10. Preserve Sequence_ID exactly as obtained from FASTA.
   11. Generate labels from Sequence_ID prefix.
   12. Perform strict validation.
   13. Save the final descriptor CSV.

Important:
    Sequence_ID values are NOT required to be unique because
    the supplied FASTA dataset may intentionally contain
    repeated headers such as P|1|training.

    No scaling or normalization is performed here.
    Scaling is performed later inside the CNN training pipeline.

Output:
    Sequence_ID + 1024 ProtBERT features + Label
    = 1026 CSV columns.
============================================================
"""

import os
import re
import random

import numpy as np
import pandas as pd
import torch

from tqdm import tqdm
from transformers import BertTokenizer, BertModel


# ============================================================
# CONFIGURATION
# ============================================================

MODEL_NAME = "Rostlab/prot_bert"

FEATURE_PREFIX = "ProtBERT_F"

INPUT_FASTA = (
    "/kaggle/input/datasets/hammadxsadiq/fasta-training-and-testing/testing_230_230.fasta"
)

OUTPUT_CSV = "ProtBERT_embeddings_training.csv"

# Sequence IDs beginning with "P" are FRP (label 1).
# All other sequence IDs are Non-FRP (label 0).
POSITIVE_PREFIX = "P"

# Safe baseline for Kaggle GPU.
BATCH_SIZE = 1

SEED = 42


# ============================================================
# REPRODUCIBILITY
# ============================================================

os.environ["PYTHONHASHSEED"] = str(SEED)

random.seed(SEED)
np.random.seed(SEED)
torch.manual_seed(SEED)

if torch.cuda.is_available():
    torch.cuda.manual_seed_all(SEED)


# ============================================================
# DEVICE
# ============================================================

device = torch.device(
    "cuda" if torch.cuda.is_available() else "cpu"
)

print("=" * 70)
print("FINAL ProtBERT EMBEDDING EXTRACTION")
print("=" * 70)
print(f"Model       : {MODEL_NAME}")
print(f"Device      : {device}")
print(f"Batch size  : {BATCH_SIZE}")
print(f"Random seed : {SEED}")
print("=" * 70)


# ============================================================
# LOAD TOKENIZER
# ============================================================

print("\nLoading ProtBERT tokenizer...")

tokenizer = BertTokenizer.from_pretrained(
    MODEL_NAME,
    do_lower_case=False
)


# ============================================================
# LOAD MODEL
# ============================================================

print("Loading ProtBERT model...")

model = BertModel.from_pretrained(
    MODEL_NAME
)

model = model.to(device)
model.eval()

print("ProtBERT loaded successfully.")


# ============================================================
# FASTA PARSER
# ============================================================

def load_fasta(file_path):
    """
    Read FASTA headers and corresponding protein sequences.

    The first whitespace-separated field of each FASTA header
    is later used as Sequence_ID.

    Repeated Sequence_ID values are allowed.
    """

    headers = []
    sequences = []

    current_header = None
    current_sequence = []

    with open(file_path, "r") as f:

        for line in f:

            line = line.strip()

            if not line:
                continue

            if line.startswith(">"):

                # Save previous record.
                if current_header is not None:

                    sequence = "".join(
                        current_sequence
                    ).replace(" ", "")

                    if not sequence:
                        raise ValueError(
                            f"Empty sequence for FASTA header: "
                            f"{current_header}"
                        )

                    headers.append(current_header)
                    sequences.append(sequence)

                current_header = line[1:].strip()
                current_sequence = []

            else:

                if current_header is None:
                    raise ValueError(
                        "FASTA sequence encountered before "
                        "the first header."
                    )

                current_sequence.append(line)

    # Save final record.
    if current_header is not None:

        sequence = "".join(
            current_sequence
        ).replace(" ", "")

        if not sequence:
            raise ValueError(
                f"Empty sequence for FASTA header: "
                f"{current_header}"
            )

        headers.append(current_header)
        sequences.append(sequence)

    if len(headers) == 0:
        raise ValueError(
            "No FASTA sequences were found."
        )

    if len(headers) != len(sequences):
        raise RuntimeError(
            "FASTA parsing error: number of headers does not "
            "match number of sequences."
        )

    return headers, sequences


# ============================================================
# PROTBERT PREPROCESSING
# ============================================================

def preprocess(sequence):
    """
    ProtBERT preprocessing.

    1. Uppercase sequence.
    2. Replace uncommon/ambiguous residues:
           U -> X
           Z -> X
           O -> X
           B -> X
    """

    sequence = sequence.upper()

    sequence = re.sub(
        r"[UZOB]",
        "X",
        sequence
    )

    if not sequence:
        raise ValueError(
            "Empty protein sequence encountered."
        )

    return sequence


# ============================================================
# EMBEDDING EXTRACTION
# ============================================================

def embed_batch(sequences):
    """
    Generate one 1024-dimensional ProtBERT embedding
    for every sequence in the batch.

    Token structure:

        [CLS] residue1 residue2 ... residueN [SEP]

    Only residue embeddings are mean-pooled.

    [CLS], [SEP], and padding are excluded.
    """

    processed_sequences = [
        preprocess(sequence)
        for sequence in sequences
    ]

    # ProtBERT expects residues separated by spaces.
    spaced_sequences = [
        " ".join(list(sequence))
        for sequence in processed_sequences
    ]

    encoded = tokenizer(
        spaced_sequences,
        add_special_tokens=True,
        padding=True,
        return_tensors="pt"
    )

    input_ids = encoded["input_ids"].to(device)
    attention_mask = encoded["attention_mask"].to(device)

    with torch.no_grad():

        outputs = model(
            input_ids=input_ids,
            attention_mask=attention_mask
        )

    hidden = outputs.last_hidden_state

    # Expected hidden representation:
    #
    # (batch_size, token_count, 1024)

    if hidden.shape[-1] != 1024:
        raise RuntimeError(
            f"Unexpected ProtBERT hidden dimension: "
            f"{hidden.shape[-1]}. Expected 1024."
        )

    results = []

    for i, sequence in enumerate(
        processed_sequences
    ):

        sequence_length = len(sequence)

        # ----------------------------------------------------
        # Check valid token count.
        #
        # [CLS] + residues + [SEP]
        #
        # therefore:
        #
        # sequence_length + 2
        # ----------------------------------------------------

        valid_token_count = int(
            attention_mask[i].sum().item()
        )

        expected_token_count = (
            sequence_length + 2
        )

        if valid_token_count != expected_token_count:

            raise RuntimeError(
                f"Unexpected token count for sequence {i}: "
                f"got {valid_token_count}, expected "
                f"{expected_token_count}."
            )

        # ----------------------------------------------------
        # Remove [CLS] and [SEP].
        #
        # Remaining positions correspond ONLY to residues.
        # ----------------------------------------------------

        residue_embeddings = hidden[i][1:-1]

        if residue_embeddings.shape[0] != sequence_length:

            raise RuntimeError(
                f"Residue/token mismatch for sequence {i}: "
                f"got {residue_embeddings.shape[0]} residue "
                f"embeddings, expected {sequence_length}."
            )

        # ----------------------------------------------------
        # Mean pooling across amino-acid residues.
        # ----------------------------------------------------

        protein_embedding = torch.mean(
            residue_embeddings,
            dim=0
        )

        protein_embedding = (
            protein_embedding
            .detach()
            .cpu()
            .numpy()
            .astype(np.float32)
        )

        # ----------------------------------------------------
        # Strict dimensionality check.
        # ----------------------------------------------------

        if protein_embedding.shape != (1024,):

            raise RuntimeError(
                f"Unexpected ProtBERT embedding shape: "
                f"{protein_embedding.shape}. "
                f"Expected (1024,)."
            )

        results.append(
            protein_embedding
        )

    return results


# ============================================================
# FASTA → PROTBERT → CSV
# ============================================================

def fasta_to_embeddings(
    input_fasta_file,
    output_csv_file,
    positive_prefix="P",
    batch_size=1
):

    print("\nReading FASTA file...")

    headers, sequences = load_fasta(
        input_fasta_file
    )

    total_sequences = len(sequences)

    print(
        f"Input FASTA sequences: {total_sequences}"
    )

    embeddings = []
    sequence_ids = []

    failed = []

    # ========================================================
    # BATCH PROCESSING
    # ========================================================

    for start in tqdm(
        range(
            0,
            total_sequences,
            batch_size
        ),
        desc="Extracting ProtBERT embeddings"
    ):

        batch_sequences = sequences[
            start:start + batch_size
        ]

        batch_headers = headers[
            start:start + batch_size
        ]

        try:

            batch_embeddings = embed_batch(
                batch_sequences
            )

            if len(batch_embeddings) != len(
                batch_sequences
            ):
                raise RuntimeError(
                    "Number of generated embeddings does "
                    "not match number of input sequences."
                )

            embeddings.extend(
                batch_embeddings
            )

            # ------------------------------------------------
            # Preserve the first whitespace-separated field
            # exactly as the Sequence_ID convention used in
            # your existing descriptor datasets.
            # ------------------------------------------------

            sequence_ids.extend(
                header.split()[0]
                for header in batch_headers
            )

        except Exception as error:

            for header in batch_headers:

                failed.append(
                    (
                        header,
                        str(error)
                    )
                )

    # ========================================================
    # FAILURE PROTECTION
    # ========================================================

    if failed:

        print("\n" + "!" * 70)
        print(
            f"ERROR: {len(failed)} / "
            f"{total_sequences} sequences failed."
        )
        print("!" * 70)

        for header, error in failed:

            print(
                f"\nSequence: {header}"
            )

            print(
                f"Error   : {error}"
            )

        raise RuntimeError(
            f"{len(failed)} sequence(s) failed during "
            "ProtBERT embedding extraction. "
            "No incomplete CSV will be accepted."
        )

    # ========================================================
    # GLOBAL COUNT VALIDATION
    # ========================================================

    if len(embeddings) != total_sequences:

        raise RuntimeError(
            "Embedding count mismatch: "
            f"{len(embeddings)} embeddings generated "
            f"for {total_sequences} sequences."
        )

    if len(sequence_ids) != total_sequences:

        raise RuntimeError(
            "Sequence_ID count mismatch."
        )

    # ========================================================
    # CREATE DATAFRAME
    # ========================================================

    df = pd.DataFrame(
        embeddings
    )

    # Must contain exactly 1024 features.
    if df.shape[1] != 1024:

        raise RuntimeError(
            f"Unexpected feature count: "
            f"{df.shape[1]}. Expected 1024."
        )

    # Feature names.
    df.columns = [
        f"{FEATURE_PREFIX}{i + 1}"
        for i in range(1024)
    ]

    # Sequence_ID first.
    df.insert(
        0,
        "Sequence_ID",
        sequence_ids
    )

    # ========================================================
    # LABEL GENERATION
    # ========================================================

    df["Label"] = (
        df["Sequence_ID"]
        .str.startswith(positive_prefix)
        .astype(int)
    )

    # ========================================================
    # LABEL VALIDATION
    # ========================================================

    if not df["Label"].isin([0, 1]).all():

        raise RuntimeError(
            "Invalid labels detected. "
            "Labels must be 0 or 1."
        )

    n_positive = int(
        (df["Label"] == 1).sum()
    )

    n_negative = int(
        (df["Label"] == 0).sum()
    )

    if n_positive == 0:

        raise RuntimeError(
            "No positive sequences detected. "
            "Check POSITIVE_PREFIX."
        )

    if n_negative == 0:

        raise RuntimeError(
            "No negative sequences detected. "
            "Check POSITIVE_PREFIX."
        )

    # ========================================================
    # FINAL DATASET STRUCTURE VALIDATION
    # ========================================================

    # 1 Sequence_ID + 1024 features + 1 Label
    expected_columns = 1026

    if df.shape[1] != expected_columns:

        raise RuntimeError(
            f"Unexpected final CSV dimensions: "
            f"{df.shape[1]} columns. "
            f"Expected {expected_columns}."
        )

    if len(df) != total_sequences:

        raise RuntimeError(
            "Final CSV row count does not match "
            "input FASTA sequence count."
        )

    # ========================================================
    # SAVE CSV
    # ========================================================

    df.to_csv(
        output_csv_file,
        index=False
    )

    # ========================================================
    # FINAL REPORT
    # ========================================================

    print("\n" + "=" * 70)
    print("PROTBERT EMBEDDING EXTRACTION COMPLETE")
    print("=" * 70)

    print(
        f"Model                  : {MODEL_NAME}"
    )

    print(
        f"Input FASTA            : {input_fasta_file}"
    )

    print(
        f"Output CSV             : {output_csv_file}"
    )

    print(
        f"Input sequences        : {total_sequences}"
    )

    print(
        f"Output rows            : {len(df)}"
    )

    print(
        f"Feature dimensions     : "
        f"{df.shape[1] - 2}"
    )

    print(
        f"Positive (FRP)         : {n_positive}"
    )

    print(
        f"Negative (Non-FRP)     : {n_negative}"
    )

    print("=" * 70)

    # ========================================================
    # LABEL VERIFICATION
    # ========================================================

    print("\nLabel verification:")

    print(
        df[
            ["Sequence_ID", "Label"]
        ].head(10).to_string(
            index=False
        )
    )

    # ========================================================
    # FEATURE VERIFICATION
    # ========================================================

    print("\nFeature verification:")

    print(
        df.iloc[
            :3,
            :8
        ].to_string(
            index=False
        )
    )

    # ========================================================
    # FINAL ASSERTIONS
    # ========================================================

    assert len(df) == total_sequences

    assert df.shape[1] == 1026

    assert df.iloc[:, 1:1025].shape[1] == 1024

    assert df["Label"].isin([0, 1]).all()

    print(
        "\nAll validation checks passed."
    )

    print(
        "\nIMPORTANT: Repeated Sequence_ID values are allowed "
        "and were NOT treated as an error."
    )

    print(
        "The descriptor matrix is ready for the downstream "
        "CNN training pipeline."
    )


# ============================================================
# RUN
# ============================================================

if __name__ == "__main__":

    fasta_to_embeddings(
        INPUT_FASTA,
        OUTPUT_CSV,
        positive_prefix=POSITIVE_PREFIX,
        batch_size=BATCH_SIZE
    )