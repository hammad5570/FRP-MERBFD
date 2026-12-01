"""
ESM2 embedding extraction + labeling.

This is the third descriptor pipeline alongside ProtT5-BFD and
ProtT5-XL-U50. It reuses the same safeguards (hard-fail on any embedding
error, row-count assertion, label verification) but does NOT reuse the
ProtT5 token-handling logic, because ESM2's tokenizer has a different
special-token layout.

Key differences from the ProtT5 scripts (deliberate, not oversights):

  1. Special tokens: ESM2 wraps every sequence as <cls> + residues + <eos>
     -- TWO special tokens, one at each end -- unlike ProtT5, which only
     appends a single trailing </s>. Official confirmation: the HF ESM
     tokenizer source builds sequences as `cls + token_ids + sep` (always
     including an EOS), and the documented example shows "MLA" tokenizing
     to <cls>, M, L, A, <eos>. Pooling here therefore drops BOTH the first
     and last valid position, not just the last.

  2. No space-separated input: ESM2's tokenizer already treats each
     amino acid as its own token natively (unlike ProtT5's SentencePiece
     tokenizer, which requires whitespace-separated residues to achieve
     the same effect). Raw sequence strings are passed directly.

  3. No U/Z/O/B -> X substitution: ESM2's vocabulary already contains
     dedicated tokens for X, B, U, Z, and O, so remapping them would
     throw away information the model was trained to use. This
     substitution is a ProtT5-specific requirement, not a general
     protein-language-model requirement.

  4. Output dimensionality: 1280, not 1024 -- this is
     facebook/esm2_t33_650M_UR50D's hidden size, a property of this
     specific checkpoint (larger ESM2 variants have different dims).

Model checkpoint: facebook/esm2_t33_650M_UR50D (650M parameters,
1280-dimensional per-residue representation). Chosen over smaller ESM2
variants (8M/35M/150M) specifically to give a defensible, competitive
baseline for the thesis comparison, rather than a small model chosen
only to match an old feature-dimension figure.
"""

import torch
from transformers import AutoTokenizer, EsmModel
import pandas as pd
from tqdm import tqdm


# ============================================================
# CONFIG — edit these for your run
# ============================================================
MODEL_NAME = "facebook/esm2_t33_650M_UR50D"
FEATURE_PREFIX = "ESM2_F"
EXPECTED_DIM = 1280   # esm2_t33_650M_UR50D hidden size

INPUT_FASTA = "/kaggle/input/datasets/hammadxsadiq/fasta-training-and-testing/testing_230_230.fasta"
OUTPUT_CSV = "ESM2_embeddings_testing.csv"
POSITIVE_PREFIX = "P"   # Sequence_ID prefix marking the positive (FRP) class

BATCH_SIZE = 1          # baseline setting for verification; raise for speed
                         # once you've confirmed embeddings match at
                         # BATCH_SIZE=1 vs. a higher value


# ============================================================
# Load tokenizer and model
# ============================================================
tokenizer = AutoTokenizer.from_pretrained(MODEL_NAME)
model = EsmModel.from_pretrained(MODEL_NAME)
device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
model = model.to(device).eval()


# ============================================================
# Load FASTA and parse headers + sequences
# ============================================================
def load_fasta(file_path):
    sequences = []
    headers = []

    with open(file_path, "r") as f:
        current_seq = ""
        current_header = ""

        for line in f:
            line = line.strip()

            if line.startswith(">"):
                if current_seq:
                    sequences.append(current_seq.replace(" ", ""))
                    headers.append(current_header)
                    current_seq = ""

                current_header = line[1:]

            else:
                current_seq += line

        if current_seq:
            sequences.append(current_seq.replace(" ", ""))
            headers.append(current_header)

    return headers, sequences


# ============================================================
# Protein sequence preprocessing
# ============================================================
def preprocess(sequence):
    # ESM2: uppercase only. No U/Z/O/B -> X substitution -- ESM2's
    # vocabulary has dedicated tokens for these residues already.
    sequence = sequence.upper()

    if not sequence:
        raise ValueError("Empty protein sequence encountered.")

    return sequence


# ============================================================
# Embed a batch of sequences
# ============================================================
def embed_batch(sequences):
    """
    Parameters
    ----------
    sequences : list
        Raw protein sequences of arbitrary length.

    Returns
    -------
    list
        One EXPECTED_DIM-dimensional NumPy vector per input sequence.
    """
    # No space-joining -- ESM2's tokenizer handles per-residue
    # tokenization natively from the raw string.
    seqs = [preprocess(s) for s in sequences]

    encoded = tokenizer(
        seqs,
        padding=True,
        return_tensors="pt",
    )

    input_ids = encoded["input_ids"].to(device)
    attention_mask = encoded["attention_mask"].to(device)

    with torch.no_grad():
        outputs = model(
            input_ids=input_ids,
            attention_mask=attention_mask,
        )
        hidden = outputs.last_hidden_state  # (batch, seq_len, EXPECTED_DIM)

    results = []

    for i, seq in enumerate(sequences):
        seq_len = len(seq)

        # Use attention mask to select valid positions: <cls> + residues + <eos>
        valid_positions = attention_mask[i].bool()
        valid_embeddings = hidden[i][valid_positions]

        n_valid = valid_embeddings.shape[0]
        assert n_valid == seq_len + 2, (
            f"Unexpected token count: got {n_valid} valid tokens for a "
            f"{seq_len}-residue sequence (expected {seq_len + 2} = "
            f"<cls> + residues + <eos>). Check tokenizer/model version."
        )

        # First valid position is <cls>, last is <eos> -- drop BOTH,
        # unlike ProtT5 where only the trailing EOS is dropped.
        residue_embeddings = valid_embeddings[1:-1]
        vector = torch.mean(residue_embeddings, dim=0).cpu().numpy()

        assert vector.shape == (EXPECTED_DIM,), (
            f"Unexpected ESM2 embedding shape: {vector.shape}; "
            f"expected ({EXPECTED_DIM},). Check that the loaded checkpoint "
            f"is really {MODEL_NAME} and hasn't silently changed."
        )
        results.append(vector)

    return results


# ============================================================
# Main FASTA → embedding CSV process
# ============================================================
def fasta_to_embeddings(
    input_fasta_file,
    output_csv_file,
    positive_prefix="P",
    batch_size=1,
):
    headers, sequences = load_fasta(input_fasta_file)
    embeddings = []
    ids = []
    failed = []  # (header, error_message)

    for start in tqdm(
        range(0, len(sequences), batch_size),
        desc="Extracting features",
    ):
        batch_seqs = sequences[start:start + batch_size]
        batch_headers = headers[start:start + batch_size]

        try:
            batch_embeddings = embed_batch(batch_seqs)
            embeddings.extend(batch_embeddings)
            ids.extend(h.split()[0] for h in batch_headers)
        except Exception as e:
            for h in batch_headers:
                failed.append((h, str(e)))

    if failed:
        print(f"\n{'!' * 70}")
        print(f"WARNING: {len(failed)} / {len(sequences)} sequences FAILED to embed:")
        for h, err in failed:
            print(f"  - {h}: {err}")
        print(f"{'!' * 70}")
        raise RuntimeError(
            f"{len(failed)} sequence(s) failed embedding extraction. "
            f"Refusing to write a CSV with a silently incomplete sequence "
            f"count. Fix the failing sequences (see list above) and re-run, "
            f"or explicitly decide to exclude them before proceeding."
        )

    df = pd.DataFrame(embeddings)
    df.columns = [f"{FEATURE_PREFIX}{i + 1}" for i in range(df.shape[1])]
    df.insert(0, "Sequence_ID", ids)
    df["Label"] = df["Sequence_ID"].str.startswith(positive_prefix).astype(int)

    df.to_csv(output_csv_file, index=False)

    n_pos = int(df["Label"].sum())
    n_neg = len(df) - n_pos
    print(f"\nSaved embeddings to: {output_csv_file}")
    print(f"Model                  : {MODEL_NAME}")
    print(f"Input FASTA sequences : {len(sequences)}")
    print(f"Output rows           : {len(df)}")
    print(f"Feature dimensions    : {df.shape[1] - 2}")
    print(f"Positive (label=1)    : {n_pos}")
    print(f"Negative (label=0)    : {n_neg}")

    print("\nLabel verification (first 10 rows):")
    print(df[["Sequence_ID", "Label"]].head(10).to_string(index=False))

    assert len(df) == len(sequences), (
        "Row count mismatch between input FASTA and output CSV -- "
        "this should be impossible given the failure check above; "
        "investigate before trusting this file."
    )


# ============================================================
# Run
# ============================================================
if __name__ == "__main__":
    fasta_to_embeddings(
        INPUT_FASTA,
        OUTPUT_CSV,
        positive_prefix=POSITIVE_PREFIX,
        batch_size=BATCH_SIZE,
    )