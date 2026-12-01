"""
ProtT5-XL-UniRef50 (U50) embedding extraction + labeling.

This is the U50 counterpart to the frozen ProtT5-BFD descriptor script.
Everything (preprocessing, masking, pooling, labeling, safeguards) is
IDENTICAL in method to the BFD version -- only the model checkpoint and
output feature-column prefix differ. This is intentional: for a fair
BFD-vs-U50 comparison in your thesis, the only variable that should change
between the two descriptor sets is the pretrained checkpoint itself.

Model checkpoint: Rostlab/prot_t5_xl_uniref50 (full precision -- matches
how Rostlab/prot_t5_xl_bfd was used, so both descriptor sets are generated
under the same precision/procedure).

This is NOT the official ProtTrans code verbatim. It implements ProtT5-U50
feature extraction according to the official Rostlab/ProtTrans preprocessing
and encoder-embedding procedure (model choice, uppercasing, U/Z/O/B -> X,
spaced tokenization, attention-mask-based token selection), with custom
logic layered on top for this study: FASTA parsing, batching, mean pooling
to a per-protein descriptor, Sequence_ID handling, and FRP/non-FRP labeling.

Audited against:
  - Official Hugging Face model card: Rostlab/prot_t5_xl_uniref50
  - Official ProtTrans GitHub embedding-extraction notebooks
    (agemagician/ProtTrans)

Preprocessing follows the official model card:
  - sequences uppercased
  - rare/ambiguous residues (U, Z, O, B) replaced with X
  - whitespace inserted between every residue before tokenization

Model identifier: Rostlab/prot_t5_xl_uniref50. T5EncoderModel provides the
encoder last_hidden_state used for the ProtT5 feature representation;
using the encoder-only class avoids loading the decoder because only
encoder representations are required for this pipeline.
"""

import re
import torch
from transformers import T5Tokenizer, T5EncoderModel
import pandas as pd
from tqdm import tqdm


# ============================================================
# CONFIG — edit these for your run
# ============================================================
MODEL_NAME = "Rostlab/prot_t5_xl_uniref50"
FEATURE_PREFIX = "ProtT5-U50_F"   # column naming, distinguishes from BFD's ProtT5-BFD_F

INPUT_FASTA = "/kaggle/input/datasets/hammadxsadiq/fasta-training-and-testing/testing_230_230.fasta"
OUTPUT_CSV = "ProtT5_U50_embeddings_testing.csv"
POSITIVE_PREFIX = "P"   # Sequence_ID prefix marking the positive (FRP) class

BATCH_SIZE = 1          # baseline setting for verification; batch size does
                         # not change the mathematical result once masking
                         # is correct -- after confirming embeddings match
                         # at BATCH_SIZE=1 vs. a higher value, raise it for
                         # speed


# ============================================================
# Load tokenizer and model
# ============================================================
tokenizer = T5Tokenizer.from_pretrained(MODEL_NAME, do_lower_case=False)
model = T5EncoderModel.from_pretrained(MODEL_NAME)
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
    # Official preprocessing: uppercase, then rare/ambiguous residues -> X
    sequence = sequence.upper()
    sequence = re.sub(r"[UZOB]", "X", sequence)

    if not sequence:
        raise ValueError("Empty protein sequence encountered.")

    return sequence


# ============================================================
# Embed a batch of sequences
# Works correctly for batch size 1 or more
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
        One 1024-dimensional NumPy vector per input sequence.
    """
    spaced = [
        " ".join(list(preprocess(sequence)))
        for sequence in sequences
    ]

    encoded = tokenizer(
        spaced,
        add_special_tokens=True,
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
        hidden = outputs.last_hidden_state  # (batch, seq_len, 1024)

    results = []

    for i, seq in enumerate(sequences):
        seq_len = len(seq)

        # Use attention mask to select valid positions: real residues + EOS
        valid_positions = attention_mask[i].bool()
        valid_embeddings = hidden[i][valid_positions]

        n_valid = valid_embeddings.shape[0]
        assert n_valid == seq_len + 1, (
            f"Unexpected token count: got {n_valid} valid tokens for a "
            f"{seq_len}-residue sequence (expected {seq_len + 1} = "
            f"residues + EOS). Check tokenizer/model version."
        )

        # Last valid position is always EOS -- drop it before pooling
        residue_embeddings = valid_embeddings[:-1]
        vector = torch.mean(residue_embeddings, dim=0).cpu().numpy()

        assert vector.shape == (1024,), (
            f"Unexpected ProtT5-U50 embedding shape: {vector.shape}; "
            "expected (1024,). Check that the loaded checkpoint is really "
            f"{MODEL_NAME} and hasn't silently changed."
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