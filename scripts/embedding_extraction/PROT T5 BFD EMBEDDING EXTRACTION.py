"""
ProtT5-BFD embedding extraction + labeling.

This is NOT the official ProtTrans code verbatim. It implements ProtT5-BFD
feature extraction according to the official Rostlab/ProtTrans preprocessing
and encoder-embedding procedure (model choice, uppercasing, U/Z/O/B -> X,
spaced tokenization, attention-mask-based token selection), with custom
logic layered on top for this study: FASTA parsing, batching, mean pooling
to a per-protein descriptor, Sequence_ID handling, and FRP/non-FRP labeling.

Audited against:
  - Official Hugging Face model card: Rostlab/prot_t5_xl_bfd
  - Official ProtTrans GitHub embedding-extraction notebooks
    (agemagician/ProtTrans)

Why this version differs from the previous "fixed" one:
  The previous script used a positional slice (embedding[0][:-1]) to drop
  the trailing </s> token. That is numerically correct ONLY because
  sequences are processed one at a time (batch size 1), so no <pad>
  tokens are ever inserted. It is correct by circumstance, not by design.

  This version instead follows the official ProtTrans/Rostlab preprocessing
  and encoder-embedding procedure, while adding study-specific FASTA
  parsing, batching, residue-level mean pooling, ID handling, and labeling:
  tokenize with add_special_tokens=True + padding=True, keep the
  attention_mask, and use that mask to select only the valid (non-pad)
  residue positions before excluding the trailing EOS and mean-pooling.
  This is safe even if you later batch multiple sequences together for
  speed -- a common, worthwhile optimization this version supports
  natively (see embed_batch()).

Preprocessing follows the official model card exactly:
  - sequences uppercased
  - rare/ambiguous residues (U, Z, O, B) replaced with X
  - whitespace inserted between every residue before tokenization

Model identifier is unchanged: Rostlab/prot_t5_xl_bfd. T5EncoderModel
provides the encoder last_hidden_state used for the ProtT5 feature
representation; using the encoder-only class avoids loading the decoder
because only encoder representations are required for this pipeline.
"""

import re
import torch
from transformers import T5Tokenizer, T5EncoderModel
import pandas as pd
from tqdm import tqdm

# ============================================================
# CONFIG — edit these for your run
# ============================================================
INPUT_FASTA = "/kaggle/input/datasets/hammadxsadiq/fasta-training-and-testing/testing_230_230.fasta"
OUTPUT_CSV = "ProtT5_BFD_embeddings_testing.csv"
POSITIVE_PREFIX = "P"   # Sequence_ID prefix marking the positive (FRP) class
BATCH_SIZE = 1          # baseline setting for verification; batch size does
                         # not change the mathematical result once masking
                         # is correct -- after confirming embeddings match
                         # at BATCH_SIZE=1 vs. a higher value, raise it for
                         # speed


# ============================================================
# Load tokenizer and model
# ============================================================
tokenizer = T5Tokenizer.from_pretrained("Rostlab/prot_t5_xl_bfd", do_lower_case=False)
model = T5EncoderModel.from_pretrained("Rostlab/prot_t5_xl_bfd")
device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
model = model.to(device).eval()


# ============================================================
# Load FASTA and parse headers + sequences
# ============================================================
def load_fasta(file_path):
    sequences = []
    headers = []
    with open(file_path, 'r') as f:
        current_seq = ''
        current_header = ''
        for line in f:
            line = line.strip()
            if line.startswith('>'):
                if current_seq:
                    sequences.append(current_seq.replace(" ", ""))
                    headers.append(current_header)
                    current_seq = ''
                current_header = line[1:]
            else:
                current_seq += line
        if current_seq:
            sequences.append(current_seq.replace(" ", ""))
            headers.append(current_header)
    return headers, sequences


def preprocess(sequence):
    # Official preprocessing: uppercase, then rare/ambiguous residues -> X
    sequence = sequence.upper()
    sequence = re.sub(r"[UZOB]", "X", sequence)

    if not sequence:
        raise ValueError("Empty protein sequence encountered.")

    return sequence


# ============================================================
# Embed a batch of sequences (works correctly for batch size 1 or more)
# ============================================================
def embed_batch(sequences):
    """
    sequences: list of raw protein sequences (any length, mixed lengths OK)
    returns: list of 1024-dim numpy vectors, one per input sequence
    """
    spaced = [' '.join(list(preprocess(s))) for s in sequences]

    encoded = tokenizer(
        spaced,
        add_special_tokens=True,
        padding=True,
        return_tensors='pt',
    )
    input_ids = encoded['input_ids'].to(device)
    attention_mask = encoded['attention_mask'].to(device)

    with torch.no_grad():
        outputs = model(input_ids=input_ids, attention_mask=attention_mask)
        hidden = outputs.last_hidden_state  # (batch, seq_len, 1024)

    results = []
    for i, seq in enumerate(sequences):
        seq_len = len(seq)  # number of real residues, pre-tokenization

        # Use the attention_mask directly to select every non-pad position
        # (real residues + trailing EOS), rather than trusting a computed
        # slice index. This is what makes the pooling genuinely mask-driven
        # instead of merely mask-checked.
        valid_positions = attention_mask[i].bool()
        valid_embeddings = hidden[i][valid_positions]  # (n_valid, 1024)

        n_valid = valid_embeddings.shape[0]
        assert n_valid == seq_len + 1, (
            f"Unexpected token count: got {n_valid} valid tokens for a "
            f"{seq_len}-residue sequence (expected {seq_len + 1} = "
            f"residues + EOS). Check tokenizer/model version."
        )

        # The last valid (non-pad) position is always the EOS token (</s>)
        # -- ProtT5 appends it after the real residues, before any padding.
        residue_embeddings = valid_embeddings[:-1]
        vector = torch.mean(residue_embeddings, dim=0).cpu().numpy()

        assert vector.shape == (1024,), (
            f"Unexpected ProtT5-BFD embedding shape: {vector.shape}; "
            "expected (1024,). Check that the loaded checkpoint is really "
            "Rostlab/prot_t5_xl_bfd and hasn't silently changed."
        )
        results.append(vector)

    return results


# ============================================================
# Main process
# ============================================================
def fasta_to_embeddings(input_fasta_file, output_csv_file,
                         positive_prefix="P", batch_size=1):
    headers, sequences = load_fasta(input_fasta_file)
    embeddings = []
    ids = []
    failed = []  # (header, error_message) for any sequence that couldn't be embedded

    for start in tqdm(range(0, len(sequences), batch_size), desc="Extracting features"):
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
    df.columns = [f"ProtT5-BFD_F{i+1}" for i in range(df.shape[1])]
    df.insert(0, "Sequence_ID", ids)
    df["Label"] = df["Sequence_ID"].str.startswith(positive_prefix).astype(int)

    df.to_csv(output_csv_file, index=False)

    n_pos = int(df["Label"].sum())
    n_neg = len(df) - n_pos
    print(f"Saved embeddings to {output_csv_file}")
    print(f"Input FASTA sequences : {len(sequences)}")
    print(f"Output rows           : {len(df)}")
    print(f"Feature dimensions    : {df.shape[1] - 2}")  # minus ID and Label cols
    print(f"Positive (label=1)    : {n_pos}")
    print(f"Negative (label=0)    : {n_neg}")
    print("\nLabel verification (first 10 rows):")
    print(df[["Sequence_ID", "Label"]].head(10).to_string(index=False))
    assert len(df) == len(sequences), (
        "Row count mismatch between input FASTA and output CSV -- "
        "this should be impossible given the failure check above; "
        "investigate before trusting this file."
    )


if __name__ == "__main__":
    fasta_to_embeddings(INPUT_FASTA, OUTPUT_CSV,
                         positive_prefix=POSITIVE_PREFIX, batch_size=BATCH_SIZE)