"""Data pipeline for language modeling.

Loads WikiText-103 or PTB via HuggingFace datasets, trains a SentencePiece
BPE tokenizer on the training split, and produces sliding windows of
(input, target) pairs for next-token prediction.

Processed data is cached to .data_cache/ so subsequent runs skip
downloading, tokenizing, and windowing.
"""

import os
import shutil
import sys
import tempfile

import jax.numpy as jnp
import numpy as np
import sentencepiece as spm


CACHE_DIR = os.path.join(os.path.dirname(__file__), "..", "..", "..", ".data_cache")


def _cache_path(dataset_name, vocab_size, seq_len):
    """Return the cache directory for a given configuration."""
    key = f"{dataset_name}_sp_v{vocab_size}_s{seq_len}"
    return os.path.join(os.path.abspath(CACHE_DIR), key)


def train_sentencepiece(texts, vocab_size, model_path):
    """Train a SentencePiece BPE model on the given texts.

    Args:
        texts: Iterable of training strings.
        vocab_size: Target vocabulary size.
        model_path: Path prefix for the output model (without extension).

    Returns:
        A loaded SentencePieceProcessor.
    """
    with tempfile.NamedTemporaryFile(mode="w", suffix=".txt", delete=False) as f:
        for text in texts:
            line = text.strip()
            if line:
                f.write(line + "\n")
        tmp_path = f.name

    try:
        spm.SentencePieceTrainer.train(
            input=tmp_path,
            model_prefix=model_path,
            vocab_size=vocab_size,
            model_type="bpe",
            pad_id=0,
            pad_piece="<pad>",
            unk_id=1,
            bos_id=-1,
            eos_id=-1,
        )
    finally:
        os.unlink(tmp_path)

    sp = spm.SentencePieceProcessor()
    sp.load(model_path + ".model")
    return sp


def make_windows(token_ids, seq_len):
    inputs = []
    targets = []
    for i in range(0, len(token_ids) - seq_len, seq_len):
        inp = token_ids[i : i + seq_len]
        tgt = token_ids[i + 1 : i + seq_len + 1]
        if len(inp) == seq_len and len(tgt) == seq_len:
            inputs.append(inp)
            targets.append(tgt)
    return np.array(inputs, dtype=np.int32), np.array(targets, dtype=np.int32)


def _save_cache(cache_dir, train_inputs, train_targets, val_inputs, val_targets, sp):
    os.makedirs(cache_dir, exist_ok=True)
    np.save(os.path.join(cache_dir, "train_inputs.npy"), train_inputs)
    np.save(os.path.join(cache_dir, "train_targets.npy"), train_targets)
    np.save(os.path.join(cache_dir, "val_inputs.npy"), val_inputs)
    np.save(os.path.join(cache_dir, "val_targets.npy"), val_targets)
    # Save the SP model binary
    model_path = os.path.join(cache_dir, "tokenizer.model")
    with open(model_path, "wb") as f:
        f.write(sp.serialized_model_proto())


def _load_cache(cache_dir):
    train_inputs = np.load(os.path.join(cache_dir, "train_inputs.npy"))
    train_targets = np.load(os.path.join(cache_dir, "train_targets.npy"))
    val_inputs = np.load(os.path.join(cache_dir, "val_inputs.npy"))
    val_targets = np.load(os.path.join(cache_dir, "val_targets.npy"))
    sp = spm.SentencePieceProcessor()
    sp.load(os.path.join(cache_dir, "tokenizer.model"))
    return train_inputs, train_targets, val_inputs, val_targets, sp


def load_lm_data(dataset_name="wikitext-103", max_vocab_size=10000, seq_len=128):
    """Load and prepare language modeling data, with on-disk caching.

    On first run: downloads, trains SentencePiece, tokenizes, windows, and
    saves to .data_cache/.
    On subsequent runs: loads directly from cache (~instant).

    Returns:
        (train_inputs, train_targets, val_inputs, val_targets, sp)
        where sp is a SentencePieceProcessor.
    """
    cache_dir = _cache_path(dataset_name, max_vocab_size, seq_len)

    if os.path.isdir(cache_dir) and os.path.exists(os.path.join(cache_dir, "tokenizer.model")):
        print(f"  Loading cached data from {cache_dir}", file=sys.stderr)
        return _load_cache(cache_dir)

    print(f"  No cache found, downloading and processing {dataset_name}...",
          file=sys.stderr)

    from datasets import load_dataset

    if dataset_name == "wikitext-103":
        ds = load_dataset("Salesforce/wikitext", "wikitext-103-raw-v1")
    elif dataset_name == "ptb":
        ds = load_dataset("ptb-text-only/ptb_text_only", trust_remote_code=True)
    else:
        raise ValueError(f"Unknown dataset: {dataset_name}")

    train_texts = [row["text"] for row in ds["train"] if row["text"].strip()]

    # Train SentencePiece on training data
    print(f"  Training SentencePiece BPE (vocab_size={max_vocab_size})...",
          file=sys.stderr)
    os.makedirs(cache_dir, exist_ok=True)
    sp_prefix = os.path.join(cache_dir, "sp_train")
    sp = train_sentencepiece(train_texts, max_vocab_size, sp_prefix)
    # Clean up the temporary .vocab file from training
    sp_vocab_path = sp_prefix + ".vocab"
    if os.path.exists(sp_vocab_path):
        os.unlink(sp_vocab_path)

    # Encode training data
    train_ids = []
    for text in train_texts:
        train_ids.extend(sp.encode(text.strip()))

    val_texts = [row["text"] for row in ds["validation"] if row["text"].strip()]
    val_ids = []
    for text in val_texts:
        val_ids.extend(sp.encode(text.strip()))

    train_inputs, train_targets = make_windows(train_ids, seq_len)
    val_inputs, val_targets = make_windows(val_ids, seq_len)

    _save_cache(cache_dir, train_inputs, train_targets, val_inputs, val_targets, sp)
    # Clean up the temporary sp_train.model (we saved tokenizer.model in cache)
    sp_model_path = sp_prefix + ".model"
    if os.path.exists(sp_model_path):
        os.unlink(sp_model_path)
    print(f"  Cached to {cache_dir}", file=sys.stderr)

    return train_inputs, train_targets, val_inputs, val_targets, sp


def batch_iterator(inputs, targets, batch_size, rng=None):
    """Yield batches of (input, target) pairs."""
    n = len(inputs)
    if rng is not None:
        perm = np.random.RandomState(rng).permutation(n)
        inputs = inputs[perm]
        targets = targets[perm]

    for i in range(0, n - batch_size + 1, batch_size):
        yield (
            jnp.array(inputs[i : i + batch_size]),
            jnp.array(targets[i : i + batch_size]),
        )
