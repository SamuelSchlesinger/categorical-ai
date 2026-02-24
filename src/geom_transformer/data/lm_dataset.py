"""Data pipeline for language modeling.

Loads WikiText-103 or PTB via HuggingFace datasets, builds a word-level
vocabulary from the training split, and produces sliding windows of
(input, target) pairs for next-token prediction.

Processed data is cached to .data_cache/ so subsequent runs skip
downloading, tokenizing, and windowing.
"""

import collections
import json
import os
import sys

import jax.numpy as jnp
import numpy as np


# Special tokens
PAD_TOKEN = "<pad>"
UNK_TOKEN = "<unk>"
SPECIAL_TOKENS = [PAD_TOKEN, UNK_TOKEN]

CACHE_DIR = os.path.join(os.path.dirname(__file__), "..", "..", "..", ".data_cache")


def _cache_path(dataset_name, max_vocab_size, seq_len):
    """Return the cache directory for a given configuration."""
    key = f"{dataset_name}_v{max_vocab_size}_s{seq_len}"
    return os.path.join(os.path.abspath(CACHE_DIR), key)


def build_vocab(texts, max_vocab_size=10000):
    counter = collections.Counter()
    for text in texts:
        tokens = text.strip().split()
        counter.update(tokens)

    most_common = counter.most_common(max_vocab_size - len(SPECIAL_TOKENS))
    idx2word = list(SPECIAL_TOKENS) + [w for w, _ in most_common]
    word2idx = {w: i for i, w in enumerate(idx2word)}
    return word2idx, idx2word


def tokenize(text, word2idx):
    unk_id = word2idx[UNK_TOKEN]
    return [word2idx.get(w, unk_id) for w in text.strip().split()]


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


def _save_cache(cache_dir, train_inputs, train_targets, val_inputs, val_targets,
                word2idx, idx2word):
    os.makedirs(cache_dir, exist_ok=True)
    np.save(os.path.join(cache_dir, "train_inputs.npy"), train_inputs)
    np.save(os.path.join(cache_dir, "train_targets.npy"), train_targets)
    np.save(os.path.join(cache_dir, "val_inputs.npy"), val_inputs)
    np.save(os.path.join(cache_dir, "val_targets.npy"), val_targets)
    with open(os.path.join(cache_dir, "vocab.json"), "w") as f:
        json.dump({"word2idx": word2idx, "idx2word": idx2word}, f)


def _load_cache(cache_dir):
    train_inputs = np.load(os.path.join(cache_dir, "train_inputs.npy"))
    train_targets = np.load(os.path.join(cache_dir, "train_targets.npy"))
    val_inputs = np.load(os.path.join(cache_dir, "val_inputs.npy"))
    val_targets = np.load(os.path.join(cache_dir, "val_targets.npy"))
    with open(os.path.join(cache_dir, "vocab.json")) as f:
        vocab = json.load(f)
    return (train_inputs, train_targets, val_inputs, val_targets,
            vocab["word2idx"], vocab["idx2word"])


def load_lm_data(dataset_name="wikitext-103", max_vocab_size=10000, seq_len=128):
    """Load and prepare language modeling data, with on-disk caching.

    On first run: downloads, tokenizes, windows, and saves to .data_cache/.
    On subsequent runs: loads directly from cache (~instant).
    """
    cache_dir = _cache_path(dataset_name, max_vocab_size, seq_len)

    if os.path.isdir(cache_dir) and os.path.exists(os.path.join(cache_dir, "vocab.json")):
        print(f"  Loading cached data from {cache_dir}", file=sys.stderr)
        return _load_cache(cache_dir)

    print(f"  No cache found, downloading and processing {dataset_name}...",
          file=sys.stderr)

    from datasets import load_dataset

    if dataset_name == "wikitext-103":
        ds = load_dataset("Salesforce/wikitext", "wikitext-103-raw-v1")
    elif dataset_name == "ptb":
        ds = load_dataset("ptb-text-only/ptb_text_only")
    else:
        raise ValueError(f"Unknown dataset: {dataset_name}")

    train_texts = [row["text"] for row in ds["train"] if row["text"].strip()]
    word2idx, idx2word = build_vocab(train_texts, max_vocab_size)

    train_ids = []
    for text in train_texts:
        train_ids.extend(tokenize(text, word2idx))

    val_texts = [row["text"] for row in ds["validation"] if row["text"].strip()]
    val_ids = []
    for text in val_texts:
        val_ids.extend(tokenize(text, word2idx))

    train_inputs, train_targets = make_windows(train_ids, seq_len)
    val_inputs, val_targets = make_windows(val_ids, seq_len)

    _save_cache(cache_dir, train_inputs, train_targets, val_inputs, val_targets,
                word2idx, idx2word)
    print(f"  Cached to {cache_dir}", file=sys.stderr)

    return train_inputs, train_targets, val_inputs, val_targets, word2idx, idx2word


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
