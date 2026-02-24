# Training Guide

Practical guide to training the Geometric Transformer, understanding
what happens during training, and interpreting the results.

## What this model is (and isn't)

This is a small autoregressive **language model** trained for next-word
prediction on Wikipedia text (WikiText-103). Think of it as a tiny GPT-2,
not a ChatGPT.

Key limitations to keep in mind:

- **Small by modern standards** -- the default ("small") preset is ~1.4M
  parameters. Even the "large" preset (~9M) is tiny compared to GPT-2
  Small (117M). Use `--size medium` or `--size large` to scale up.
- **SentencePiece BPE tokenization** -- subword tokenizer trained on the
  training data. Every string can be represented (no `<unk>` tokens).
  Default vocabulary size is 10k pieces.
- **Trained on Wikipedia** -- it produces Wikipedia-style text
  continuations, not conversational responses.

The purpose of this codebase is not to produce a good text generator --
it's to compare the training dynamics (loss curves, commutator energy)
across the baseline vs GT variants, demonstrating the effect of
geometric inductive biases from simplicial category theory.

## Model sizes

Use the `--size` flag to select a named preset instead of specifying
individual dimension flags:

| Preset   | d_model | n_heads | d_ff | n_layers | Params (approx) | Train time (10k steps, 3080) |
|----------|---------|---------|------|----------|-----------------|------------------------------|
| `tiny`   | 48      | 2       | 192  | 2        | ~350k           | < 5 min                      |
| `small`  | 96      | 4       | 384  | 4        | ~1.4M           | ~15-20 min                   |
| `medium` | 192     | 8       | 768  | 6        | ~5M             | ~1-1.5 hr                    |
| `large`  | 256     | 8       | 1024 | 8        | ~9M             | ~3-4 hr                      |

Recommended `--max-steps` per size:
- **tiny**: 500 (fast iteration, checking training dynamics)
- **small**: 5000 (quick experiments, sanity checks)
- **medium**: 10000 (default comparison experiments)
- **large**: 20000 (best quality, longest wait)

For the fastest possible iteration loop, combine `--size tiny` with
`--dataset ptb` (Penn Treebank, ~1M tokens vs WikiText's ~100M):

```bash
# Under a minute on most GPUs
.venv/bin/python scripts/run_training.py --size tiny --dataset ptb --max-steps 500
```

Example:

```bash
# Medium model -- good balance of quality and speed
.venv/bin/python scripts/run_training.py --size medium --max-steps 10000

# Large model with explicit override of one dimension
.venv/bin/python scripts/run_training.py --size large --d-model 512
```

Explicit dimension flags (e.g. `--d-model 128`) always override the
preset value, so you retain full control.

## Task loss vs total loss

The live training dashboard shows two loss curves:

- **Task loss** (`l_task`): Standard cross-entropy for next-token
  prediction. This is what a normal Transformer optimizes.

- **Total loss** (`total`): Task loss plus the commutator energy penalty:

  ```
  total = l_task + lambda_db * warmup(step) * l_db
  ```

  The gap between these two curves *is* the Diagrammatic Backpropagation
  penalty. Early in training this gap is small (warmup hasn't kicked in).
  As warmup increases, the gap shows how much geometric structure the
  model is being pushed to learn.

When `--lambda-db 0`, these two curves are identical (no DB penalty).

## Training phases

### Steps 0-500 (warmup)

The learning rate is ramping up from 0 to peak. The DB warmup is at
0-50% strength. You'll see `l_task` drop steeply as the model learns
basic word frequency patterns. The commutator energy (`l_db`) will be
noisy and high -- the sub-operators haven't learned any structure yet.

### Steps 500-1000

Learning rate is at peak. DB penalty reaching full strength (warmup
hits 1.0 at step 1000 by default). The commutator energy should start
getting pulled down as the geometric transport operator learns to
commute with attention and FFN. This is where you first see the effect
of the geometric inductive bias.

### Steps 1000-5000

Full training with the DB penalty at full weight. Watch for:

- **Commutator energy trend**: Should decrease for GT variants,
  indicating the sub-operators are learning to approximately commute.
  For baseline, it tends to grow or stay flat.
- **Task loss**: GT variants may show lower task loss than baseline
  despite the additional constraint -- the geometric structure helps
  the model learn more efficiently.
- **Validation perplexity**: Evaluated every 250 steps. This is the
  true measure of generalization.

## What to look for in the live plot

The dashboard shows three panels (when `lambda_db > 0`):

### 1. Training Loss

Two curves: task loss (blue) and total loss (red). The gap between them
is the DB penalty. If this gap shrinks over training, it means the
commutator energy is decreasing -- the operators are learning to commute.

### 2. Validation Perplexity

Updated at each eval step (every 250 steps by default). Lower is better.
Don't worry if it's in the thousands early on -- with 2M parameters, it
will settle to a few hundred, not state-of-the-art levels. The
interesting comparison is between variants.

### 3. Commutator Energy (Cech Obstruction)

The core metric for this research. Shows the total commutator energy
across all blocks over time. For GT-Full, this is the sum of:
- MSE(A(F(x)) - F(A(x)))
- MSE(A(G(x)) - G(A(x)))
- MSE(F(G(x)) - G(F(x)))

over all 4 blocks. Expected behavior:
- **Baseline**: commutator energy grows or stays high (no incentive
  to commute).
- **GT-Full with DB**: commutator energy trends downward (the penalty
  pushes toward commutativity).

## Interacting with a trained model

After training (or after Ctrl-C saves a checkpoint):

```bash
.venv/bin/python scripts/interact.py --checkpoint checkpoints
```

Tips for better results:

- **Use Wikipedia-style prompts**: The training data is Wikipedia text,
  so prompts like "The city of London" work better than "What is London?".
  The SentencePiece tokenizer can handle any input, but Wikipedia-style
  phrasing matches what the model was trained on.
- **Train longer**: At least 1000-2000 steps before the model produces
  recognizable English.
- **Lower temperature**: `:temp 0.5` produces more conservative
  (and more coherent) output.
- **Restrict vocabulary**: `:topk 20` limits sampling to the 20 most
  likely subword pieces, reducing nonsense.

## Running comparison experiments

The main value of this codebase is comparing variants. A suggested
experiment:

```bash
# Train baseline (no geometric bias)
.venv/bin/python scripts/run_training.py \
    --remote samuel@desktop \
    --variant baseline --size medium --lambda-db 0 \
    --max-steps 10000 --checkpoint-dir checkpoints/baseline

# Train GT-Full with Diagrammatic Backpropagation
.venv/bin/python scripts/run_training.py \
    --remote samuel@desktop \
    --variant gt_full --size medium --lambda-db 0.1 \
    --max-steps 10000 --checkpoint-dir checkpoints/gt_full

# Train GT-Lite (lighter geometric bias)
.venv/bin/python scripts/run_training.py \
    --remote samuel@desktop \
    --variant gt_lite --size medium --lambda-db 0.1 \
    --max-steps 10000 --checkpoint-dir checkpoints/gt_lite
```

Then compare the `training_history.json` files from each checkpoint
directory to see the loss curves and commutator energy trajectories.

## Remote GPU training

Training runs on a remote GPU (e.g. an NVIDIA 3080) with metrics
streamed back over SSH for local visualization:

```bash
.venv/bin/python scripts/run_training.py \
    --remote user@hostname \
    --variant gt_full --lambda-db 0.1
```

What happens under the hood:
1. **rsync** syncs project source to the remote host
2. **SSH** runs training with `--stream-metrics` (JSON lines to stdout)
3. Your local machine reads the JSON stream and renders the live
   matplotlib dashboard
4. **Ctrl-C** sends SIGINT to the remote process, which saves the
   checkpoint
5. **rsync** pulls the checkpoint back to your local machine

The remote host needs: Python 3.12+, an NVIDIA GPU with CUDA drivers,
and a venv with `jax[cuda12]` installed. The `remote_train.py` script
handles venv setup on first run.

## Checkpoint contents

Every checkpoint directory contains:

| File | Contents |
|---|---|
| `params.msgpack` | All model weights (Flax-serialized) |
| `config.json` | ModelConfig (variant, dimensions, etc.) |
| `tokenizer.model` | SentencePiece BPE model binary |
| `opt_state.msgpack` | Optimizer state (for resuming training) |
| `train_state.json` | Step counter + full training metric history |

Resume from any checkpoint:

```bash
.venv/bin/python scripts/run_training.py --resume checkpoints --max-steps 10000
```

## Data caching

Processed training data (tokenized, windowed numpy arrays) is cached to
`.data_cache/`. The first run downloads WikiText-103 (~180MB) and
processes it (~30 seconds). Subsequent runs load from cache instantly.

The cache key includes dataset name, vocab size, and sequence length, so
changing any of these parameters triggers a fresh download and
processing.
