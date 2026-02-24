# Geometric Transformer

A JAX/Flax implementation of the **Geometric Transformer** from Lecture 7
of Mahadevan's *Categories for AGI* course. The Geometric Transformer
augments the standard Transformer with explicit geometric inductive biases
derived from simplicial category theory, trained using **Diagrammatic
Backpropagation**.

## Background

A standard Transformer block composes sub-operators (attention, feedforward)
in a fixed order with no structural constraint relating them. The Geometric
Transformer adds operators inspired by simplicial set theory -- convolution
smoothing, message-passing geometric transport, or mixture-of-experts -- and
trains them with an auxiliary loss that penalizes *non-commutativity* between
sub-operators.

This commutativity penalty is a proxy for the **Cech obstruction** from
algebraic topology: it measures whether the sub-operators can be coherently
composed regardless of order, which is analogous to the face/degeneracy map
identities in a simplicial set. When the commutator energy is low, the
learned representations have genuine geometric structure rather than being
arbitrary high-dimensional vectors.

The total training loss is:

```
L = L_task + lambda_db * warmup(step) * L_commutator
```

where `L_task` is standard cross-entropy for next-token prediction, and
`L_commutator = sum over blocks of MSE(T1(T2(x)) - T2(T1(x)))` for each
pair of sub-operators (T1, T2) in a block.

## Model variants

| Variant | Sub-operators | Description |
|---|---|---|
| `baseline` | A, F | Standard pre-norm Transformer |
| `gt_lite` | A, C, F | + Conv1d smoothing between attention and FFN (Alg 9) |
| `gt_full` | A, F, G | + Geometric transport via message passing after FFN (Alg 8) |
| `gt_moe` | A, M | Mixture-of-experts replaces FFN (Alg 10) |

Where A = causal self-attention, F = position-wise FFN, C = conv smoothing,
G = geometric transport (GRU message passing on positional adjacency graph),
M = gated mixture of expert FFNs.

## Project structure

```
src/geom_transformer/
    config.py               ModelConfig + TrainConfig dataclasses
    model.py                GeometricTransformerLM (embeddings + blocks + LM head)
    train.py                Training loop with DB loss, live plotting, remote support
    evaluate.py             Validation perplexity + commutator energy
    checkpoint.py           Save/load params, optimizer state, vocab, training progress
    layers/
        attention.py        CausalSelfAttention (multi-head, causal mask)
        feedforward.py      PositionwiseFFN (Dense-ReLU-Dropout-Dense)
        smoothing.py        ConvSmoothing (Algorithm 9)
        geometric_transport.py  GeometricTransport message passing (Algorithm 8)
        moe.py              MoELayer with top-k gating (Algorithm 10)
    blocks/
        baseline.py         Standard Transformer block
        gt_lite.py          + conv smoothing
        gt_full.py          + geometric transport
        gt_moe.py           MoE variant
    losses/
        commutator.py       Algorithm 6: pairwise commutator energy probe
        diagrammatic.py     Algorithm 7: DB loss = task loss + commutator penalty
    data/
        lm_dataset.py       WikiText-103 loading, word-level vocab, sliding windows
scripts/
    run_training.py         CLI entry point (local, remote, or streaming)
    remote_train.py         Remote training orchestrator (rsync + SSH + local plot)
    interact.py             Interactive text generation REPL
tests/
    test_layers.py          Shape checks and gradient flow for all layers
    test_blocks.py          Block output shapes, sub-operator access, gradients
    test_model.py           Full model tests across all variants
    test_losses.py          Commutator energy and DB loss tests
    test_train_step.py      Overfit-one-batch test for all variants
```

## Setup

```bash
python3 -m venv .venv
.venv/bin/pip install -e ".[test]"
```

For GPU training (NVIDIA), install JAX with CUDA support:

```bash
.venv/bin/pip install "jax[cuda12]"
```

## Usage

### Train locally

```bash
# Baseline Transformer
.venv/bin/python scripts/run_training.py --variant baseline --lambda-db 0

# GT-Full with Diagrammatic Backpropagation
.venv/bin/python scripts/run_training.py --variant gt_full --lambda-db 0.1

# With live matplotlib dashboard
.venv/bin/python scripts/run_training.py --variant gt_full --lambda-db 0.1 --live-plot
```

### Train on a remote GPU

```bash
.venv/bin/python scripts/run_training.py \
    --remote user@hostname \
    --variant gt_full --lambda-db 0.1 --max-steps 5000
```

This syncs the code, runs training on the remote GPU, streams metrics back
over SSH, displays a live matplotlib dashboard locally, and rsyncs the
checkpoint back when done. Ctrl-C saves gracefully.

### Resume training

```bash
.venv/bin/python scripts/run_training.py --resume checkpoints --max-steps 10000
```

### Interact with a trained model

```bash
.venv/bin/python scripts/interact.py --checkpoint checkpoints
```

```
>>> The city of London
  The city of London is a major centre of ...

>>> :temp 0.5     # lower temperature
>>> :topk 20      # top-k sampling
>>> :maxlen 100   # more tokens
>>> :quit
```

### Run tests

```bash
.venv/bin/python -m pytest tests/ -v
```

## Further reading

- **[Theory and intuition](docs/theory.md)**: Why commutativity matters,
  the Cech obstruction analogy, and how simplicial category theory
  motivates the Geometric Transformer's design.
- **[Training guide](docs/training_guide.md)**: What to expect during
  training, how to interpret the live dashboard, running comparison
  experiments, and remote GPU training.

## Algorithms reference

The implementation follows the algorithms from Lecture 7:

- **Algorithm 6** (`commutator.py`): Layerwise commutator-energy probe.
  Measures MSE(T1(T2(x)) - T2(T1(x))) for all sub-operator pairs per block.
- **Algorithm 7** (`diagrammatic.py`, `train.py`): Diagrammatic
  Backpropagation. Composes task loss with warmup-weighted commutator penalty.
- **Algorithm 8** (`geometric_transport.py`): Geometric transport via
  message passing on a positional adjacency graph with GRU updates.
- **Algorithm 9** (`smoothing.py`): Conv1d smoothing with residual mixing
  controlled by alpha.
- **Algorithm 10** (`moe.py`): Gated mixture of experts with top-k
  sparsification.

## Configuration defaults

| Parameter | Value | Source |
|---|---|---|
| d_model | 96 | Lecture 7 |
| n_heads | 4 | Lecture 7 |
| d_ff | 384 | 4 * d_model |
| n_layers | 4 | Lecture 7 |
| max_seq_len | 128 | Lecture 7 |
| conv_alpha | 0.2 | Algorithm 9 |
| kernel_size | 3 | Algorithm 9 |
| transport_rounds | 2 | Algorithm 8 |
| lambda_db | 0.1 | Algorithm 7 |
| db_warmup_steps | 1000 | Algorithm 7 |
