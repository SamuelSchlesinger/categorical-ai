# Geometric Transformer

A JAX/Flax implementation of the **Geometric Transformer** and
**Diagrammatic Backpropagation** from Lecture 7 of Mahadevan's
[*Categories for AGI*](https://people.cs.umass.edu/~maMDev/catagi.html)
course.

The Geometric Transformer augments the standard Transformer with geometric
inductive biases derived from simplicial category theory. An auxiliary
training loss penalizes *non-commutativity* between sub-operators within
each block -- a neural-network proxy for the **Cech obstruction** from
algebraic topology. When this commutator energy is low, the learned
representations have genuine geometric structure rather than being
arbitrary high-dimensional vectors.

```
L = L_task + lambda_db * warmup(step) * L_commutator
```

where `L_task` is cross-entropy for next-token prediction, and
`L_commutator = sum over blocks of MSE(T1(T2(x)) - T2(T1(x)))` for each
pair of sub-operators in a block.

## Quickstart

```bash
# Setup
python3 -m venv .venv
.venv/bin/pip install -e ".[test]"

# Train GT-Full with Diagrammatic Backpropagation
.venv/bin/python scripts/run_training.py --variant gt_full --lambda-db 0.1 --live-plot

# Interact with a trained model
.venv/bin/python scripts/interact.py --checkpoint checkpoints
```

For GPU training (NVIDIA), install JAX with CUDA support:

```bash
.venv/bin/pip install "jax[cuda12]"
```

## Model variants

| Variant | Sub-operators | Description |
|---|---|---|
| `baseline` | A, F | Standard pre-norm Transformer |
| `gt_lite` | A, C, F | + Conv1d smoothing (Algorithm 9) |
| `gt_full` | A, F, G | + Geometric transport via message passing (Algorithm 8) |
| `gt_moe` | A, M | Mixture-of-experts replaces FFN (Algorithm 10) |

**A** = causal self-attention, **F** = position-wise FFN, **C** = conv
smoothing, **G** = geometric transport (GRU message passing on causal
adjacency graph), **M** = gated mixture of expert FFNs.

## Model sizes

Use `--size` to select a preset:

| Preset | d_model | n_heads | d_ff | n_layers | ~Params |
|--------|---------|---------|------|----------|---------|
| `tiny` | 48 | 2 | 192 | 2 | 350k |
| `small` | 96 | 4 | 384 | 4 | 1.4M |
| `medium` | 192 | 8 | 768 | 6 | 5M |
| `large` | 256 | 8 | 1024 | 8 | 9M |

Explicit dimension flags (e.g. `--d-model 128`) override preset values.

## Usage

### Training

```bash
# Baseline (no geometric bias)
.venv/bin/python scripts/run_training.py --variant baseline --lambda-db 0

# GT-Full with DB loss and live dashboard
.venv/bin/python scripts/run_training.py --variant gt_full --lambda-db 0.1 --live-plot

# Medium model, more steps
.venv/bin/python scripts/run_training.py --size medium --variant gt_full --max-steps 10000
```

### Remote GPU training

```bash
.venv/bin/python scripts/run_training.py \
    --remote user@hostname \
    --variant gt_full --lambda-db 0.1 --max-steps 5000
```

Syncs code via rsync, runs on the remote GPU, streams metrics back over
SSH for a live local plot, and pulls the checkpoint back when done. Ctrl-C
saves gracefully on both ends.

### Resume training

```bash
.venv/bin/python scripts/run_training.py --resume checkpoints --max-steps 10000
```

### Text generation

```bash
.venv/bin/python scripts/interact.py --checkpoint checkpoints
```

```
>>> The city of London
  The city of London is a major centre of ...

>>> :temp 0.5     # lower temperature
>>> :topk 20      # top-k sampling
>>> :maxlen 100   # generate more tokens
>>> :quit
```

### GUI

A PySide6-based training monitor with live plots and checkpoint management:

```bash
.venv/bin/pip install -e ".[gui]"
.venv/bin/python scripts/run_gui.py
```

### Tests

```bash
.venv/bin/python -m pytest tests/ -v
```

## Project structure

```
src/geom_transformer/
    config.py               ModelConfig + TrainConfig dataclasses, size presets
    model.py                GeometricTransformerLM (embeddings + blocks + LM head)
    train.py                Training loop with DB loss, live plotting, remote support
    evaluate.py             Validation perplexity + commutator energy
    checkpoint.py           Save/load params, optimizer state, tokenizer, training state
    layers/
        attention.py        CausalSelfAttention (multi-head, causal mask)
        feedforward.py      PositionwiseFFN (Dense-ReLU-Dropout-Dense)
        smoothing.py        ConvSmoothing (Algorithm 9)
        geometric_transport.py  GeometricTransport message passing (Algorithm 8)
        moe.py              MoELayer with top-k gating (Algorithm 10)
    blocks/
        baseline.py         Standard Transformer block (A, F)
        gt_lite.py          + conv smoothing (A, C, F)
        gt_full.py          + geometric transport (A, F, G)
        gt_moe.py           MoE variant (A, M)
    losses/
        commutator.py       Algorithm 6: pairwise commutator energy probe
        diagrammatic.py     Algorithm 7: DB loss = task loss + commutator penalty
    data/
        lm_dataset.py       WikiText-103 loading, SentencePiece BPE, sliding windows
scripts/
    run_training.py         CLI entry point (local, remote, resume)
    remote_train.py         Remote training orchestrator (rsync + SSH + local plot)
    interact.py             Interactive text generation REPL
    run_gui.py              PySide6 GUI entry point
tests/
    test_layers.py          Shape checks and gradient flow for all layers
    test_blocks.py          Block output shapes, sub-operator access, gradients
    test_model.py           Full model tests across all variants
    test_losses.py          Commutator energy and DB loss tests
    test_train_step.py      Overfit-one-batch test for all variants
docs/
    theory.md               Category-theoretic motivation and algorithm details
    training_guide.md       Training walkthrough, dashboard interpretation, experiments
```

## Algorithms reference

The implementation follows the algorithms from Lecture 7:

| Algorithm | Module | Description |
|-----------|--------|-------------|
| 6 | `losses/commutator.py` | Layerwise commutator-energy probe: MSE(T1(T2(x)) - T2(T1(x))) for all sub-operator pairs |
| 7 | `losses/diagrammatic.py` | Diagrammatic Backpropagation: task loss + warmup-weighted commutator penalty |
| 8 | `layers/geometric_transport.py` | Message passing on a causal positional adjacency graph with GRU updates |
| 9 | `layers/smoothing.py` | Conv1d smoothing with residual mixing controlled by alpha |
| 10 | `layers/moe.py` | Gated mixture of experts with top-k sparsification |

## Further reading

- **[Theory and intuition](docs/theory.md)** -- Why commutativity matters,
  the Cech obstruction analogy, and how simplicial category theory
  motivates the Geometric Transformer's design.
- **[Training guide](docs/training_guide.md)** -- What to expect during
  training, how to interpret the live dashboard, running comparison
  experiments, and remote GPU training.

## License

[MIT](LICENSE)
