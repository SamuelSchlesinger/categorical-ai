# Geometric Transformer: Theory and Intuition

This document explains the category-theoretic ideas behind the Geometric
Transformer and Diagrammatic Backpropagation, translating the formalism
from Lecture 7 of Mahadevan's *Categories for AGI* into concrete
intuitions about what the model is doing and why.

## The core idea in one paragraph

A standard Transformer block composes sub-operators (attention, FFN) in a
fixed order with no structural constraint relating them. The Geometric
Transformer adds an auxiliary training loss that penalizes
*non-commutativity* between these sub-operators. This is motivated by
simplicial category theory: in a simplicial set, the face and degeneracy
maps satisfy commutativity identities that make the geometry coherent. By
encouraging the neural sub-operators to approximately commute, we give
the model an explicit geometric inductive bias -- the representations it
learns have genuine geometric structure rather than being arbitrary
high-dimensional vectors.

## Which operators are commuting?

Each block variant exposes named sub-operators. The commutator probe
(Algorithm 6) checks every pair:

| Variant  | Sub-operators                          | Pairs checked       |
|----------|----------------------------------------|---------------------|
| Baseline | **A** (attention), **F** (feedforward) | (A, F)              |
| GT-Lite  | **A**, **C** (conv smoothing), **F**   | (A,C), (A,F), (C,F) |
| GT-Full  | **A**, **F**, **G** (geometric transport) | (A,F), (A,G), (F,G) |
| GT-MoE   | **A**, **M** (mixture of experts)      | (A, M)              |

For each pair, the commutator energy is:

```
commutator(T1, T2, x) = MSE( T1(T2(x)) - T2(T1(x)) )
```

When this is zero, applying attention-then-FFN gives the same result as
FFN-then-attention. The total commutator energy sums this over all pairs
in all blocks.

## Building the intuition

### 1. A Transformer block is a composite of maps

In GT-Full, each block applies three transformations in sequence:
attention (A), feedforward (F), geometric transport (G). These are
morphisms in a category -- maps from "representations at layer n" to
"representations at layer n."

### 2. Simplicial sets have commutativity constraints

In a simplicial set, the face maps d_i and degeneracy maps s_j satisfy
identities like `d_i d_j = d_{j-1} d_i` (for i < j). These aren't
optional -- they're what make the geometry *coherent*. They ensure that
if you look at a simplex from two different "faces," you get a
consistent picture.

### 3. The analogy to Transformers

Mahadevan's insight is to treat the sub-operators (A, F, G) as analogous
to these face/degeneracy maps. In a standard Transformer, nothing
enforces any relationship between attention and FFN -- they're composed
sequentially and that's it. But if you think of the representation space
as having geometric structure (like a simplicial complex), then the
sub-operators *should* satisfy compatibility conditions.

### 4. Commutativity as geometric coherence

When `A(F(x)) ≈ F(A(x))`, it means the two operations are acting on
"independent aspects" of the representation. Think of it physically: if
attention operates on "which positions to mix" and FFN operates on "how
to transform each position's features," then ideally these should be
somewhat independent -- the order shouldn't matter much.

When they *don't* commute, it means one operation is creating structure
that the other then destroys or distorts, which is geometrically
incoherent.

### 5. The Cech obstruction connection

In algebraic topology, a Cech obstruction measures whether local data
(defined on overlapping neighborhoods) can be assembled into something
globally consistent. The commutator energy is a neural-network proxy for
this: each sub-operator defines a "local" transformation, and the
commutator measures whether they're globally consistent.

- **High commutator energy** = the operators are fighting each other.
- **Low commutator energy** = they compose coherently regardless of order.

### 6. Why this helps in practice

The geometric transport operator (G) in GT-Full is explicitly designed
to propagate information along a positional adjacency graph -- it's
literally a geometric operation. The DB loss says: "this geometric
operation should be compatible with attention and FFN." This constrains
the learned representations to have *actual geometric structure* rather
than just being arbitrary high-dimensional vectors.

The lecture's experimental results show this leads to lower perplexity
with fewer parameters -- the geometric inductive bias is doing real work.

### The punchline

A standard Transformer's sub-operators are composed in a fixed order and
have no obligation to be compatible. Diagrammatic Backpropagation adds a
soft constraint saying "these operations should approximately commute" --
which is the neural network translation of the simplicial identity
conditions that make geometry coherent. You're training the model not
just to predict the next word, but to do so using representations that
have genuine geometric structure.

## Diagrammatic Backpropagation (Algorithm 7)

The total training loss is composed of three terms:

```
L = L_task + lambda_db * warmup(step) * L_commutator
```

### Task loss (L_task)

Standard cross-entropy for next-token prediction. This is what a normal
Transformer optimizes.

### Commutator loss (L_commutator)

The total commutator energy across all blocks, as described above. This
measures how far the learned sub-operators are from commuting.

### Warmup schedule

The commutator penalty is multiplied by `warmup(step)`, which ramps
linearly from 0 to 1 over `db_warmup_steps` (default 1000 steps). This
is important: the model first learns to do language modeling (the task
loss pulls the representations into a useful region), then gradually gets
pushed toward geometric consistency.

Without warmup, the commutator penalty would dominate early training when
the model hasn't learned anything yet, pushing toward degenerate
solutions where everything commutes trivially (e.g., all operators are
the identity).

### Lambda weighting

`lambda_db` (default 0.1) controls the relative strength of the
geometric penalty vs the task loss. Too high and you sacrifice language
modeling performance for geometric purity. Too low and the commutator
has no effect. The default of 0.1 means the commutator penalty is
weighted at 10% relative to the task loss.

## Geometric transport (Algorithm 8)

The geometric transport layer is the most distinctive component of
GT-Full. It performs K rounds of message passing over a positional
adjacency graph:

1. **Graph structure**: Edges connect each position i to its predecessor
   i-1 only (causal -- no future positions). This preserves the
   autoregressive property while forming a 1-dimensional chain.

2. **Messages**: For each edge (src, dst), concatenate the source and
   destination features and pass through an MLP to produce a message
   vector.

3. **Aggregation**: Messages arriving at each node are summed
   (scatter-add).

4. **Update**: A GRU cell updates each node's state using the aggregated
   messages, followed by LayerNorm.

This is repeated for K rounds (default 2), allowing information to
propagate across 2*K positions. The key insight is that this is a
*geometric* operation -- it respects the sequential structure of the
input and propagates information along it, rather than the "attend to
everything" approach of self-attention.

## Conv smoothing (Algorithm 9)

GT-Lite uses a simpler geometric operation: a 1D convolution along the
sequence dimension with a residual connection:

```
u = Conv1d(z)
z' = z + alpha * u
z'' = LayerNorm(z')
```

The `alpha` parameter (default 0.2) controls how much smoothing is
applied. This blends information from neighboring positions, acting as
a lightweight geometric prior that says "nearby positions should have
related representations."

## Mixture of experts (Algorithm 10)

GT-MoE replaces the FFN with a gated mixture of expert FFNs:

1. A gate network produces logits over N experts
2. Top-k sparsification zeros out non-top-k experts
3. Softmax over remaining experts gives routing weights
4. Each expert is an independent FFN
5. Output is the weighted sum of expert outputs

The connection to simplicial structure: different experts can specialize
in different "faces" of the representation space, with the gate learning
which face is relevant for each input.
