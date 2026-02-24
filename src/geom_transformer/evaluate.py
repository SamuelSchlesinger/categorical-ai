"""Evaluation: perplexity and commutator energy."""

import jax
import jax.numpy as jnp
import numpy as np

from geom_transformer.losses.diagrammatic import task_loss
from geom_transformer.losses.commutator import model_commutator_energy


def evaluate(model, params, val_inputs, val_targets, batch_size, seq_len):
    """Compute validation perplexity and commutator energy.

    Args:
        model: GeometricTransformerLM instance.
        params: Model parameters.
        val_inputs: (N, L) numpy array of input token IDs.
        val_targets: (N, L) numpy array of target token IDs.
        batch_size: Batch size for evaluation.
        seq_len: Sequence length.

    Returns:
        perplexity: Scalar validation perplexity.
        commutator_energy: Scalar total commutator energy (averaged over batches).
    """
    total_loss = 0.0
    total_comm = 0.0
    n_batches = 0
    rng = jax.random.PRNGKey(0)

    for i in range(0, len(val_inputs) - batch_size + 1, batch_size):
        batch_in = jnp.array(val_inputs[i : i + batch_size])
        batch_tgt = jnp.array(val_targets[i : i + batch_size])

        logits = model.apply(params, batch_in, deterministic=True, rngs={"dropout": rng})
        loss = task_loss(logits, batch_tgt)
        total_loss += float(loss)

        comm, _ = model_commutator_energy(
            model, params, batch_in, {"dropout": rng}, deterministic=True,
        )
        total_comm += float(comm)
        n_batches += 1

        # Limit eval to avoid being too slow
        if n_batches >= 20:
            break

    avg_loss = total_loss / max(n_batches, 1)
    avg_comm = total_comm / max(n_batches, 1)
    perplexity = float(np.exp(min(avg_loss, 100)))  # cap to avoid overflow

    return perplexity, avg_comm
