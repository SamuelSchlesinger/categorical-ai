"""Algorithm 7: Diagrammatic Backpropagation loss composition.

L = L_task + lambda_db * warmup(step) * L_db

where L_task is the cross-entropy language modeling loss and L_db is
the commutator energy from Algorithm 6.
"""

import jax.numpy as jnp
import optax

from geom_transformer.losses.commutator import model_commutator_energy


def db_warmup(step, warmup_steps):
    """Linear warmup from 0 to 1 over warmup_steps."""
    return jnp.minimum(step / jnp.maximum(warmup_steps, 1.0), 1.0)


def task_loss(logits, targets):
    """Cross-entropy loss for next-token prediction.

    Args:
        logits: (B, L, V) raw logits from the model.
        targets: (B, L) integer target token IDs.

    Returns:
        Scalar mean cross-entropy loss.
    """
    return optax.softmax_cross_entropy_with_integer_labels(logits, targets).mean()


def diagrammatic_loss(model, params, token_ids, targets, rngs, train_config, step):
    """Compute full DB loss (Algorithm 7).

    Args:
        model: GeometricTransformerLM instance.
        params: Model parameters.
        token_ids: (B, L) input token IDs.
        targets: (B, L) target token IDs.
        rngs: RNG dict.
        train_config: TrainConfig instance.
        step: Current training step (int or jnp scalar).

    Returns:
        total_loss: Scalar combined loss.
        metrics: Dict with l_task, l_db, warmup, total.
    """
    logits = model.apply(params, token_ids, deterministic=False, rngs=rngs)
    l_task = task_loss(logits, targets)

    metrics = {"l_task": l_task}

    if train_config.lambda_db > 0:
        warmup = db_warmup(step, train_config.db_warmup_steps)
        l_db, _ = model_commutator_energy(
            model, params, token_ids, rngs, deterministic=True
        )
        total_loss = l_task + train_config.lambda_db * warmup * l_db
        metrics["l_db"] = l_db
        metrics["warmup"] = warmup
    else:
        total_loss = l_task

    metrics["total"] = total_loss
    return total_loss, metrics
