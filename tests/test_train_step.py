"""Test that a single training step runs and reduces loss (overfit 1 batch)."""

import jax
import jax.numpy as jnp
import optax
import pytest

from geom_transformer.config import ModelConfig, TrainConfig
from geom_transformer.model import GeometricTransformerLM
from geom_transformer.losses.diagrammatic import diagrammatic_loss


KEY = jax.random.PRNGKey(42)
B, L, V = 4, 16, 50


VARIANTS = ["baseline", "gt_lite", "gt_full", "gt_moe"]


@pytest.mark.parametrize("variant", VARIANTS)
def test_overfit_one_batch(variant):
    """All variants should drive loss down when overfitting a single batch."""
    cfg = ModelConfig(variant=variant, vocab_size=V, n_layers=2, max_seq_len=L,
                      d_model=32, n_heads=2, d_ff=64, transport_mlp_dim=32)
    model = GeometricTransformerLM(config=cfg)
    tcfg = TrainConfig(lambda_db=0.0, learning_rate=1e-3)

    rng = KEY
    rng, init_rng, dropout_rng = jax.random.split(rng, 3)

    tokens = jax.random.randint(init_rng, (B, L), 0, V)
    targets = jax.random.randint(dropout_rng, (B, L), 0, V)

    params = model.init({"params": init_rng, "dropout": dropout_rng}, tokens)
    optimizer = optax.adam(tcfg.learning_rate)
    opt_state = optimizer.init(params)

    initial_loss = None

    for step in range(50):
        rng, dropout_rng = jax.random.split(rng)

        def loss_fn(p):
            return diagrammatic_loss(
                model, p, tokens, targets,
                {"dropout": dropout_rng}, tcfg, step,
            )

        (loss, metrics), grads = jax.value_and_grad(loss_fn, has_aux=True)(params)
        updates, opt_state = optimizer.update(grads, opt_state, params)
        params = optax.apply_updates(params, updates)

        if step == 0:
            initial_loss = float(loss)

    final_loss = float(loss)
    assert final_loss < initial_loss, (
        f"{variant}: loss did not decrease ({initial_loss:.4f} -> {final_loss:.4f})"
    )
