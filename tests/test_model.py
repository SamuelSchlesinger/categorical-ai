"""Tests for the full GeometricTransformerLM model."""

import jax
import jax.numpy as jnp
import pytest

from geom_transformer.config import ModelConfig
from geom_transformer.model import GeometricTransformerLM


KEY = jax.random.PRNGKey(0)
RNGS = {"params": KEY, "dropout": KEY}
B, L, V = 2, 16, 100


VARIANTS = ["baseline", "gt_lite", "gt_full", "gt_moe"]


@pytest.mark.parametrize("variant", VARIANTS)
class TestGeometricTransformerLM:
    def test_output_shape(self, variant):
        cfg = ModelConfig(variant=variant, vocab_size=V, n_layers=2, max_seq_len=L)
        model = GeometricTransformerLM(config=cfg)
        tokens = jnp.ones((B, L), dtype=jnp.int32)
        params = model.init(RNGS, tokens)
        logits = model.apply(params, tokens, rngs={"dropout": KEY})
        assert logits.shape == (B, L, V)

    def test_gradient_flows(self, variant):
        cfg = ModelConfig(variant=variant, vocab_size=V, n_layers=2, max_seq_len=L)
        model = GeometricTransformerLM(config=cfg)
        tokens = jnp.ones((B, L), dtype=jnp.int32)
        params = model.init(RNGS, tokens)

        def loss_fn(p):
            logits = model.apply(p, tokens, rngs={"dropout": KEY})
            return logits.sum()

        grads = jax.grad(loss_fn)(params)
        leaves = jax.tree.leaves(grads)
        nonzero = [jnp.any(g != 0) for g in leaves]
        # MoE top-k routing can zero out some expert gradients
        frac_nonzero = sum(bool(x) for x in nonzero) / len(nonzero)
        assert frac_nonzero > 0.8, f"Only {frac_nonzero:.0%} of param leaves have gradients"

    def test_get_blocks(self, variant):
        cfg = ModelConfig(variant=variant, vocab_size=V, n_layers=2, max_seq_len=L)
        model = GeometricTransformerLM(config=cfg)
        tokens = jnp.ones((B, L), dtype=jnp.int32)
        params = model.init(RNGS, tokens)
        bound = model.bind(params)
        blocks = bound.get_blocks()
        assert len(blocks) == 2

    def test_deterministic_mode(self, variant):
        """Deterministic=True should give reproducible outputs."""
        cfg = ModelConfig(variant=variant, vocab_size=V, n_layers=2, max_seq_len=L)
        model = GeometricTransformerLM(config=cfg)
        tokens = jnp.ones((B, L), dtype=jnp.int32)
        params = model.init(RNGS, tokens)

        out1 = model.apply(params, tokens, deterministic=True, rngs={"dropout": KEY})
        out2 = model.apply(params, tokens, deterministic=True, rngs={"dropout": KEY})
        assert jnp.allclose(out1, out2)
