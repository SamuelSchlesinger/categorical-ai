"""Tests for commutator energy and diagrammatic backpropagation loss."""

import jax
import jax.numpy as jnp
import pytest

from geom_transformer.config import ModelConfig, TrainConfig
from geom_transformer.model import GeometricTransformerLM
from geom_transformer.losses.commutator import model_commutator_energy
from geom_transformer.losses.diagrammatic import (
    task_loss, db_warmup, diagrammatic_loss,
)


KEY = jax.random.PRNGKey(0)
RNGS = {"params": KEY, "dropout": KEY}
B, L, V = 2, 16, 100


class TestTaskLoss:
    def test_shape(self):
        logits = jax.random.normal(KEY, (B, L, V))
        targets = jnp.ones((B, L), dtype=jnp.int32)
        loss = task_loss(logits, targets)
        assert loss.shape == ()

    def test_perfect_prediction(self):
        """Loss should be low when logits strongly predict the target."""
        logits = jnp.full((B, L, V), -10.0)
        targets = jnp.zeros((B, L), dtype=jnp.int32)
        logits = logits.at[:, :, 0].set(10.0)
        loss = task_loss(logits, targets)
        assert float(loss) < 0.01


class TestDBWarmup:
    def test_zero_at_start(self):
        assert float(db_warmup(0, 1000)) == 0.0

    def test_one_after_warmup(self):
        assert float(db_warmup(2000, 1000)) == 1.0

    def test_half_at_midpoint(self):
        assert abs(float(db_warmup(500, 1000)) - 0.5) < 1e-5


VARIANTS = ["baseline", "gt_lite", "gt_full"]


@pytest.mark.parametrize("variant", VARIANTS)
class TestCommutatorEnergy:
    def test_returns_scalar(self, variant):
        cfg = ModelConfig(variant=variant, vocab_size=V, n_layers=2, max_seq_len=L)
        model = GeometricTransformerLM(config=cfg)
        tokens = jnp.ones((B, L), dtype=jnp.int32)
        params = model.init(RNGS, tokens)

        total, per_block = model_commutator_energy(
            model, params, tokens, {"dropout": KEY},
        )
        assert total.shape == ()
        assert len(per_block) == 2

    def test_non_negative(self, variant):
        cfg = ModelConfig(variant=variant, vocab_size=V, n_layers=2, max_seq_len=L)
        model = GeometricTransformerLM(config=cfg)
        tokens = jnp.ones((B, L), dtype=jnp.int32)
        params = model.init(RNGS, tokens)

        total, _ = model_commutator_energy(
            model, params, tokens, {"dropout": KEY},
        )
        assert float(total) >= 0.0


@pytest.mark.parametrize("variant", VARIANTS)
class TestDiagrammaticLoss:
    def test_with_db(self, variant):
        cfg = ModelConfig(variant=variant, vocab_size=V, n_layers=2, max_seq_len=L)
        model = GeometricTransformerLM(config=cfg)
        tokens = jnp.ones((B, L), dtype=jnp.int32)
        targets = jnp.ones((B, L), dtype=jnp.int32)
        params = model.init(RNGS, tokens)
        tcfg = TrainConfig(lambda_db=0.1)

        loss, metrics = diagrammatic_loss(
            model, params, tokens, targets,
            {"dropout": KEY}, tcfg, 500,
        )
        assert "l_task" in metrics
        assert "l_db" in metrics
        assert "total" in metrics
        assert float(loss) > 0

    def test_without_db(self, variant):
        cfg = ModelConfig(variant=variant, vocab_size=V, n_layers=2, max_seq_len=L)
        model = GeometricTransformerLM(config=cfg)
        tokens = jnp.ones((B, L), dtype=jnp.int32)
        targets = jnp.ones((B, L), dtype=jnp.int32)
        params = model.init(RNGS, tokens)
        tcfg = TrainConfig(lambda_db=0.0)

        loss, metrics = diagrammatic_loss(
            model, params, tokens, targets,
            {"dropout": KEY}, tcfg, 500,
        )
        assert "l_task" in metrics
        assert "l_db" not in metrics
