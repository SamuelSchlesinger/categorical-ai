"""Tests for encoder blocks: shapes, sub-operators, and gradient flow."""

import jax
import jax.numpy as jnp
import pytest

from geom_transformer.blocks.baseline import BaselineBlock
from geom_transformer.blocks.gt_lite import GTLiteBlock
from geom_transformer.blocks.gt_full import GTFullBlock
from geom_transformer.blocks.gt_moe import GTMoEBlock


B, L, D = 2, 8, 96
KEY = jax.random.PRNGKey(0)
RNGS = {"params": KEY, "dropout": KEY}


BLOCKS = [
    (BaselineBlock, ("A", "F")),
    (GTLiteBlock, ("A", "C", "F")),
    (GTFullBlock, ("A", "F", "G")),
    (GTMoEBlock, ("A", "M")),
]


@pytest.mark.parametrize("block_cls,expected_ops", BLOCKS,
                         ids=["baseline", "gt_lite", "gt_full", "gt_moe"])
class TestBlock:
    def test_output_shape(self, block_cls, expected_ops):
        x = jax.random.normal(KEY, (B, L, D))
        block = block_cls()
        params = block.init(RNGS, x)
        out = block.apply(params, x, rngs={"dropout": KEY})
        assert out.shape == (B, L, D)

    def test_sub_operator_names(self, block_cls, expected_ops):
        assert block_cls.get_sub_operator_names() == expected_ops

    def test_sub_operators_produce_valid_output(self, block_cls, expected_ops):
        x = jax.random.normal(KEY, (B, L, D))
        block = block_cls()
        params = block.init(RNGS, x)

        for name in expected_ops:
            def _call_op(mdl, z, _name=name):
                ops = mdl.get_sub_operators()
                return ops[_name](z, deterministic=True)

            out = block.apply(params, x, rngs={"dropout": KEY}, method=_call_op)
            assert out.shape == (B, L, D), f"Sub-op {name} shape mismatch"

    def test_gradient_flows(self, block_cls, expected_ops):
        x = jax.random.normal(KEY, (B, L, D))
        block = block_cls()
        params = block.init(RNGS, x)

        def loss_fn(p):
            return block.apply(p, x, rngs={"dropout": KEY}).sum()

        grads = jax.grad(loss_fn)(params)
        leaves = jax.tree.leaves(grads)
        assert all(jnp.any(g != 0) for g in leaves)
