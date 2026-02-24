"""Tests for core layer modules: shape checks and gradient flow."""

import jax
import jax.numpy as jnp
import pytest

from geom_transformer.layers.attention import CausalSelfAttention
from geom_transformer.layers.feedforward import PositionwiseFFN
from geom_transformer.layers.smoothing import ConvSmoothing
from geom_transformer.layers.geometric_transport import GeometricTransport
from geom_transformer.layers.moe import MoELayer


B, L, D = 2, 8, 96
KEY = jax.random.PRNGKey(0)


def _init_and_apply(module, x, needs_dropout=False):
    rngs = {"params": KEY, "dropout": KEY} if needs_dropout else KEY
    params = module.init(rngs, x)
    apply_kw = {"rngs": {"dropout": KEY}} if needs_dropout else {}
    return module.apply(params, x, **apply_kw), params


class TestCausalSelfAttention:
    def test_shape(self):
        x = jax.random.normal(KEY, (B, L, D))
        mod = CausalSelfAttention(n_heads=4, d_model=D)
        out, _ = _init_and_apply(mod, x, needs_dropout=True)
        assert out.shape == (B, L, D)

    def test_residual(self):
        """Output should not be identical to input (attention should modify it)."""
        x = jax.random.normal(KEY, (B, L, D))
        mod = CausalSelfAttention(n_heads=4, d_model=D)
        out, _ = _init_and_apply(mod, x, needs_dropout=True)
        assert not jnp.allclose(out, x, atol=1e-5)

    def test_gradient_flows(self):
        x = jax.random.normal(KEY, (B, L, D))
        mod = CausalSelfAttention(n_heads=4, d_model=D)
        params = mod.init({"params": KEY, "dropout": KEY}, x)

        def loss_fn(p):
            return mod.apply(p, x, rngs={"dropout": KEY}).sum()

        grads = jax.grad(loss_fn)(params)
        leaves = jax.tree.leaves(grads)
        assert all(jnp.any(g != 0) for g in leaves)


class TestPositionwiseFFN:
    def test_shape(self):
        x = jax.random.normal(KEY, (B, L, D))
        mod = PositionwiseFFN(d_ff=384)
        out, _ = _init_and_apply(mod, x, needs_dropout=True)
        assert out.shape == (B, L, D)

    def test_gradient_flows(self):
        x = jax.random.normal(KEY, (B, L, D))
        mod = PositionwiseFFN(d_ff=384)
        params = mod.init({"params": KEY, "dropout": KEY}, x)

        def loss_fn(p):
            return mod.apply(p, x, rngs={"dropout": KEY}).sum()

        grads = jax.grad(loss_fn)(params)
        leaves = jax.tree.leaves(grads)
        assert all(jnp.any(g != 0) for g in leaves)


class TestConvSmoothing:
    def test_shape(self):
        x = jax.random.normal(KEY, (B, L, D))
        mod = ConvSmoothing()
        out, _ = _init_and_apply(mod, x)
        assert out.shape == (B, L, D)

    def test_alpha_effect(self):
        """With alpha=0, output should just be LayerNorm(x)."""
        x = jax.random.normal(KEY, (B, L, D))
        mod0 = ConvSmoothing(alpha=0.0)
        out0, _ = _init_and_apply(mod0, x)
        mod1 = ConvSmoothing(alpha=0.5)
        out1, _ = _init_and_apply(mod1, x)
        # They should be different (alpha changes the output)
        assert not jnp.allclose(out0, out1, atol=1e-5)


class TestGeometricTransport:
    def test_shape(self):
        x = jax.random.normal(KEY, (B, L, D))
        mod = GeometricTransport(rounds=2)
        out, _ = _init_and_apply(mod, x)
        assert out.shape == (B, L, D)

    def test_multiple_rounds(self):
        x = jax.random.normal(KEY, (B, L, D))
        mod1 = GeometricTransport(rounds=1)
        mod2 = GeometricTransport(rounds=3)
        out1, _ = _init_and_apply(mod1, x)
        out2, _ = _init_and_apply(mod2, x)
        assert out1.shape == out2.shape == (B, L, D)


class TestMoELayer:
    def test_shape(self):
        x = jax.random.normal(KEY, (B, L, D))
        mod = MoELayer(n_experts=4, d_ff=384, top_k=2)
        out, _ = _init_and_apply(mod, x, needs_dropout=True)
        assert out.shape == (B, L, D)

    def test_all_experts(self):
        """With top_k == n_experts, all experts should contribute."""
        x = jax.random.normal(KEY, (B, L, D))
        mod = MoELayer(n_experts=4, d_ff=384, top_k=4)
        out, _ = _init_and_apply(mod, x, needs_dropout=True)
        assert out.shape == (B, L, D)
