import jax
import jax.numpy as jnp
from flax import linen as nn


class CausalSelfAttention(nn.Module):
    n_heads: int
    d_model: int
    dropout_rate: float = 0.1

    @nn.compact
    def __call__(self, x, deterministic: bool = False):
        B, L, D = x.shape
        mask = jnp.tril(jnp.ones((L, L), dtype=jnp.bool_))
        mask = mask[None, None, :, :]  # (1, 1, L, L)

        x_norm = nn.LayerNorm()(x)
        attn_out = nn.MultiHeadDotProductAttention(
            num_heads=self.n_heads,
            qkv_features=self.d_model,
            dropout_rate=self.dropout_rate,
            deterministic=deterministic,
        )(x_norm, x_norm, mask=mask)

        return x + attn_out
