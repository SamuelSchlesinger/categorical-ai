"""GT-MoE: Mixture of Experts layer (Algorithm 10).

Gate logits -> softmax -> optional top-k sparsification ->
weighted sum of expert FFN outputs -> residual + LayerNorm.
"""

import jax
import jax.numpy as jnp
from flax import linen as nn


class MoELayer(nn.Module):
    n_experts: int = 4
    d_ff: int = 384
    top_k: int = 2
    dropout_rate: float = 0.1

    @nn.compact
    def __call__(self, x, deterministic: bool = False):
        B, L, D = x.shape
        x_norm = nn.LayerNorm()(x)

        # Gate logits and top-k routing
        gate_logits = nn.Dense(self.n_experts, name="gate")(x_norm)  # (B, L, n_experts)

        if self.top_k < self.n_experts:
            # Top-k sparsification: zero out non-top-k experts
            top_k_vals, _ = jax.lax.top_k(gate_logits, self.top_k)
            threshold = top_k_vals[:, :, -1:]  # (B, L, 1)
            mask = gate_logits >= threshold
            gate_logits = jnp.where(mask, gate_logits, -1e9)

        gate_weights = nn.softmax(gate_logits, axis=-1)  # (B, L, n_experts)

        # Compute expert outputs
        expert_outputs = []
        for i in range(self.n_experts):
            h = nn.Dense(self.d_ff, name=f"expert_{i}_up")(x_norm)
            h = nn.relu(h)
            h = nn.Dropout(rate=self.dropout_rate, deterministic=deterministic)(h)
            h = nn.Dense(D, name=f"expert_{i}_down")(h)
            expert_outputs.append(h)

        # Stack and weight: (B, L, n_experts, D)
        stacked = jnp.stack(expert_outputs, axis=2)
        # Weighted sum: gate_weights (B, L, n_experts, 1) * stacked
        out = jnp.sum(gate_weights[..., None] * stacked, axis=2)  # (B, L, D)

        return x + out
