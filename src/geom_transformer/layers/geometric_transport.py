"""GT-Full: geometric transport via message passing (Algorithm 8).

K rounds of message passing over a causal positional adjacency graph.
Edges connect each position i only to its predecessor i-1 (never to
future positions), preserving the autoregressive property.  Messages
are computed by an MLP, aggregated by scatter-add, and node states
are updated by a GRU cell + LayerNorm.
"""

import jax
import jax.numpy as jnp
from flax import linen as nn


class GeometricTransport(nn.Module):
    rounds: int = 2
    mlp_dim: int = 96

    @nn.compact
    def __call__(self, z):
        B, L, D = z.shape

        # Causal adjacency: position i receives a message from i-1 only.
        # src[e] -> dst[e] means "src sends to dst".
        src = jnp.arange(L - 1)      # [0, 1, ..., L-2]
        dst = jnp.arange(1, L)       # [1, 2, ..., L-1]

        h = z  # (B, L, D)

        for round_idx in range(self.rounds):
            # Compute messages from edge pairs
            src_feats = h[:, src, :]  # (B, E, D)
            dst_feats = h[:, dst, :]  # (B, E, D)
            edge_input = jnp.concatenate([src_feats, dst_feats], axis=-1)  # (B, E, 2D)

            msg = nn.Dense(self.mlp_dim, name=f"msg_dense1_{round_idx}")(edge_input)
            msg = nn.relu(msg)
            msg = nn.Dense(D, name=f"msg_dense2_{round_idx}")(msg)  # (B, E, D)

            # Aggregate messages at destination nodes
            agg = jnp.zeros_like(h)  # (B, L, D)
            agg = agg.at[:, dst, :].add(msg)

            # GRU update
            # Flax GRUCell: (carry, inputs) -> (new_carry, new_carry)
            gru = nn.GRUCell(features=D, name=f"gru_{round_idx}")
            # Apply GRU per position: reshape to (B*L, D)
            carry_flat = h.reshape(-1, D)
            input_flat = agg.reshape(-1, D)
            new_carry, _ = gru(carry_flat, input_flat)
            h = new_carry.reshape(B, L, D)
            h = nn.LayerNorm(name=f"ln_{round_idx}")(h)

        return h
