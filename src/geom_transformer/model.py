"""GeometricTransformerLM: full language model.

Token embedding + positional embedding + N blocks + LayerNorm + LM head.
Variant selection via config.variant string.
Exposes get_blocks() for commutator probe access.
"""

import jax.numpy as jnp
from flax import linen as nn

from geom_transformer.config import ModelConfig
from geom_transformer.blocks.baseline import BaselineBlock
from geom_transformer.blocks.gt_lite import GTLiteBlock
from geom_transformer.blocks.gt_full import GTFullBlock
from geom_transformer.blocks.gt_moe import GTMoEBlock


def _make_block(config: ModelConfig, name: str):
    common = dict(
        d_model=config.d_model,
        n_heads=config.n_heads,
        d_ff=config.d_ff,
        dropout_rate=config.dropout_rate,
    )
    if config.variant == "baseline":
        return BaselineBlock(**common, name=name)
    elif config.variant == "gt_lite":
        return GTLiteBlock(
            **common,
            conv_alpha=config.conv_alpha,
            kernel_size=config.kernel_size,
            name=name,
        )
    elif config.variant == "gt_full":
        return GTFullBlock(
            **common,
            transport_rounds=config.transport_rounds,
            transport_mlp_dim=config.transport_mlp_dim,
            name=name,
        )
    elif config.variant == "gt_moe":
        return GTMoEBlock(
            **common,
            n_experts=config.n_experts,
            top_k_experts=config.top_k_experts,
            name=name,
        )
    else:
        raise ValueError(f"Unknown variant: {config.variant}")


class GeometricTransformerLM(nn.Module):
    config: ModelConfig

    def setup(self):
        cfg = self.config
        self.token_emb = nn.Embed(cfg.vocab_size, cfg.d_model)
        self.pos_emb = nn.Embed(cfg.max_seq_len, cfg.d_model)
        self.blocks = [
            _make_block(cfg, name=f"block_{i}")
            for i in range(cfg.n_layers)
        ]
        self.ln_f = nn.LayerNorm()

    def __call__(self, token_ids, deterministic=False):
        B, L = token_ids.shape
        positions = jnp.arange(L)[None, :]  # (1, L)

        x = self.token_emb(token_ids) + self.pos_emb(positions)

        for block in self.blocks:
            x = block(x, deterministic=deterministic)

        x = self.ln_f(x)

        # Tie weights: project back through token embedding
        logits = x @ self.token_emb.embedding.T  # (B, L, vocab_size)
        return logits

    def get_blocks(self):
        return self.blocks
