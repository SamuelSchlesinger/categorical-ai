"""GT-MoE block: MoE replaces FFN."""

from flax import linen as nn

from geom_transformer.layers.attention import CausalSelfAttention
from geom_transformer.layers.moe import MoELayer


class GTMoEBlock(nn.Module):
    d_model: int = 96
    n_heads: int = 4
    d_ff: int = 384
    dropout_rate: float = 0.1
    n_experts: int = 4
    top_k_experts: int = 2

    def setup(self):
        self.attn = CausalSelfAttention(
            n_heads=self.n_heads,
            d_model=self.d_model,
            dropout_rate=self.dropout_rate,
        )
        self.moe = MoELayer(
            n_experts=self.n_experts,
            d_ff=self.d_ff,
            top_k=self.top_k_experts,
            dropout_rate=self.dropout_rate,
        )

    def attn_sublayer(self, z, deterministic=False):
        return self.attn(z, deterministic=deterministic)

    def moe_sublayer(self, z, deterministic=False):
        return self.moe(z, deterministic=deterministic)

    def __call__(self, z, deterministic=False):
        z = self.attn_sublayer(z, deterministic=deterministic)
        z = self.moe_sublayer(z, deterministic=deterministic)
        return z

    @staticmethod
    def get_sub_operator_names():
        return ("A", "M")

    def get_sub_operators(self):
        return {
            "A": self.attn_sublayer,
            "M": self.moe_sublayer,
        }
