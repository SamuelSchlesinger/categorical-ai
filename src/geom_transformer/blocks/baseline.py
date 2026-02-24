"""Standard pre-norm Transformer block.

Exposes attn_sublayer and ff_sublayer as separate methods so the
commutator probe (Algorithm 6) can measure commutativity.
"""

from flax import linen as nn

from geom_transformer.layers.attention import CausalSelfAttention
from geom_transformer.layers.feedforward import PositionwiseFFN


class BaselineBlock(nn.Module):
    d_model: int = 96
    n_heads: int = 4
    d_ff: int = 384
    dropout_rate: float = 0.1

    def setup(self):
        self.attn = CausalSelfAttention(
            n_heads=self.n_heads,
            d_model=self.d_model,
            dropout_rate=self.dropout_rate,
        )
        self.ffn = PositionwiseFFN(
            d_ff=self.d_ff,
            dropout_rate=self.dropout_rate,
        )

    def attn_sublayer(self, z, deterministic=False):
        return self.attn(z, deterministic=deterministic)

    def ff_sublayer(self, z, deterministic=False):
        return self.ffn(z, deterministic=deterministic)

    def __call__(self, z, deterministic=False):
        z = self.attn_sublayer(z, deterministic=deterministic)
        z = self.ff_sublayer(z, deterministic=deterministic)
        return z

    @staticmethod
    def get_sub_operator_names():
        return ("A", "F")

    def get_sub_operators(self):
        return {
            "A": self.attn_sublayer,
            "F": self.ff_sublayer,
        }
