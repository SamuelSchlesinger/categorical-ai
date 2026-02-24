"""GT-Full block: adds geometric transport after FFN."""

from flax import linen as nn

from geom_transformer.layers.attention import CausalSelfAttention
from geom_transformer.layers.feedforward import PositionwiseFFN
from geom_transformer.layers.geometric_transport import GeometricTransport


class GTFullBlock(nn.Module):
    d_model: int = 96
    n_heads: int = 4
    d_ff: int = 384
    dropout_rate: float = 0.1
    transport_rounds: int = 2
    transport_mlp_dim: int = 96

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
        self.geo = GeometricTransport(
            rounds=self.transport_rounds,
            mlp_dim=self.transport_mlp_dim,
        )

    def attn_sublayer(self, z, deterministic=False):
        return self.attn(z, deterministic=deterministic)

    def ff_sublayer(self, z, deterministic=False):
        return self.ffn(z, deterministic=deterministic)

    def geo_sublayer(self, z, deterministic=False):
        return self.geo(z)

    def __call__(self, z, deterministic=False):
        z = self.attn_sublayer(z, deterministic=deterministic)
        z = self.ff_sublayer(z, deterministic=deterministic)
        z = self.geo_sublayer(z, deterministic=deterministic)
        return z

    @staticmethod
    def get_sub_operator_names():
        return ("A", "F", "G")

    def get_sub_operators(self):
        return {
            "A": self.attn_sublayer,
            "F": self.ff_sublayer,
            "G": self.geo_sublayer,
        }
