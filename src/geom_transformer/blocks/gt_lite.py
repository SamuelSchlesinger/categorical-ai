"""GT-Lite block: adds Conv1d smoothing between attention and FFN."""

from flax import linen as nn

from geom_transformer.layers.attention import CausalSelfAttention
from geom_transformer.layers.feedforward import PositionwiseFFN
from geom_transformer.layers.smoothing import ConvSmoothing


class GTLiteBlock(nn.Module):
    d_model: int = 96
    n_heads: int = 4
    d_ff: int = 384
    dropout_rate: float = 0.1
    conv_alpha: float = 0.2
    kernel_size: int = 3

    def setup(self):
        self.attn = CausalSelfAttention(
            n_heads=self.n_heads,
            d_model=self.d_model,
            dropout_rate=self.dropout_rate,
        )
        self.smooth = ConvSmoothing(
            kernel_size=self.kernel_size,
            alpha=self.conv_alpha,
        )
        self.ffn = PositionwiseFFN(
            d_ff=self.d_ff,
            dropout_rate=self.dropout_rate,
        )

    def attn_sublayer(self, z, deterministic=False):
        return self.attn(z, deterministic=deterministic)

    def smooth_sublayer(self, z, deterministic=False):
        return self.smooth(z)

    def ff_sublayer(self, z, deterministic=False):
        return self.ffn(z, deterministic=deterministic)

    def __call__(self, z, deterministic=False):
        z = self.attn_sublayer(z, deterministic=deterministic)
        z = self.smooth_sublayer(z, deterministic=deterministic)
        z = self.ff_sublayer(z, deterministic=deterministic)
        return z

    @staticmethod
    def get_sub_operator_names():
        return ("A", "C", "F")

    def get_sub_operators(self):
        return {
            "A": self.attn_sublayer,
            "F": self.ff_sublayer,
            "C": self.smooth_sublayer,
        }
