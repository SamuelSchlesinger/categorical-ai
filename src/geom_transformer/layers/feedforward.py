from flax import linen as nn


class PositionwiseFFN(nn.Module):
    d_ff: int
    dropout_rate: float = 0.1

    @nn.compact
    def __call__(self, x, deterministic: bool = False):
        x_norm = nn.LayerNorm()(x)
        h = nn.Dense(self.d_ff)(x_norm)
        h = nn.relu(h)
        h = nn.Dropout(rate=self.dropout_rate, deterministic=deterministic)(h)
        h = nn.Dense(x.shape[-1])(h)
        return x + h
