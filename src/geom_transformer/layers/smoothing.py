"""GT-Lite: Conv1d smoothing (Algorithm 9).

Applies a 1-D convolution along the sequence dimension to blend
information from neighboring positions, then mixes via a residual
connection controlled by conv_alpha.
"""

from flax import linen as nn


class ConvSmoothing(nn.Module):
    kernel_size: int = 3
    alpha: float = 0.2

    @nn.compact
    def __call__(self, z):
        # z: (B, L, D) -- Flax Conv operates on the last spatial dim
        d = z.shape[-1]
        u = nn.Conv(
            features=d,
            kernel_size=(self.kernel_size,),
            padding="SAME",
        )(z)
        out = z + self.alpha * u
        return nn.LayerNorm()(out)
