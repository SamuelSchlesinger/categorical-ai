import hashlib
import json
from dataclasses import asdict, dataclass, field

SIZE_PRESETS = {
    "tiny": {
        "d_model": 48,
        "n_heads": 2,
        "d_ff": 192,
        "n_layers": 2,
        "transport_mlp_dim": 48,
    },
    "small": {
        "d_model": 96,
        "n_heads": 4,
        "d_ff": 384,
        "n_layers": 4,
        "transport_mlp_dim": 96,
    },
    "medium": {
        "d_model": 192,
        "n_heads": 8,
        "d_ff": 768,
        "n_layers": 6,
        "transport_mlp_dim": 192,
    },
    "large": {
        "d_model": 256,
        "n_heads": 8,
        "d_ff": 1024,
        "n_layers": 8,
        "transport_mlp_dim": 256,
    },
}


def apply_size_preset(name: str) -> dict:
    """Return the dimension overrides for a named size preset.

    Raises KeyError if *name* is not a recognised preset.
    """
    return dict(SIZE_PRESETS[name])


@dataclass
class ModelConfig:
    vocab_size: int = 10000
    d_model: int = 96
    n_heads: int = 4
    d_ff: int = 384
    n_layers: int = 4
    max_seq_len: int = 128
    dropout_rate: float = 0.1
    variant: str = "baseline"  # "baseline", "gt_lite", "gt_full", "gt_moe"

    # GT-Lite: Conv1d smoothing (Algorithm 9)
    conv_alpha: float = 0.2
    kernel_size: int = 3

    # GT-Full: Geometric transport (Algorithm 8)
    transport_rounds: int = 2
    transport_mlp_dim: int = 96

    # GT-MoE (Algorithm 10)
    n_experts: int = 4
    top_k_experts: int = 2


def model_config_slug(config: ModelConfig, size_name: str | None = None) -> str:
    """Return a slug like ``medium-gt_full-a3f7c2`` for checkpoint namespacing.

    The 6-char hex hash covers every :class:`ModelConfig` field, so any
    configuration change produces a distinct directory name.
    """
    config_json = json.dumps(asdict(config), sort_keys=True)
    short_hash = hashlib.sha256(config_json.encode()).hexdigest()[:6]
    parts = []
    if size_name:
        parts.append(size_name)
    parts.append(config.variant)
    parts.append(short_hash)
    return "-".join(parts)


@dataclass
class TrainConfig:
    learning_rate: float = 3e-4
    weight_decay: float = 0.01
    max_grad_norm: float = 1.0
    batch_size: int = 32
    max_steps: int = 5000
    warmup_steps: int = 500
    eval_every: int = 250
    log_every: int = 50
    seed: int = 42

    # Diagrammatic backpropagation (Algorithm 7)
    lambda_db: float = 0.1
    lambda_geom: float = 0.05
    db_warmup_steps: int = 1000

    # Data
    dataset: str = "wikitext-103"  # "wikitext-103" or "ptb"
