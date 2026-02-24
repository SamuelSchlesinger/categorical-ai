"""Checkpoint save/load for model parameters, config, vocabulary, and optimizer state."""

import json
import os
from dataclasses import asdict

import jax
import jax.numpy as jnp
from flax import serialization

from geom_transformer.config import ModelConfig
from geom_transformer.model import GeometricTransformerLM


def save_checkpoint(path, params, model_config, word2idx, idx2word,
                    opt_state=None, step=None, history=None):
    """Save a training checkpoint to a directory.

    Contents:
        params.msgpack    - Flax-serialized parameter pytree
        config.json       - ModelConfig as JSON
        vocab.json        - word2idx + idx2word
        opt_state.msgpack - (optional) optimizer state for resuming
        train_state.json  - (optional) step counter + training history
    """
    os.makedirs(path, exist_ok=True)

    with open(os.path.join(path, "params.msgpack"), "wb") as f:
        f.write(serialization.to_bytes(params))

    with open(os.path.join(path, "config.json"), "w") as f:
        json.dump(asdict(model_config), f, indent=2)

    with open(os.path.join(path, "vocab.json"), "w") as f:
        json.dump({"word2idx": word2idx, "idx2word": idx2word}, f)

    if opt_state is not None:
        with open(os.path.join(path, "opt_state.msgpack"), "wb") as f:
            f.write(serialization.to_bytes(opt_state))

    if step is not None or history is not None:
        train_state = {}
        if step is not None:
            train_state["step"] = step
        if history is not None:
            train_state["history"] = history
        with open(os.path.join(path, "train_state.json"), "w") as f:
            json.dump(train_state, f, indent=2)


def load_checkpoint(path, load_opt_state=False, optimizer=None):
    """Load a checkpoint.

    Args:
        path: Checkpoint directory.
        load_opt_state: If True, also load optimizer state for resuming training.
        optimizer: Required if load_opt_state=True -- used to create a template.

    Returns:
        model, params, model_config, word2idx, idx2word
        If load_opt_state: also returns (opt_state, step, history)
    """
    with open(os.path.join(path, "config.json")) as f:
        config_dict = json.load(f)
    model_config = ModelConfig(**config_dict)

    with open(os.path.join(path, "vocab.json")) as f:
        vocab = json.load(f)
    word2idx = vocab["word2idx"]
    idx2word = vocab["idx2word"]

    model = GeometricTransformerLM(config=model_config)
    rng = jax.random.PRNGKey(0)
    dummy = jnp.ones((1, model_config.max_seq_len), dtype=jnp.int32)
    param_template = model.init({"params": rng, "dropout": rng}, dummy)

    with open(os.path.join(path, "params.msgpack"), "rb") as f:
        params = serialization.from_bytes(param_template, f.read())

    if not load_opt_state:
        return model, params, model_config, word2idx, idx2word

    # Load optimizer state and training progress
    opt_state = None
    step = 0
    history = []

    opt_state_path = os.path.join(path, "opt_state.msgpack")
    if os.path.exists(opt_state_path) and optimizer is not None:
        opt_template = optimizer.init(params)
        with open(opt_state_path, "rb") as f:
            opt_state = serialization.from_bytes(opt_template, f.read())

    train_state_path = os.path.join(path, "train_state.json")
    if os.path.exists(train_state_path):
        with open(train_state_path) as f:
            train_state = json.load(f)
        step = train_state.get("step", 0)
        history = train_state.get("history", [])

    return model, params, model_config, word2idx, idx2word, opt_state, step, history
