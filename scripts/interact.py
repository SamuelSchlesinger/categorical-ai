"""Interactive text generation from a trained Geometric Transformer checkpoint."""

import argparse

import jax
import jax.numpy as jnp

from geom_transformer.checkpoint import load_checkpoint
from geom_transformer.data.lm_dataset import UNK_TOKEN


def sample_token(rng, logits, temperature=1.0, top_k=0):
    """Sample a token from logits with temperature and optional top-k."""
    logits = logits / temperature

    if top_k > 0:
        top_k_vals, _ = jax.lax.top_k(logits, top_k)
        threshold = top_k_vals[-1]
        logits = jnp.where(logits >= threshold, logits, -1e9)

    probs = jax.nn.softmax(logits)
    return jax.random.categorical(rng, jnp.log(probs))


def generate(model, params, word2idx, idx2word, prompt_text,
             max_tokens=50, temperature=0.8, top_k=40, seed=0):
    """Generate text continuation from a prompt."""
    unk_id = word2idx[UNK_TOKEN]
    max_seq_len = model.config.max_seq_len

    # Tokenize prompt
    words = prompt_text.strip().split()
    token_ids = [word2idx.get(w, unk_id) for w in words]

    if not token_ids:
        token_ids = [unk_id]

    rng = jax.random.PRNGKey(seed)
    generated_words = []

    for _ in range(max_tokens):
        # Use the last max_seq_len tokens as context
        context = token_ids[-max_seq_len:]
        input_ids = jnp.array([context], dtype=jnp.int32)

        logits = model.apply(params, input_ids, deterministic=True,
                             rngs={"dropout": rng})
        # Take logits at the last position
        next_logits = logits[0, -1, :]

        rng, sample_rng = jax.random.split(rng)
        next_token = int(sample_token(sample_rng, next_logits, temperature, top_k))

        token_ids.append(next_token)
        generated_words.append(idx2word[next_token])

    return " ".join(generated_words)


def main():
    parser = argparse.ArgumentParser(description="Interact with a trained GT model")
    parser.add_argument("--checkpoint", type=str, default="checkpoints",
                        help="Path to checkpoint directory")
    parser.add_argument("--temperature", type=float, default=0.8)
    parser.add_argument("--top-k", type=int, default=40)
    parser.add_argument("--max-tokens", type=int, default=50)
    args = parser.parse_args()

    print(f"Loading checkpoint from {args.checkpoint}...")
    model, params, model_config, word2idx, idx2word = load_checkpoint(args.checkpoint)
    print(f"Loaded {model_config.variant} model "
          f"(d={model_config.d_model}, L={model_config.n_layers}, "
          f"vocab={model_config.vocab_size})")
    print(f"Temperature={args.temperature}, top_k={args.top_k}, "
          f"max_tokens={args.max_tokens}")
    print()
    print("Enter a prompt and press Enter to generate a continuation.")
    print("Commands:  :temp N  :topk N  :maxlen N  :quit")
    print()

    temperature = args.temperature
    top_k = args.top_k
    max_tokens = args.max_tokens
    seed = 0

    while True:
        try:
            prompt = input(">>> ").strip()
        except (EOFError, KeyboardInterrupt):
            print("\nBye!")
            break

        if not prompt:
            continue

        if prompt == ":quit":
            break
        elif prompt.startswith(":temp "):
            temperature = float(prompt.split()[1])
            print(f"  temperature = {temperature}")
            continue
        elif prompt.startswith(":topk "):
            top_k = int(prompt.split()[1])
            print(f"  top_k = {top_k}")
            continue
        elif prompt.startswith(":maxlen "):
            max_tokens = int(prompt.split()[1])
            print(f"  max_tokens = {max_tokens}")
            continue

        seed += 1
        continuation = generate(
            model, params, word2idx, idx2word, prompt,
            max_tokens=max_tokens, temperature=temperature,
            top_k=top_k, seed=seed,
        )
        print(f"  {prompt} {continuation}")
        print()


if __name__ == "__main__":
    main()
