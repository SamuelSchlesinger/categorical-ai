"""Interactive text generation from a trained Geometric Transformer checkpoint."""

import argparse
import json
import subprocess
import sys

import jax
import jax.numpy as jnp

from geom_transformer.checkpoint import load_checkpoint


def sample_token(rng, logits, temperature=1.0, top_k=0):
    """Sample a token from logits with temperature and optional top-k."""
    logits = logits / temperature

    if top_k > 0:
        top_k_vals, _ = jax.lax.top_k(logits, top_k)
        threshold = top_k_vals[-1]
        logits = jnp.where(logits >= threshold, logits, -1e9)

    probs = jax.nn.softmax(logits)
    return jax.random.categorical(rng, jnp.log(probs))


def _clean_wikitext(text):
    """Remove WikiText tokenization artifacts."""
    text = text.replace(" @-@ ", "-")
    text = text.replace(" @.@ ", ".")
    text = text.replace(" @,@ ", ",")
    return text


def generate(model, params, sp, prompt_text,
             max_tokens=50, temperature=0.8, top_k=40, seed=0):
    """Generate text continuation from a prompt."""
    max_seq_len = model.config.max_seq_len
    unk_id = sp.unk_id()  # typically 1

    # Encode prompt with SentencePiece
    token_ids = sp.encode(prompt_text.strip())

    if not token_ids:
        # Fall back to a single pad token if prompt is empty
        token_ids = [0]

    rng = jax.random.PRNGKey(seed)
    generated_ids = []

    for _ in range(max_tokens):
        # Use the last max_seq_len tokens as context
        context = token_ids[-max_seq_len:]
        input_ids = jnp.array([context], dtype=jnp.int32)

        logits = model.apply(params, input_ids, deterministic=True,
                             rngs={"dropout": rng})
        # Take logits at the last position
        next_logits = logits[0, -1, :]

        # Suppress unk and pad tokens
        next_logits = next_logits.at[0].set(-1e9)   # pad
        next_logits = next_logits.at[unk_id].set(-1e9)  # unk

        rng, sample_rng = jax.random.split(rng)
        next_token = int(sample_token(sample_rng, next_logits, temperature, top_k))

        token_ids.append(next_token)
        generated_ids.append(next_token)

    return _clean_wikitext(sp.decode(generated_ids))


def serve_loop(model, params, model_config, sp):
    """Headless JSON-over-stdin/stdout server for remote inference."""
    # Announce readiness
    ready = {
        "type": "ready",
        "variant": model_config.variant,
        "d_model": model_config.d_model,
        "n_layers": model_config.n_layers,
        "vocab_size": model_config.vocab_size,
    }
    sys.stdout.write(json.dumps(ready) + "\n")
    sys.stdout.flush()

    seed = 0

    for line in sys.stdin:
        line = line.strip()
        if not line:
            continue
        try:
            msg = json.loads(line)
        except json.JSONDecodeError as e:
            print(f"[serve] bad JSON: {e}", file=sys.stderr)
            continue

        msg_type = msg.get("type")

        if msg_type == "quit":
            break
        elif msg_type == "set":
            # Echo back acknowledged settings
            ack = {"type": "ack"}
            for key in ("temperature", "top_k", "max_tokens"):
                if key in msg:
                    ack[key] = msg[key]
            sys.stdout.write(json.dumps(ack) + "\n")
            sys.stdout.flush()
        elif msg_type == "generate":
            prompt = msg.get("prompt", "")
            temperature = msg.get("temperature", 0.8)
            top_k = msg.get("top_k", 40)
            max_tokens = msg.get("max_tokens", 50)
            seed = msg.get("seed", seed + 1)
            continuation = generate(
                model, params, sp, prompt,
                max_tokens=max_tokens, temperature=temperature,
                top_k=top_k, seed=seed,
            )
            resp = {"type": "result", "continuation": continuation}
            sys.stdout.write(json.dumps(resp) + "\n")
            sys.stdout.flush()
        else:
            print(f"[serve] unknown message type: {msg_type}", file=sys.stderr)


def remote_repl(host, checkpoint, temperature, top_k, max_tokens):
    """Local REPL that forwards inference to a remote --serve process over SSH."""
    cmd = [
        "ssh", host,
        f"cd ~/categorical-ai && .venv/bin/python scripts/interact.py"
        f" --serve --checkpoint {checkpoint}",
    ]
    print(f"Connecting to {host}...")
    proc = subprocess.Popen(
        cmd,
        stdin=subprocess.PIPE,
        stdout=subprocess.PIPE,
        stderr=None,  # inherit stderr so we see remote logs
    )

    def send(msg):
        proc.stdin.write((json.dumps(msg) + "\n").encode())
        proc.stdin.flush()

    def recv():
        line = proc.stdout.readline()
        if not line:
            return None
        return json.loads(line)

    # Wait for ready message
    ready = recv()
    if ready is None or ready.get("type") != "ready":
        print("Failed to get ready message from remote server.", file=sys.stderr)
        proc.terminate()
        return
    print(f"Connected: {ready['variant']} model "
          f"(d={ready['d_model']}, L={ready['n_layers']}, "
          f"vocab={ready['vocab_size']})")
    print(f"Temperature={temperature}, top_k={top_k}, max_tokens={max_tokens}")
    print()
    print("Enter a prompt and press Enter to generate a continuation.")
    print("Commands:  :temp N  :topk N  :maxlen N  :quit")
    print()

    seed = 0

    try:
        while True:
            try:
                prompt = input(">>> ").strip()
            except EOFError:
                print("\nBye!")
                break

            if not prompt:
                continue

            if prompt == ":quit":
                send({"type": "quit"})
                break
            elif prompt.startswith(":temp "):
                temperature = float(prompt.split()[1])
                send({"type": "set", "temperature": temperature})
                ack = recv()
                if ack and ack.get("type") == "ack":
                    print(f"  temperature = {ack['temperature']}")
                continue
            elif prompt.startswith(":topk "):
                top_k = int(prompt.split()[1])
                send({"type": "set", "top_k": top_k})
                ack = recv()
                if ack and ack.get("type") == "ack":
                    print(f"  top_k = {ack['top_k']}")
                continue
            elif prompt.startswith(":maxlen "):
                max_tokens = int(prompt.split()[1])
                send({"type": "set", "max_tokens": max_tokens})
                ack = recv()
                if ack and ack.get("type") == "ack":
                    print(f"  max_tokens = {ack['max_tokens']}")
                continue

            seed += 1
            send({
                "type": "generate",
                "prompt": prompt,
                "temperature": temperature,
                "top_k": top_k,
                "max_tokens": max_tokens,
                "seed": seed,
            })
            result = recv()
            if result is None:
                print("  [connection lost]")
                break
            if result.get("type") == "result":
                print(f"  {prompt} {result['continuation']}")
                print()
    except KeyboardInterrupt:
        print("\nBye!")
    finally:
        try:
            proc.stdin.close()
        except BrokenPipeError:
            pass
        proc.terminate()
        proc.wait()


def local_repl(model, params, model_config, sp,
               temperature, top_k, max_tokens):
    """Interactive REPL with a locally loaded model."""
    print(f"Loaded {model_config.variant} model "
          f"(d={model_config.d_model}, L={model_config.n_layers}, "
          f"vocab={model_config.vocab_size})")
    print(f"Temperature={temperature}, top_k={top_k}, "
          f"max_tokens={max_tokens}")
    print()
    print("Enter a prompt and press Enter to generate a continuation.")
    print("Commands:  :temp N  :topk N  :maxlen N  :quit")
    print()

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
            model, params, sp, prompt,
            max_tokens=max_tokens, temperature=temperature,
            top_k=top_k, seed=seed,
        )
        print(f"  {prompt} {continuation}")
        print()


def main():
    parser = argparse.ArgumentParser(description="Interact with a trained GT model")
    parser.add_argument("--checkpoint", type=str, default="checkpoints",
                        help="Path to checkpoint directory")
    parser.add_argument("--temperature", type=float, default=0.8)
    parser.add_argument("--top-k", type=int, default=40)
    parser.add_argument("--max-tokens", type=int, default=50)
    parser.add_argument("--serve", action="store_true",
                        help="Run as headless JSON server (stdin/stdout protocol)")
    parser.add_argument("--remote", type=str, default=None, metavar="HOST",
                        help="Run REPL locally, forward inference to HOST via SSH")
    args = parser.parse_args()

    if args.remote:
        remote_repl(args.remote, args.checkpoint,
                    args.temperature, args.top_k, args.max_tokens)
        return

    print(f"Loading checkpoint from {args.checkpoint}...", file=sys.stderr)
    model, params, model_config, sp = load_checkpoint(args.checkpoint)

    if args.serve:
        print(f"[serve] Loaded {model_config.variant} model "
              f"(d={model_config.d_model}, L={model_config.n_layers}, "
              f"vocab={model_config.vocab_size})", file=sys.stderr)
        serve_loop(model, params, model_config, sp)
    else:
        local_repl(model, params, model_config, sp,
                   args.temperature, args.top_k, args.max_tokens)


if __name__ == "__main__":
    main()
