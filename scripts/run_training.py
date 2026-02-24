"""CLI entry point for training the Geometric Transformer."""

import argparse
import os
import sys

from geom_transformer.config import ModelConfig, TrainConfig, SIZE_PRESETS, apply_size_preset, model_config_slug
from geom_transformer.train import train


def main():
    parser = argparse.ArgumentParser(
        description="Train a Geometric Transformer language model.",
        epilog="""\
size presets (--size):
  tiny    d=48,  2 heads, d_ff=192,  2 layers  (~350k params, fast iteration)
  small   d=96,  4 heads, d_ff=384,  4 layers  (~1.4M params, ~20 min/10k steps)
  medium  d=192, 8 heads, d_ff=768,  6 layers  (~5M params,   ~1 hr/10k steps)
  large   d=256, 8 heads, d_ff=1024, 8 layers  (~9M params,   ~3 hr/10k steps)

  Explicit dimension flags (--d-model, etc.) override the preset.
  Without --size, dimensions default to the "small" preset values.

examples:
  # Fast iteration: tiny model on PTB
  %(prog)s --size tiny --dataset ptb --max-steps 500

  # Quick local test with the small (default) model
  %(prog)s --variant gt_full --max-steps 500 --live-plot

  # Medium model on a remote GPU, comparing GT-Full vs baseline
  %(prog)s --remote user@gpu --size medium --variant gt_full  --lambda-db 0.1 --max-steps 10000
  %(prog)s --remote user@gpu --size medium --variant baseline --lambda-db 0   --max-steps 10000

  # Large model with a custom learning rate
  %(prog)s --remote user@gpu --size large --lr 1e-4 --max-steps 20000

  # Resume a previous run for more steps
  %(prog)s --resume checkpoints --max-steps 20000
""",
        formatter_class=argparse.RawDescriptionHelpFormatter,
    )

    # -- Size preset --------------------------------------------------------
    size_group = parser.add_argument_group("model size preset")
    size_group.add_argument(
        "--size", type=str, default=None,
        choices=["tiny", "small", "medium", "large"],
        help="Named size preset. Sets d_model, n_heads, d_ff, n_layers, and "
             "transport_mlp_dim in one flag. Any explicit dimension flag "
             "overrides the corresponding preset value. "
             "Without --size the 'small' dimensions are used.")

    # -- Model architecture -------------------------------------------------
    model_group = parser.add_argument_group("model architecture")
    model_group.add_argument(
        "--variant", type=str, default="baseline",
        choices=["baseline", "gt_lite", "gt_full", "gt_moe"],
        help="Transformer variant. 'baseline' is a standard Transformer. "
             "'gt_lite' adds Conv1d geometric smoothing (Alg 9). "
             "'gt_full' adds learned geometric transport (Alg 8). "
             "'gt_moe' uses mixture-of-experts geometric routing (Alg 10). "
             "(default: baseline)")
    model_group.add_argument(
        "--d-model", type=int, default=None,
        help="Hidden dimension of the model. Must be divisible by n_heads. "
             "(default: from --size preset, or 96)")
    model_group.add_argument(
        "--n-heads", type=int, default=None,
        help="Number of attention heads. d_model must be divisible by this. "
             "(default: from --size preset, or 4)")
    model_group.add_argument(
        "--d-ff", type=int, default=None,
        help="Inner dimension of the feed-forward layers. "
             "Typically 4x d_model. "
             "(default: from --size preset, or 384)")
    model_group.add_argument(
        "--n-layers", type=int, default=None,
        help="Number of Transformer blocks. "
             "(default: from --size preset, or 4)")
    model_group.add_argument(
        "--max-seq-len", type=int, default=128,
        help="Maximum sequence length in tokens. Longer sequences use more "
             "memory but capture more context. (default: 128)")
    model_group.add_argument(
        "--vocab-size", type=int, default=10000,
        help="SentencePiece BPE vocabulary size. The tokenizer is trained "
             "on the fly; changing this retriggers data processing. "
             "(default: 10000)")
    model_group.add_argument(
        "--dropout-rate", type=float, default=0.1,
        help="Dropout rate applied during training. (default: 0.1)")

    # -- Variant-specific architecture --------------------------------------
    variant_group = parser.add_argument_group("variant-specific architecture")
    variant_group.add_argument(
        "--conv-alpha", type=float, default=0.2,
        help="GT-Lite: Conv1d smoothing alpha (Alg 9). (default: 0.2)")
    variant_group.add_argument(
        "--kernel-size", type=int, default=3,
        help="GT-Lite: Conv1d kernel size. (default: 3)")
    variant_group.add_argument(
        "--transport-rounds", type=int, default=2,
        help="GT-Full/MoE: number of geometric transport rounds (Alg 8). "
             "(default: 2)")
    variant_group.add_argument(
        "--transport-mlp-dim", type=int, default=None,
        help="GT-Full/MoE: transport MLP hidden dimension. "
             "(default: from --size preset, or d_model)")
    variant_group.add_argument(
        "--n-experts", type=int, default=4,
        help="GT-MoE: number of experts (Alg 10). (default: 4)")
    variant_group.add_argument(
        "--top-k-experts", type=int, default=2,
        help="GT-MoE: top-k experts per token. (default: 2)")

    # -- Training hyperparameters -------------------------------------------
    train_group = parser.add_argument_group("training hyperparameters")
    train_group.add_argument(
        "--lr", type=float, default=3e-4,
        help="Peak learning rate (AdamW). Warmup ramps linearly from 0 "
             "over the first 500 steps. (default: 3e-4)")
    train_group.add_argument(
        "--batch-size", type=int, default=32,
        help="Training batch size. Reduce if you hit OOM. (default: 32)")
    train_group.add_argument(
        "--max-steps", type=int, default=5000,
        help="Total training steps. Recommended: 5000 (small), "
             "10000 (medium), 20000 (large). (default: 5000)")
    train_group.add_argument(
        "--lambda-db", type=float, default=0.1,
        help="Weight of the Diagrammatic Backpropagation (commutator energy) "
             "penalty. Set to 0 to disable the geometric loss entirely -- "
             "useful as a baseline control. (default: 0.1)")
    train_group.add_argument(
        "--lambda-geom", type=float, default=0.05,
        help="Weight of the auxiliary geometric regularisation term. "
             "(default: 0.05)")
    train_group.add_argument(
        "--dataset", type=str, default="wikitext-103",
        choices=["wikitext-103", "ptb"],
        help="Training corpus. 'wikitext-103' (~100M tokens of Wikipedia) "
             "is recommended. 'ptb' (Penn Treebank, ~1M tokens) is smaller "
             "and trains faster but produces weaker models. "
             "(default: wikitext-103)")
    train_group.add_argument(
        "--weight-decay", type=float, default=0.01,
        help="AdamW weight decay coefficient. (default: 0.01)")
    train_group.add_argument(
        "--max-grad-norm", type=float, default=1.0,
        help="Maximum gradient norm for clipping. (default: 1.0)")
    train_group.add_argument(
        "--warmup-steps", type=int, default=500,
        help="Number of linear warmup steps. (default: 500)")
    train_group.add_argument(
        "--eval-every", type=int, default=250,
        help="Run validation every N steps. (default: 250)")
    train_group.add_argument(
        "--log-every", type=int, default=50,
        help="Log training metrics every N steps. (default: 50)")
    train_group.add_argument(
        "--seed", type=int, default=42,
        help="Random seed for reproducibility. (default: 42)")

    # -- Checkpointing & resuming -------------------------------------------
    ckpt_group = parser.add_argument_group("checkpointing")
    ckpt_group.add_argument(
        "--checkpoint-dir", type=str, default="checkpoints",
        help="Directory to save checkpoints (params, optimizer state, "
             "config, tokenizer, training history). (default: checkpoints)")
    ckpt_group.add_argument(
        "--run-name", type=str, default=None,
        help="Override the auto-generated checkpoint subdirectory name. "
             "By default a slug like 'medium-gt_full-a3f7c2' is derived "
             "from the size preset and model config hash.")
    ckpt_group.add_argument(
        "--resume", type=str, default=None, metavar="DIR",
        help="Path to a checkpoint directory to resume training from. "
             "Loads model weights, optimizer state, and step counter. "
             "Combine with --max-steps to extend training.")

    # -- Visualization ------------------------------------------------------
    viz_group = parser.add_argument_group("visualization")
    viz_group.add_argument(
        "--live-plot", action="store_true",
        help="Show a live matplotlib dashboard with training loss, "
             "validation perplexity, and commutator energy curves. "
             "Requires a display (not available over bare SSH).")

    # -- Remote training ----------------------------------------------------
    remote_group = parser.add_argument_group("remote training")
    remote_group.add_argument(
        "--stream-metrics", action="store_true",
        help="Emit training metrics as JSON lines to stdout. Used "
             "internally by --remote; rarely needed directly.")
    remote_group.add_argument(
        "--remote", type=str, default=None, metavar="HOST",
        help="Run training on a remote GPU host via SSH (e.g. "
             "user@hostname). Syncs source via rsync, runs training with "
             "--stream-metrics, streams the live dashboard locally, and "
             "pulls checkpoints back when done. The remote host needs "
             "Python 3.12+, CUDA drivers, and jax[cuda12].")

    args = parser.parse_args()

    # Resolve size preset: start from preset defaults, then layer on
    # explicit CLI flags (which are None when not provided).
    small = SIZE_PRESETS["small"]
    preset = apply_size_preset(args.size) if args.size else {}

    def _resolve(flag_val, preset_key):
        """Return explicit flag > preset > small-preset default."""
        if flag_val is not None:
            return flag_val
        return preset.get(preset_key, small[preset_key])

    args.d_model = _resolve(args.d_model, "d_model")
    args.n_heads = _resolve(args.n_heads, "n_heads")
    args.d_ff = _resolve(args.d_ff, "d_ff")
    args.n_layers = _resolve(args.n_layers, "n_layers")

    # Build transport_mlp_dim from preset or fall back to d_model
    if args.transport_mlp_dim is not None:
        transport_mlp_dim = args.transport_mlp_dim
    else:
        transport_mlp_dim = preset.get("transport_mlp_dim", args.d_model)

    model_config = ModelConfig(
        variant=args.variant,
        d_model=args.d_model,
        n_heads=args.n_heads,
        d_ff=args.d_ff,
        n_layers=args.n_layers,
        max_seq_len=args.max_seq_len,
        vocab_size=args.vocab_size,
        dropout_rate=args.dropout_rate,
        conv_alpha=args.conv_alpha,
        kernel_size=args.kernel_size,
        transport_rounds=args.transport_rounds,
        transport_mlp_dim=transport_mlp_dim,
        n_experts=args.n_experts,
        top_k_experts=args.top_k_experts,
    )

    # Compute checkpoint subdirectory from slug + config hash
    run_dir = args.run_name or model_config_slug(model_config, args.size)
    checkpoint_path = os.path.join(args.checkpoint_dir, run_dir)

    # --remote delegates to remote_train.py
    if args.remote:
        import subprocess
        scripts_dir = os.path.dirname(os.path.abspath(__file__))
        remote_cmd = [
            sys.executable, os.path.join(scripts_dir, "remote_train.py"),
            args.remote,
            "--checkpoint-dir", checkpoint_path,
            "--remote-checkpoint-dir", "checkpoints/" + run_dir,
        ]
        # Forward all training args (already resolved through preset)
        for flag, val in [
            ("--variant", args.variant),
            ("--d-model", str(args.d_model)),
            ("--n-heads", str(args.n_heads)),
            ("--d-ff", str(args.d_ff)),
            ("--n-layers", str(args.n_layers)),
            ("--max-seq-len", str(args.max_seq_len)),
            ("--vocab-size", str(args.vocab_size)),
            ("--dropout-rate", str(args.dropout_rate)),
            ("--conv-alpha", str(args.conv_alpha)),
            ("--kernel-size", str(args.kernel_size)),
            ("--transport-rounds", str(args.transport_rounds)),
            ("--transport-mlp-dim", str(transport_mlp_dim)),
            ("--n-experts", str(args.n_experts)),
            ("--top-k-experts", str(args.top_k_experts)),
            ("--lr", str(args.lr)),
            ("--weight-decay", str(args.weight_decay)),
            ("--max-grad-norm", str(args.max_grad_norm)),
            ("--batch-size", str(args.batch_size)),
            ("--max-steps", str(args.max_steps)),
            ("--warmup-steps", str(args.warmup_steps)),
            ("--eval-every", str(args.eval_every)),
            ("--log-every", str(args.log_every)),
            ("--lambda-db", str(args.lambda_db)),
            ("--lambda-geom", str(args.lambda_geom)),
            ("--dataset", args.dataset),
            ("--seed", str(args.seed)),
            ("--run-name", run_dir),
        ]:
            remote_cmd.extend([flag, val])
        if args.resume:
            remote_cmd.extend(["--resume", args.resume])

        sys.exit(subprocess.call(remote_cmd))

    train_config = TrainConfig(
        learning_rate=args.lr,
        weight_decay=args.weight_decay,
        max_grad_norm=args.max_grad_norm,
        batch_size=args.batch_size,
        max_steps=args.max_steps,
        warmup_steps=args.warmup_steps,
        eval_every=args.eval_every,
        log_every=args.log_every,
        lambda_db=args.lambda_db,
        lambda_geom=args.lambda_geom,
        dataset=args.dataset,
        seed=args.seed,
    )

    out = sys.stderr if args.stream_metrics else sys.stdout
    print(f"Checkpoint dir: {checkpoint_path}", file=out)
    print("Model config:", model_config, file=out)
    print("Train config:", train_config, file=out)

    train(
        model_config, train_config,
        checkpoint_dir=checkpoint_path,
        resume_from=args.resume,
        live_plot=args.live_plot,
        stream_metrics=args.stream_metrics,
    )


if __name__ == "__main__":
    main()
