"""CLI entry point for training the Geometric Transformer."""

import argparse
import os
import sys

from geom_transformer.config import ModelConfig, TrainConfig
from geom_transformer.train import train


def main():
    parser = argparse.ArgumentParser(description="Train Geometric Transformer LM")

    # Model args
    parser.add_argument("--variant", type=str, default="baseline",
                        choices=["baseline", "gt_lite", "gt_full", "gt_moe"])
    parser.add_argument("--d-model", type=int, default=96)
    parser.add_argument("--n-heads", type=int, default=4)
    parser.add_argument("--d-ff", type=int, default=384)
    parser.add_argument("--n-layers", type=int, default=4)
    parser.add_argument("--max-seq-len", type=int, default=128)
    parser.add_argument("--vocab-size", type=int, default=10000)

    # Training args
    parser.add_argument("--lr", type=float, default=3e-4)
    parser.add_argument("--batch-size", type=int, default=32)
    parser.add_argument("--max-steps", type=int, default=5000)
    parser.add_argument("--lambda-db", type=float, default=0.1)
    parser.add_argument("--lambda-geom", type=float, default=0.05)
    parser.add_argument("--dataset", type=str, default="wikitext-103",
                        choices=["wikitext-103", "ptb"])
    parser.add_argument("--seed", type=int, default=42)

    # Checkpoint / resume
    parser.add_argument("--checkpoint-dir", type=str, default="checkpoints",
                        help="Directory to save checkpoints")
    parser.add_argument("--resume", type=str, default=None,
                        help="Path to checkpoint directory to resume from")

    # Visualization
    parser.add_argument("--live-plot", action="store_true",
                        help="Show live matplotlib training dashboard")

    # Remote / streaming
    parser.add_argument("--stream-metrics", action="store_true",
                        help="Emit JSON lines to stdout (for remote mode)")
    parser.add_argument("--remote", type=str, default=None, metavar="HOST",
                        help="Run training on a remote host via SSH "
                             "(e.g. samuel@desktop)")

    args = parser.parse_args()

    # --remote delegates to remote_train.py
    if args.remote:
        import subprocess
        scripts_dir = os.path.dirname(os.path.abspath(__file__))
        remote_cmd = [
            sys.executable, os.path.join(scripts_dir, "remote_train.py"),
            args.remote,
            "--checkpoint-dir", args.checkpoint_dir,
        ]
        # Forward all training args
        for flag, val in [
            ("--variant", args.variant),
            ("--d-model", str(args.d_model)),
            ("--n-heads", str(args.n_heads)),
            ("--d-ff", str(args.d_ff)),
            ("--n-layers", str(args.n_layers)),
            ("--max-seq-len", str(args.max_seq_len)),
            ("--vocab-size", str(args.vocab_size)),
            ("--lr", str(args.lr)),
            ("--batch-size", str(args.batch_size)),
            ("--max-steps", str(args.max_steps)),
            ("--lambda-db", str(args.lambda_db)),
            ("--lambda-geom", str(args.lambda_geom)),
            ("--dataset", args.dataset),
            ("--seed", str(args.seed)),
        ]:
            remote_cmd.extend([flag, val])
        if args.resume:
            remote_cmd.extend(["--resume", args.resume])
        if args.checkpoint_dir != "checkpoints":
            remote_cmd.extend(["--checkpoint-dir", args.checkpoint_dir])

        sys.exit(subprocess.call(remote_cmd))

    model_config = ModelConfig(
        variant=args.variant,
        d_model=args.d_model,
        n_heads=args.n_heads,
        d_ff=args.d_ff,
        n_layers=args.n_layers,
        max_seq_len=args.max_seq_len,
        vocab_size=args.vocab_size,
    )

    train_config = TrainConfig(
        learning_rate=args.lr,
        batch_size=args.batch_size,
        max_steps=args.max_steps,
        lambda_db=args.lambda_db,
        lambda_geom=args.lambda_geom,
        dataset=args.dataset,
        seed=args.seed,
    )

    out = sys.stderr if args.stream_metrics else sys.stdout
    print("Model config:", model_config, file=out)
    print("Train config:", train_config, file=out)

    train(
        model_config, train_config,
        checkpoint_dir=args.checkpoint_dir,
        resume_from=args.resume,
        live_plot=args.live_plot,
        stream_metrics=args.stream_metrics,
    )


if __name__ == "__main__":
    main()
