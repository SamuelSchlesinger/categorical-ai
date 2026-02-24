"""Training loop implementing Algorithm 7 (Diagrammatic Backpropagation).

Supports:
- Live matplotlib dashboard (--live-plot)
- Graceful Ctrl-C interrupt with checkpoint save
- Resume from a previous checkpoint (--resume)
"""

import json
import signal
import sys

import jax
import jax.numpy as jnp
import optax
from tqdm import tqdm

from geom_transformer.config import ModelConfig, TrainConfig
from geom_transformer.model import GeometricTransformerLM
from geom_transformer.losses.diagrammatic import diagrammatic_loss
from geom_transformer.data.lm_dataset import load_lm_data, batch_iterator
from geom_transformer.evaluate import evaluate
from geom_transformer.checkpoint import save_checkpoint, load_checkpoint


def create_optimizer(config: TrainConfig):
    """AdamW with linear warmup + cosine decay and gradient clipping."""
    decay_steps = max(config.max_steps, config.warmup_steps + 1)
    schedule = optax.warmup_cosine_decay_schedule(
        init_value=0.0,
        peak_value=config.learning_rate,
        warmup_steps=config.warmup_steps,
        decay_steps=decay_steps,
    )
    return optax.chain(
        optax.clip_by_global_norm(config.max_grad_norm),
        optax.adamw(learning_rate=schedule, weight_decay=config.weight_decay),
    )


def make_train_step(model, train_config):
    """Create a JIT-compiled train step function."""

    @jax.jit
    def train_step(params, opt_state, batch_inputs, batch_targets, step, rng):
        rng, dropout_rng = jax.random.split(rng)
        rngs = {"dropout": dropout_rng}

        def loss_fn(p):
            return diagrammatic_loss(
                model, p, batch_inputs, batch_targets,
                rngs, train_config, step,
            )

        (loss, metrics), grads = jax.value_and_grad(loss_fn, has_aux=True)(params)
        return loss, metrics, grads, rng

    return train_step


class LivePlotter:
    """Live matplotlib dashboard for training metrics."""

    def __init__(self, has_db):
        import matplotlib.pyplot as plt

        self.plt = plt
        self.has_db = has_db

        n_plots = 3 if has_db else 2
        self.fig, self.axes = plt.subplots(1, n_plots, figsize=(5 * n_plots, 4))
        if n_plots == 2:
            self.axes = list(self.axes)
        self.fig.suptitle("Geometric Transformer Training")

        self.steps = []
        self.task_losses = []
        self.total_losses = []
        self.db_energies = []
        self.val_steps = []
        self.val_ppls = []
        self.val_comms = []

        plt.ion()
        self.fig.show()

    def update(self, step, metrics):
        self.steps.append(step)
        self.task_losses.append(metrics["l_task"])
        self.total_losses.append(metrics["total"])
        if "l_db" in metrics:
            self.db_energies.append(metrics["l_db"])

        ax = self.axes[0]
        ax.clear()
        ax.plot(self.steps, self.task_losses, "b-", alpha=0.7, label="task loss")
        ax.plot(self.steps, self.total_losses, "r-", alpha=0.5, label="total loss")
        ax.set_xlabel("step")
        ax.set_ylabel("loss")
        ax.set_title("Training Loss")
        ax.legend(fontsize=8)

        if self.val_steps:
            ax = self.axes[1]
            ax.clear()
            ax.plot(self.val_steps, self.val_ppls, "g-o", markersize=3)
            ax.set_xlabel("step")
            ax.set_ylabel("perplexity")
            ax.set_title("Validation Perplexity")

        if self.has_db and self.db_energies:
            ax = self.axes[-1]
            ax.clear()
            ax.plot(self.steps[:len(self.db_energies)], self.db_energies,
                    "m-", alpha=0.7)
            if self.val_comms:
                ax.plot(self.val_steps, self.val_comms, "ko", markersize=4,
                        label="val commutator")
                ax.legend(fontsize=8)
            ax.set_xlabel("step")
            ax.set_ylabel("commutator energy")
            ax.set_title("Commutator Energy (Čech Obstruction)")

        self.fig.tight_layout()
        self.fig.canvas.draw_idle()
        self.fig.canvas.flush_events()

    def update_val(self, step, ppl, comm):
        self.val_steps.append(step)
        self.val_ppls.append(ppl)
        self.val_comms.append(comm)

    def close(self):
        self.plt.ioff()
        self.plt.close(self.fig)


def train(model_config: ModelConfig, train_config: TrainConfig,
          checkpoint_dir="checkpoints", resume_from=None, live_plot=False,
          stream_metrics=False):
    """Main training loop.

    Args:
        model_config: Model configuration.
        train_config: Training configuration.
        checkpoint_dir: Where to save checkpoints.
        resume_from: Path to checkpoint directory to resume from, or None.
        live_plot: If True, show a live matplotlib dashboard.
        stream_metrics: If True, emit JSON lines to stdout (for remote mode).

    Returns:
        params, history, model_config, word2idx, idx2word
    """
    def _log(msg):
        """Print to stderr in stream mode, stdout otherwise."""
        if stream_metrics:
            print(msg, file=sys.stderr, flush=True)
        else:
            print(msg)

    def _emit(event):
        """In stream mode, write a JSON line to stdout."""
        if stream_metrics:
            sys.stdout.write(json.dumps(event) + "\n")
            sys.stdout.flush()

    # Load data
    _log(f"Loading {train_config.dataset}...")
    train_inputs, train_targets, val_inputs, val_targets, word2idx, idx2word = (
        load_lm_data(
            dataset_name=train_config.dataset,
            max_vocab_size=model_config.vocab_size,
            seq_len=model_config.max_seq_len,
        )
    )
    _log(f"Train: {len(train_inputs)} sequences, Val: {len(val_inputs)} sequences")
    _log(f"Vocab size: {len(word2idx)}")

    model_config = ModelConfig(
        **{**model_config.__dict__, "vocab_size": len(word2idx)}
    )

    optimizer = create_optimizer(train_config)

    # Initialize or resume
    if resume_from is not None:
        _log(f"Resuming from {resume_from}...")
        (model, params, model_config, word2idx, idx2word,
         opt_state, start_step, history) = load_checkpoint(
            resume_from, load_opt_state=True, optimizer=optimizer,
        )
        if opt_state is None:
            _log("  No optimizer state found, reinitializing optimizer.")
            opt_state = optimizer.init(params)
        _log(f"  Resumed at step {start_step} with {len(history)} history entries.")
    else:
        model = GeometricTransformerLM(config=model_config)
        rng = jax.random.PRNGKey(train_config.seed)
        rng, init_rng, dropout_rng = jax.random.split(rng, 3)
        dummy_input = jnp.ones((1, model_config.max_seq_len), dtype=jnp.int32)
        params = model.init({"params": init_rng, "dropout": dropout_rng}, dummy_input)
        opt_state = optimizer.init(params)
        start_step = 0
        history = []

    n_params = sum(p.size for p in jax.tree.leaves(params))
    _log(f"Model variant: {model_config.variant}, params: {n_params:,}")

    # JIT-compiled train step
    train_step_fn = make_train_step(model, train_config)

    # Live plot
    plotter = None
    if live_plot:
        try:
            plotter = LivePlotter(has_db=train_config.lambda_db > 0)
            # Replay history into the plotter
            for entry in history:
                plotter.update(entry["step"], entry)
        except Exception as e:
            print(f"Could not start live plot ({e}), continuing without it.")
            plotter = None

    # Interrupt handling
    interrupted = False

    def _handle_interrupt(signum, frame):
        nonlocal interrupted
        if interrupted:
            # Second Ctrl-C: exit immediately
            raise KeyboardInterrupt
        interrupted = True
        print("\n\nInterrupted! Finishing current step and saving checkpoint...")

    original_handler = signal.getsignal(signal.SIGINT)
    signal.signal(signal.SIGINT, _handle_interrupt)

    rng = jax.random.PRNGKey(train_config.seed + start_step)
    step = start_step
    epoch = 0

    pbar = None if stream_metrics else tqdm(
        total=train_config.max_steps, initial=start_step, desc="Training",
    )

    try:
        while step < train_config.max_steps and not interrupted:
            epoch += 1
            batches = batch_iterator(
                train_inputs, train_targets,
                train_config.batch_size,
                rng=epoch,
            )

            for batch_inputs, batch_targets in batches:
                if step >= train_config.max_steps or interrupted:
                    break

                loss, metrics, grads, rng = train_step_fn(
                    params, opt_state, batch_inputs, batch_targets,
                    jnp.array(step, dtype=jnp.float32), rng,
                )

                updates, opt_state = optimizer.update(grads, opt_state, params)
                params = optax.apply_updates(params, updates)

                if step % train_config.log_every == 0:
                    log = {k: float(v) for k, v in metrics.items()}
                    log["step"] = step
                    history.append(log)

                    if pbar is not None:
                        desc = f"step {step} | loss {log['l_task']:.4f}"
                        if "l_db" in log:
                            desc += f" | db {log['l_db']:.4f}"
                        pbar.set_description(desc)

                    _emit({"type": "train", **log})

                    if plotter is not None:
                        try:
                            plotter.update(step, log)
                        except Exception:
                            pass

                if step > 0 and step % train_config.eval_every == 0:
                    val_ppl, val_comm = evaluate(
                        model, params, val_inputs, val_targets,
                        train_config.batch_size, model_config.max_seq_len,
                    )
                    _log(f"\n[Eval step {step}] val_ppl={val_ppl:.2f}, "
                         f"val_commutator={val_comm:.6f}")
                    _emit({"type": "eval", "step": step,
                           "val_ppl": val_ppl, "val_commutator": val_comm})
                    if plotter is not None:
                        try:
                            plotter.update_val(step, val_ppl, val_comm)
                        except Exception:
                            pass

                step += 1
                if pbar is not None:
                    pbar.update(1)

    finally:
        if pbar is not None:
            pbar.close()
        signal.signal(signal.SIGINT, original_handler)

        # Always save checkpoint at the end
        _log(f"\nSaving checkpoint to {checkpoint_dir}/ (step {step})...")
        save_checkpoint(
            checkpoint_dir, params, model_config, word2idx, idx2word,
            opt_state=opt_state, step=step, history=history,
        )
        _log("Checkpoint saved.")
        _emit({"type": "done", "step": step, "checkpoint_dir": checkpoint_dir})

        if plotter is not None:
            plotter.close()

    # Final eval (skip if interrupted early)
    if not interrupted:
        val_ppl, val_comm = evaluate(
            model, params, val_inputs, val_targets,
            train_config.batch_size, model_config.max_seq_len,
        )
        _log(f"\n[Final] val_ppl={val_ppl:.2f}, val_commutator={val_comm:.6f}")

    return params, history, model_config, word2idx, idx2word
