"""Remote training orchestrator.

Rsyncs the project to a remote host, runs training there with --stream-metrics,
reads JSON lines back over SSH, and displays a live matplotlib plot locally.
On completion or Ctrl-C, rsyncs the checkpoint back.
"""

import argparse
import json
import os
import signal
import subprocess
import sys


REMOTE_DIR = "~/categorical-ai"
LOCAL_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))


def rsync_to_remote(host, local_root, remote_dir):
    """Sync project source to the remote host."""
    print(f"Syncing project to {host}:{remote_dir} ...")
    cmd = [
        "rsync", "-az", "--delete",
        "--exclude", ".venv",
        "--exclude", "__pycache__",
        "--exclude", "*.egg-info",
        "--exclude", ".data_cache",
        "--exclude", "checkpoints",
        "--exclude", ".claude",
        "--exclude", ".pytest_cache",
        "--exclude", "book",
        "--exclude", "lectures",
        local_root + "/",
        f"{host}:{remote_dir}/",
    ]
    subprocess.run(cmd, check=True)
    print("  Sync complete.")


def rsync_checkpoint_back(host, remote_dir, local_checkpoint_dir, remote_checkpoint_dir):
    """Rsync the remote checkpoint directory back to local."""
    print(f"\nSyncing checkpoint from {host}:{remote_dir}/{remote_checkpoint_dir}/ ...")
    os.makedirs(local_checkpoint_dir, exist_ok=True)
    cmd = [
        "rsync", "-az",
        f"{host}:{remote_dir}/{remote_checkpoint_dir}/",
        local_checkpoint_dir + "/",
    ]
    result = subprocess.run(cmd)
    if result.returncode == 0:
        print(f"  Checkpoint saved to {local_checkpoint_dir}/")
    else:
        print(f"  Warning: rsync checkpoint returned code {result.returncode}")


def build_remote_command(remote_dir, args, passthrough_args):
    """Build the SSH command to run training remotely."""
    train_cmd = (
        f"cd {remote_dir} && "
        f".venv/bin/python scripts/run_training.py --stream-metrics"
    )

    # Forward all training arguments
    for arg in passthrough_args:
        train_cmd += f" {arg}"

    return train_cmd


def run_remote_training(host, remote_dir, train_cmd, has_db, local_checkpoint_dir,
                        remote_checkpoint_dir, stream_metrics=False):
    """SSH into remote, run training, read JSON metrics stream, plot locally.

    When *stream_metrics* is True, raw JSON events are re-emitted to stdout
    (for consumption by the GUI's ProcessManager) and human-readable logs go
    to stderr.  LivePlotter is skipped.
    """
    ssh_cmd = ["ssh", "-tt", host, train_cmd]

    out = sys.stderr if stream_metrics else sys.stdout

    print(f"Starting remote training on {host} ...", file=out)
    print(f"  Command: {train_cmd}", file=out)
    print(file=out)

    proc = subprocess.Popen(
        ssh_cmd,
        stdout=subprocess.PIPE,
        stderr=sys.stderr,
        bufsize=1,
    )

    # Set up live plotter (skip when streaming metrics for the GUI)
    plotter = None
    if not stream_metrics:
        from geom_transformer.train import LivePlotter
        try:
            plotter = LivePlotter(has_db=has_db)
        except Exception as e:
            print(f"Could not start live plot ({e}), will print metrics only.")

    # Handle Ctrl-C: send SIGINT to the remote process, then sync checkpoint
    interrupted = False

    def _handle_interrupt(signum, frame):
        nonlocal interrupted
        if interrupted:
            proc.kill()
            raise KeyboardInterrupt
        interrupted = True
        print("\n\nInterrupting remote training (sending signal)...", file=out)
        proc.send_signal(signal.SIGINT)

    signal.signal(signal.SIGINT, _handle_interrupt)

    try:
        for raw_line in proc.stdout:
            line = raw_line.decode("utf-8", errors="replace").strip()
            if not line:
                continue

            try:
                event = json.loads(line)
            except json.JSONDecodeError:
                # Not a JSON line -- print it as-is (stray output)
                print(line, file=out)
                continue

            # In stream-metrics mode, re-emit raw JSON for the GUI
            if stream_metrics:
                sys.stdout.write(json.dumps(event) + "\n")
                sys.stdout.flush()

            etype = event.get("type")

            if etype == "train":
                step = event["step"]
                l_task = event["l_task"]
                msg = f"  step {step:>5d} | loss {l_task:.4f}"
                if "l_db" in event:
                    msg += f" | db {event['l_db']:.4f}"
                print(msg, file=out)

                if plotter is not None:
                    try:
                        plotter.update(step, event)
                    except Exception:
                        pass

            elif etype == "eval":
                step = event["step"]
                val_ppl = event["val_ppl"]
                val_comm = event["val_commutator"]
                print(f"  [Eval step {step}] val_ppl={val_ppl:.2f}, "
                      f"val_commutator={val_comm:.6f}", file=out)

                if plotter is not None:
                    try:
                        plotter.update_val(step, val_ppl, val_comm)
                    except Exception:
                        pass

            elif etype == "done":
                print(f"\n  Remote training finished at step {event['step']}.",
                      file=out)

    except KeyboardInterrupt:
        pass
    finally:
        proc.wait()
        if plotter is not None:
            plotter.close()

    # Sync checkpoint back
    rsync_checkpoint_back(host, remote_dir, local_checkpoint_dir,
                          remote_checkpoint_dir)


def main():
    parser = argparse.ArgumentParser(
        description="Run GT training remotely with local live plot",
    )
    parser.add_argument("host", help="SSH host (e.g. samuel@desktop)")
    parser.add_argument("--remote-dir", default=REMOTE_DIR,
                        help="Project directory on remote host")
    parser.add_argument("--checkpoint-dir", default="checkpoints",
                        help="Local directory to sync checkpoint into")
    parser.add_argument("--remote-checkpoint-dir", default="checkpoints",
                        help="Checkpoint directory name on remote")
    parser.add_argument("--no-sync", action="store_true",
                        help="Skip initial rsync (code already on remote)")
    parser.add_argument("--stream-metrics", action="store_true",
                        help="Re-emit JSON metric events to stdout (for GUI)")

    # We parse known args and pass the rest through to run_training.py
    args, passthrough = parser.parse_known_args()

    # Detect whether --lambda-db is set in passthrough args
    has_db = False
    for i, a in enumerate(passthrough):
        if a == "--lambda-db" and i + 1 < len(passthrough):
            try:
                has_db = float(passthrough[i + 1]) > 0
            except ValueError:
                pass

    if not args.no_sync:
        rsync_to_remote(args.host, LOCAL_ROOT, args.remote_dir)

    # Re-install editable package on remote (in case source changed)
    print("Ensuring remote package is up to date...")
    subprocess.run([
        "ssh", args.host,
        f"cd {args.remote_dir} && .venv/bin/pip install -e . -q 2>&1 | tail -1",
    ], check=True)

    train_cmd = build_remote_command(
        args.remote_dir, args, passthrough,
    )

    run_remote_training(
        args.host, args.remote_dir, train_cmd, has_db,
        args.checkpoint_dir, args.remote_checkpoint_dir,
        stream_metrics=args.stream_metrics,
    )


if __name__ == "__main__":
    main()
