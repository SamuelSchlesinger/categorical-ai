"""QProcess wrapper that launches training as a subprocess and emits Qt signals.

The training script emits structured JSON lines via --stream-metrics.
This manager line-buffers stdout, parses each JSON object, and re-emits
typed signals that the GUI panels connect to.
"""

import json
import os
import sys

from PySide6.QtCore import QObject, QProcess, QTimer, Signal


class ProcessManager(QObject):
    """Manages a single training subprocess."""

    started = Signal(str)               # run_label
    train_metric = Signal(dict)         # {"type":"train", "step":..., ...}
    eval_metric = Signal(dict)          # {"type":"eval", "step":..., ...}
    log_line = Signal(str)              # stderr text
    status_changed = Signal(str)        # human-readable status
    finished = Signal(int, str)         # exit_code, run_label

    def __init__(self, parent=None):
        super().__init__(parent)
        self._process: QProcess | None = None
        self._run_label = ""
        self._line_buffer = b""
        self._kill_timer: QTimer | None = None

    def is_running(self) -> bool:
        return (self._process is not None
                and self._process.state() != QProcess.ProcessState.NotRunning)

    def launch(self, args: list[str], run_label: str, remote_host: str | None = None):
        """Start the training subprocess.

        Args:
            args: CLI arguments passed *after* the training script.
            run_label: Human-readable label for this run.
            remote_host: If set, run via ``remote_train.py`` on this SSH host.
        """
        if self.is_running():
            return

        self._run_label = run_label
        self._line_buffer = b""

        self._process = QProcess(self)
        self._process.setProcessChannelMode(QProcess.ProcessChannelMode.SeparateChannels)
        self._process.readyReadStandardOutput.connect(self._on_stdout)
        self._process.readyReadStandardError.connect(self._on_stderr)
        self._process.finished.connect(self._on_finished)

        scripts_dir = os.path.join(
            os.path.dirname(os.path.abspath(__file__)),
            os.pardir, os.pardir, os.pardir, "scripts",
        )

        if remote_host:
            script = os.path.normpath(os.path.join(scripts_dir, "remote_train.py"))
            full_args = [script, remote_host, "--stream-metrics"] + args
        else:
            script = os.path.normpath(os.path.join(scripts_dir, "run_training.py"))
            full_args = [script, "--stream-metrics"] + args

        self._process.start(sys.executable, full_args)

        self.started.emit(run_label)
        self.status_changed.emit(f"Training: {run_label}")

    def stop(self):
        """Gracefully stop the subprocess (SIGINT, then SIGKILL after 10s)."""
        if not self.is_running():
            return

        self.status_changed.emit(f"Stopping: {self._run_label}")

        # On Unix, QProcess.terminate() sends SIGTERM. We want SIGINT so the
        # training loop's signal handler saves a checkpoint.
        pid = self._process.processId()
        if pid:
            import signal
            try:
                os.kill(pid, signal.SIGINT)
            except OSError:
                self._process.terminate()
        else:
            self._process.terminate()

        # If still running after 10s, force kill (guard against double-stop)
        if self._kill_timer is not None:
            self._kill_timer.stop()
        self._kill_timer = QTimer(self)
        self._kill_timer.setSingleShot(True)
        self._kill_timer.setInterval(10_000)
        self._kill_timer.timeout.connect(self._force_kill)
        self._kill_timer.start()

    def _force_kill(self):
        if self.is_running():
            self._process.kill()

    # -- I/O callbacks -----------------------------------------------------

    def _on_stdout(self):
        """Line-buffer stdout and parse JSON metric lines."""
        data = self._process.readAllStandardOutput().data()
        self._line_buffer += data

        while b"\n" in self._line_buffer:
            line, self._line_buffer = self._line_buffer.split(b"\n", 1)
            text = line.decode("utf-8", errors="replace").strip()
            if not text:
                continue
            try:
                obj = json.loads(text)
            except json.JSONDecodeError:
                self.log_line.emit(text)
                continue

            event_type = obj.get("type")
            if event_type == "train":
                self.train_metric.emit(obj)
                step = obj.get("step", "?")
                self.status_changed.emit(
                    f"Training: {self._run_label} (step {step})")
            elif event_type == "eval":
                self.eval_metric.emit(obj)
            elif event_type == "done":
                self.status_changed.emit(f"Done: {self._run_label}")
            else:
                self.log_line.emit(text)

    def _on_stderr(self):
        data = self._process.readAllStandardError().data()
        for line in data.decode("utf-8", errors="replace").splitlines():
            stripped = line.strip()
            if stripped:
                self.log_line.emit(stripped)

    def _on_finished(self, exit_code, _exit_status):
        if self._kill_timer is not None:
            self._kill_timer.stop()
            self._kill_timer = None

        label = self._run_label
        if exit_code == 0:
            self.status_changed.emit("Idle")
        else:
            self.status_changed.emit(f"Exited ({exit_code}): {label}")

        self.finished.emit(exit_code, label)
