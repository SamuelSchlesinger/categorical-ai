"""Live training charts and log output."""

from dataclasses import dataclass, field

from matplotlib.backends.backend_qtagg import FigureCanvasQTAgg
from matplotlib.figure import Figure

from PySide6.QtWidgets import (
    QHBoxLayout, QPlainTextEdit, QPushButton, QSplitter, QVBoxLayout, QWidget,
)
from PySide6.QtCore import Qt

from geom_transformer.gui.process_manager import ProcessManager


@dataclass
class RunData:
    """Accumulated metrics for a single run."""
    steps: list[int] = field(default_factory=list)
    task_losses: list[float] = field(default_factory=list)
    total_losses: list[float] = field(default_factory=list)
    db_energies: list[float] = field(default_factory=list)
    val_steps: list[int] = field(default_factory=list)
    val_ppls: list[float] = field(default_factory=list)
    val_comms: list[float] = field(default_factory=list)
    is_historical: bool = False


class MonitorPanel(QWidget):

    def __init__(self, process_manager: ProcessManager, parent=None):
        super().__init__(parent)
        self._pm = process_manager
        self._runs: dict[str, RunData] = {}
        self._active_label: str | None = None

        layout = QVBoxLayout(self)

        # -- Matplotlib canvases -------------------------------------------
        self._fig = Figure(figsize=(12, 3.5), tight_layout=True)
        self._ax_loss = self._fig.add_subplot(1, 3, 1)
        self._ax_ppl = self._fig.add_subplot(1, 3, 2)
        self._ax_comm = self._fig.add_subplot(1, 3, 3)
        self._canvas = FigureCanvasQTAgg(self._fig)

        # -- Log view + clear button ---------------------------------------
        log_widget = QWidget()
        log_layout = QVBoxLayout(log_widget)
        log_layout.setContentsMargins(0, 0, 0, 0)

        btn_row = QHBoxLayout()
        clear_btn = QPushButton("Clear")
        clear_btn.clicked.connect(self.clear)
        btn_row.addWidget(clear_btn)
        btn_row.addStretch()
        log_layout.addLayout(btn_row)

        self._log_view = QPlainTextEdit()
        self._log_view.setReadOnly(True)
        self._log_view.setMaximumBlockCount(5000)
        log_layout.addWidget(self._log_view)

        # -- Splitter: charts above, log below -----------------------------
        splitter = QSplitter(Qt.Orientation.Vertical)
        splitter.addWidget(self._canvas)
        splitter.addWidget(log_widget)
        splitter.setStretchFactor(0, 3)
        splitter.setStretchFactor(1, 1)
        layout.addWidget(splitter)

        # -- Wire signals --------------------------------------------------
        self._pm.train_metric.connect(self._on_train_metric)
        self._pm.eval_metric.connect(self._on_eval_metric)
        self._pm.log_line.connect(self._on_log_line)
        self._pm.started.connect(self._on_started)

    # -- Public API --------------------------------------------------------

    def add_historical_run(self, label: str, history: list[dict]):
        """Overlay a past run's training history onto the charts."""
        rd = RunData(is_historical=True)
        for entry in history:
            rd.steps.append(entry.get("step", 0))
            rd.task_losses.append(entry.get("l_task", 0.0))
            rd.total_losses.append(entry.get("total", 0.0))
            if "l_db" in entry:
                rd.db_energies.append(entry["l_db"])
        self._runs[label] = rd
        self._redraw()

    def clear(self):
        """Remove all series and clear the log."""
        self._runs.clear()
        self._active_label = None
        self._log_view.clear()
        self._redraw()

    # -- Signal handlers ---------------------------------------------------

    def _on_started(self, label: str):
        self._active_label = label
        if label not in self._runs:
            self._runs[label] = RunData()

    def _on_train_metric(self, m: dict):
        label = self._active_label
        if label is None:
            return
        rd = self._runs.setdefault(label, RunData())
        rd.steps.append(m.get("step", 0))
        rd.task_losses.append(m.get("l_task", 0.0))
        rd.total_losses.append(m.get("total", 0.0))
        if "l_db" in m:
            rd.db_energies.append(m["l_db"])
        self._redraw()

    def _on_eval_metric(self, m: dict):
        label = self._active_label
        if label is None:
            return
        rd = self._runs.setdefault(label, RunData())
        rd.val_steps.append(m.get("step", 0))
        rd.val_ppls.append(m.get("val_ppl", 0.0))
        rd.val_comms.append(m.get("val_commutator", 0.0))
        self._redraw()

    def _on_log_line(self, text: str):
        self._log_view.appendPlainText(text)

    # -- Drawing -----------------------------------------------------------

    _COLORS = ["tab:blue", "tab:orange", "tab:green", "tab:red",
               "tab:purple", "tab:brown", "tab:pink", "tab:gray"]

    def _redraw(self):
        for ax in (self._ax_loss, self._ax_ppl, self._ax_comm):
            ax.clear()

        for idx, (label, rd) in enumerate(self._runs.items()):
            color = self._COLORS[idx % len(self._COLORS)]
            alpha = 0.4 if rd.is_historical else 0.9

            # Loss
            if rd.steps:
                self._ax_loss.plot(
                    rd.steps, rd.task_losses,
                    color=color, alpha=alpha, label=label)

            # Perplexity
            if rd.val_steps:
                self._ax_ppl.plot(
                    rd.val_steps, rd.val_ppls,
                    color=color, alpha=alpha, marker="o", markersize=3,
                    label=label)

            # Commutator energy
            if rd.db_energies:
                self._ax_comm.plot(
                    rd.steps[:len(rd.db_energies)], rd.db_energies,
                    color=color, alpha=alpha, label=label)
            if rd.val_comms:
                self._ax_comm.plot(
                    rd.val_steps, rd.val_comms,
                    color=color, alpha=max(alpha - 0.2, 0.2),
                    marker="s", markersize=3, linestyle="none")

        self._ax_loss.set_xlabel("step")
        self._ax_loss.set_ylabel("loss")
        self._ax_loss.set_title("Training Loss")
        if self._ax_loss.get_legend_handles_labels()[1]:
            self._ax_loss.legend(fontsize=7)

        self._ax_ppl.set_xlabel("step")
        self._ax_ppl.set_ylabel("perplexity")
        self._ax_ppl.set_title("Validation Perplexity")
        if self._ax_ppl.get_legend_handles_labels()[1]:
            self._ax_ppl.legend(fontsize=7)

        self._ax_comm.set_xlabel("step")
        self._ax_comm.set_ylabel("commutator energy")
        self._ax_comm.set_title("Commutator Energy")
        if self._ax_comm.get_legend_handles_labels()[1]:
            self._ax_comm.legend(fontsize=7)

        self._canvas.draw_idle()
