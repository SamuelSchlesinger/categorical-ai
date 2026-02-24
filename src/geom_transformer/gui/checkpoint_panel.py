"""Browse checkpoint directories and load historical runs for comparison."""

import json
import os

from PySide6.QtWidgets import (
    QFormLayout, QGroupBox, QHBoxLayout, QLabel, QLineEdit, QListWidget,
    QPushButton, QSplitter, QVBoxLayout, QWidget,
)
from PySide6.QtCore import Qt

from geom_transformer.gui.monitor_panel import MonitorPanel


class CheckpointPanel(QWidget):

    def __init__(self, monitor_panel: MonitorPanel, parent=None):
        super().__init__(parent)
        self._monitor = monitor_panel
        self._checkpoint_dir = "checkpoints"
        self._selected_config: dict | None = None
        self._selected_history: list[dict] | None = None
        self._selected_slug: str | None = None

        layout = QVBoxLayout(self)

        # -- Dir selector --------------------------------------------------
        dir_row = QHBoxLayout()
        dir_row.addWidget(QLabel("Checkpoint dir:"))
        self._dir_edit = QLineEdit(self._checkpoint_dir)
        self._dir_edit.textChanged.connect(self._on_dir_changed)
        dir_row.addWidget(self._dir_edit)
        refresh_btn = QPushButton("Refresh")
        refresh_btn.clicked.connect(self.refresh)
        dir_row.addWidget(refresh_btn)
        layout.addLayout(dir_row)

        # -- Splitter: list left, detail right -----------------------------
        splitter = QSplitter(Qt.Orientation.Horizontal)

        self._list = QListWidget()
        self._list.currentTextChanged.connect(self._on_selection_changed)
        splitter.addWidget(self._list)

        detail_widget = QWidget()
        self._detail_layout = QVBoxLayout(detail_widget)
        self._detail_layout.setAlignment(Qt.AlignmentFlag.AlignTop)

        self._detail_group = QGroupBox("Details")
        self._detail_form = QFormLayout(self._detail_group)
        self._detail_layout.addWidget(self._detail_group)

        self._lbl_variant = QLabel("-")
        self._lbl_d_model = QLabel("-")
        self._lbl_n_layers = QLabel("-")
        self._lbl_n_heads = QLabel("-")
        self._lbl_vocab = QLabel("-")
        self._lbl_step = QLabel("-")
        self._lbl_history = QLabel("-")

        self._detail_form.addRow("variant", self._lbl_variant)
        self._detail_form.addRow("d_model", self._lbl_d_model)
        self._detail_form.addRow("n_layers", self._lbl_n_layers)
        self._detail_form.addRow("n_heads", self._lbl_n_heads)
        self._detail_form.addRow("vocab_size", self._lbl_vocab)
        self._detail_form.addRow("step", self._lbl_step)
        self._detail_form.addRow("history entries", self._lbl_history)

        splitter.addWidget(detail_widget)
        splitter.setStretchFactor(0, 1)
        splitter.setStretchFactor(1, 2)
        layout.addWidget(splitter)

        # -- Buttons -------------------------------------------------------
        btn_row = QHBoxLayout()
        self._load_btn = QPushButton("Load to Monitor")
        self._load_btn.setEnabled(False)
        self._load_btn.clicked.connect(self._load_to_monitor)
        btn_row.addWidget(self._load_btn)
        btn_row.addStretch()
        layout.addLayout(btn_row)

    # -- Public API --------------------------------------------------------

    def set_checkpoint_dir(self, path: str):
        self._dir_edit.setText(path)

    def refresh(self):
        self._list.clear()
        self._clear_detail()

        base = self._checkpoint_dir
        if not os.path.isdir(base):
            return

        for name in sorted(os.listdir(base)):
            subdir = os.path.join(base, name)
            if os.path.isfile(os.path.join(subdir, "config.json")):
                self._list.addItem(name)

    # -- Internals ---------------------------------------------------------

    def _on_dir_changed(self, text: str):
        self._checkpoint_dir = text

    def _on_selection_changed(self, slug: str):
        self._selected_slug = slug
        self._selected_config = None
        self._selected_history = None

        if not slug:
            self._clear_detail()
            return

        subdir = os.path.join(self._checkpoint_dir, slug)

        # Read config.json
        config_path = os.path.join(subdir, "config.json")
        try:
            with open(config_path) as f:
                cfg = json.load(f)
            self._selected_config = cfg
        except (OSError, json.JSONDecodeError):
            self._clear_detail()
            return

        self._lbl_variant.setText(cfg.get("variant", "-"))
        self._lbl_d_model.setText(str(cfg.get("d_model", "-")))
        self._lbl_n_layers.setText(str(cfg.get("n_layers", "-")))
        self._lbl_n_heads.setText(str(cfg.get("n_heads", "-")))
        self._lbl_vocab.setText(str(cfg.get("vocab_size", "-")))

        # Read train_state.json
        state_path = os.path.join(subdir, "train_state.json")
        try:
            with open(state_path) as f:
                state = json.load(f)
            self._lbl_step.setText(str(state.get("step", "-")))
            history = state.get("history", [])
            self._selected_history = history
            self._lbl_history.setText(str(len(history)))
        except (OSError, json.JSONDecodeError):
            self._lbl_step.setText("-")
            self._lbl_history.setText("-")

        self._load_btn.setEnabled(self._selected_history is not None
                                  and len(self._selected_history) > 0)

    def _clear_detail(self):
        for lbl in (self._lbl_variant, self._lbl_d_model, self._lbl_n_layers,
                    self._lbl_n_heads, self._lbl_vocab, self._lbl_step,
                    self._lbl_history):
            lbl.setText("-")
        self._load_btn.setEnabled(False)

    def _load_to_monitor(self):
        if self._selected_slug and self._selected_history:
            self._monitor.add_historical_run(
                self._selected_slug, self._selected_history)
