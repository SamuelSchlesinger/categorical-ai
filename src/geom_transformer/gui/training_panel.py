"""Configuration form for launching training runs."""

from PySide6.QtCore import Signal
from PySide6.QtWidgets import (
    QComboBox, QDoubleSpinBox, QFileDialog, QFormLayout, QGroupBox,
    QHBoxLayout, QLabel, QLineEdit, QPushButton, QSpinBox, QVBoxLayout,
    QWidget,
)

from geom_transformer.config import ModelConfig, TrainConfig, SIZE_PRESETS, model_config_slug
from geom_transformer.gui.process_manager import ProcessManager


def _int_spin(value, lo=1, hi=999999):
    sb = QSpinBox()
    sb.setRange(lo, hi)
    sb.setValue(value)
    return sb


def _float_spin(value, lo=0.0, hi=1e6, decimals=6, step=0.01):
    sb = QDoubleSpinBox()
    sb.setRange(lo, hi)
    sb.setDecimals(decimals)
    sb.setSingleStep(step)
    sb.setValue(value)
    return sb


class TrainingPanel(QWidget):
    checkpoint_dir_changed = Signal(str)

    def __init__(self, process_manager: ProcessManager, parent=None):
        super().__init__(parent)
        self._pm = process_manager
        self._defaults = ModelConfig()
        self._train_defaults = TrainConfig()

        layout = QVBoxLayout(self)

        # -- Preset row ----------------------------------------------------
        preset_row = QHBoxLayout()
        preset_row.addWidget(QLabel("Size preset:"))
        self.size_combo = QComboBox()
        self.size_combo.addItems(["(custom)", "tiny", "small", "medium", "large"])
        self.size_combo.setCurrentText("(custom)")
        self.size_combo.currentTextChanged.connect(self._on_preset_changed)
        preset_row.addWidget(self.size_combo)

        preset_row.addWidget(QLabel("Variant:"))
        self.variant_combo = QComboBox()
        self.variant_combo.addItems(["baseline", "gt_lite", "gt_full", "gt_moe"])
        self.variant_combo.currentTextChanged.connect(self._on_variant_changed)
        preset_row.addWidget(self.variant_combo)
        preset_row.addStretch()
        layout.addLayout(preset_row)

        # -- Two-column form -----------------------------------------------
        columns = QHBoxLayout()

        # Left: model config
        model_box = QGroupBox("Model")
        ml = QFormLayout(model_box)
        self.d_model = _int_spin(self._defaults.d_model)
        self.n_heads = _int_spin(self._defaults.n_heads, lo=1, hi=64)
        self.d_ff = _int_spin(self._defaults.d_ff)
        self.n_layers = _int_spin(self._defaults.n_layers, lo=1, hi=64)
        self.max_seq_len = _int_spin(self._defaults.max_seq_len, lo=8, hi=4096)
        self.vocab_size = _int_spin(self._defaults.vocab_size, lo=100, hi=100000)
        self.dropout_rate = _float_spin(self._defaults.dropout_rate, hi=1.0, decimals=3, step=0.01)

        ml.addRow("d_model", self.d_model)
        ml.addRow("n_heads", self.n_heads)
        ml.addRow("d_ff", self.d_ff)
        ml.addRow("n_layers", self.n_layers)
        ml.addRow("max_seq_len", self.max_seq_len)
        ml.addRow("vocab_size", self.vocab_size)
        ml.addRow("dropout_rate", self.dropout_rate)

        # Variant-specific fields
        self.conv_alpha = _float_spin(self._defaults.conv_alpha, hi=1.0, decimals=3)
        self.kernel_size = _int_spin(self._defaults.kernel_size, lo=1, hi=31)
        self.transport_rounds = _int_spin(self._defaults.transport_rounds, lo=1, hi=16)
        self.transport_mlp_dim = _int_spin(self._defaults.transport_mlp_dim)
        self.n_experts = _int_spin(self._defaults.n_experts, lo=1, hi=64)
        self.top_k_experts = _int_spin(self._defaults.top_k_experts, lo=1, hi=64)

        ml.addRow("conv_alpha", self.conv_alpha)
        ml.addRow("kernel_size", self.kernel_size)
        ml.addRow("transport_rounds", self.transport_rounds)
        ml.addRow("transport_mlp_dim", self.transport_mlp_dim)
        ml.addRow("n_experts", self.n_experts)
        ml.addRow("top_k_experts", self.top_k_experts)

        columns.addWidget(model_box)

        # Right: training config
        train_box = QGroupBox("Training")
        tl = QFormLayout(train_box)
        self.lr = _float_spin(self._train_defaults.learning_rate, hi=1.0, decimals=6, step=0.0001)
        self.weight_decay = _float_spin(self._train_defaults.weight_decay, hi=1.0, decimals=4)
        self.max_grad_norm = _float_spin(self._train_defaults.max_grad_norm, hi=100.0, decimals=2)
        self.batch_size = _int_spin(self._train_defaults.batch_size, lo=1, hi=4096)
        self.max_steps = _int_spin(self._train_defaults.max_steps, lo=1)
        self.warmup_steps = _int_spin(self._train_defaults.warmup_steps, lo=0)
        self.eval_every = _int_spin(self._train_defaults.eval_every, lo=1)
        self.log_every = _int_spin(self._train_defaults.log_every, lo=1)
        self.seed = _int_spin(self._train_defaults.seed, lo=0)
        self.lambda_db = _float_spin(self._train_defaults.lambda_db, hi=10.0, decimals=4)
        self.lambda_geom = _float_spin(self._train_defaults.lambda_geom, hi=10.0, decimals=4)
        self.dataset_combo = QComboBox()
        self.dataset_combo.addItems(["wikitext-103"])

        tl.addRow("learning_rate", self.lr)
        tl.addRow("weight_decay", self.weight_decay)
        tl.addRow("max_grad_norm", self.max_grad_norm)
        tl.addRow("batch_size", self.batch_size)
        tl.addRow("max_steps", self.max_steps)
        tl.addRow("warmup_steps", self.warmup_steps)
        tl.addRow("eval_every", self.eval_every)
        tl.addRow("log_every", self.log_every)
        tl.addRow("seed", self.seed)
        tl.addRow("lambda_db", self.lambda_db)
        tl.addRow("lambda_geom", self.lambda_geom)
        tl.addRow("dataset", self.dataset_combo)

        columns.addWidget(train_box)
        layout.addLayout(columns)

        # -- Checkpoint / resume row ---------------------------------------
        ckpt_row = QHBoxLayout()
        ckpt_row.addWidget(QLabel("Checkpoint dir:"))
        self.checkpoint_dir = QLineEdit("checkpoints")
        self.checkpoint_dir.textChanged.connect(self.checkpoint_dir_changed.emit)
        ckpt_row.addWidget(self.checkpoint_dir)

        ckpt_row.addWidget(QLabel("Run name:"))
        self.run_name = QLineEdit()
        self.run_name.setPlaceholderText("(auto-generated slug)")
        ckpt_row.addWidget(self.run_name)
        layout.addLayout(ckpt_row)

        resume_row = QHBoxLayout()
        resume_row.addWidget(QLabel("Resume from:"))
        self.resume_path = QLineEdit()
        self.resume_path.setPlaceholderText("(none)")
        resume_row.addWidget(self.resume_path)
        browse_btn = QPushButton("Browse...")
        browse_btn.clicked.connect(self._browse_resume)
        resume_row.addWidget(browse_btn)
        layout.addLayout(resume_row)

        remote_row = QHBoxLayout()
        remote_row.addWidget(QLabel("Remote host:"))
        self.remote_host = QLineEdit()
        self.remote_host.setPlaceholderText("(local)")
        remote_row.addWidget(self.remote_host)
        layout.addLayout(remote_row)

        # -- Buttons -------------------------------------------------------
        btn_row = QHBoxLayout()
        self.launch_btn = QPushButton("Launch")
        self.launch_btn.clicked.connect(self._launch)
        btn_row.addWidget(self.launch_btn)

        self.stop_btn = QPushButton("Stop")
        self.stop_btn.setEnabled(False)
        self.stop_btn.clicked.connect(self._pm.stop)
        btn_row.addWidget(self.stop_btn)
        btn_row.addStretch()
        layout.addLayout(btn_row)

        # Wire process state
        self._pm.started.connect(lambda _: self._set_running(True))
        self._pm.finished.connect(lambda _code, _label: self._set_running(False))

        # Initialise variant-specific field states
        self._on_variant_changed(self.variant_combo.currentText())

    # -- Callbacks ---------------------------------------------------------

    def _on_preset_changed(self, name: str):
        if name == "(custom)":
            return
        preset = SIZE_PRESETS[name]
        self.d_model.setValue(preset["d_model"])
        self.n_heads.setValue(preset["n_heads"])
        self.d_ff.setValue(preset["d_ff"])
        self.n_layers.setValue(preset["n_layers"])
        self.transport_mlp_dim.setValue(preset["transport_mlp_dim"])

    def _on_variant_changed(self, variant: str):
        is_lite = variant == "gt_lite"
        is_full = variant in ("gt_full", "gt_moe")
        is_moe = variant == "gt_moe"

        self.conv_alpha.setEnabled(is_lite)
        self.kernel_size.setEnabled(is_lite)
        self.transport_rounds.setEnabled(is_full)
        self.transport_mlp_dim.setEnabled(is_full)
        self.n_experts.setEnabled(is_moe)
        self.top_k_experts.setEnabled(is_moe)

    def _browse_resume(self):
        path = QFileDialog.getExistingDirectory(self, "Select checkpoint directory")
        if path:
            self.resume_path.setText(path)

    def _set_running(self, running: bool):
        self.launch_btn.setEnabled(not running)
        self.stop_btn.setEnabled(running)

    def _build_model_config(self) -> ModelConfig:
        return ModelConfig(
            vocab_size=self.vocab_size.value(),
            d_model=self.d_model.value(),
            n_heads=self.n_heads.value(),
            d_ff=self.d_ff.value(),
            n_layers=self.n_layers.value(),
            max_seq_len=self.max_seq_len.value(),
            dropout_rate=self.dropout_rate.value(),
            variant=self.variant_combo.currentText(),
            conv_alpha=self.conv_alpha.value(),
            kernel_size=self.kernel_size.value(),
            transport_rounds=self.transport_rounds.value(),
            transport_mlp_dim=self.transport_mlp_dim.value(),
            n_experts=self.n_experts.value(),
            top_k_experts=self.top_k_experts.value(),
        )

    def _launch(self):
        if self._pm.is_running():
            return

        mc = self._build_model_config()
        size_name = self.size_combo.currentText()
        if size_name == "(custom)":
            size_name = None

        run_label = self.run_name.text().strip() or model_config_slug(mc, size_name)
        remote = self.remote_host.text().strip() or None

        args: list[str] = []

        if size_name:
            args += ["--size", size_name]

        args += [
            "--variant", mc.variant,
            "--d-model", str(mc.d_model),
            "--n-heads", str(mc.n_heads),
            "--d-ff", str(mc.d_ff),
            "--n-layers", str(mc.n_layers),
            "--max-seq-len", str(mc.max_seq_len),
            "--vocab-size", str(mc.vocab_size),
            "--dropout-rate", str(mc.dropout_rate),
            "--conv-alpha", str(mc.conv_alpha),
            "--kernel-size", str(mc.kernel_size),
            "--transport-rounds", str(mc.transport_rounds),
            "--transport-mlp-dim", str(mc.transport_mlp_dim),
            "--n-experts", str(mc.n_experts),
            "--top-k-experts", str(mc.top_k_experts),
            "--lr", str(self.lr.value()),
            "--weight-decay", str(self.weight_decay.value()),
            "--max-grad-norm", str(self.max_grad_norm.value()),
            "--batch-size", str(self.batch_size.value()),
            "--max-steps", str(self.max_steps.value()),
            "--warmup-steps", str(self.warmup_steps.value()),
            "--eval-every", str(self.eval_every.value()),
            "--log-every", str(self.log_every.value()),
            "--lambda-db", str(self.lambda_db.value()),
            "--lambda-geom", str(self.lambda_geom.value()),
            "--dataset", self.dataset_combo.currentText(),
            "--seed", str(self.seed.value()),
        ]

        ckpt_dir = self.checkpoint_dir.text()
        if remote:
            # remote_train.py uses --checkpoint-dir for local rsync destination
            # and --remote-checkpoint-dir for the path on the remote host
            ckpt_path = f"{ckpt_dir}/{run_label}"
            args += [
                "--checkpoint-dir", ckpt_path,
                "--remote-checkpoint-dir", f"checkpoints/{run_label}",
                "--run-name", run_label,
            ]
        else:
            args += [
                "--checkpoint-dir", ckpt_dir,
                "--run-name", run_label,
            ]

        resume = self.resume_path.text().strip()
        if resume:
            args += ["--resume", resume]

        self._pm.launch(args, run_label, remote_host=remote)
