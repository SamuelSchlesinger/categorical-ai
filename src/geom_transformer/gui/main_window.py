"""Main application window with tabbed panels and a shared ProcessManager."""

from PySide6.QtWidgets import (
    QMainWindow, QMessageBox, QStatusBar, QTabWidget,
)

from geom_transformer.gui.process_manager import ProcessManager
from geom_transformer.gui.training_panel import TrainingPanel
from geom_transformer.gui.monitor_panel import MonitorPanel
from geom_transformer.gui.checkpoint_panel import CheckpointPanel


class MainWindow(QMainWindow):

    def __init__(self):
        super().__init__()
        self.setWindowTitle("Geometric Transformer")
        self.resize(1100, 700)

        # Shared subprocess manager
        self.process_manager = ProcessManager(self)

        # Tabs
        self.tabs = QTabWidget()
        self.setCentralWidget(self.tabs)

        self.monitor_panel = MonitorPanel(self.process_manager)
        self.training_panel = TrainingPanel(self.process_manager)
        self.checkpoint_panel = CheckpointPanel(self.monitor_panel)

        self.tabs.addTab(self.training_panel, "Training")
        self.tabs.addTab(self.monitor_panel, "Monitor")
        self.tabs.addTab(self.checkpoint_panel, "Checkpoints")

        # Sync checkpoint dir between panels
        self.training_panel.checkpoint_dir_changed.connect(
            self.checkpoint_panel.set_checkpoint_dir)

        # Auto-switch to Monitor when training starts
        self.process_manager.started.connect(self._on_training_started)

        # Auto-refresh checkpoints when training finishes
        self.process_manager.finished.connect(
            lambda _code, _label: self.checkpoint_panel.refresh())

        # Status bar
        status_bar = QStatusBar()
        self.setStatusBar(status_bar)
        status_bar.showMessage("Idle")
        self.process_manager.status_changed.connect(status_bar.showMessage)

    def _on_training_started(self, _label: str):
        self.tabs.setCurrentWidget(self.monitor_panel)

    def closeEvent(self, event):
        if self.process_manager.is_running():
            reply = QMessageBox.question(
                self, "Training in progress",
                "A training run is still active. Stop it and exit?",
                QMessageBox.StandardButton.Yes | QMessageBox.StandardButton.No,
                QMessageBox.StandardButton.No,
            )
            if reply == QMessageBox.StandardButton.No:
                event.ignore()
                return
            self.process_manager.stop()
        event.accept()
