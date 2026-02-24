"""Entry point for the Geometric Transformer GUI."""

import sys

from PySide6.QtWidgets import QApplication

from geom_transformer.gui.main_window import MainWindow


def main():
    app = QApplication(sys.argv)
    app.setApplicationName("Geometric Transformer")
    window = MainWindow()
    window.show()
    sys.exit(app.exec())


if __name__ == "__main__":
    main()
