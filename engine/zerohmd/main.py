"""Entrypoint for ZeroHMD Studio GUI application."""

from __future__ import annotations

import sys

from PySide6.QtWidgets import QApplication

from zerohmd.ui.studio_window import StudioMainWindow


def main() -> int:
    app = QApplication(sys.argv)
    app.setApplicationName("ZeroHMD Studio")
    win = StudioMainWindow()
    win.show()
    return app.exec()


if __name__ == "__main__":
    raise SystemExit(main())
