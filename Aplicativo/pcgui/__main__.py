"""Entry point:  python -m pcgui [database.tdb]"""
import multiprocessing as mp
import os
import sys


def main():
    mp.freeze_support()
    from PySide6.QtWidgets import QApplication
    from .gui import settings as st
    from .gui.main_window import MainWindow
    app = QApplication(sys.argv)
    app.setApplicationName("pcgui")
    prefs = st.load()
    st.apply_appearance(prefs, app)          # before the window exists: no flash of the other theme
    tdb = sys.argv[1] if len(sys.argv) > 1 else (prefs.default_tdb if os.path.isfile(prefs.default_tdb or "") else None)
    w = MainWindow(tdb)
    if len(sys.argv) == 1 and prefs.reopen_last and prefs.recent and os.path.isdir(prefs.recent[0]):
        w.load_project(prefs.recent[0])      # Settings > Start-up: reopen the last project
    w.show()
    sys.exit(app.exec())


if __name__ == "__main__":
    main()
