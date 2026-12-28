"""Record Qt imports, platform choice and Linux process mappings in launch order."""
import argparse
import json
import os
from pathlib import Path
import sys


def mapped_libraries():
    maps = Path("/proc/self/maps")
    try:
        rows = maps.read_text(encoding="utf-8", errors="replace").splitlines()
    except OSError:
        return None
    selected = set()
    for row in rows:
        fields = row.split(None, 5)
        if len(fields) < 6:
            continue
        file = fields[-1]
        if "/libQt5" in file or "/platforms/libq" in file:
            selected.add(file)
    return sorted(selected)


def output(stage, **info):
    keys = ("QT_PLUGIN_PATH", "QT_QPA_PLATFORM_PLUGIN_PATH", "QT_QPA_PLATFORM")
    record = dict(stage=stage, environment={k: os.getenv(k) for k in keys},
                  mapped=mapped_libraries(), **info)
    print(json.dumps(record, ensure_ascii=False), flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--app", action="store_true", help="create a QApplication")
    parser.add_argument("--cv2", choices=("first", "last"), help="import OpenCV before or after PyQt5")
    args = parser.parse_args()

    def opencv():
        import cv2
        output("cv2", file=cv2.__file__, version=cv2.__version__)

    output("entry", executable=sys.executable)
    if args.cv2 == "first":
        opencv()
    from PyQt5 import QtCore, QtGui, QtWidgets
    output("binding", core=QtCore.__file__, gui=QtGui.__file__,
           pyqt=QtCore.PYQT_VERSION_STR, build=QtCore.QT_VERSION_STR,
           runtime=QtCore.qVersion(),
           configured=QtCore.QLibraryInfo.location(QtCore.QLibraryInfo.PluginsPath))
    if args.cv2 == "last":
        opencv()
    if args.app:
        app = QtWidgets.QApplication([sys.argv[0]])
        output("app", platform=app.platformName(), search=list(app.libraryPaths()))
        app.quit()


if __name__ == "__main__":
    main()
