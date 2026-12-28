import sys
from PyQt5 import QtCore, QtGui, QtWidgets


class Sample(QtWidgets.QWidget):
    painted = False

    def paintEvent(self, event):
        painter = QtGui.QPainter(self)
        painter.fillRect(self.rect(), QtGui.QColor("#19355c"))
        painter.fillRect(self.rect().adjusted(40, 24, -40, -24),
                         QtGui.QColor("#f5b657"))
        painter.end()
        self.painted = True


def main():
    app = QtWidgets.QApplication(sys.argv)
    window = Sample()
    window.setFixedSize(320, 120)
    window.setWindowTitle("Qt paint check")
    print("platform", app.platformName(), flush=True)

    def check():
        painted = window.painted  # grab 本身也可能触发绘制
        frame = window.grab().toImage()
        if frame.isNull():
            app.exit(2)
            return
        colors = [frame.pixelColor(x, y).name() for x, y in
                  [(0, 0), (frame.width() // 2, frame.height() // 2)]]
        print("painted", painted, "samples", *colors)
        passed = painted and colors == ["#19355c", "#f5b657"]
        window.close()
        app.exit(0 if passed else 2)

    window.show()
    if "--check" in sys.argv or app.platformName() == "offscreen":
        app.setQuitOnLastWindowClosed(False)
        QtCore.QTimer.singleShot(800, check)
    return app.exec_()


if __name__ == "__main__":
    sys.exit(main())
