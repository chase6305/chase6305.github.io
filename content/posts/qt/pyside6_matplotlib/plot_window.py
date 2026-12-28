import sys
import math
from PySide6.QtCore import QTimer
from PySide6.QtWidgets import QApplication, QMainWindow
from matplotlib.backends.backend_qtagg import FigureCanvasQTAgg
from matplotlib.figure import Figure


class PlotWindow(QMainWindow):
    def __init__(self):
        super().__init__()
        self.setWindowTitle("Matplotlib + PySide6")
        self.canvas = FigureCanvasQTAgg(Figure(figsize=(6, 4), layout="constrained"))
        self.setCentralWidget(self.canvas)
        self.axes = self.canvas.figure.subplots()
        self.line, = self.axes.plot([], [])
        self.axes.set(xlabel="x", ylabel="sin(x + phase)")
        self.phase = 0.0
        self.update_plot()
        self.timer = QTimer(self)  # 随窗口销毁，不使用无父对象的临时定时器。
        self.timer.setInterval(100)
        self.timer.timeout.connect(self.update_plot)
        self.timer.start()

    def update_plot(self):
        xs = [i * 0.05 for i in range(126)]
        ys = [math.sin(x + self.phase) for x in xs]
        self.line.set_data(xs, ys)  # 复用同一条曲线，不在每次刷新时继续 plot。
        self.axes.relim()
        self.axes.autoscale_view()
        self.canvas.draw_idle()
        self.phase += 0.1

    def closeEvent(self, event):
        self.timer.stop()
        super().closeEvent(event)


if __name__ == "__main__":
    app = QApplication(sys.argv)
    window = PlotWindow()
    window.show()
    sys.exit(app.exec())
