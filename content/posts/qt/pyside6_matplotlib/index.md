---
title: "在 PySide6 窗口中嵌入 Matplotlib 并更新曲线"
date: 2025-08-04
lastmod: 2026-12-15
draft: false
tags: ["PySide6", "Matplotlib"]
categories: ["编程开发"]
authors: ["chase"]
summary: "区分 Matplotlib Agg 与 QtAgg，给出 PySide6 嵌入图表的完整窗口，并说明后端选择、线程与事件循环。"
showToc: true
TocOpen: true
hidemeta: false
comments: false
description: "区分 Matplotlib Agg 与 QtAgg，给出 PySide6 嵌入图表的完整窗口，并说明后端选择、线程与事件循环。"
contentLanguage: "zh-CN"
reading_prerequisites: "PySide6 信号槽与 Matplotlib"
reading_focus: "把耗时计算移到工作线程，让主线程接收结果并刷新画布。"
related_posts:
  - "/posts/gui/qt/pyside6"
  - "/posts/gui/qt/qt5"
---

同一组数据能保存成图片，嵌进 PySide6 窗口却无法刷新。保存图片只能验证静态绘图，窗口还依赖 Qt 事件循环与画布更新。

<!-- reading-guide -->

先记录 Matplotlib 和 PySide6 的实际版本、导入顺序以及程序选中的 Qt 绑定。如果窗口只在计算期间卡住，还要检查主线程是否一直在执行耗时任务。

## 1. 记录当前环境

```bash
python -m pip show matplotlib PySide6 PyQt5 PyQt6 toppra
python -m pip check
python -c "import sys, matplotlib; print(sys.executable); print(matplotlib.__version__)"
```

不要仅根据某篇旧教程推断第三方库要求 `matplotlib<3.0`。应查看正在使用的包版本与安装元数据。Matplotlib 2.2.3 与 PySide6 6.2 也不是本文建议的组合。

## 2. 仅保存图片：Agg

下载 [save_plot.py](save_plot.py)，在空目录中运行 `python save_plot.py`。先选后端，再导入 `pyplot`。脚本以独占模式创建输出文件，重复运行前需要另选文件名或目录。

```python
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

fig, ax = plt.subplots()
ax.plot([1, 2, 3], [4, 5, 6])
ax.set(xlabel="x", ylabel="y", title="Headless rendering")
try:
    with open("output.png", "xb") as stream:
        fig.savefig(stream, format="png", dpi=150, bbox_inches="tight")
finally:
    plt.close(fig)
```

Agg 不创建交互窗口，适合服务器批量出图；它不负责消除其他依赖问题。

## 3. 嵌入 Qt：使用 backend_qtagg

先导入所需的 Qt 绑定，再创建画布，避免环境中其他绑定先被选中。这里用 Matplotlib 3.10.9 的约束布局给刻度和轴标题留空间。缩小窗口后，检查左侧的 `sin(x + phase)` 和底部的 `x` 是否都完整可见。

```python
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
```

下载 [plot_window.py](plot_window.py)，在具有桌面显示权限的环境执行 `python plot_window.py`。需要缩放和平移工具栏时，可添加同一后端中的 `NavigationToolbar2QT`。[Matplotlib Qt 后端文档](https://matplotlib.org/stable/api/backend_qt_api.html)

曲线每 100 ms 请求一次重绘；`draw_idle()` 会等待 GUI 事件循环，必要时合并重绘，并不保证精确 10 FPS。关闭窗口会停止定时器；本示例不复用已经关闭的实例，需要再次打开时创建新窗口。持续自动缩放会影响手动缩放体验；实现交互浏览时应允许暂停刷新或固定坐标范围。

![PySide6 窗口实际截图，缩小画布后正弦曲线、横轴 x 和纵轴 sin(x + phase) 完整可见](plot-updated.png)

**怎样分辨数据更新和真正重绘？** 在 `update_plot()` 里统计数据更新次数，用 `window.canvas.mpl_connect("draw_event", 回调函数)` 单独统计完成绘制的次数。两者分别反映你提交了多少次新数据、画布完成了多少次绘制。窗口暴露或调整大小也可能引起绘制。

用 PySide6 6.8.3 和 Matplotlib 3.10.9，在虚拟 X11 会话里把界面缩放设为两倍，连续打开、更新并关闭三个窗口。每个窗口手动调用 `update_plot()` 50 次，再让事件循环继续运行。这次每个窗口包括初始化和定时器共更新 56 次，触发 7 次绘制。次数会随调度而变，复查时看下面三项。

- 更新前后 `window.line` 指向同一个对象，`len(window.axes.lines)` 始终为 1。
- 缩小窗口后两个轴标题和刻度仍在画布内。截图显示其中一次更新后的曲线。
- 关闭后 `window.timer.isActive()` 为 `False`，在新窗口更新期间，旧窗口的 `phase` 也保持不变。

## 4. 按症状排查

| 症状 | 优先检查 |
| --- | --- |
| 导入时出现 Qt 枚举或符号错误 | 实际导入的 Qt 绑定、版本及包来源 |
| 找不到 xcb 或无法连接 display | 显示会话与平台插件依赖 |
| 能保存图片但没有窗口 | 是否选择了 Agg、是否进入 Qt 事件循环 |
| 更新曲线时卡顿或崩溃 | 是否在主线程操作 GUI、是否重复创建 QApplication |

数据计算可以放在工作线程，界面和画布更新通过 Qt 信号交给主线程。修改依赖后重启 Python 进程，以免旧 Qt 动态库仍留在进程中。


## 每秒收到 100 批数据，画布也要重绘 100 次吗？ {#worked-case}

假设后台每 10 ms 发布一个完整快照，界面每 50 ms 刷新一次。若一秒内有 100 帧进入先进先出队列、界面只取走 20 帧，队列就会多出 80 帧，显示延迟会继续增长。

若只关心当前曲线，可让后台替换最新快照，界面线程在刷新时读取一份稳定副本并请求重绘。若每个采样点都要保存，把原始记录另行写出。用快照时间戳检查屏幕上的数据年龄，用记录条数检查存档完整性。

把两只时钟的零点对齐，假设同一时刻先采集、后刷新。看第 20 次刷新，也就是第 950 ms。先进先出队列交出第 20 份快照，它采于第 190 ms，显示的数据已落后 760 ms。若只读最新值，拿到的就是第 950 ms 那份。

再让界面晚 7 ms 启动。第 20 次刷新移到 957 ms，最新值来自 950 ms，落后 7 ms。真实界面还要加上事件等待、计算与绘制时间。要测读者实际看到的数据有多旧，可以在快照里带上单调时钟时间戳，到 `draw_event` 时记录这次绘制所用快照的年龄。该时间仍不包含显示器扫描输出。

## 阅读自测与验收

<details class="blog-question">
<summary>1. 关闭旧窗口再新建一个，绘图回调频率翻倍。该怎样定位残留的回调？</summary>

给每个窗口的回调记录窗口标识和时间戳。检查是否重复连接同一信号，以及关闭时有没有停止旧定时器。关闭窗口可能只隐藏它，所以示例在`closeEvent`里显式停止定时器。

[回看窗口和定时器的生命周期](#3-嵌入-qt使用-backend_qtagg)

</details>

<details class="blog-question">
<summary>2. 后台每秒生成 100 个快照，界面只能每秒画约 20 次，怎样防止曲线越画越旧？</summary>

如果界面只需最新状态，可合并待显示的快照，由 GUI 线程按刷新节奏取出稳定副本并更新画布。需要完整存档时另存全部采样，用快照时间戳检查显示延迟。

[回看线程和画布更新](#4-按症状排查)

</details>

**动手验收** 连续创建、更新和关闭三个窗口，核对回调只来自当前窗口。提高采集速率，分别记录界面显示延迟与存档条数，并检查关闭操作是否及时响应。
