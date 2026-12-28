---
title: "Jetson 上的 PyQt5 无法加载 xcb 插件，如何定位原因"
date: 2025-03-06
lastmod: 2026-12-27
draft: false
tags: ["PyQt5", "Jetson", "Qt"]
categories: ["编程开发"]
authors: ["chase"]
summary: "在 Jetson 上区分 PyQt5 xcb 插件缺依赖与显示授权错误，按本机、SSH 和无窗口场景验证最小界面。"
showToc: true
TocOpen: true
hidemeta: false
comments: false
description: "在 Jetson 上区分 PyQt5 xcb 插件缺依赖与显示授权错误，按本机、SSH 和无窗口场景验证最小界面。"
contentLanguage: "zh-CN"
reading_prerequisites: "Jetson、Python 环境与 Qt"
reading_focus: "对照本地和远程会话的显示权限、环境变量与 Qt 插件路径。"
related_posts:
  - "/posts/xcb/post_2"
  - "/posts/gui/qt/qt5"
---

同一个 PyQt5 窗口程序，在电脑上能打开，搬到 Jetson 上却连窗口都没出现。先从报错里分清程序卡在导入模块，还是创建窗口。

<!-- reading-guide -->

## 先看第一条错误，而不是最后一句提示

Jetson 上的 PyQt5 启动错误常见两类：

```text
qt.qpa.xcb: could not connect to display
qt.qpa.plugin: Could not load the Qt platform plugin "xcb" ... even though it was found.
```

第一行说明程序没能连上显示服务，先查当前会话的显示连接和授权。第二行里容易漏看的是 `even though it was found`，Qt 已经找到了插件文件，加载时还可能缺少依赖，或混用了多个 Qt 版本。

两种情况最后都可能出现“重新安装可能修复”的通用提示。定位时要保留前面的具体报错。

## 1. 确认运行环境

```bash
uname -m
printf 'DISPLAY=%s\nWAYLAND_DISPLAY=%s\n' "$DISPLAY" "$WAYLAND_DISPLAY"
python -c "import sys; from PyQt5.QtCore import QT_VERSION_STR, PYQT_VERSION_STR; print(sys.executable, QT_VERSION_STR, PYQT_VERSION_STR)"
QT_DEBUG_PLUGINS=1 python example.py
```

Jetson 的系统镜像、JetPack、ARM64 架构和 Qt 包来源要一起记录。不要将桌面 x86_64 环境的插件目录复制过来。

## 2. 根据场景选择显示方式

| 场景 | 应检查的条件 |
| --- | --- |
| Jetson 本机桌面 | 在已登录桌面的终端运行，检查真实 DISPLAY 与会话权限 |
| SSH 图形转发 | 客户端有 X server，服务端允许转发，使用 `ssh -X user@jetson` |
| 远程桌面 | 在远程桌面会话内部启动程序，使用该会话的显示变量 |
| 无窗口图片输出 | 评估 `offscreen` 或不依赖 Qt 的渲染后端 |

`export DISPLAY=:0` 只设置一个地址，不会创建 X server 或授予访问权限。不要使用 `xhost +` 关闭所有访问控制。若确需跨用户访问，应由显示会话拥有者按最小权限授权，并在完成后撤销。

SSH 转发不保证所有 OpenGL/EGL 应用都可用；遇到硬件加速需求，应单独验证渲染后端。

## 3. 插件存在但无法加载

从 `QT_DEBUG_PLUGINS` 输出找到实际的 `libqxcb.so`，再对这个可信文件运行 `ldd`。只针对报告的缺失库安装对应架构的软件包，避免盲目安装一串桌面依赖。

同时检查 `QT_PLUGIN_PATH`、`QT_QPA_PLATFORM_PLUGIN_PATH` 是否指向另一套 Qt。`qt5-default` 的包名不是跨 Ubuntu 版本通用的修复方案，系统 Qt 与 pip/Conda Qt 也不应混用插件。

## 4. 最小窗口验证

下载 [example.py](example.py) 或保存下列程序。它只依赖 PyQt5 和 Python 标准库。先观察平台名、窗口绘制和事件循环，把业务代码与通信线程留到下一步。

```python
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
```

本机桌面执行 `python example.py`，确认窗口可显示和关闭。无窗口任务可试：

```bash
QT_QPA_PLATFORM=offscreen python example.py
```

桌面上应看到深蓝底和金色矩形。默认等待读者关闭窗口。带 `--check` 或使用 `offscreen` 时，事件循环启动约 800 ms 后自动检查并退出。程序先记录是否已经收到 `paintEvent`，再抓取控件图像，避免把抓图本身触发的绘制算成先前已经显示。

退出码 2 表示没有按时完成绘制、抓图失败或两个采样点的颜色与预期不符。慢设备可以延长等待时间再试。检查不包含 Qt Quick、OpenGL、屏幕合成或真实输入事件。

参考：[Qt 插件部署与诊断](https://doc.qt.io/qt-6/deployment-plugins.html)。


## 相同的程序为什么在本机有窗口，远程却没有？ {#worked-case}

在 Jetson 的桌面终端和远程终端启动同一个最小窗口，记下解释器、平台插件的实际路径和显示会话。假设前两项相同，本机能显示，远程日志停在连接显示服务。

先明确窗口应该出现在开发机、设备桌面，还是根本无需显示。三种目标需要不同的会话条件。若只要一张结果图，可先在支持离屏输出的后端验证内容，单独记录交互窗口仍未验证。

把两次测试放进同一份记录。第一步走当前桌面入口，第二步只改变平台插件。

```bash
python example.py --check
QT_QPA_PLATFORM=offscreen python example.py --check
```

如果两次都打印 `painted True samples #19355c #f5b657`，说明控件内部能画出预期颜色。远程用户仍看不到窗口时，继续查桌面和转发路径。若只在第一步失败，先比较两次实际加载的插件和连接的显示服务。

在 Ubuntu 22.04 x86_64、Qt 5.15.3 的独立 Xvfb 和离屏环境中，上述两个颜色在 1 倍和 2 倍显示缩放下均通过。这次没有使用 Jetson 或远程显示转发。板端应重新记录系统镜像、架构和平台选择，可配合 [Qt 启动检查包](../../../xcb/post_2/#selected-plugin) 比较加载日志。

## 阅读自测与验收

<details class="blog-question">
<summary>1. Jetson 上能找到 libqxcb.so，为什么仍可能加载失败？</summary>

先确认报错进程实际选择了这份文件。再核对解释器、Qt 绑定、插件和依赖库的体系结构与版本，特别留意是否误用了开发机上的 x86_64 文件。即使插件自身架构正确，缺少传递依赖也会失败。

[回看平台插件的架构与依赖](#3-插件存在但无法加载)

</details>

<details class="blog-question">
<summary>2. 本机能打开窗口，远程会话设置了同一个 DISPLAY 却仍失败。两者还差什么？</summary>

`DISPLAY` 指定显示地址，能否访问还取决于会话和授权。需要交互窗口时，应从获准访问目标显示的会话验证。若只需导出图像，再确认所选离屏后端支持应用用到的绘制功能。

[回看不同显示场景的选择](#2-根据场景选择显示方式)

</details>

**动手验收** 从目标入口运行最小窗口或离屏示例，记录解释器、插件架构、实际依赖和显示会话，保存可见窗口或输出图像作为结果。
