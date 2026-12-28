---
title: "用 PySide6 把 .ui 文件转换为 Python 界面类"
date: 2022-07-01
lastmod: 2026-12-27
draft: false
tags: ["PySide6", "Qt", "Python"]
categories: ["编程开发"]
authors: ["chase"]
summary: "将 Qt UI 文件转换为 PySide6 界面类，分离生成代码和业务逻辑，并解释 Unicode 转义与真正国际化的区别。"
showToc: true
TocOpen: true
hidemeta: false
comments: false
description: "将 Qt UI 文件转换为 PySide6 界面类，分离生成代码和业务逻辑，并解释 Unicode 转义与真正国际化的区别。"
contentLanguage: "zh-CN"
reading_prerequisites: "Python 模块与 Qt Designer"
reading_focus: "沿界面文件、生成类和信号连接追踪一次按钮改名。"
related_posts:
  - "/posts/qt/pyside6_matplotlib"
  - "/posts/unicode"
---

在设计器里改了按钮名，运行程序后为什么还在找旧按钮？

<!-- reading-guide -->

## UI 文件与业务代码分开维护

沿着三个文件依次查。Qt Designer 或 Qt Creator 把控件名称保存在 `.ui` 文件里，`pyside6-uic` 把它转换成 Python 类，业务代码再导入这个类并连接信号。

控件改名后，重新生成界面类，并同步检查业务代码里的引用。直接修改生成文件，下次转换就会覆盖修改。

![在设计器中编辑机器人设置对话框](robot_dialog_ui.png)

## 1. 使用同一 PySide6 环境转换

下载 [最小对话框工程](robot-dialog.zip)，解压后进入含 `main.py` 的目录。包内保留设计文件和业务代码，生成类由你本地的 `pyside6-uic` 生成。也可以只下载 [两控件 UI 文件](robot-dialog.ui)，保存为 `UI/robot-dialog.ui` 并新建空的 `UI/__init__.py`。下图的目录树展示转换后的结果。

```text
demo/
├── main.py
└── UI/
    ├── __init__.py
    ├── robot-dialog.ui
    └── robot_dialog.py  # 由下一步命令生成
```

在 `demo` 目录中运行：

```bash
python -m pip show PySide6
command -v pyside6-uic
pyside6-uic UI/robot-dialog.ui -o UI/robot_dialog.py
```

确认目标 `UI` 目录已存在，并且 `pyside6-uic` 来自运行程序所用的环境。不要用 PyQt5 的转换工具生成代码后再按 PySide6 导入。

![由 UI 文件生成的 Python 界面类](robot_dialog_py.png)

## 2. 在业务文件中实例化

保存为 `main.py`。本文 UI 的类名为 `Ui_Dialog`、基类为 `QDialog`，控件名为 `applyButton` 和 `statusLabel`；换用自己的 UI 时，需要同时核对这些名称。

```python
import sys
from PySide6.QtCore import Slot
from PySide6.QtWidgets import QApplication, QDialog
from UI.robot_dialog import Ui_Dialog


class RobotDialog(QDialog):
    def __init__(self):
        super().__init__()
        self.ui = Ui_Dialog()
        self.ui.setupUi(self)
        self.applied_count = 0
        self.ui.applyButton.clicked.connect(self.apply_settings)

    @Slot()
    def apply_settings(self):
        self.applied_count += 1
        self.ui.statusLabel.setText(f"已应用 {self.applied_count} 次")


if __name__ == "__main__":
    app = QApplication(sys.argv)
    window = RobotDialog()
    window.show()
    sys.exit(app.exec())
```

执行 `python main.py`，连续点击两次“应用设置”，应显示“已应用 2 次”。修改 `.ui` 的窗口标题并重新转换，业务类不需要改动；再次启动后，按钮仍应正常计数。每次启动计数重新从零开始，并不持久化设置。

![从压缩包内 UI 文件生成的对话框，点击两次后，标签显示已应用 2 次，下方保留应用设置按钮](dialog-applied.png)

这是用 PySide6 6.8.3 重新生成后，在虚拟 X11 会话里截取的窗口内容。如果按一下就显示“已应用 2 次”，先在 `apply_settings()` 首行加断点。若同一次点击进了两回，核对是不是在初始化和显示窗口时各连了一次信号。

有图标等 Qt 资源时，还需要使用 `pyside6-rcc` 处理对应 `.qrc` 文件，并确认生成模块的导入路径。无桌面 CI 可用 `QT_QPA_PLATFORM=offscreen` 验证控件创建和信号，但这不能代替桌面平台插件、字体和实际显示的测试。

## 3. Unicode 转义不等于国际化失败

源码中的 `"\u673a\u5668\u4eba"` 和 `"机器人"` 表示同一个 Python 字符串，无需通过 `ascii2uni` 重写生成文件。历史截图中的差异只是源码显示方式：

![Unicode 字符在源码中直接显示的历史截图](robot_dialog_py_unit.png)

真正的多语言国际化需要 Qt 的翻译提取、翻译文件与 `QTranslator` 工作流；改变字符串转义形式不会生成翻译。验收时检查窗口实际显示、信号连接和重新生成后业务逻辑是否保持。

参考：[Qt for Python：使用 UI 文件](https://doc.qt.io/qtforpython-6/tutorials/basictutorial/uifiles.html)。


## 按钮改名后，错误会出现在哪一层？ {#worked-case}

设计器中把对象名从 `saveButton` 改成 `applyButton`，但按钮上显示的文字仍是“保存”。重新生成界面类后，原来的信号连接还在访问 `saveButton`，窗口可能在初始化时就报属性错误。

先在生成文件里确认新属性，再改业务层的连接。最后从原始界面文件重新生成一次，打开窗口并点击按钮，检查回调恰好触发一次。这样既能发现旧名称，也能查出重复连接。

## 阅读自测与验收

<details class="blog-question">
<summary>1. 修改一次布局后重新生成界面，保存按钮的业务逻辑全没了。代码应该搬到哪里？</summary>

让生成文件只描述界面。在独立的业务类里创建界面对象，调用 `setupUi` 后再连接按钮和处理函数。这样下一次生成可以覆盖界面定义，业务逻辑仍由自己的模块维护。

[回看界面生成文件与业务类的分工](#ui-文件与业务代码分开维护)

</details>

<details class="blog-question">
<summary>2. 窗口可以打开，按一次按钮却保存了两次。怎样分辨是重复连接还是用了旧版界面？</summary>

先确认运行解释器、`PySide6` 和 `pyside6-uic` 来自目标环境，生成代码含最新控件名。再记录窗口初始化与槽函数调用次数，检查反复显示窗口时是否又执行了一次连接逻辑。

[回看业务类中的信号连接](#2-在业务文件中实例化)

</details>

**动手验收** 连续修改并生成两次界面。每次都从同一解释器启动、点击一次、关闭，再重新打开，检查每次点击只触发一次业务操作。
