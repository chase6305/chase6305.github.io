---
title: "如何排查 Qt_5_PRIVATE_API 符号版本冲突"
date: 2025-02-28
lastmod: 2026-12-27
draft: false
tags: ["Qt", "Shared Libraries", "Troubleshooting"]
categories: ["编程开发"]
authors: ["chase"]
summary: "定位 Qt 版本、模块和平台插件的来源，使用最小程序确认安装组合，避免系统 Qt 与 Python 环境插件混用。"
showToc: true
TocOpen: true
hidemeta: false
comments: false
description: "定位 Qt 版本、模块和平台插件的来源，使用最小程序确认安装组合，避免系统 Qt 与 Python 环境插件混用。"
contentLanguage: "zh-CN"
reading_prerequisites: "Qt 模块与 Python 包管理"
reading_focus: "用最小窗口复现故障，检查实际加载的 Qt 库和插件。"
related_posts:
  - "/posts/xcb/post_2"
  - "/posts/gui/qt/jetson"
---

窗口程序启动时报告找不到 Qt 的私有符号。插件和 Qt 主库都已经安装，运行时却可能各自来自一套不同的环境。怎么查出它们实际来自哪里？

<!-- reading-guide -->

以 `symbol version Qt_5_PRIVATE_API not defined in libQt5Gui.so.5` 为例，先找报错涉及的插件，再查它实际加载的 Qt 库。单看 PyQt5-sip 的版本无法确认这两个路径。

## 1. 记录解释器与 Qt 版本

```bash
python -m pip show PyQt5 PyQt5-Qt5 PyQt5-sip
python -m pip check
python -c "from PyQt5.QtCore import QT_VERSION_STR, PYQT_VERSION_STR; print(QT_VERSION_STR, PYQT_VERSION_STR)"
```

`QT_VERSION_STR` 表示绑定编译时的 Qt 版本。进一步查看实际运行的版本与插件目录：

```python
from PyQt5.QtCore import QLibraryInfo, qVersion

print("Runtime Qt:", qVersion())
print("Plugins:", QLibraryInfo.location(QLibraryInfo.PluginsPath))
```

## 2. 查看插件与动态库来源

```bash
QT_DEBUG_PLUGINS=1 python app.py
LD_DEBUG=libs python app.py
printenv QT_PLUGIN_PATH QT_QPA_PLATFORM_PLUGIN_PATH LD_LIBRARY_PATH
```

如果系统 Qt、pip 自带 Qt、Conda Qt 或 OpenCV 的插件目录混在一起，优先在独立环境复现并统一来源。Qt 对插件版本有兼容性检查，私有 API 更不能按公共 API 的兼容假设处理。[Qt 插件部署文档](https://doc.qt.io/qt-6/deployment-plugins.html)

### 怎样阅读一组“路径不一致”的证据

假设 `sys.executable` 指向 `/opt/project/.venv/bin/python`，插件日志却选择了另一套 Conda 环境中的 `libqxcb.so`，而加载器又从 `/usr/lib/` 取得 QtGui。这个组合提示需要核对来源，但路径分散本身还不是不兼容的证明：有些发行方式本来就会使用系统依赖，关键是这些二进制是否属于支持的组合。

可把解释器、QtCore、QtGui 和平台插件的实际路径放在同一份记录中，再检查是谁设置了插件路径或库路径。只比较 `pip show` 中的 Python 包版本，会漏掉进程最终加载的动态库；只删除一个环境变量，也可能漏掉应用代码对搜索路径的修改。

隔离实验一次只改变一个来源：先用原环境中的最小窗口测试，再在独立环境安装同一套绑定及其相容依赖。如果后者成功，继续比较库路径；不要把“独立环境成功”直接写成已经找到了原环境中哪个包有错。

## 3. 用最小窗口验收

先运行只导入 PyQt5 并创建 `QApplication` 的小程序，再逐个加回 OpenCV、Matplotlib 等依赖。若只有某个依赖加入后失败，比较加入前后的插件搜索路径。

确需重装时，让包管理器为当前 Python 版本解析一组相容依赖，并保存版本清单。不要把 `PyQt5==5.13.2` 视为所有平台、Python 和系统 Qt 的通用修复版本。


## 应用启动失败，先拿掉哪一层依赖？ {#worked-case}

在同一个解释器里做三次独立启动。第一次只导入 Qt 绑定，第二次创建应用和空窗口，第三次再加入业务模块。每次保留首条错误与加载路径，避免上一次进程里已经加载的库影响判断。

假设前两次都成功，第三次才报告平台插件问题。可以把业务导入分成两组，逐组加回并对照插件目录。若单独导入都正常，还要交换导入顺序，检查哪个模块先加载了另一套 Qt。

### 把实际装入的库按阶段列出来 {#mapped-qt}

下载 [qt_paths.py](qt_paths.py)。在有 PyQt5 的 Linux 环境中，先做第一、二次启动。后两次还需要当前项目本来就在用的 OpenCV。如果原程序从桌面启动，也在同一个桌面会话里做实验。

```bash
python qt_paths.py
python qt_paths.py --app
python qt_paths.py --app --cv2 first
python qt_paths.py --app --cv2 last
```

脚本在入口、导入、创建应用几个阶段各输出一行 JSON。`first` 在 PyQt5 之前导入 OpenCV，`last` 在绑定导入后、应用创建前导入。`--app` 创建应用后便退出，窗口绘制留给[最小窗口实验](../jetson/#4-最小窗口验证)。

| 字段 | 可以回答的问题 |
| --- | --- |
| `core`、`gui` | Python 导入的是哪两个绑定文件？ |
| `build`、`runtime` | 绑定的编译版本和当前进程的 Qt 版本分别是多少？ |
| `configured`、`search` | 默认插件目录和创建应用后的搜索列表有哪些？ |
| `mapped` | 此时进程实际映射了哪些名称含 `libQt5` 或平台插件路径的文件？ |

本次在 Ubuntu 22.04 的 x86_64 环境里使用 PyQt5 5.15.6 和 OpenCV 4.5.4。`build` 和 `runtime` 都为 5.15.3。

导入绑定后，列表中有 QtCore、QtGui、QtWidgets 三个库，还没有平台插件。创建应用后，在 Xvfb 上看到 `libqxcb.so`，在离屏模式下看到 `libqoffscreen.so`。调换两次导入顺序，平台插件路径没有改变。

这个对照没有复现私有符号冲突。若你只拿到 `binding` 行，下一步用同一命令打开插件日志，定位应用创建时的首个错误。`mapped` 依赖 Linux 的 `/proc/self/maps`，读取失败会返回 `null`。它只记录该时刻筛出的文件，早先失败或已卸载的库还要从加载日志里找。公开日志前先去掉本机目录与用户名。

## 阅读自测与验收

<details class="blog-question">
<summary>1. 程序报告 Qt_5_PRIVATE_API 符号错误，包管理器却显示只安装了一个 Qt 版本。还可能漏掉什么？</summary>

应用依赖可能自带 Qt 库或平台插件。查报错进程实际导入的绑定、Qt 版本、插件目录和动态库路径，检查它们是否来自兼容的构建。只看包管理器列出的版本容易遗漏打包在依赖中的文件。

[回看插件和动态库来源的检查](#2-查看插件与动态库来源)

</details>

<details class="blog-question">
<summary>2. 最小 Qt 窗口能打开，加入绘图或图像库后才失败。怎样找到首次发生冲突的位置？</summary>

固定解释器和启动方式，每次从新进程增加一个依赖，记录导入顺序、插件搜索路径和首条加载错误。若最小窗口本身就失败，先查平台插件、依赖和显示会话。

[回看最小窗口的验证方法](#3-用最小窗口验收)

</details>

**动手验收** 保留最小窗口、加入单个依赖和完整应用的三组记录。核对每组实际加载的插件与 Qt 库，用真实启动入口复验修复。
