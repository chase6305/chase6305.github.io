---
title: 'Ubuntu 为项目选择 Python 版本：venv、Conda 与解释器排查'
date: 2025-03-13
lastmod: 2026-12-15
draft: false
tags: ["Python", "Ubuntu", "Environment Management"]
categories: ["编程开发"]
authors: ["chase"]
summary: "使用 venv、Conda 和显式解释器管理 Python 版本，核对 pip 与运行路径，并说明系统 Python 的保护边界。"
showToc: true
TocOpen: true
hidemeta: false
comments: false
description: "使用 venv、Conda 和显式解释器管理 Python 版本，核对 pip 与运行路径，并说明系统 Python 的保护边界。"
contentLanguage: "zh-CN"
reading_prerequisites: "Linux shell 与 Python 包安装"
reading_focus: "在两个终端核对解释器、pip 和导入路径，保留系统 Python。"
related_posts:
  - "/posts/python/py39"
  - "/posts/vscode/two-env"
---

在 Ubuntu 上为项目选择 Python 版本，优先使用指定版本解释器创建虚拟环境。系统工具可能依赖发行版自带的 `/usr/bin/python3`，修改这个入口会让系统工具和项目依赖混在一起。

<!-- reading-guide -->

## 1. 确认当前解释器

```bash
command -v python3
python3 --version
python3 -c "import sys; print(sys.executable); print(sys.prefix)"
```

终端里的环境名只是提示。判断程序实际使用哪个环境，应查看 `sys.executable`，并使用同一解释器运行 `python -m pip`。

## 2. 用指定版本创建项目环境

以下以机器上已经安装的 Python 3.10 为例。可用版本与安装方式取决于 Ubuntu 版本；`venv` 不会替你安装新的 Python 解释器。

```bash
python3.10 --version
python3.10 -m venv .venv
source .venv/bin/activate
python --version
python -m pip --version
```

如果提示缺少 `ensurepip`，检查当前发行版是否提供对应的 `python3.10-venv` 包。激活只改变当前 shell 的命令查找路径；也可以直接运行 `.venv/bin/python app.py`。更多行为见 [Python venv 文档](https://docs.python.org/3/library/venv.html)。

## 3. 使用 Conda 管理解释器与依赖

已经使用 Conda 的项目可以创建独立环境：

```bash
conda create -n project-py310 python=3.10
conda activate project-py310
python -c "import sys; print(sys.executable)"
python -m pip --version
```

项目内选择一种环境管理方式即可。VS Code 还需要通过 **Python: Select Interpreter** 选择同一个解释器，已有终端可能需要重新打开。

## 4. update-alternatives 适用在哪里

`update-alternatives` 管理的是符号链接组：自动模式选择最高优先级候选项，手动模式固定用户选择。它不负责 Python 包隔离，也不保证系统脚本兼容另一个 Python 版本。

因此，不把替换 `/usr/bin/python3` 作为项目版本切换步骤。需要恢复之前修改过的系统入口时，先确认发行版原本提供的 Python 版本和包归属，再通过对应包恢复，不能照抄其他 Ubuntu 版本的链接路径。

## 5. 验证与退出

```bash
python -c "import sys; print(sys.version); print(sys.executable)"
python -m pip check
```

`venv` 使用 `deactivate` 退出，Conda 使用 `conda deactivate` 退出。检查实际解释器和依赖是否一致，比仅观察命令提示符更可靠。

## 6. 已安装却导入失败：沿四个入口排查

同样显示 Python 3.10，不代表两个进程共享同一套包。把解释器、包安装目标、模块来源和实际接口分开检查，通常比反复重装更快。

```bash
python -c "import sys; print('executable:', sys.executable); print('prefix:', sys.prefix); print('base_prefix:', sys.base_prefix)"
python -m pip --version
python -c "import importlib.util; s=importlib.util.find_spec('numpy'); print(None if s is None else s.origin)"
python -c "import numpy; print(numpy.__version__); print(numpy.__file__)"
```

这里用 NumPy 作例子；更换为正在排查的顶层模块名即可。第三条定位导入目标，第四条才真正加载模块，因而还能暴露共享库或二进制兼容问题。[`find_spec` 文档](https://docs.python.org/3/library/importlib.html#importlib.util.find_spec)也说明：查询带点的子模块名时可能先导入父包，因此不要把它当作适用于所有名称的“绝不执行代码”检查。

| 现象 | 优先看什么 | 典型处理 |
| --- | --- | --- |
| `ModuleNotFoundError` | 当前解释器与 `python -m pip` 的路径 | 在实际运行环境安装，而不是另一个同版本环境 |
| 模块来源指向项目里的 `numpy.py` 或 `cv2.py` | 文件名遮蔽 | 重命名自己的冲突模块，再重启 Python 进程 |
| `ImportError` / 缺少 `.so` / 未定义符号 | 实际模块文件、包版本与动态库依赖 | 在独立环境复现，定位二进制依赖，不先改系统软链接 |
| 导入成功但缺少某个函数 | `__version__`、`__file__`、`hasattr` | 核对该发行包的接口，版本号本身不能证明功能存在 |
{.table-readable}

`sys.prefix != sys.base_prefix` 可用于识别普通 `venv`，但不能据此否定一个 Conda 环境；两者的管理机制不同。`pip check` 也只检查声明的包依赖，无法保证所有动态库都能加载或每个 API 都存在。手眼标定中的 [OpenCV 接口检查]({{< relref "/posts/calibration/model" >}})给出了后一种情况的具体例子。


## 两个终端都显示 Python 3.11，为什么只有一个能导入包？ {#worked-case}

设终端 A 与 B 使用从同一解释器创建的两个独立虚拟环境。它们的版本字符串可以完全相同，但第三方包只装进了 A。把 A 的版本号与 B 的报错放在一起，容易误以为安装丢失。

在两边分别记录 `sys.executable`、`sys.prefix` 和该解释器运行 `-m pip --version` 时显示的目录。若前三项都吻合，继续检查当前目录和实际导入文件，排除项目中同名模块遮蔽已安装包。

### 用两个临时环境复现同名遮蔽 {#env-report}

下载 [env_report.py](env_report.py)，在 Linux 上运行 `python3 env_report.py demo`。脚本使用标准库，在临时目录创建两个不带 pip 的环境。它只在 A 中放入一个演示模块，最后再放一份同名文件到脚本旁。退出时清理这两个测试环境。

| 观察项 | A | B | A 的脚本旁出现同名文件后 |
| --- | --- | --- | --- |
| 解释器版本 | 相同 | 相同 | 相同 |
| 解析符号链接后的解释器路径 | 相同 | 相同 | 相同 |
| 环境前缀 | 目录 a | 目录 b | 目录 a |
| 顶层模块的查找结果 | a 里的 site-packages | 找不到 | 优先找到脚本旁的文件 |
{.table-readable}

这解释了为什么只比较 `realpath` 也会漏掉问题。两个虚拟环境可以通过符号链接共享解释器文件，但各有自己的包目录。前缀相同也还不能排除同名遮蔽。演示模块一旦导入就会主动抛错，脚本只查找它的位置。

在自己的项目中，把脚本放在要比较的入口文件旁，在两个终端使用同一份脚本，各保存一份记录。下面以 NumPy 的导入名为例。

```bash
# 在终端 A 的项目目录中运行
python env_report.py snapshot numpy --save a.json
# 切到终端 B 的同一目录
python env_report.py snapshot numpy --save b.json
python env_report.py compare a.json b.json
```

比较结果只列出不同字段，每组值按 A、B 的顺序排列。输出文件已存在时会拒绝覆盖。报告会显示本机路径，分享前检查用户名和项目名。若真实入口通过 `python -m`、专用启动器或运行时修改了搜索路径，还应在出错进程中核对 `sys.path`。

## 阅读自测与验收

<details class="blog-question">
<summary>1. 终端和 IDE 都显示 Python 3.11，为什么只有终端能导入新包？</summary>

两边分别打印`sys.executable`。再用各自的解释器运行`-m pip --version`和`-m pip show`检查安装位置。若两边都能导入，再看模块的`__file__`，排除项目中同名文件的遮挡。

[回看解释器的身份](#1-确认当前解释器)

</details>

<details class="blog-question">
<summary>2. 另一个项目仍需旧版本，怎样只让新项目使用新解释器？</summary>

用选定版本的解释器创建项目自己的虚拟环境，把 IDE 运行配置也指向该环境中的 Python。换一个终端后用完整路径验证安装和启动，无需改写系统默认链接。

[回看指定版本创建环境](#2-用指定版本创建项目环境)

</details>

**动手验收** 从全新终端和 IDE 运行同一个最小导入文件，记录解释器与包的路径，再启动真实项目。确认另一个项目仍可沿原入口运行。
