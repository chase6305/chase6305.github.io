---
title: "Isaac Lab 找不到 omni.usd.UsdContext 时先检查什么"
date: 2025-11-17
lastmod: 2026-12-27
draft: false
tags: ["Isaac Lab", "USD", "Troubleshooting"]
categories: ["人工智能"]
authors: ["chase"]
summary: "排查 Isaac Lab 中 UsdContext 导入失败，核对 AppLauncher 启动顺序、环境和完整异常，避免误删安装扩展。"
showToc: true
TocOpen: true
hidemeta: false
comments: false
description: "排查 Isaac Lab 中 UsdContext 导入失败，核对 AppLauncher 启动顺序、环境和完整异常，避免误删安装扩展。"
contentLanguage: "zh-CN"
reading_prerequisites: "Isaac Lab 启动流程与 Python 导入"
reading_focus: "按启动顺序找出第一条报错，核对依赖 Kit 的模块何时导入。"
related_posts:
  - "/posts/egl/x11_warnning"
  - "/posts/vscode/two-env"
---

Python 能导入 `omni.usd`，访问 `UsdContext` 却报属性不存在。先确认导入了哪个模块，以及调用这一行时，应用和扩展是否已经初始化。

<!-- reading-guide -->

原始报错是 `module 'omni.usd' has no attribute 'UsdContext'`。启动顺序、版本混用、模块遮蔽都值得核对。仅凭这条信息无法判断扩展缓存是否损坏。

## 1. 确认启动顺序

下面按 Isaac Lab 2.3.0 教程里的 `AppLauncher` 入口写。需要先创建应用，再导入依赖运行中 Kit 扩展的模块。下载 [usd_startup.py](usd_startup.py)，用这套安装提供的 Python 启动入口运行，保留从进程启动到退出的日志。其他发行版先对照随版本提供的示例。

```python
import sys


def inspect_usd():
    from isaaclab.app import AppLauncher

    print("python", sys.executable, flush=True)
    launcher = AppLauncher(headless=True)
    app = launcher.app
    try:
        print("app ready", flush=True)
        import omni.usd as usd

        print("module", getattr(usd, "__file__", None), flush=True)
        print("class exported", hasattr(usd, "UsdContext"), flush=True)
        context = usd.get_context()
        if context is None:
            raise RuntimeError("get_context returned None")
        print("context type", type(context), flush=True)
        print("stage present", context.get_stage() is not None, flush=True)
    finally:
        app.close()


if __name__ == "__main__":
    inspect_usd()
```

对照 [Isaac Lab 2.3.0 的空场景启动顺序](https://isaac-sim.github.io/IsaacLab/v2.3.0/source/tutorials/00_sim/create_empty.html)。[`get_context`](https://docs.omniverse.nvidia.com/kit/docs/omni.usd/latest/omni.usd/omni.usd.get_context.html) 取得上下文，[`get_stage`](https://docs.omniverse.nvidia.com/kit/docs/omni.usd/latest/omni.usd/omni.usd.UsdContext.html) 再查询当前场景。这里单独输出模块是否导出 `UsdContext`，让原错误涉及的类名也得到检查。应用创建成功后，后续查询即使抛出异常也会进入 `finally` 关闭应用。

## 2. 核对版本与模块来源

```bash
python -m pip show isaaclab isaacsim
python -m pip check
python -c "import sys; print(sys.executable); print(sys.version)"
```

核对版本之后，还要确认进程实际导入了哪一份模块。项目里的 `omni.py` 或 `omni/` 可能遮蔽目标模块，`PYTHONPATH` 也可能指向另一套安装。模块来源正确后，再回到启动日志，检查应用和扩展的初始化顺序。

选择 Isaac Lab、Isaac Sim 和 Python 版本时，应使用对应发行版的兼容组合，而不是无条件照抄 `Python 3.11 + Isaac Lab 2.3.0`。

## 3. 只有日志支持时才处理缓存

先保存完整启动日志，定位**第一条扩展加载错误**。后续的 AttributeError 可能只是前序错误的结果。

`site-packages/isaacsim/extscache` 可能由已安装的软件包提供，不应默认当成可随时删除、且一定能自动重新下载的普通缓存。确认安装方式与包归属后，按对应版本的恢复或重装流程处理。

需要隔离验证时，新建另一个环境复现，保留原环境以便比较；不要把删除整个旧环境作为首步。

## 4. 修复完成的标准

应用能启动，`omni.usd.get_context()` 能返回上下文，项目所需扩展加载成功，并且原始最小复现可以运行。单纯看到某个导入不再报错，还不足以证明完整仿真流程正常。


## 第一次启动失败，第二次成功，能算修好了吗？ {#worked-case}

同一交互会话里，首次导入依赖 Kit 的模块失败。随后创建应用，再执行原来的导入就成功了。此时第二次运行继承了应用初始化产生的状态，无法说明脚本从头执行也能通过。

用两个新进程分别跑原顺序和调整后的顺序。让成功路径继续获取上下文、打开一个已知场景并检查预期节点，最后关闭应用。只有后者能稳定完成整条链路，才有证据把问题缩小到初始化顺序。

### 看最后一条成功记录 {#startup-log}

| 日志停在哪里 | 已有证据 | 下一步 |
| --- | --- | --- |
| 打印了解释器，没有 `app ready` | 已导入启动器，应用构造还未顺利返回 | 找启动器更早的错误和版本信息 |
| 有 `app ready`，没有 `module` | 应用对象已取得，USD 模块导入未完成 | 看完整导入异常和扩展日志 |
| `class exported False`，却能打印 `context type` | 取得实例和直接引用类名在这次检查中给出了不同结果 | 查原脚本实际访问的符号及对应版本 API |
| 能得到上下文，但 `stage present False` | 此刻没有取得场景 | 记录原应用在何处创建或打开场景，在加载完成节点再查一次 |
{.table-compact}

这些分支用替身模块分别检验过输出顺序与关闭行为。检查没有启动 Isaac Sim，也没有生成场景。脚本只观察当前状态。若原错误出现在场景加载之后，还要用项目的真实启动入口和可丢弃的测试场景复验。

## 阅读自测与验收

<details class="blog-question">
<summary>1. 同一解释器里能导入 omni，为什么脚本第一行访问 USD 上下文仍会失败？</summary>

包名可见不代表应用已经初始化并加载对应扩展。先按当前安装附带的最小示例创建应用，再导入依赖扩展的模块。取得上下文后还要确认场景的 `stage` 已经存在，才可以读写场景。

[回看应用与扩展的初始化顺序](#1-确认启动顺序)

</details>

<details class="blog-question">
<summary>2. 第二次启动碰巧成功，怎样区分扩展加载时序和版本不匹配？</summary>

对照两次启动器、解释器、模块路径和扩展加载日志，把首次访问上下文的时刻标在日志上。如果失败发生在加载完成之前，先修正初始化顺序。若日志指向缺失依赖或版本不匹配，就沿对应模块核查，避免先删除缓存丢失线索。

[回看判断缓存问题需要的证据](#3-只有日志支持时才处理缓存)

</details>

**动手验收** 在两个全新进程里分别跑安装自带示例和增加 USD 操作的版本。保存启动方式和加载记录，在临时场景中写入并读回一个可辨认的变化。
