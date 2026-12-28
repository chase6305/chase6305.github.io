---
title: "使用 watch 命令监控系统和进程状态"
date: 2025-03-07
lastmod: 2026-12-15
draft: false
tags: ["Linux", "Process Monitoring", "CLI"]
categories: ["系统与工具"]
authors: ["chase"]
summary: "用 watch 周期性查看资源、进程和 EtherCAT 状态，讲清刷新间隔、命令引用与监控副作用。"
showToc: true
TocOpen: true
hidemeta: false
comments: false
description: "用 watch 周期性查看资源、进程和 EtherCAT 状态，讲清刷新间隔、命令引用与监控副作用。"
contentLanguage: "zh-CN"
reading_prerequisites: "Linux shell 与只读诊断命令"
reading_focus: "对照采样窗口与刷新间隔，判断短暂的 CPU 尖峰能否被记录。"
related_posts:
  - "/posts/process/pid"
  - "/posts/dialout/dh"
---

如果每两秒读取一次当前值，一次只持续 0.1 秒的尖峰可能完全落在两次读取之间。看到屏幕上的数值一直平稳，并不能排除短时波动。

<!-- reading-guide -->

`watch` 周期性执行命令，用新结果替换上一屏。它适合看内存、磁盘和进程快照。能观察到多短的变化，还取决于被调用命令本身的采样窗口。以下以 Linux 的 procps-ng 实现为例。

## 1. 先单次检查，再放进循环

先确认命令的目标、权限、输出单位与副作用，再加 `watch`。`Ctrl+C` 停止刷新。

```bash
free -h
watch -n 1 -d 'free -h'

# 只读磁盘快照，降低刷新频率。
watch -n 5 'df -h'

# 按内存占用排序；表头加十个进程。
watch -n 2 'ps aux --sort=-%mem | head -n 11'
```

| 选项 | 含义与边界 |
| --- | --- |
| `-n 1` | 两次更新间隔设为 1 秒；执行本身耗时也会影响刷新 |
| `-d` | 标出相邻画面的变化，不会保留完整变化历史 |
| `-t` | 隐藏标题和间隔信息 |
| `-g` | 检测到可见输出变化时退出，不能替代业务成功条件 |
| `-e` | 命令返回非零时冻结更新，等待按键后退出，不适合当作无人值守重试器 |
| `-c` | 解释 ANSI 颜色和样式控制序列，仅用于可信输出 |

默认模式由 shell 解释命令。管道整体用单引号包住，避免外层 shell 提前执行管道或变量替换：

```bash
# date 会在每次刷新时执行，而不是启动 watch 时只执行一次。
watch -n 2 'date; cat /proc/loadavg'

# 将模式换成自己的程序名；方括号避免匹配携带原模式的 shell 命令行。
watch -n 2 'pgrep -af "[r]obot_program" || true'
```

最后的 `|| true` 有意把“未匹配到进程”变为空输出；它也会掩盖 `pgrep` 自身的错误。需要区分“没有进程”与“查询失败”的自动化，不应直接复用这个展示命令。

## 2. 不把快照当成区间采样

`ps %CPU` 通常是进程运行以来累计的 CPU 时间比例；反复启动 `top -b -n 1` 也不等同于保持同一个采样器连续运行。想观察最近一秒的变化，可以直接运行：

```bash
top -d 1

# pidstat 来自 sysstat；将 12345 替换为已核实的目标 PID。
pidstat -p 12345 1
```

这些程序自己维持采样间隔，无需再包一层 `watch`。磁盘较大时反复 `du` 会产生明显 I/O；远程查询、SDO 读取也会占用相应资源，刷新越快并不一定越有用。

## 3. 用 tmux 同时看三组指标

下载 [三个监控窗格的示例](watch-panes.zip) 或把下方代码存为 `monitor_tmux.sh`。先读一遍要执行的三条 `watch` 命令。在空闲终端里运行脚本，它会新建 `blog-monitor` 会话。所有拆分都指向新会话返回的窗格 ID。

```bash
#!/usr/bin/env bash
set -euo pipefail

for required in tmux watch free df cat; do
  command -v "$required" >/dev/null || {
    printf '缺少命令：%s\n' "$required" >&2
    exit 1
  }
done

monitor_session=blog-monitor
if tmux has-session -t "=$monitor_session" 2>/dev/null; then
  printf '会话 %s 已存在；请先查看它，脚本不会覆盖。\n' "$monitor_session" >&2
  exit 1
fi

first_pane=$(tmux new-session -d -P -F '#{pane_id}' \
  -s "$monitor_session" -n metrics -x 120 -y 30 'watch -n 1 free -h')
tmux split-window -d -h -t "$first_pane" 'watch -n 5 df -h'
tmux split-window -d -v -t "$first_pane" 'watch -n 2 cat /proc/loadavg'
tmux select-layout -t "$monitor_session:metrics" tiled
printf '查看新会话：tmux attach-session -t %s\n' "$monitor_session"
```

```bash
bash monitor_tmux.sh
tmux attach-session -t blog-monitor
```

默认键位下，按 `Ctrl+B` 再按方向键切换窗格。按 `Ctrl+B` 再按 `D` 只会分离客户端，监控仍在后台运行。回到外层终端后，可以查看每个窗格的编号和当前命令。

```bash
tmux list-panes -t 'blog-monitor:metrics' -F '#{pane_id} #{pane_current_command}'
```

记下三个编号，再运行一次脚本。应提示同名会话已存在，编号不变。如果第一次就发生占名冲突，先确认那是谁的会话，不要直接接管。若创建中途失败，脚本也会保留已创建的窗格，便于排查。

要结束自己启动的监控，回到相应窗格按 `Ctrl+C`。脚本让 `watch` 作为窗格的启动命令运行，它退出时窗格通常会随之关闭。若仍在 shell 提示符下，确认所在窗格后再退出。最后一个窗格关闭时，默认配置下会话结束。

## 4. EtherCAT：只在确认现场环境后查询

以下不是通用电脑的必需命令。先确认已安装并配置相应主站工具、设备节点权限和现场拓扑，再单次查询：

```bash
ethercat slaves
ethercat master

# 确认上面查询安全且轮询负载可接受后，再按需运行这一条。
watch -n 2 'ethercat slaves'
```

读取某个从站的对象字典前，还需核实从站位置、对象索引、类型及设备手册；不同设备不一定提供相同对象。不要把写寄存器、状态切换、重启服务或清理文件放进刷新循环，也不要为只读监控直接扩大系统权限。

参考：[watch 手册](https://man7.org/linux/man-pages/man1/watch.1.html)、[tmux 的目标会话与窗格](https://github.com/tmux/tmux/wiki/Advanced-Use)。

## 两秒刷新一次，能看见 200 毫秒的尖峰吗？ {#worked-case}

假设每个偶数秒都读一次瞬时状态，负载却总在整秒后的 0.4 到 0.6 秒之间升高。即使盯着屏幕看一分钟，每一帧也都可能正常。这个例子还没有计入命令本身的耗时。

若系统提供单调累计计数，可同时记录两次读数和时间戳。两次快照之间计数增加 40，实际间隔 2.5 秒，区间平均就是每秒 16 次。它能证明期间有活动，仍无法告诉你尖峰发生在哪一刻。

## 阅读自测与验收

<details class="blog-question">
<summary>1. 准备每 0.2 秒刷新一次，但被监控命令单次就要跑 0.6 秒。能按每秒 5 个独立样本解读吗？</summary>

不能。先单独运行命令，记录耗时、筛选对象和输出单位。命令本身比期望间隔还慢，刷新请求不能让单次测量提前完成。用实际采样时刻计算间隔，并评估轮询对被测任务的影响。

[回看单次执行与刷新间隔](#1-先单次检查再放进循环)

</details>

<details class="blog-question">
<summary>2. 累计计数从 1200 变成 1500，两次读取相隔 3 秒。换成更快的屏幕刷新后，这段数据能说明瞬时峰值吗？</summary>

假设计数没有复位或回绕，只能得到区间平均每秒增加 100。增量可能集中在很短一段时间里。要观察峰值，需要底层数据源提供更细的时间分辨率，重复展示同一读数没有新增观测。

[回看快照、累计量和区间速率](#2-不把快照当成区间采样)

</details>

**动手验收** 选一个只读指标，对照单次与重复执行的输出，记录单位、实际采样间隔、底层时间窗及命令耗时。指出至少一种可能漏掉的波动。
