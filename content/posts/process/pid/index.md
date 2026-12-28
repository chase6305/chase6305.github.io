---
title: "在 Ubuntu 上核对进程 PID 并停止指定任务"
date: 2025-02-26
lastmod: 2026-12-27
draft: false
tags: ["Linux", "Process Management"]
categories: ["系统与工具"]
authors: ["chase"]
summary: "在 Ubuntu 上核对 PID、用户和启动信息，再选择 SIGTERM 或 SIGKILL，说明进程回收与服务自动重启。"
showToc: true
TocOpen: true
hidemeta: false
comments: false
description: "在 Ubuntu 上核对 PID、用户和启动信息，再选择 SIGTERM 或 SIGKILL，说明进程回收与服务自动重启。"
contentLanguage: "zh-CN"
reading_prerequisites: "Linux 进程与信号"
reading_focus: "核对进程身份和启动来源，优先通过应用或服务管理器停止任务。"
related_posts:
  - "/posts/linux/watch"
  - "/posts/vscode/debug"
---

终端里同时有两个名为 `python` 的进程，一个在跑自己的脚本，另一个可能正在采集硬件数据。要区分它们，先核对用户、完整命令行、启动时间和父进程。

<!-- reading-guide -->

## 先识别进程，再发送信号

这里的 PID 指进程标识。终止进程可能丢失未保存的数据或中断硬件通信，不能只按解释器名称批量结束。

## 查找与确认

```bash
pgrep -a -u "$USER" -f 'your_application.py'
ps -p 1234 -o pid,ppid,user,lstart,stat,args
```

这里的脚本名和 `1234` 都是占位示例，需要替换。`pgrep -f` 匹配整个命令行，是正则匹配，可能命中不止一个进程。第二步必须检查精确 PID，尤其是在长时间等待后，PID 可能已被系统复用。

交互检查也可使用 `top` 或 `htop`；`top` 中通常用 `Shift+M` 按内存排序、`Shift+P` 按 CPU 排序，`q` 退出。

## 优先使用应用自己的停止方式

前台终端通常先按 `Ctrl+C`，让应用处理 SIGINT 并清理资源。由 systemd、容器或任务调度器管理的服务，应使用对应的停止入口，否则直接杀子进程后可能立即被拉起。

若确定需要直接发信号，只在已核实属于自己的单个进程上操作。下面的 Bash 示例每次都重新读取 PID，空输入会跳过操作。不要沿用上一步的示意编号。

```bash
read -r -p '正常终止，输入已核实的单个 PID，回车取消 ' target &&
    [[ $target =~ ^[1-9][0-9]{0,6}$ && $target != 1 ]] &&
    kill -TERM -- "$target"
```

SIGTERM 可以被应用处理，便于保存状态、关闭文件和断开连接。等待应用正常退出，再用 `ps -p "$target" -o pid,ppid,user,lstart,stat,args` 核实。示例只接受 2 到 9,999,999 范围内、没有前导零的十进制数，避免空输入、负数、零和过长数字。系统实际允许的范围可能更窄，格式合法也不能证明目标身份。

## 何时才考虑 SIGKILL

只有在明确目标、接受无法清理的后果且正常停止无效时，才考虑：

```bash
read -r -p '强制终止，重新核对后输入单个 PID，回车取消 ' target &&
    [[ $target =~ ^[1-9][0-9]{0,6}$ && $target != 1 ]] &&
    kill -KILL -- "$target"
```

SIGKILL 无法被捕获，不能保证文件和共享状态完整；不可中断内核等待中的进程也可能不会立即消失。对于机器人，软件进程消失更不等于驱动器已经安全停机，硬件安全链应独立存在。

不要把 `killall python`、`pkill -9 python` 作为默认排障命令，它们可能结束同一用户的其他训练、服务或编辑器任务。

### 进程消失以后，还要看哪一层

假设 PID 1234 是某个被管理的服务子进程。发送终止信号后它消失了，但同名程序以 PID 1250 出现，说明需要检查父进程或服务管理器的策略；不能把两个 PID 当成同一个进程“杀不掉”。如果目标状态是 `Z`，则执行主体已经退出，只剩等待父进程回收的记录，重复发信号不会让它再退出一次。

因此一次完整停止应按应用语义验收：普通计算任务看进程和输出收尾；服务看管理器状态与端口；硬件程序还要检查设备反馈。`ps` 中不再有某个 PID，只证明那条进程记录消失，不能替代后两类结果。

## 常见现象

- `No such process`：目标已退出或 PID 不正确，重新查询，不继续猜 PID。
- `Operation not permitted`：核对所有者和权限，先确认是否有操作该服务的授权。
- 状态 `Z`：僵尸进程已经退出，需要父进程回收，重复 kill 通常无效。
- 停止后重新出现：检查服务管理器或父进程的重启策略，不循环强杀。


## 进程号没变，还是刚才那个任务吗？ {#worked-case}

假设上午记录的进程号是 4200，启动时间为 09:10。下午再查时，4200 仍在列表中，启动时间却是 13:25。即使命令名同为 Python，也不能沿用上午的身份判断。

重新核对用户、完整命令、启动时间与所属服务。若原任务已结束，就回到任务日志确认退出原因。把进程号当成一次快照里的索引，能避免把后来的无关任务误当作旧任务。

### 分开观察退出事件和父进程回收 {#watch-child}

下载 [child_identity.py](child_identity.py)，在有 procfs 的 Linux 上用 `python3 child_identity.py` 运行。脚本不接受外部 PID，只观察自己依次创建的两个短任务。父进程关闭输入管道，子进程读到文件结束后打印 `finished` 并自行退出。整个实验不用发信号。

| 输出 | 它记录了什么 |
| --- | --- |
| `synthetic snapshots` | 两份构造记录的 PID 和进程名相同，启动计数分别为 1,500 和 1,720 |
| `start ticks` | 真实子进程自本次开机以来的启动时刻，以时钟滴答计 |
| `exit event before wait` | 在提供 `pidfd_open` 的环境中，先观察到该子进程退出事件 |
| `finished, status 0, reaped` | 父进程已调用 `wait`，确认退出码和最后一行输出 |

两个容易写错的细节都在 `identity` 里。`stat` 的第 2 个字段用括号包住进程名，构造样例的名字 `job ) helper` 里既有空格又有右括号。先从最后一个右括号分开，剩余字段从第 3 项开始，所以第 22 项 `starttime` 落在下标 19。[Linux 的 stat 字段定义](https://man7.org/linux/man-pages/man5/proc_pid_stat.5.html)给出了时钟单位和转换方法。

这次三个解释器都完成了两轮退出与回收。系统 Python 3.10 还记录了 [pidfd 上的退出事件](https://man7.org/linux/man-pages/man2/pidfd_open.2.html)，另两套构建没有提供这个 Python 接口。启动计数适合在同一次开机内辅助核对记录，分辨率有限，不能消除读完快照后 PID 恰好被复用的时间窗口。`pidfd` 只在成功取得后才关联具体进程。

## 阅读自测与验收

<details class="blog-question">
<summary>1. 两次查到的 PID 一样，进程名也一样，为什么仍要比较启动时间？</summary>

原进程可能已经退出，系统又把数字分给了新的实例。对照用户、完整命令行、父进程和启动时间。若目标已经消失或身份发生变化，就重新确认，避免把早先的查询结果用于另一个实例。

[回看确认进程身份的字段](#查找与确认)

</details>

<details class="blog-question">
<summary>2. 进程列表里找不到原任务，怎样判断清理工作有没有完成？</summary>

查正常退出记录、子进程、仍打开的文件以及占用的资源，确认没有被服务管理器重新拉起。对于外接设备，进程生命周期和设备状态是两项独立检查，单靠进程消失无法判断设备状态。

[回看进程退出后的复核](#进程消失以后还要看哪一层)

</details>

**动手验收** 只用自己创建的临时测试任务记录启动、正常退出和资源释放。用启动时间区分重复启动的实例，保留身份核对和清理结果。
