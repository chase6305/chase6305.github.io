---
title: "排查 nvidia-smi 的 No devices were found 报错"
date: 2025-11-15
lastmod: 2026-12-27
draft: false
tags: ["NVIDIA", "Linux", "Troubleshooting"]
categories: ["系统与工具"]
authors: ["chase"]
summary: "结合 RTX 5070 Ti 历史排障记录，说明 Blackwell 开放内核模块要求，并按 PCI、模块、签名和固件检查设备识别。"
showToc: true
TocOpen: true
hidemeta: false
comments: false
description: "结合 RTX 5070 Ti 历史排障记录，说明 Blackwell 开放内核模块要求，并按 PCI、模块、签名和固件检查设备识别。"
contentLanguage: "zh-CN"
reading_prerequisites: "Ubuntu 驱动与内核日志"
reading_focus: "逐层核对硬件识别、已加载驱动和应用可见设备，留意版本差异。"
related_posts:
  - "/posts/cuda/gcc"
  - "/posts/vscode/gdm"
---

系统能在 PCI 设备列表里看到显卡，运行 `nvidia-smi` 却提示找不到设备。怎样判断问题出在硬件识别、驱动加载，还是驱动与显卡的匹配上？

<!-- reading-guide -->

## 结论先行：先核对架构与内核模块类型

这是一份 2025 年 11 月的 RTX 5070 Ti 排障记录，下面的内核、驱动版本和输出均属于当时环境，不是今天所有机器的安装清单。Blackwell GPU 要求使用 NVIDIA 的开放内核模块，不能把 `-open` 仅理解为可选性能优化；它也不等于 Nouveau，用户态驱动仍需匹配。

先只读检查，再决定安装方案：

```bash
lspci -nnk -d 10de:
uname -r
modinfo -F license nvidia
cat /proc/driver/nvidia/version
journalctl -k -b | rg -i 'nvidia|nvrm|nouveau|verification|firmware'
```

同一句 `No devices were found` 可能出现在不同环节。先按手里的证据缩小范围。

- PCI 列表中没有设备，先核对硬件、虚拟机直通或 BIOS。
- 内核日志报告模块签名失败，检查 Secure Boot 与签名流程。
- 日志明确要求 open kernel modules，再核对并修正内核模块类型。

参考：[NVIDIA 内核模块类型与硬件要求](https://docs.nvidia.com/datacenter/tesla/driver-installation-guide/latest/kernel-modules.html)。

## Ubuntu 22.04 下的历史排障记录

### 问题背景

当时，Ubuntu 的驱动工具把 `nvidia-driver-580` 标成推荐项。安装后 `lspci` 仍能列出显卡，但 `nvidia-smi` 返回 `No devices were found`。下面把两段输出放在一起，先看它们各自能证明什么。

### 系统环境

- **操作系统**: Ubuntu 22.04 LTS
- **内核版本**: 6.8.0-87-generic
- **显卡**: NVIDIA RTX 5070 Ti
- **多显卡配置**: NVIDIA RTX 5070 Ti 和 AMD 集成显卡

### 问题排查过程

#### 1. 初始硬件检测

```text
# 检查系统内核版本
chase@chase:~$ uname -r
6.8.0-87-generic

# 查看显卡硬件信息
chase@chase:~$ lspci | grep -i vga
01:00.0 VGA compatible controller: NVIDIA Corporation Device 2c05 (rev a1)
79:00.0 VGA compatible controller: Advanced Micro Devices, Inc. [AMD/ATI] Device 13c0 (rev c9)
```

从输出可以看到，PCI 总线列出了 NVIDIA 设备 `2c05` 和 AMD 集成显卡。这里只记录了设备枚举，尚未记录 `01:00.0` 使用的内核驱动。

#### 2. 可用驱动检测

```text
chase@chase:~$ ubuntu-drivers devices
== /sys/devices/pci0000:00/0000:00:01.1/0000:01:00.0 ==
modalias : pci:v000010DEd00002C05sv00001043sd000089F4bc03sc00i00
vendor   : NVIDIA Corporation
driver   : nvidia-driver-580-server-open - distro non-free
driver   : nvidia-driver-570-server-open - distro non-free
driver   : nvidia-driver-570 - distro non-free
driver   : nvidia-driver-570-open - distro non-free
driver   : nvidia-driver-580 - distro non-free recommended
driver   : nvidia-driver-570-server - distro non-free
driver   : nvidia-driver-580-open - distro non-free
driver   : nvidia-driver-580-server - distro non-free
driver   : xserver-xorg-video-nouveau - distro free builtin
```

系统推荐安装`nvidia-driver-580`版本驱动。

#### 3. 初次安装尝试

下面的命令记录了当时根据发行版推荐项做的选择。

```bash
sudo apt-get install nvidia-driver-580
```

安装完成后，检查驱动状态：

```bash
nvidia-smi
```

这次查询返回了以下信息。

```text
No devices were found
```

### 问题分析与解决方案

#### 根本原因

经过多次尝试和排查，发现问题可能源于以下几个方面：

1. **模块类型不匹配**：Blackwell 需要开放内核模块，不能使用专有内核模块。
2. **加载与固件错误**：需要以内核日志确认，不从安装成功推断驱动已经接管设备。
3. **Secure Boot 与签名**：无论开放还是专有模块，签名策略都可能影响加载；没有日志证据时不能认定它是本次原因。

#### 最终解决方案

当时在这台机器上改用了 580 的开放内核模块包。下面保留当年的操作记录。移除正在使用的显示驱动会影响图形会话，复查问题时先用文章开头的只读命令收集信息。

```bash
# 卸载之前安装的驱动（如有）
sudo apt-get remove nvidia-driver-580

# 安装开源版本的580驱动
sudo apt-get install nvidia-driver-580-open
```

安装完成后，重启系统并验证：

### 成功验证

```text
chase@chase:~$ nvidia-smi
Sat Nov 15 15:27:11 2025
+-----------------------------------------------------------------------------------------+
| NVIDIA-SMI 580.95.05              Driver Version: 580.95.05      CUDA Version: 13.0     |
+-----------------------------------------+------------------------+----------------------+
| GPU  Name                 Persistence-M | Bus-Id          Disp.A | Volatile Uncorr. ECC |
| Fan  Temp   Perf          Pwr:Usage/Cap |           Memory-Usage | GPU-Util  Compute M. |
|                                         |                        |               MIG M. |
|=========================================+========================+======================|
|   0  NVIDIA GeForce RTX 5070 Ti     Off |   00000000:01:00.0  On |                  N/A |
|  0%   35C    P8             20W /  300W |     921MiB /  16303MiB |      6%      Default |
|                                         |                        |                  N/A |
+-----------------------------------------+------------------------+----------------------+

+-----------------------------------------------------------------------------------------+
| Processes:                                                                              |
|  GPU   GI   CI              PID   Type   Process name                        GPU Memory |
|        ID   ID                                                               Usage      |
|=========================================================================================|
|    0   N/A  N/A            2044      G   /usr/lib/xorg/Xorg                      392MiB |
|    0   N/A  N/A            2191      G   /usr/bin/gnome-shell                     80MiB |
|    0   N/A  N/A            4977      G   ...rack-uuid=3190708988185955192        386MiB |
+-----------------------------------------------------------------------------------------+
```

### 经验总结

1. **先核对架构要求**：Blackwell 对开放内核模块的要求不是一般性的“新卡优先尝试”。
2. **核对发行版推荐结果**：软件源元数据与硬件要求不一致时，以设备支持表和内核日志继续定位。
3. **多显卡不等于冲突**：分别确认设备绑定的驱动和显示/计算用途。
4. **记录完整版本组合**：本例证明当时的 580.95.05-open 组合可用，不能由此推断所有 570 或 580 包的表现。

### CUDA Toolkit 是另一个安装问题

不要同时照抄发行版 Toolkit 包和 `.run` 安装器两条路线。选择一种与项目要求匹配的安装方式；若使用包含驱动的安装器，避免覆盖已经验证的系统驱动。`nvidia-smi` 里的 CUDA Version 不是本地 `nvcc` 版本。下面保留当时独立安装 CUDA 12.8 后的版本记录。

```bash
# 仅在需要本地 CUDA 编译时检查 Toolkit
nvcc --version

```

```text
nvcc: NVIDIA (R) Cuda compiler driver
Copyright (c) 2005-2025 NVIDIA Corporation
Built on Wed_Jan_15_19:20:09_PST_2025
Cuda compilation tools, release 12.8, V12.8.61
Build cuda_12.8.r12.8/compiler.35404655_0
```

### 结论

本例通过匹配 Blackwell 所需的开放内核模块恢复设备识别。其他机器仍应按 PCI 枚举、模块加载、固件、签名和用户态库逐层检查；修复后除 `nvidia-smi` 外，还应运行实际应用的最小 GPU 测试。


## 能在总线上看到显卡，为什么应用仍数到零张？ {#worked-case}

假设 PCI 枚举中有目标设备，主机管理工具也能列出它，但容器中的最小程序报告零张。三个观测对应总线、主机驱动和进程可见性三个层次。

先在主机运行同一项最小枚举，再对照容器内的设备映射、可见范围和运行库。若主机也失败，再回到内核日志与实际加载的模块。这样能避免把一条容器内的报错直接套进历史驱动安装记录。

### 让进程暂时看不到卡 {#process-visibility}

下面是可在已有环境里做的一个对照。第一条命令检查主机。第二条只为这一次 Python 进程设置空的设备可见列表，退出后原终端设置保持原样。需要预先装好支持 CUDA 的 PyTorch。

```bash
nvidia-smi --query-gpu=index,name --format=csv
CUDA_VISIBLE_DEVICES="" python -c 'import torch; print(torch.version.cuda, torch.cuda.is_available())'
```

这次对照在另一台主机上完成。第一条列出一块设备，第二条输出 `12.8 False`。这里已知是进程主动隐藏了设备，无法由 `False` 推出主机驱动损坏。它也没有复现上文 5070 Ti 在主机上报的错误。

| 最早出现差异的位置 | 下一份有用的证据 |
| --- | --- |
| 同一设备在一次启动中根本没出现在 PCI 列表 | 两次启动的 PCI 地址、设备 ID 和虚拟机分配记录 |
| PCI 设备仍在，主机查询失败 | 该地址实际绑定的内核驱动和本次启动的模块日志 |
| 主机查询成功，只有某个应用找不到 | 该进程启动时的可见列表、容器设备映射和包的构建版本 |

[下载两次启动的记录表](device-record.csv)。第一行按历史记录填写，缺少证据的字段写为“未记录”，尤其不能根据当时安装的包名反推当时内核实际加载的模块。接下来的两行是构造对照，同一启动批次只改变进程可见性。最后四行留给自己的主机和应用。比较时先把同一批次的两行并排，再对照下一次启动中同一入口的结果。

还可以做一次[主机编译对照](../../cuda/gcc/#host-check)。即使进程看不到卡，仍有机会区分本地编译失败与运行库加载失败。

## 阅读自测与验收

<details class="blog-question">
<summary>1. 系统能列出显卡，但 nvidia-smi 找不到设备。哪些环节仍然没有证据？</summary>

PCI 枚举只证明系统看到了设备。继续核对目标内核、模块类型与签名、驱动是否绑定到这块设备，最后确认用户态工具和驱动配套。只有实际日志指向某个环节，才能把本文记录的原因用在当前机器上。

[回看 PCI 设备枚举的检查](#1-初始硬件检测)

</details>

<details class="blog-question">
<summary>2. 安装工具返回成功，当前会话也能查询显卡。怎样判断下一次启动是否仍会使用同一套驱动？</summary>

先保存内核版本、驱动来源、模块信息和设备绑定记录。再与目标内核后续启动时的记录对照，检查模块加载日志与用户态查询结果。如果不同来源的文件混在一起，还要查实际加载文件的归属。

[回看安装后的复测结果](#成功验证)

</details>

**动手验收** 把一个启动周期里的设备枚举、模块、绑定、用户态结果按顺序排好。与下一次启动的记录对照，找出最早变化的一层，单独记录 Toolkit 版本。
