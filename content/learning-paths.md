---
title: 技术学习路线
description: 按运动学、规划控制、标定、AI 和工程工具选择学习任务，查看建议阅读顺序、练习目标和可直接试做的案例。
contentLanguage: zh-CN
layout: default
toc: false
---

先选专题，再挑一组文章。点「先试一题」看完整解法，点「动手实验」下的问题直接调参数。也可以在[实验目录]({{< relref "/experiments" >}})按问题找算例。预计阅读时间含代码，动手操作的时间另计。

{{< blog-topics >}}
## 从手上的任务出发

- **训练一个模型**。先[读懂损失与训练记录](#ai-training)，再选[视觉任务](#ai-vision)、[策略更新](#ai-reward)或[优化器](#ai-optimizers)。保留同一批样本，比较改动前后的结果。
- **把示教变成机器人动作**。先[整理示教](#embodied-ai-demonstrations)，用 ACT 核对一个样本。再看[实时执行](#embodied-ai-realtime)，比较 [PyRUA 与 Lento 的闭环](#embodied-ai-agents)。
- **从相机估计运动**。先[算投影和深度](#geometry-depth)，再[核对相机与机器人坐标](#calibration-transforms)。需要从人手动作生成示范时，转到[动作重定向](#embodied-ai-retargeting)。
- **让机械臂完成一次操作**。从[工具位姿](#kinematics-frames)开始，用 [A* 检查路径](#planning-control-search)，再看[任务分解](#planning-control-tasks)与[时间分配](#planning-control-timing)。分别记录几何可行性和执行约束。

每次只验证一个问题。读懂论文、算通构造例子、复现实验和验证实机各自需要不同的证据。排查具体报错时，可以直接[按关键词找文章](/posts/)。
{{< /blog-topics >}}
