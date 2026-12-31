---
title: "SuperMimic 论文详解：用可微世界模型训练全身控制"
date: 2026-10-22
lastmod: 2026-12-15
draft: false
tags: ["SuperMimic", "Humanoid", "Whole-Body Control", "World Model", "Reinforcement Learning", "Imitation Learning", "Automatic Differentiation", "Paper Notes"]
categories: ["人工智能"]
authors: ["chase"]
summary: "参考运动怎样变成 G1 的控制动作？用两步算例追踪 SuperMimic 的短时域梯度，分析存活权重和价值估计的作用。"
description: "参考运动怎样变成 G1 的控制动作？用两步算例追踪 SuperMimic 的短时域梯度，分析存活权重和价值估计的作用。"
contentLanguage: "zh-CN"
math: true
toc: true
images: ["assets/training-cycle.webp"]
imageZoom: true
reading_prerequisites: "函数与链式法则。真机部分涉及关节控制和本体观测。"
reading_focus: "对齐终止步、奖励和价值估计，核对提前终止如何改变学习信号。"
related_posts:
  - "/posts/ai/light-loco-parkour"
  - "/posts/ai/ppo-dpo-grpo"
  - "/posts/ai/vla-world-model-data"
  - "/posts/planner/to_mpc_wbc"
  - "/posts/ai/morphmimic"
---

让人形机器人跟随一段跑步动作，与让同一个策略覆盖十几万段舞蹈、跳跃、翻滚动作，是两种不同规模的问题。已有方法可以为每段动作训练专家再蒸馏，也可以直接用大量 GPU 训练通用跟踪器。动作越多，仿真采样和策略优化的成本越突出。

<!-- reading-guide -->

**SuperMimic 的出发点是：动作库里的动作虽然不同，执行它们的机器人却共享同一套身体与接触动力学。** 如果先把这种共同结构学成一个可微模型，策略就能在模型预测的短轨迹中直接获得“动作怎样改变未来回报”的梯度。

本文依据 Qiayuan Liao、Yiyang Shao、Junfeng Long、Kevin Zakka、Roberto Horowitz、Pieter Abbeel 和 Koushil Sreenath 的 [《SuperMimic: Scaling Humanoid Whole-Body Control with One Differentiable World Model》arXiv v1](https://arxiv.org/abs/2610.28480v1)，版本日期为 2026-10-20。

作者来自 UC Berkeley；[项目页](https://supermimic.github.io/)提供真机视频和浏览器演示。下文的实验数字来自论文，公式推导中的解释会与作者报告的结论分开。

先区分四个角色，后面的训练闭环就容易对上：

- **模拟器提供经验。** MuJoCo Warp 运行当前策略，记录实际执行动作及后续状态。
- **世界模型提供预测和导数。** 它学习机器人动力学，供策略在短轨迹中计算回报梯度。
- **Critic 估计更远的回报。** 它评价短轨迹末端之后还有多少回报，并为策略提供末端状态的价值梯度。
- **Actor 提供实时控制。** 它读取本体历史和运动目标，输出由低层 PD 执行的关节设定值。

部署时，真机运行 actor 和低层控制器。世界模型与 critic 主要帮助训练 actor；训练中的 32 步预测不会变成真机每个控制周期都要求解的规划问题。

论文最醒目的结果是：单张 H100 训练 3 h 后超过 SONIC 已发布检查点的归一化回报；两张 H100 训练 9.8 h 后，在 129,514 段训练动作的固定仿真评估中零失败。[主实验](#compute)会分别解释这两个检查点的预算与评估条件。

## 阅读路线

首次阅读可沿着[三阶段闭环](#training-loop) → [策略梯度](#policy-gradient) → [critic](#critic) → [控制接口](#interfaces) → [主实验](#compute)建立主线。关注实现时，再读[两步手算](#bptt-example)、[训练参数](#implementation)和[速度接口](#downstream)；也可以直接打开[两步策略梯度实验](/labs/supermimic/)，观察固定模型怎样指导策略。

<details id="supermimic-reading-questions">
<summary>展开按问题查阅的章节索引</summary>

| 想回答的问题 | 阅读入口 |
| --- | --- |
| 参考运动怎样变成当前控制动作 | [目标与控制输入](#reference-versus-action) |
| 50 Hz 控制与 32 步想象是什么关系 | [控制周期与训练窗口](#training-versus-control) |
| 一个模型为什么能服务十几万段动作 | [任务与共享动力学](#task)、[三阶段闭环](#training-loop) |
| 模型、actor 与 critic 分别何时更新 | [阶段与参数](#phase-parameter-updates) |
| 解析梯度到底怎样算 | [模型拟合](#world-model)、[策略梯度与存活权重](#policy-gradient)、[两步手算](#bptt-example) |
| 为什么只想象 32 步还需要 critic | [短时域 actor–critic](#critic) |
| G1 真正读取什么、输出什么 | [网络和控制接口](#interfaces)、[奖励与随机化](#reward-randomization) |
| “1000 倍省算力”怎样比较 | [主实验与比较口径](#compute)、[机制消融](#ablations) |
| 真机、速度指令和泛化分别证明了什么 | [真机迁移](#real-robot)、[下游接口](#downstream)、[局限](#limitations) |
{.table-readable}

</details>

## 1. 任务：跟踪动作，而非直接生成任务计划 {#task}

参考动作给出机器人应当随时间呈现的身体运动。控制器每隔一个控制周期读取本体观测与目标，输出动作，让真实动力学中的机器人尽量跟上参考，同时保持可执行性。

把系统写成目标条件的部分可观测决策过程：

$$
a_t=\pi_\theta(o_t,g_t),\qquad
s_{t+1}\sim P(\cdot\mid s_t,a_t,\xi).
$$

这里 $s_t$ 是完整状态，$o_t$ 是策略能获得的观测，$g_t$ 是目标，$\xi$ 是该回合的物理参数上下文，例如摩擦系数。论文用确定性 actor；数据采集时再在动作上添加噪声。

参考动作不同，$g_t$ 随之改变，但同一台 G1 的关节、惯性、地面接触规律并没有为每个动作重新定义。SuperMimic 希望复用的是这个状态转移规律，而不是记忆“跳跃动作编号对应哪串电机命令”。

因此要区分三种模型：

| 模型 | 要回答的问题 | SuperMimic 中的角色 |
| --- | --- | --- |
| 动作或运动生成模型 | 接下来应该做什么动作 | 参考动作在主任务中由数据集提供 |
| 世界模型 | 在这个状态下执行动作会发生什么 | 提供可微预测与策略优化路径 |
| 控制策略 | 根据观测和目标现在输出什么 | 部署到机器人执行全身跟踪 |
{.table-readable}

本文的“世界模型”主要处于低层控制训练环节。它没有自动解决语言理解、任务分解或物体交互规划。与[视觉／动作世界模型](../vla-world-model-data/)比较时，应先看预测对象和使用位置。

### 1.1 参考运动与控制动作怎样区分 {#reference-versus-action}

先沿一次跟踪计算区分 motion 与 action：参考帧规定脚和躯干应在哪里，观测反映机器人实际在哪里，actor 再输出本周期的 29 维归一化 $a_t$，映射成关节设定值交给 PD。参考相同但身体已经侧倾时，纠偏设定值也应不同。

所以参考序列是**身体运动目标**，并非 actor 的现成控制标签。训练依据执行后的跟踪回报改进策略，而非逐帧要求 actor 复写参考关节角。

回放缓冲区中的动作也有明确含义：它记录模拟器实际执行的控制输入，用来监督“这个输入导致什么转移”。参考目标 $g_t$ 与记录动作 $a_t$ 在模型拟合、奖励计算中的职责不同。

### 1.2 先分清控制周期与训练窗口 {#training-versus-control}

<div style="break-inside: avoid">

| 所在环节 | 一次计算在做什么 | 默认时间尺度 |
| --- | --- | --- |
| 真机执行 | 根据最新本体历史与目标，运行 actor 并更新关节设定值 | 50 Hz，即每 20 ms 一次控制输出 |
| 世界模型拟合 | 用日志动作从窗口起点自回归预测，并与日志状态比较 | 8 个控制步，代表 0.16 s 轨迹 |
| 策略训练 | 在固定参数的模型中，用当前 actor 想象未来并求梯度 | 32 个控制步，代表 0.64 s 轨迹 |
{.table-readable}

</div>

后两行的秒数是**轨迹所代表的任务时间**，不是程序必须等待的墙钟时间。32 步想象用于训练策略参数；真机执行已训练好的策略时，并不重新做一轮 32 步 BPTT 或 MPC 搜索。

## 2. 三阶段闭环：采集、拟合、改进 {#training-loop}

SuperMimic 没有先训练一个永久固定的世界模型，再从头训练策略。两个学习过程在同一个循环中交替进行。[论文 Section 3、Figure 2 与 Algorithm A.1](https://arxiv.org/pdf/2610.28480v1#page=4)

<figure class="article-figure" id="fig-supermimic-loop">
  {{< post-image src="assets/training-cycle.webp" alt="SuperMimic 三阶段训练闭环：模拟器记录带噪执行动作，回放窗口拟合世界模型，当前策略在参数固定的模型中滚动并通过模型计算获得梯度" >}}
  <figcaption>
    <span class="article-figure__number">图 1</span>
    <span class="article-figure__text">每轮依次采集数据、拟合模型、改进策略。实线表示前向计算或数据流，橙色虚线表示反向梯度；策略更新时模型权重固定，但状态与动作的导数仍然通过模型。图中省略目标输入、观测构造和 critic 拟合细节；完整流程可对照<a href="assets/training-loop.webp">论文 Figure 2</a>。</span>
  </figcaption>
</figure>

### 2.1 在模拟器中采集当前策略的数据 {data-short-id="section-2-1"}

当前策略先计算 $a_t=\pi_\theta(o_t,g_t)$，模拟器实际执行 $a_t+\epsilon_t$。回放缓冲区记录状态、**实际执行的带噪动作**、下一状态、奖励、终止标记及上下文等信息。新记录覆盖最旧的数据。

动作噪声扩大模型看过的动作范围。如果缓冲区记录的是没有执行的 $a_t$，却把执行 $a_t+\epsilon_t$ 后的状态作为标签，动力学监督就会错位。论文默认使用逐动作维度标准差为 0.1 的高斯噪声；作者也明确说明，这种噪声服务于模型拟合，并非方法必需条件。

### 2.2 用回放窗口拟合世界模型

从缓冲区取出短序列，用记录的动作逐步驱动模型，让预测轨迹接近模拟器轨迹。这里更新世界模型参数 $\omega$，不通过该损失训练策略。

旧数据仍可用于模型拟合，因为策略版本改变了哪些动作被采集，却没有改变给定状态、动作和物理上下文后的转移规律。

### 2.3 在世界模型里改进策略

从回放状态开始，用**当前策略产生的新动作**滚动预测。模型参数保持固定，回报沿预测轨迹反向传播，更新策略；critic 也在这一阶段学习未来回报。

动作来源在这里发生切换：拟合模型时重放日志动作，改进策略时则在预测状态上重新调用当前 actor。后者才是 on-policy imagination。改进后的策略再回模拟器采集新状态，下一轮模型据此修正预测与导数，形成闭环。

### 2.4 每个阶段究竟更新谁 {#phase-parameter-updates}

用三个参数符号追踪训练：$\omega$ 属于世界模型，$\theta$ 属于 actor，$\psi$ 属于 critic。下面把第三阶段中的 actor 改进与 critic 拟合分成两行，按实际使用数据与梯度的顺序列出：

<div style="break-inside: avoid">

| 阶段 | 更新的参数 | 数据或计算来自哪里 |
| --- | --- | --- |
| 模拟器采集 | 不更新网络，只更新回放数据 | 当前 actor 输出动作，模拟器执行带噪控制并记录转移 |
| 模型拟合 | 世界模型 $\omega$ | 输入日志动作，比较预测轨迹与模拟器日志 |
| Actor 改进 | Actor $\theta$；模型与 critic 参数固定 | 当前 actor 在模型预测状态上输出新动作，计算想象回报 |
| Critic 拟合 | Critic $\psi$；样本与监督目标固定 | 使用同批想象轨迹与已算好的回报目标 |
{.table-readable}

</div>

三项损失因此分别消费转移标签、回报对动作的导数和未来回报目标。**固定模型只发生在当前 actor 更新内部**，下一轮仍会拟合 $\omega$。

## 3. 世界模型：学动力学，也学可用于优化的反馈 {#world-model}

模拟器中的多刚体动力学已经给定。SuperMimic 学习世界模型，是为了建立适合批量想象和反向传播的替代函数：模拟器提供转移样本，世界模型提供对状态与动作的导数，改进后的策略再回到模拟器收集经验、评价跟踪表现。模型预测是否准确、导数是否有用，都需要在这个闭环中检查。[论文 Section 3.2](https://arxiv.org/pdf/2610.28480v1#page=5)

### 3.1 输入状态、动作和物理上下文

论文把世界模型写成状态转移及奖励、观测、终止几个部分：

$$
\begin{aligned}
\hat s_{t+1}&=f_\omega(\hat s_t,a_t,\xi),\\
\hat r_{t+1}&=r_\omega(\hat s_t,a_t,g_t),\\
\hat{\bar o}_t&=g_\omega(\hat s_t,\xi),\\
\hat d_t&=d_\omega(\hat s_t,g_t).
\end{aligned}
$$

帽子表示模型中的量，$\bar o_t$ 表示无传感噪声的观测。各个头可以学习，也可以用解析关系计算；解析头不需要对应的拟合损失。不能仅凭这个记号就断言所有输出都由独立神经网络预测。

目标 $g_t$ 出现在奖励与终止中，用来评价是否跟上参考；转移 $f_\omega$ 则由身体状态、动作和物理上下文 $\xi$ 决定。换舞蹈改变目标与控制动作，仍可复用同一转移函数。注意 $g_\omega$ 是观测映射，与目标 $g_t$ 同字母而不同职责。

模型还直接读取本回合 $\xi$，例如摩擦变化后的制动响应因此成为条件差异。加上在模型外重新采样的已知观测噪声，这套设计可以使用确定性动力学预测；它没有假设真实机器人不存在其他不确定性。

### 3.2 八步自回归拟合，而非只学单步

模型训练从日志中的真实起始状态出发：

$$
\hat s_0=s_0,\qquad
\hat s_{j+1}=f_\omega(\hat s_j,a_j^{\mathrm{logged}},\xi).
$$

这里 $j$ 是抽取窗口内的步号，$a_j^{\mathrm{logged}}$ 是该步实际执行的记录动作；后续输入使用上一步**预测状态**，日志真值只作监督。默认窗口 $k=8$，损失为：

$$
\begin{aligned}
\mathcal L_{\mathrm{WM}}(\omega)
&=\mathbb E_{\mathcal B}\sum_{j=1}^{k}\Bigl[
\|\hat s_j-s_j\|^2\\
&\quad+(\hat r_j-r_j)^2
+\|\hat{\bar o}_j-\bar o_j\|^2\\
&\quad+\operatorname{BCE}(\hat d_j,d_j)\Bigr].
\end{aligned}
$$

$\mathbb E_{\mathcal B}$ 对回放窗口平均，各步累加状态、奖励、观测的平方误差与终止概率的二元交叉熵；解析头对应项省略。这是论文 Equation 1 的结构。后一步误差会通过前一步预测回传，让模型接触自身偏移；但 **8 步拟合不保证任意长滚动准确**，可用想象长度仍需控制实验判断。

### 3.3 为什么低预测误差还不够

策略不只使用模型的预测值，也使用它对输入的局部导数矩阵（Jacobian）：

$$
\frac{\partial f_\omega}{\partial s},\qquad
\frac{\partial f_\omega}{\partial a}.
$$

因此，模型对已见轨迹拟合得好，并不自动意味着所有动作方向上的梯度都正确。策略还可能利用模型尚未学准的区域。持续采集当前策略的数据、从回放状态开始短滚动，以及控制想象时域，都是这个闭环的实际组成部分。

用一个构造的一步问题就能看出差别。固定起点 $s=0$，真实转移为 $f(a)=2a$，替代模型为 $\hat f(a)=0.4-2a$。在日志动作 $a=0.1$ 处，两者都预测下一状态 0.2，**该样本的状态预测误差为零，动作导数却分别为 $+2$ 与 $-2$。**

若奖励为 $r(s')=-(s'-1)^2$，同一点的回报梯度为：

$$
\begin{aligned}
\frac{\mathrm d r(f(a))}{\mathrm da}&=+3.2,\\
\frac{\mathrm d r(\hat f(a))}{\mathrm da}&=-3.2
\quad(a=0.1).
\end{aligned}
$$

真实回报希望增大动作，替代模型却建议减小；这是构造的导数反例。动作噪声和持续采集能补充邻域样本，是否得到有用梯度仍要回到控制评估。[后文有限差分](#bptt-example)只核对替代目标本身的求导；论文主实验评价整套方法，没有独立给出接触导数误差保证。

## 4. 策略梯度：沿预测轨迹直接求导 {#policy-gradient}

### 4.1 “解析梯度”是哪个目标的梯度

把同一组 actor 和世界模型参数沿时间重复使用，就得到一张展开的计算图。**沿时间反向传播**（BPTT，Backpropagation Through Time）从整段预测回报出发，追踪早先动作怎样改变后续状态、后续动作与奖励。“解析梯度”指利用这张图的链式导数，程序仍可用自动微分计算，不要求手写一个闭式控制器。

设暂时忽略终止、噪声和目标变化，只看模型中的一步：

$$
\hat s_{t+1}=f_\omega\bigl(\hat s_t,\pi_\theta(\hat s_t),\xi\bigr).
$$

链式法则给出：

$$
\begin{aligned}
\frac{\mathrm d\hat s_{t+1}}{\mathrm d\theta}
&=\frac{\partial f_\omega}{\partial s}
\frac{\mathrm d\hat s_t}{\mathrm d\theta}\\
&\quad+\frac{\partial f_\omega}{\partial a}
\left(
\frac{\partial\pi_\theta}{\partial s}
\frac{\mathrm d\hat s_t}{\mathrm d\theta}
+\frac{\partial\pi_\theta}{\partial\theta}
\right).
\end{aligned}
$$

将第一行的 $\partial f_\omega/\partial s$ 理解为**保持动作不变**时，转移对输入状态的偏导；它还没有计入 actor 随状态改变动作的影响。

括号中的 $\partial\pi_\theta/\partial s$ 才补上后者，$\partial\pi_\theta/\partial\theta$ 则是固定当前状态时参数的直接作用。真实 actor 读取带噪观测与目标，完整图还需接入观测映射。

与 PPO 对采样动作的对数概率乘以优势估计不同，这条路径直接求“动作变化怎样改变预测回报”。论文把它称作 analytic policy gradient，即通过模型计算的一阶梯度。它是**学到的替代模型目标的梯度**，并不自动等于真实模拟器期望回报的无偏梯度。

低方差和模型偏差可以同时存在：BPTT 减少了短时域上仅靠采样估计动作影响的噪声，但需要模型提供有用的局部导数。

因此逐步计算动作偏导仍不够：早先动作留下的状态变化也必须保留。第 4.5 节会将这两部分化成数字。

### 4.2 终止为什么要变成概率

模拟器的终止标记 $d_t\in\{0,1\}$ 是硬事件。在想象轨迹中，模型输出 $\hat d_t\in[0,1]$，并累计软存活权重：

$$
\hat c_0=1,\qquad
\hat c_{t+1}=\hat c_t(1-\hat d_{t+1}).
$$

展开递推，$\hat c_t=\prod_{j=1}^{t}(1-\hat d_j)$；它累积的是到达状态 $t$ 后仍继续的软权重，用于下一次转移的回报。早期动作若提高某一步终止概率，就会压低此后奖励和末端价值的权重，给策略增加一条可微反馈路径。

例如连续两步的终止概率分别为 0.1 和 0.2，则 $\hat c_1=0.9$、$\hat c_2=0.72$。它们是模型内的软权重，不是对两步实测成功率的报告，也不要求把训练时的终止判据改成随机判据。

注意时间下标：论文用 $\hat c_t$ 加权转移产生的 $\hat r_{t+1}$。第一步奖励的权重为 $\hat c_0=1$，到达下一状态后的终止概率再降低后续回报的权重；不能把目标中的每个 $\hat c_t$ 一律替换成 $\hat c_{t+1}$，否则会改变终止转移本身的奖励口径。

### 4.3 完整的短时域目标

每次从缓冲区抽取初始状态与上下文，重新注入传感噪声，滚动 $H=32$ 步：

$$
\begin{aligned}
\hat J(\theta)&=\mathbb E\Bigl[
\sum_{t=0}^{H-1}\gamma^t\hat c_t\hat r_{t+1}\\
&\qquad+\gamma^H\hat c_H V_\psi(\hat s_H,g_H,\xi)
\Bigr].
\end{aligned}
$$

这是论文 Equation 2。$\gamma$ 为逐步折扣，默认 0.99；$\psi$ 是 critic 参数，$V_\psi$ 估计末端之后的价值。每个窗口内奖励先乘折扣、再乘到该转移之前的存活权重，末端价值则用 $\gamma^H\hat c_H$。32 步想象与八步拟合承担不同任务，控制时间换算见第 1.2 节。

<figure class="article-figure" id="fig-supermimic-horizons">
  {{< post-image src="assets/short-horizon-gradients.webp" alt="两个训练时域：上行用记录动作自回归八步并比较预测与模拟器真值，下行用当前策略想象三十二步，将窗口内奖励和末端价值一起反向传播到策略" >}}
  <figcaption>
    <span class="article-figure__number">图 2</span>
    <span class="article-figure__text">上行学习模型参数，监督真值只进入损失，不替换中间预测。下行的每个组合块包含 actor 与模型的一步计算，更新 actor 并固定模型权重；末端 critic 提供标量价值。两个时域属于不同训练阶段，各步复用同一组模型参数。图中省略目标、物理上下文、观测噪声和各奖励项，完整权重见式中的折扣与存活因子。</span>
  </figcaption>
</figure>

### 4.4 冻结权重，仍然要让梯度通过输入 {data-short-id="section-4-4"}

策略更新时，世界模型参数不更新，但动作必须能通过模型影响回报。因此下面两个操作含义不同：

```text
固定世界模型参数 ω：不计算或不应用对 ω 的参数更新
保留状态和动作的计算图：仍计算回报对 actor 参数 θ 的导数
```

如果把整个模型前向放进 `no_grad`，或每一步都 `detach` 预测状态，策略所需的时间反向传播路径就被切断了。critic 在 actor 更新中的使用也有同样区别：可以不更新其参数，同时保留末端价值对末端状态的导数。

在 PyTorch 中还应区分 `eval()`：它切换 Dropout、BatchNorm 等层的行为，本身既不冻结参数，也不关闭自动求导。是否更新某组权重、是否保留动作到回报的计算图，是两个需要分别控制的决定。[PyTorch 自动求导说明](https://docs.pytorch.org/docs/2.14/notes/autograd.html#evaluation-mode-nn-module-eval)

### 4.5 两步手算：固定模型怎样指导策略 {#bptt-example}

为了把长公式变成可核对的数字，考虑一个一维、两步的控制问题。它只保留“动作改变状态、状态产生奖励”这条路径：

$$
\begin{aligned}
s_0&=0,\\
a_0=a_1&=\theta,\\
s_{t+1}&=s_t+2a_t,\\
r_{t+1}&=-(s_{t+1}-1)^2.
\end{aligned}
$$

模型增益 2 固定；为便于手算，把 actor 简化成每步都输出同一个标量参数 $\theta$。真实 actor 会根据各步的新观测与目标输出不同动作，但各步复用同一组策略参数。暂时令 $\gamma=1$，忽略终止、噪声和 critic。这组构造值用于说明链式法则，与论文 G1 实验无关。

第一步 $s_1=2\theta$，第二步 $s_2=4\theta$，于是：

$$
J(\theta)=-(2\theta-1)^2-(4\theta-1)^2,
$$

$$
\frac{\mathrm dJ}{\mathrm d\theta}
=-4(2\theta-1)-8(4\theta-1)
=12-40\theta.
$$

当 $\theta=0.1$ 时，两步状态为 0.2、0.4，总回报为 −1，梯度为 8。做一次学习率 0.01 的梯度上升，$\theta$ 变为 0.18，回报提高到 −0.488。整个过程中模型的增益始终为 2，**改变的是策略，提供方向的是固定模型对动作的导数。**

第二步的导数来自 $s_2=s_1+2\theta$：$\mathrm ds_1/\mathrm d\theta=2$，当前动作又贡献 2，总计为 4。若传入的 $s_1$ 被 detach，第二步只剩当前动作贡献。在 $\theta=0.1$ 处，这种计算图得到：

$$
\begin{aligned}
\frac{\mathrm dr_1}{\mathrm d\theta}
&=-2(0.2-1)\times2=3.2,\\
\frac{\mathrm dr_2}{\mathrm d\theta}\bigg|_{\mathrm{detach}}
&=-2(0.4-1)\times2=2.4.
\end{aligned}
$$

合计 5.6。前向值没有变，少算的是早先动作对第二步回报的影响。

可以用不依赖深度学习框架的有限差分核对完整梯度：

```python
from math import isclose

def return_two_steps(theta):
    state, total = 0.0, 0.0
    for _ in range(2):
        state += 2.0 * theta
        total -= (state - 1.0) ** 2
    return total

theta, epsilon = 0.1, 1e-6
finite_difference = (
    return_two_steps(theta + epsilon)
    - return_two_steps(theta - epsilon)
) / (2.0 * epsilon)
analytic_gradient = 12.0 - 40.0 * theta
assert isclose(finite_difference, analytic_gradient, rel_tol=1e-8)
print(f"gradient={analytic_gradient:.1f}, return={return_two_steps(theta):.3f}")
```

输出为 `gradient=8.0, return=-1.000`。SuperMimic 把同样的依赖关系扩展到高维身体状态、目标条件策略、软终止和末端价值，使用自动微分完成沿时间的计算。

<details id="frozen-model-autograd">
<summary>可选：用 PyTorch 查看固定模型参数时的梯度</summary>

若已经安装 PyTorch，可以对同一个两步目标直接求导。用一个固定的参数 `gain` 表示动力学增益，它不接收梯度；`theta` 仍通过乘法与状态累积影响回报：

<div style="break-inside: avoid">

```python
import torch

gain = torch.nn.Parameter(
    torch.tensor(2.0, dtype=torch.float64), requires_grad=False
)
theta = torch.tensor(0.1, dtype=torch.float64, requires_grad=True)
state = torch.zeros((), dtype=torch.float64)
total_return = torch.zeros((), dtype=torch.float64)
for _ in range(2):
    state = state + gain * theta
    total_return = total_return - (state - 1.0).square()

total_return.backward()
print(f"actor gradient={theta.grad.item():.1f}")
print(f"model gradient={gain.grad}")
```

输出为 `actor gradient=8.0` 和 `model gradient=None`。

</div>

固定模型参数与保留 actor 梯度在同一张计算图中同时成立。对完整 `nn.Module` 可以用 `requires_grad_(False)` 固定参数；若把这里的状态转移前向放进 `torch.no_grad()`，输出就不再保留 actor 所需的这条依赖。

这段代码只验证标量计算图，不包含学习动力学、机器人仿真或策略优化器。原来的标准库有限差分不依赖 PyTorch，仍可单独运行。

</details>

### 4.6 交互实验：轨迹相同，更新方向也可能相反 {#gradient-lab}

打开[两步策略梯度实验](/labs/supermimic/)，可以调整 $\theta$、替代模型的增益与偏移，以及梯度上升的学习率。参照转移固定为 $s'=s+2a$，替代转移为 $s'=s+ba+c$；两步都输出 $a=\theta$，每步奖励仍是 $-(s'-1)^2$。模型参数 $b,c$ 在每次策略更新中固定。

<div style="break-inside: avoid">

依次载入三个预设。前两行模型为 $b=2,c=0$，第三行改为 $b=-2,c=0.4$；各行起始的两步状态都为 0.2、0.4：

| 预设 | 策略梯度 | 更新后参照回报 |
| --- | ---: | ---: |
| 完整 BPTT | 8 | −0.488 |
| 状态 detach | 5.6 | −0.61472 |
| 反向模型 | −8 | −1.768 |

</div>

各行都从 $\theta=0.1$、回报 −1 开始，学习率为 0.01。第一行与前面的手算一致；第二行的前向轨迹不变，但丢失了一条跨步依赖。第三行中，**两步预测与参照都相同，替代目标的解析梯度也能通过有限差分核对，却把参照系统的回报从 −1 降到 −1.768。** 同时，替代模型自己预测的更新后回报升到了 −0.488。

先只切换 BPTT／状态 detach，就能隔离跨步求导的作用；再恢复完整梯度、换成反向模型，则隔离模型导数的作用。两次对照分别检查计算图是否完整、替代方向是否改善参照执行，不能只看模型自己的更新后回报。

这里是与前文一致的一维构造问题，没有模拟接触，也没有加入终止、critic 或观测噪声。表中的回报和梯度用于说明计算关系，不能作为论文算法的性能比较。

## 5. Critic：让短窗口考虑更远的恢复与平衡 {#critic}

如果只优化 0.64 s 内的奖励，策略可能偏爱暂时贴合参考、却把身体送进更难恢复的状态。critic 给窗口末端提供未来价值，让 actor 在短滚动中也考虑之后的影响。

论文的 critic 为 $V_\psi(\hat s_t,g_t,\xi)$，读取状态、目标和物理上下文。它比部署 actor 拥有更多训练信息。部署时不需要运行这个价值网络。

<div style="break-inside: avoid">

可以先用一组构造的回报理解它的作用。假设两种策略参数在训练模型中产生 A、B 两条短轨迹，末端系数同为 $\gamma^H\hat c_H=0.5$。表中的窗口回报已经应用折扣与存活权重：

| 短轨迹 | 窗口回报 | 末端估值 $V_\psi$ | Actor 目标 |
| --- | ---: | ---: | ---: |
| A | 0.50 | 0.10 | 0.55 |
| B | 0.48 | 0.20 | 0.58 |
{.table-readable}

</div>

A 的目标为 $0.50+0.5\times0.10=0.55$，B 为 $0.48+0.5\times0.20=0.58$。只看窗口内奖励会偏向 A，加入末端估值后则偏向 B。直观上，B 可以稍微牺牲当前贴合度，换一个更有利于后续恢复的末端状态。这张表只说明目标怎样使用价值估计；实际改善仍取决于 critic 是否估得可靠。

在 SuperMimic 中，critic 通过末端价值项参与 actor 目标；在 [PPO 后训练管线](../rlhf-rlvr-rlcd/#reward-model-and-critic)中，value critic 通常为优势估计提供基线。网络都在预测未来回报，但接入策略更新的位置不同。

critic 的目标只从想象轨迹计算，采用以下递推：[论文 Equation 3](https://arxiv.org/pdf/2610.28480v1#page=5)

$$
\begin{aligned}
\hat R_H&=V_\psi(\hat s_H,g_H,\xi),\\
\hat R_t&=\hat r_{t+1}+\gamma(1-\hat d_{t+1})\\
&\quad\cdot\left[(1-\lambda)V_{t+1}+\lambda\hat R_{t+1}\right],\\
\mathcal L_V(\psi)&=\mathbb E\sum_{t=0}^{H-1}(V_t-\hat R_t)^2.
\end{aligned}
$$

其中 $V_t=V_\psi(\hat s_t,g_t,\xi)$，$\lambda$ 是回报混合系数，默认 0.95。计算从窗口末端开始：先设 $\hat R_H=V_H$，再按 $H-1,H-2,\ldots,0$ 倒推。全部目标算好后固定，再拟合 critic；论文没有另用指数滑动平均的目标 critic 网络。

取两步看，倒推的第一步为：

$$
\begin{aligned}
\hat R_2&=V_2,\\
\hat R_1&=\hat r_2+\gamma(1-\hat d_2)V_2.
\end{aligned}
$$

末步的两项混合因相同而合并。再算 $\hat R_0$ 时，$\lambda=0$ 接 $V_1$，$\lambda=1$ 则接刚算出的 $\hat R_1$；后者展开后正是两步加末端价值的完整回报。中间值混合这些长度。$\lambda$ 改变 **critic 监督目标**，不改写 actor 的 Equation 2。

“Bootstrap”补上的是末端价值，不额外生成真实未来轨迹。同批想象有两种用法：actor 保留 $V_\psi$ 对末端状态的导数，critic 用停止梯度的轨迹和 $\hat R_t$ 更新自身参数。复用轨迹并没有合并优化对象。

作者把这个更新与 SHAC 的短时域 actor–critic 联系起来，但这里使用的是学到的动力学模型与软存活权重。与之相比，直接对可微模拟器求导的路线依赖模拟器自身的梯度接口。

critic 的实验证据有两部分，不能只看最终跟踪回报：

- **允许更短窗口。** 有 critic 时，$H=16$ 能达到无 critic 的 $H=32$ 的表现；两者在 $H=8$ 都未达到目标回报，无 critic 在 $H=16$ 也未达到。
- **改变恢复行为。** 在仿真静态 T-pose 测试中，施加 0.5–4 m/s 的速度扰动，有 critic 的策略在 0.5–2.4 s 内稳定；无 critic 的策略在 0.5 m/s 时仍持续踉跄，在 4 m/s 时跌倒。

这里的扰动单位是速度增量，不能把它改写成以牛顿计的外力，也不能直接当作真机推搡测试。

### 5.1 用两步算例核对存活与末端价值 {#survival-credit}

前面的交互实验省略了终止和 critic。现在另外构造一个两步问题，核对这两条反向路径：模型、终止函数和价值函数的系数都固定，但它们的输出仍随策略产生的状态改变。[下载标准库脚本](survival_credit.py)，可以分别保留或切断存活权重、末端价值对状态的梯度。

<details>
<summary>展开函数定义、三种梯度对照与运行方法</summary>

仍令 $s_0=0$、两步动作均为 $\theta$，转移为 $s_{t+1}=s_t+2\theta$；本节改用以下构造函数：

$$
\begin{aligned}
r(s)&=1-(s-1)^2,\\
d(s)&=\operatorname{sigmoid}\bigl(5(s-0.6)\bigr),\\
V(s)&=1.2-(s-0.8)^2.
\end{aligned}
$$

奖励和终止均在到达状态上计算。取 $\theta=0.1$、$\gamma=0.9$，有 $s_1=0.2$、$s_2=0.4$，$c_0=1$、$c_1\approx0.880797$、$c_2\approx0.643914$，$V(s_2)=1.04$。两步目标具体为：

$$
\begin{aligned}
J_2&=r(s_1)+\gamma c_1r(s_2)\\
&\quad+\gamma^2c_2V(s_2).
\end{aligned}
$$

到达 $s_1$ 后的终止只减少后两项，不抹掉第一步奖励。

| 反向路径 | 两步目标值 | 策略梯度 |
| --- | ---: | ---: |
| 全部保留 | 1.409772 | 4.505054 |
| 只切断存活权重的梯度 | 1.409772 | 8.674069 |
| 只切断末端价值的输入梯度 | 1.409772 | 2.836028 |
{.table-readable}

三行前向函数相同。求导时分别对奖励 $r$、权重 $c$ 和末端 $V$ 使用乘法法则，三类贡献约为 7.005、−4.169、1.669。

例如末端路径含 $V'(s_2)=0.8$ 与 $\mathrm ds_2/\mathrm d\theta=4$，贡献 $\gamma^2c_2\times0.8\times4\approx1.669$。detach 移除对应导数，固定函数系数则不会；完整有限差分约为 4.505054。

本节奖励增加了常数 1。由于存活权重依赖策略，这个常数也进入存活梯度；在这种可终止目标中，奖励平移会改变优化方向。因此表内三行使用同一套奖励比较，不能直接用它们与前一节梯度 8 的差值归因于某个单独因素。

脚本还用两项独立关系检查时间下标：第一步必定终止时，保留第一步奖励，去掉之后的回报；当 $\lambda=1$ 时，critic 递推的 $R_0$ 与两步目标的标量值一致。后者用于核对递推，不改变 critic 拟合时固定监督目标的约定。

```bash
python3 -B survival_credit.py --check
python3 -B survival_credit.py --theta 0.2 --gamma 0.9
```

只需要 Python 3.10+ 标准库。`--check` 核对 500 组固定种子的输入、完整梯度的有限差分、$\lambda=0/1$ 两种递推端点、终止奖励的下标、detach 的前向一致性和错误输入。[参考输出](assets/survival-credit-results.json)包含函数假设、三种反向配置与未舍入数值。这些固定标量函数没有拟合世界模型或 critic，也不提供机器人控制性能。

</details>

## 6. G1 的观测、动作与网络结构 {#interfaces}

训练时，世界模型与 critic 为 actor 提供学习信号；部署时，完整参考目标与本体历史经过 actor，直接形成低层控制设定值。[图 3](#fig-supermimic-deployment) 把这两条路径放在一起，便于逐项核对哪些信息可以带到真机。

<figure class="article-figure" id="fig-supermimic-deployment">
  {{< post-image src="assets/train-deploy-interface.webp" alt="训练与真机部署的区别：训练模型读取模拟器转移和物理上下文；部署的运动编码器读取未来十帧参考，三十二维潜变量与十帧本体历史进入共享解码器，输出二十九维动作，经关节设定值与 PD 控制 G1" >}}
  <figcaption>
    <span class="article-figure__number">图 3</span>
    <span class="article-figure__text">左侧概括训练信号，模型拟合与策略改进在不同阶段进行。右侧为默认完整参考跟踪接口：十帧参考经编码器形成 32 维潜变量，每帧 93 维的十帧本体历史直接输入解码器，29 维动作以 50 Hz 更新关节设定值。物理上下文、世界模型和 critic 用于训练，真机反馈回到本体观测。</span>
  </figcaption>
</figure>

### 6.1 部署 actor 看见什么

策略使用最近十帧本体观测。每一帧由五部分组成：

| 观测 | 维数 | 论文中的逐维噪声 |
| --- | ---: | --- |
| 相对默认姿态的关节位置 $q-q^0$ | 29 | $U[-0.01,0.01]$ rad |
| 关节速度 $\dot q$ | 29 | $U[-0.5,0.5]$ rad/s |
| IMU 底座角速度 | 3 | $U[-0.2,0.2]$ rad/s |
| 底座坐标系中的投影重力 | 3 | $U[-0.05,0.05]$ |
| 上一步动作 $a_{t-1}$ | 29 | 不加噪声 |

合计每帧 93 维，十帧为 930 个标量。历史观测提供速度、运动趋势及部分不可观测因素的线索；这不等于 actor 直接读到了完整模拟器状态或摩擦参数。

运动目标编码器读取未来 $K=10$ 帧参考动作。这里的“未来”来自已知参考序列，而非从真机未来状态取得的信息。完整参考跟踪接口需要参考输入，不能据此把策略描述成无需目标序列的自主行为系统。

### 6.2 目标编码器与共享解码器

策略分成两段：

$$
\begin{aligned}
z&=\operatorname{enc}_{\theta,i}(g)\in\mathbb R^{32},\\
a&=\operatorname{dec}_\theta(z,o_{\mathrm{history}}).
\end{aligned}
$$

32 维潜变量经 `tanh` 限幅。不同目标接口使用各自的编码器，复用同一个解码器。默认运动编码器的目标是未来参考动作；速度编码器则还读取历史观测特征。

| 网络 | 输入与输出 | 隐藏层宽度 |
| --- | --- | --- |
| 动力学模型 | 状态、动作、上下文 → 下一状态 | 2048、2048、2048 |
| 运动目标编码器 | 未来十帧参考 → 32 维潜变量 | 2048、1024、512、256 |
| 共享解码器 | 潜变量、十帧观测 → 动作 | 2048、1024、512、256 |
| 每个接口的 critic | 状态、目标、上下文 → 标量价值 | 256、128 |
| 速度编码器 | 归一化速度命令、历史特征 → 潜变量 | 256、256 |
{.table-readable}

这些是附录 Table A.4 给出的 MLP 隐藏宽度。这里没有把世界模型或策略主干改成 Transformer。

### 6.3 输出是关节设定值

动作映射为：

$$
q^{\mathrm{sp}}=\alpha a_t+q^0.
$$

PD 再由设定值产生控制作用。论文沿用 BeyondMimic 的低增益，指出设定值更像关节力矩的代理变量，因而目标位置不是电机精确到达的承诺。这个真机闭环直接调用 actor，不包含训练中的世界模型滚动与反向传播。

## 7. 奖励、终止与物理随机化 {#reward-randomization}

### 7.1 跟踪奖励约束身体运动

主任务沿用 BeyondMimic 的跟踪奖励，包含身体位置、朝向、线速度和角速度，以及根部位置与朝向。例如身体位置项为：

$$
r_{\mathrm{body\ pos}}=
\exp\left(-\frac{1}{|\mathcal T|}
\sum_{b\in\mathcal T}\frac{\|p_b^{\mathrm{des}}-p_b\|^2}{0.3^2}\right),
$$

其中 $\mathcal T$ 是被跟踪身体部件集合，位置按米计；0.3 m 是该项的误差尺度。四个身体跟踪项权重均为 1，根部位置与朝向项权重均为 0.5。此外还有动作变化惩罚和关节限位惩罚。每个奖励项都乘以 $\Delta t=0.02$ s。

论文作了两处调整：去掉自碰撞惩罚，将关节限位惩罚权重从 −10 降为 −2。作者解释，原有随机策略可能通过让相邻身体部件压在一起抑制动作噪声，虚增速度跟踪奖励；确定性想象策略没有同样的收益动机。这是针对特定奖励利用方式的设计理由，不能理解成自碰撞在真实硬件上永远不需要约束。

### 7.2 失败判据是相对参考的根部偏差 {data-short-id="section-7-2"}

运动跟踪回合在以下任一条件成立时终止：

$$
|e_{p,z}|>0.25\ \mathrm m,\qquad
e_{\mathrm{tilt}}>0.8.
$$

前者是根部高度相对参考的误差；后者是参考与机器人根部坐标系中重力方向的 $z$ 分量之差的绝对值。对直立参考，0.8 大约对应 78° 倾斜。**0.8 是重力分量差阈值，不能直接写成 0.8 rad。**

翻滚或倒立参考本身会改变朝向，因此这里比较的是与参考的偏差，不能一律使用相对世界竖直方向的倾角。论文也没有像 BeyondMimic 那样因末端偏差终止。

### 7.3 随机物理参数训练模型与策略

每回合采样的上下文包括：

| 参数 | 分布 |
| --- | --- |
| 地面摩擦系数 | $U[0.3,1.2]$ |
| 关节标定偏移 | 每关节 $U[-0.01,0.01]$ rad |
| 躯干质心的 $x$ 偏移 | $U[-0.025,0.025]$ m |
| 躯干质心的 $y,z$ 偏移 | 各 $U[-0.05,0.05]$ m |

世界模型接收这些上下文；actor 通过带噪本体历史学习控制。论文去掉训练中的根部速度推扰，因为未作为输入的外部推扰会造成确定性模型无法解释的状态突变。作者发现物理参数随机化已足以支持文中真机迁移，但这不排除未来显式建模外力或使用真机数据的价值。

## 8. 动作数据：为什么要先排除物理不可行样本 {#motion-data}

主实验使用公开的 **G1 重定向 BONES-SEED** 数据。并不是所有人体动作在没有物体、只有平地的机器人环境里都有可行对应：坐椅子、爬梯子或站在箱子上的动作需要外部支撑，重定向还可能造成穿地或悬空。

附录 E 的筛选过程为：

| 阶段 | 剩余片段数 | 本阶段移除 |
| --- | ---: | ---: |
| 原始 G1 重定向数据 | 142,220 | — |
| 动作名称过滤后 | 129,667 | 12,553 |
| 几何可行性过滤后 | 129,514 | 153 |

第一轮按名称去掉依赖楼梯、梯子、箱子、椅子等对象的片段。第二轮对动作做 MuJoCo 前向运动学，检查名称没有揭示的问题：

- **高处支撑：** 最低身体连杆高度持续至少 0.6 s 高于 0.20 m。
- **穿地：** 最低连杆高度低于 −0.12 m，或超过 80% 的片段时间低于 −0.08 m。
- **静态悬空：** 至少 0.5 s 双脚离地超过 0.02 m，同时骨盆直立、接近站立高度且身体几乎静止。

最后一项使用脚部碰撞几何与地面的精确距离，而非脚部连杆原点的高度；静止门控将正常的弹道跳跃排除在外。这些阈值针对 G1 的 50 Hz 数据，不能原样推广到任意机器人。

过滤说明了论文结论的适用范围：它扩展的是**平地上可执行的人体动作覆盖**，没有证明一个自由站立的机器人可以在缺少椅子时跟踪所有坐椅子动作。

训练还使用基于回报的重置采样。时间轴分为 1 s 小段，50% 重置均匀采样，40% 偏向当前低回报段，10% 按历史困难权重采样。这样，难动作获得更多练习，学会后仍能保留部分训练机会。

## 9. 主实验：算力与覆盖率分别怎样读 {#compute}

### 9.1 单卡三小时超过 SONIC 的哪个指标

主比较使用 SONIC 已发布检查点，基线训练成本引用其报告值；SuperMimic 的成本在 H100 80 GB SXM5 上测量。两者在同一组 129,514 段动作上评分。[论文 Section 4.1、Figure 3、Appendix F](https://arxiv.org/pdf/2610.28480v1#page=6)

| 项目 | SONIC 已发布检查点 | SuperMimic 单卡检查点 | SuperMimic 双卡检查点 |
| --- | --- | --- | --- |
| 训练 GPU | 128 × L40 | 1 × H100 | 2 × H100 |
| 墙钟时间 | 168 h | 3 h | 9.8 h |
| 按卡数乘时间计 | 21,504 GPU-h | 3 GPU-h | 19.6 GPU-h |
| 主比较归一化回报 | 0.90 | 已超过 0.90 | 亦超过基线 |
| 基准失败动作数 | 179 | 25 | 0 |
{.table-readable}

这里的归一化回报，是整回合**未折扣**奖励和除以它能取得的最大值。提前终止会损失后续回报，因此这个指标同时反映跟踪质量和完整执行程度，不能等同于二元成功率。

<figure class="article-figure" id="fig-supermimic-scaling">
  {{< post-image src="assets/compute-scaling.webp" alt="SuperMimic 原论文实验曲线：单卡与双卡回报超过 SONIC 检查点，数据从一小时扩展到二百六十四小时时到目标回报的算力缓慢增长，八步状态预测误差保持在相近范围" >}}
  <figcaption>
    <span class="article-figure__number">图 4</span>
    <span class="article-figure__text">来源：SuperMimic v1，Figure 3。左图比较同一动作基准上的检查点评分；右图是 1、7、40、264 h 的数据子集实验。右下为按预设名义误差归一化的八步状态预测误差，不是以米计的关节位置误差。</span>
  </figcaption>
</figure>

### 9.2 “超过 1000 倍”不是同卡同数据的纯算法加速比

按报告预算直接计算：

$$
\frac{168}{3}=56,\qquad
\frac{128\times168}{1\times3}=7168.
$$

所以作者保守表述为墙钟时间减少超过 50 倍、GPU-hours 减少超过 1000 倍。三小时包括模拟器采集、世界模型拟合和策略更新，**不包括训练后运行的检查点评估**。

这组比较有两个明确差异：SuperMimic 使用约 264.56 h 的公开动作子集，SONIC 的完整训练集为 611 h；H100 与 L40 也不是同一种 GPU。因此 GPU-hours 是硬件预算指标，不能直接转换成等比例 FLOPs、能耗或费用。它有力展示了预算差距，但不能单独识别所有算法因素的因果贡献。

作者为此还做了统一设定的 PPO-Sim 对照，见下一节。这比只看跨系统的 7168 倍预算比更适合分析方法本身。

### 9.3 零失败的评估条件

每段动作都从首帧播放一次，脚部摩擦为 1.0，不加域随机化或观测噪声，使用确定性物理。各策略使用自身的执行器增益、动作缩放和训练环境的观测构造方式；失败统一按 SuperMimic 的根部高度／倾斜终止条件判断。

SONIC 自身的成功判据还涉及根部与末端高度偏差，与这里并不相同。读者不能把表中的 179 直接当成在 SONIC 原始评估协议下复现出的失败数。

括号内是各组的总片段数，后三列是失败片段数。SuperMimic 的单卡和双卡结果分别来自 3 小时和 9.8 小时的训练。

| 动作组 | SONIC | 单卡 | 双卡 |
| --- | ---: | ---: | ---: |
| 侧滚（22） | 22 | 2 | 0 |
| 360°／180°／90° 翻转（44） | 44 | 1 | 0 |
| fire-in-the-hole 转身（20） | 3 | 3 | 0 |
| 交叉腿（10） | 9 | 0 | 0 |
| 躺下、休息与起身（99） | 28 | 8 | 0 |
| 立定远跳（24） | 15 | 0 | 0 |
| 一组舞蹈动作（8） | 8 | 0 | 0 |
| 其他动作（129,287） | 50 | 11 | 0 |
| 合计（129,514） | 179 | 25 | 0 |

表格对应附录 Table A.8。难动作的组内结果比总成功比例更能显示差别：SONIC 在这里未覆盖全部 44 段翻转和 22 段侧滚，单卡 SuperMimic 已明显改善。

但这些评估动作都是两种方法的**训练动作**。一次确定性执行无失败，说明该检查点在指定协议下覆盖了这组动作；它不测未见动作泛化，也不测随机扰动下的重复可靠性。附录另报告 SONIC v1.1 检查点失败 239 段，主表的 179 仍指最初发布检查点，不能混用。

## 10. 消融：收益来自哪里 {#ablations}

### 10.1 统一任务下，与模拟器 PPO 比较

在 LAFAN1 的 40 个片段、2.45 h 动作上，PPO-Sim 与 SuperMimic 共享动作、观测、奖励、终止、随机化、actor／critic 网络大小和评估协议。PPO-Sim 使用 BeyondMimic 的 PPO 超参数，每卡 8192 个并行环境，是 SuperMimic 的两倍。

SuperMimic 在单卡 1.2 h 内达到评估回报 0.82；PPO-Sim 在 18 h 预算内未达到这一值，单卡、四卡、八卡最终回报分别约为 0.60、0.70、0.72。

这说明在作者测试的同任务设定中，单纯增加 PPO 仿真并行规模并未弥合差距。它也有实验边界：这是给定 PPO 配置的对照，不是对所有可能调参方案的穷尽比较。

<figure class="article-figure" id="fig-supermimic-critic">
  {{< post-image src="assets/ppo-critic-ablation.webp" alt="SuperMimic 原论文受控对照：单卡模型训练比模拟器 PPO 更快达到高回报，critic 支持十六步短时域，默认三十二步达到目标最快" >}}
  <figcaption>
    <span class="article-figure__number">图 5</span>
    <span class="article-figure__text">来源：SuperMimic v1，Figure 4。左图为完整片段上的检查点评估；右图为训练回报及达到目标所需时间，训练初始状态受重置采样影响，两种回报口径不同。叉号表示未达到 0.82，阴影标出默认 H=32。</span>
  </figcaption>
</figure>

### 10.2 更多动作没有同比增加动力学预测难度 {data-short-id="section-10-2"}

数据长度从 1、7、40 h 扩到 264 h 时，八步状态预测误差保持在 0.007–0.011，达到目标回报所需 GPU-hours 增长缓慢。

这个误差按预设名义误差归一化，在线测量于策略滚动数据，且只计状态。不能将 0.007 解读成 7 mm，也不能据此得出对任意外部分布都准确的结论。

结果支持“同一身体的动力学可被多段动作摊销学习”的解释。不过四个数据规模点并不足以建立适用于任意机器人、任意接触任务的通用 scaling law。

### 10.3 想象滚动更快，解析梯度还减少所需步数 {data-short-id="section-10-3"}

这两项收益通过不同实验测量：

- **吞吐率：** 在 H100 上、实际使用的 2k–16k 并行规模中，世界模型比 MuJoCo Warp 快超过 10 倍；64k 时约为 62 倍。
- **优化所需步数：** 在 LAFAN1 的行走、跑步、冲刺子集上，与同样在世界模型内运行的 PPO-WM 比，SuperMimic 达到 PPO-WM 最佳训练回报所需的想象步数约少 64 倍。

<figure class="article-figure" id="fig-supermimic-efficiency">
  {{< post-image src="assets/rollout-gradient-efficiency.webp" alt="SuperMimic 原论文机制实验：世界模型每秒控制步数高于 MuJoCo Warp；同在世界模型中训练时，BPTT actor–critic 比 PPO-WM 用更少想象步数达到相同训练回报" >}}
  <figcaption>
    <span class="article-figure__number">图 6</span>
    <span class="article-figure__text">来源：SuperMimic v1，Figure 5。左图一步对应 50 Hz 控制周期，模拟器每步计算四个 5 ms 物理子步；世界模型使用训练所用的 TF32。右图横轴为想象步数而非时间，PPO-WM 图例表示并行滚动数乘每条滚动的步数。</span>
  </figcaption>
</figure>

右图把“模拟器被更快模型替代”这个因素基本固定下来，进一步观察可微策略更新的步数效率。它使用的子集、目标回报与成本口径都与 SONIC 主比较不同，所以不能把 10、64、1000 等数字简单相乘，得到一个新的总加速结论。

### 10.4 想象更长并非总是更好

默认 $H=32$ 达到目标回报最快。从 64 增至 128 步，达到目标的时间接近三倍，最终回报反而下降；128 步也是该实验在 H100 上能够容纳的最长时域。

更长计算图会增加反向传播成本和模型误差暴露，也可能使优化更困难。论文实测确定了这一取舍，但没有将上述因素分别量化。critic 的作用是让有限窗口有价值地连接未来，而不是无限延长动力学反向传播。

作者表示尝试多个随机种子后训练较稳定，主图未报告种子变化范围。因此这些曲线适合解释所报告的趋势，不能当作具有完整置信区间的跨种子统计结果。

## 11. 真机迁移：同一个跟踪器覆盖多类动作 {#real-robot}

论文在物理 Unitree G1 上部署同一个通用运动跟踪器，无需按动作分别调参。Figure 6 展示跳步、侧滚、90° 翻转和原地 360° 翻转，覆盖了行进、躯干与肢体接地、空中姿态变化等情况。

<figure class="article-figure" id="fig-supermimic-hardware">
  {{< post-image src="assets/g1-real-robot.webp" alt="SuperMimic 原论文 G1 真机连续帧：依次为跳步、侧滚、九十度翻转和原地三百六十度翻转，同一个通用跟踪策略完成四类动作" >}}
  <figcaption>
    <span class="article-figure__number">图 7</span>
    <span class="article-figure__text">来源：SuperMimic v1，Figure 6。四行从上到下分别为跳步、侧滚、90° 翻转、原地 360° 翻转。第一、三、四行帧间隔为 0.2 s，第二行为 0.3 s；这是动作连续帧展示，没有给出重复试验成功率。</span>
  </figcaption>
</figure>

策略由只用模拟器转移拟合的模型训练，再部署到物理机器人。序列展示了这些动作的可执行性，但没有用真机数据修正动力学，也没有全动作库真机评测、逐动作重复成功率或复杂地形鲁棒性统计。

与 [Light-Loco-Parkour](../light-loco-parkour/)对照可以看到研究重点的差异：后者重点处理地形配对参考、技能衔接和深度视觉部署，SuperMimic 重点处理平地大动作库的跟踪训练效率。平地翻滚时发生复杂身体接触，不等于已经具备地形感知或物体交互能力。

## 12. 下游速度指令：共享控制器怎样接新接口 {#downstream}

### 12.1 从完整参考改为三维速度命令

完整参考描述未来身体运动，而速度命令只指定：

$$
g^{\mathrm{vel}}=(v_x,v_y,\omega_z).
$$

其中 $v_x,v_y$ 是机器人朝向坐标系中的平面根部速度，$\omega_z$ 是世界坐标系的偏航角速度。前两项随机器人朝向定义前后与左右。速度编码器把命令和历史观测特征映射到共享潜空间，再由同一解码器输出动作。

作者比较两种训练信号：

| 速度接口 | 命令与目标 | 学习信号 |
| --- | --- | --- |
| 文中的 distillation 基线 | 从参考动作读取速度 | 仍优化完整动作跟踪奖励 |
| RL 编码器 | 参考速度与均匀采样命令混合 | 直接优化速度跟踪任务奖励 |
{.table-readable}

这里的 distillation 是论文对接口训练方式的命名，不宜自行替换成“对教师动作做 MSE”。该基线仍通过世界模型中的参考跟踪奖励训练；RL 接口则直接面对部署命令对应的任务目标。

### 12.2 解码器参数固定，梯度仍可穿过它训练编码器 {data-short-id="section-12-2"}

速度编码器先改变 $z$，共享解码器将其变成动作，世界模型再预测运动；速度奖励沿相反方向穿过后两者，只更新速度编码器。两处固定权重仍允许输入导数通过。

解码器继续由运动跟踪目标更新，因而并非所有任务奖励共同更新整个策略。作者尚未验证让速度奖励也更新解码器是否有额外收益。

### 12.3 672 个阶跃命令测试

每个接口各自从头训练一轮，100,000 次迭代，速度接口和运动跟踪接口各占一半环境与想象 batch。RL 接口的命令来源一半为参考速度，一半为随机命令；随机范围为：

$$
\begin{aligned}
v_x&\in[-1.5,2]\ \mathrm{m/s},\\
v_y&\in[-1.32,1.32]\ \mathrm{m/s},\\
\omega_z&\in[-3.35,3.35]\ \mathrm{rad/s}.
\end{aligned}
$$

随机命令还以 0.1 概率置零，形成站立目标。使用参考命令的滚动额外带权重 0.1 的潜变量对齐损失，将速度 latent 拉向运动编码器的 latent。

评估时从站立开始保持命令 5 s。令 $u=(v_x,v_y,\omega_z)$，每次试验的相对稳态误差为：

$$
e_{\mathrm{ss}}=
\frac{\left\|\operatorname{mean}_{\text{最后 2 s}}
\bigl(u(t)-u^{\mathrm{cmd}}\bigr)\right\|_2}
{\|u^{\mathrm{cmd}}\|_2}.
$$

这里是**先对误差向量取时间平均，再求范数**，不是对逐时刻误差范数取平均。比如一维误差等时交替为 $+1$ 与 $-1$，前一种计算得到 0，后一种得到 1。因此该指标反映平均稳态偏差，不能单独判断速度是否平滑、是否振荡。公式沿用论文对平移速度与偏航角速度组成命令向量的口径，数值也不是位置误差或成功率。

每个命令执行四次，命令级得分取**未跌倒试验**的误差中位数；它不会自动把已跌倒试验计为一个大的有限误差。如果四次全部跌倒，Figure 7 将该命令画在 0.9 的上限；超过 0.9 的误差也在图中截到 0.9。这是绘图上限，不是误差的理论最大值。站立零命令被排除，避免分母为零。

三张命令平面各取 $15\times15$ 网格，去掉各自的零命令，得到 $3\times224=672$ 个阶跃响应：

- RL 编码器在 650 个响应上误差更低，distillation 基线在 15 个上更低。
- 两者的命令级相对误差中位数分别为 0.16 和 0.49。
- distillation 基线在 7 个命令上四次全部跌倒，均涉及平移加至少 2.8 rad/s 的快速转向，而动作库在这些区域几乎没有数据。

0.16 与 0.49 比较的是上述命令级相对误差，不意味着成功率为 84% 与 51%。还应同时看跌倒数量，因为只保留未跌倒试验的误差统计不能替代可靠性统计。

这个结果支持用任务奖励训练接口来覆盖参考数据稀疏的命令区域，但只是初步实验：每种策略只有一个训练种子，也不是在全部三维命令空间中连续扫描。“650 对 15”没有穷尽 672 的剩余响应，原文没有进一步说明其归类；不能把差出的 7 个直接认作“四次全部跌倒”的同一组命令。[论文 Section 4.5 与 Appendix G](https://arxiv.org/pdf/2610.28480v1#page=19)

## 13. 实现时先核对哪些参数 {#implementation}

附录 [Algorithm A.1](https://arxiv.org/pdf/2610.28480v1#page=15) 与 [Equations 1–3](https://arxiv.org/pdf/2610.28480v1#page=5) 对应[前面的阶段表](#phase-parameter-updates)。按各自更新对象读取下列 batch 和次数；完整复现还需机器人资产、动作预处理与物理配置。

下游速度接口另按第 12.2 节限制更新范围。默认训练参数如下：

| 项目 | 默认设置 | 核对要点 |
| --- | --- | --- |
| 模型拟合窗口 | 8 步 | 用预测状态自回归，输入记录的实际动作 |
| 世界模型 batch | 每次更新 10 个 batch，各 2048 个窗口 | 区分窗口数与转移数 |
| 想象窗口 | 32 步 | actor 每步读取重新加噪的观测 |
| 策略 batch | 4096 条想象滚动 | 初始状态和上下文来自回放 |
| 折扣／GAE | $\gamma=0.99$、$\lambda=0.95$ | 存活权重与末端 bootstrap 都要保留 |
| 仿真环境 | 每 GPU 4096 个 | 数据采集使用动作噪声 |
| 回放容量 | 每环境 1000 步 | 新转移覆盖最旧转移 |
| 学习率 | 单卡 $2\times10^{-4}$；双卡乘 $\sqrt 2$ | 模型、actor、critic 使用相同基础学习率 |
| Critic 拟合 | 每轮 5 个 epoch，各 4 个打乱 minibatch | 回报目标在拟合期间固定 |
| 训练长度 | 320,000 次迭代 | 前 250,000 次按 cosine 降至 0.03 倍，其后固定 |
{.table-readable}

世界模型和 critic 使用全局范数 1.0 的梯度裁剪；actor 先按全局范数 1.0 裁剪，再按元素 0.1 裁剪。论文还给出 update-to-data ratio 为 0.4、每次世界模型更新对应一次策略更新。复现时应核对这些量在训练调度中的计数单位，不能只靠名称推断每次要采集几步。

若模型误差高，先查带噪执行动作与标签是否对应；若值拟合良好却越训练越差，再查梯度路径和模型邻域导数。两者通过后，仍要从首帧执行完整片段并测受扰恢复，才能将替代目标的改进接回控制效果。

## 14. 这篇论文的贡献和边界 {#limitations}

SuperMimic 展示了一条可部署的人形控制训练路线：用普通刚体模拟器收集数据，在线学习共享动力学，用短时域 BPTT 和 critic 训练通用跟踪策略。主实验、受控 PPO 对照、吞吐率和 PPO-WM 消融从不同角度支持训练效率收益。

它还有四个需要继续研究的边界：

1. **模型只学过模拟器动力学。** 真机数据校正和借助可微模型进行系统辨识是后续方向；目前并没有实测的真机在线适应闭环。
2. **训练环境只有平地。** 地形、物体接触和感知条件会增加新的状态与动力学结构，不能直接沿用现有覆盖结论。
3. **多接口训练仍是初步设计。** 下游奖励不更新共享解码器，其他接口如何共同塑造控制能力尚未充分验证。
4. **动作覆盖与分布外泛化需要分别测量。** 训练动作的零失败、在线模型误差稳定和四类真机演示，各自提供不同证据，不能互相替代。

对机器人学习的启发是：扩大动作库时，值得单独分析哪些知识属于任务变化，哪些属于共享身体动力学。SuperMimic 的结果说明，在这组平地全身跟踪任务中，复用后者并直接利用其导数，可以大幅降低训练预算。

继续阅读 [MorphMimic](../morphmimic/) 时，可以把问题从“同一种身体覆盖更多动作”推进到“不同身体怎样共享网络”。按[项目说明](https://lzyang2000.github.io/morphmimic/)，MorphMimic 在 SuperMimic 的独立实现上增加统一关节布局、形态条件与本机动作映射。三机联合训练检验的是参与训练的身体能否共享模型和策略；SuperMimic 的动作库覆盖率与这种跨身体共享，应分别按各自的评估协议理解。

## 模仿到一半就终止，平均奖励还能直接比较吗？ {#worked-case}

设两段模拟都最多执行 100 步，每个存活步最多得 1 分，不折扣。甲只走了 20 步，每步都得 1 分。乙走满 100 步，每步得 0.8 分。按已执行步取平均，甲高于乙。

按整段累计，甲只有 20 分，乙有 80 分。若另外给终止转移一个惩罚，还要明确它落在哪一步。把跟踪质量、存活长度和累计回报分列，才能看出改动让动作更准、维持更久，还是两者兼有。

## 阅读自测与验收

### 模拟器、世界模型与策略各自负责什么 {#review-1 data-short-id="supermimic-self-check-answers"}

<details class="blog-question">
<summary>1. SuperMimic 需要可微的 MuJoCo 模拟器吗？</summary>

不需要。MuJoCo 产生状态转移样本，随后用这些样本拟合可微的世界模型。策略更新沿学到的模型反传，所以还要单独检查模型误差。

[回看模拟器中的策略采样](#section-2-1)

</details>

<details class="blog-question">
<summary>2. 世界模型先预训练一次，之后永久冻结吗？</summary>

不是。模型与策略交替更新，只在单次策略优化中固定模型参数。

[回看交替更新的三个阶段](#phase-parameter-updates)

</details>

<details class="blog-question">
<summary>3. 冻结模型参数为什么不能直接使用 no_grad？</summary>

冻结参数让优化器不再改变世界模型的权重，但动作到下一状态的导数仍要进入策略更新。若把整个模型调用放进 `no_grad`，就会在这一步切断策略需要的反向路径。

[回看固定参数后的梯度路径](#section-4-4)

</details>

<details class="blog-question">
<summary>4. 八步拟合窗口与三十二步想象窗口有什么区别？</summary>

前者监督动力学模型，后者用当前策略预测并优化控制回报。

[回看世界模型的拟合窗口](#32-八步自回归拟合而非只学单步)

</details>

<details class="blog-question">
<summary>5. Critic 是否需要部署到 G1？</summary>

不需要。Critic 在训练时补充想象窗口结束后的价值估计。部署时策略依据观测产生动作，无须为了取得这次动作再调用 Critic 估值。

[回看部署策略的输入](#61-部署-actor-看见什么)

</details>

### 训练成本与实验结论的边界 {#review-6}

<details class="blog-question">
<summary>6. 终止条件里的 0.8 是倾斜角的弧度数吗？</summary>

这里分别在参考根部和实际根部的坐标系中表示重力方向，再取两个 z 分量之差的绝对值。它是方向分量的差，不能直接按弧度换算成角度。

[回看相对倾斜的失败判据](#section-7-2)

</details>

<details class="blog-question">
<summary>7. 一张 H100 三小时已经在全部基准动作上零失败吗？</summary>

没有。该检查点失败 25 段，零失败对应两张 H100 训练 9.8 h。

[回看单卡三小时的比较对象](#91-单卡三小时超过-sonic-的哪个指标)

</details>

<details class="blog-question">
<summary>8. 129,514 段零失败能证明未知动作泛化吗？</summary>

不能。它们来自训练动作库，评估是固定条件下从首帧执行一次。

[回看零失败的评估条件](#93-零失败的评估条件)

</details>

<details class="blog-question">
<summary>9. 0.007 的模型误差能解释成 7 mm 吗？</summary>

这个数汇总了按名义误差归一化的多个状态分量。要报告毫米误差，应取出对应的位置分量，恢复各自的尺度和单位后再统计。

[回看预测误差的量纲与规模对照](#section-10-2)

</details>

<details class="blog-question">
<summary>10. 世界模型快十倍与解析更新少六十四倍步数可以直接相乘吗？</summary>

两个倍数来自不同的任务和成本统计。要估算端到端加速，需要在同一任务、同一目标表现下分别计入采样、世界模型训练和策略更新的耗时。

[回看每步代价和样本数量](#section-10-3)

</details>

<details class="blog-question">
<summary>11. 速度接口的任务奖励会更新共享解码器吗？</summary>

该实验不会，只经解码器传梯度训练速度编码器。解码器由运动跟踪目标更新。

[回看共享解码器的梯度](#section-12-2)

</details>

<details class="blog-question">
<summary>12. 真机翻滚是否证明能够自主处理复杂地形？</summary>

没有。论文研究平地运动跟踪，未包含地形感知与物体交互。

[回看真机动作跟踪](#real-robot)

</details>

### 沿两步状态转移检查梯度 {#review-13}

<details class="blog-question">
<summary>13. 两步算例在 θ 为 0.1 时，固定模型怎样给出策略梯度 8？</summary>

两步状态分别为 `2θ` 和 `4θ`。第一步奖励的导数是 `−2 × (0.2 − 1) × 2 = 3.2`，第二步是 `−2 × (0.4 − 1) × 4 = 4.8`，相加得到 8。模型增益始终是 2，第二步的导数还包含经第一步状态传来的那一份。

[回看两步回报的手算](#bptt-example)

</details>

<details class="blog-question">
<summary>14. Critic 的 bootstrap 会预测一条窗口外的状态轨迹吗？</summary>

不会。它用末端标量价值估计补上窗口外回报，并为 actor 提供对末端状态的价值梯度。

[回看短窗口末端的价值](#critic)

</details>

<details class="blog-question">
<summary>15. 一个日志动作上的状态预测误差为零，能证明策略梯度正确吗？</summary>

设记录里只有动作 0，两种模型给出的下一状态分别为 `a` 和 `−a`。在动作 0 上预测完全相同，局部导数却是 +1 和 −1。要验证更新方向还得扰动动作检查响应。

[回看预测误差与局部导数](#33-为什么低预测误差还不够)

</details>

<details class="blog-question">
<summary>16. 速度评估先求范数还是先取时间平均？跌倒试验怎样处理？</summary>

先取最后两秒误差向量的时间平均，再求范数并除以命令范数。命令级得分取未跌倒试验的中位数，四次全部跌倒在图中记到 0.9 上限。应另看跌倒统计。

[回看速度指令的评分规则](#123-672-个阶跃命令测试)

</details>

<details class="blog-question">
<summary>17. 交互实验中三种预设的初始轨迹相同，为什么更新后回报不同？</summary>

前向值相同不约束反向依赖与动作导数。detach 丢失跨步路径，反向增益模型还会给出相反方向。策略按不同梯度更新后，参照执行的回报也随之不同。

[回看交互实验的三种预设](#gradient-lab)

</details>

### 价值目标、参考运动与部署 {#review-18}

<details class="blog-question">
<summary>18. Critic 拟合时，需要继续对生成监督目标的 actor 和世界模型求导吗？</summary>

不需要。此阶段用固定的想象样本和回报目标拟合价值网络。保留末端价值对状态导数，是另一个阶段中 actor 改进的需要。

[回看各阶段的优化对象](#phase-parameter-updates)

</details>

<details class="blog-question">
<summary>19. 切断存活权重或末端价值输入的梯度，会改变前向回报吗？</summary>

本节的 detach 配置保持前向回报，改变的是反向依赖。完整梯度约为 4.505。切断存活或末端价值输入后分别约为 8.674、2.836。固定函数系数仍可保留这些输入梯度。

[回看存活权重和末端估值](#survival-credit)

</details>

<details class="blog-question">
<summary>20. 参考运动中的关节角就是当前 actor 的正确输出标签吗？</summary>

不是。参考定义身体运动目标，actor 根据实际观测输出控制设定值。参考相同但身体状态不同，纠偏动作也可以不同，训练用执行后的跟踪回报改进策略。

[回看参考动作与控制输出](#reference-versus-action)

</details>

<details class="blog-question">
<summary>21. 真机每个 20 ms 控制周期都要重新做 32 步 BPTT 或 MPC 搜索吗？</summary>

不需要。真机运行已训练的 actor 与低层控制器。32 步、0.64 s 是训练中的预测窗口，不是每个部署周期重新优化一遍的计划。

[回看训练窗口与控制周期](#training-versus-control)

</details>

<details class="blog-question">
<summary>22. Critic 的 λ 改变的是哪一个目标？</summary>

它混合不同长度的回报，形成 critic 的监督目标。actor 仍优化窗口内回报加末端价值。$\lambda=0$ 是一步奖励加下一状态估值，$\lambda=1$ 展开到窗口末端再接 $V_H$。

[回看价值函数的监督目标](#critic)

</details>

**动手验收** 手算两步策略梯度，对照断开中间状态的结果。分别列出世界模型、策略与价值函数的输入和监督目标，给零失败数字附上动作库与检查点。

## 参考资料与继续阅读

- [SuperMimic 论文 v1](https://arxiv.org/abs/2610.28480v1)：方法见 Sections 3、4；观测与奖励见 Appendix A，网络与训练设置见 C、D，过滤和评估见 E、F，速度接口见 G。
- [SuperMimic 项目页](https://supermimic.github.io/)：真机视频、模型预测对照及浏览器策略演示。
- [BONES-SEED 数据集](https://huggingface.co/datasets/bones-studio/seed)：论文使用其中公开的 G1 重定向动作并进一步筛选。
- [MorphMimic 详解](../morphmimic/)：沿统一关节、形态条件与动作接口，继续分析三种机器人共享世界模型和策略的条件。
- [Light-Loco-Parkour 深度解析](../light-loco-parkour/)：比较地形参考、多技能衔接和视觉部署。
- [PPO、DPO 与 GRPO](../ppo-dpo-grpo/)：补充策略梯度、优势与优化目标的基础。
- [TO、MPC 与 WBC 的分工](../../planner/to_mpc_wbc/)：对照学习型跟踪器与规划／控制层的职责。
