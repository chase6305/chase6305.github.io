---
title: "TAMP 详解：任务与运动联合规划的建模、约束与搜索"
date: 2026-10-29
lastmod: 2026-12-27
draft: false
tags: ["TAMP", "Motion Planning", "Robotics", "Optimization", "Paper Notes"]
categories: ["机器人", "规划与控制"]
authors: ["chase"]
summary: "结合综述原图拆解任务骨架、模式切换、混合约束与搜索；用门洞搬运和解析平面臂，复算几何证据、unknown 重访、共享抓法与中间重抓。"
description: "结合综述原图拆解任务骨架、模式切换、混合约束与搜索；用门洞搬运和解析平面臂，复算几何证据、unknown 重访、共享抓法与中间重抓。"
contentLanguage: "zh-CN"
math: true
toc: true
images: ["assets/tamp-refinement-v2.png"]
imageZoom: true
reading_prerequisites: "机器人位姿、正逆运动学与图搜索；不要求掌握某个 TAMP 软件库"
reading_focus: "让抓取和放置共用一个抓姿，判断哪条约束排除了当前方案。"
related_posts:
  - "/posts/planner/to_mpc_wbc"
  - "/posts/casadi"
  - "/posts/robotics/kinematics/pinocchio"
  - "/posts/ai/jev-decision-layer"
---

锅就在手边，炉灶也有空位，机械臂却搬不过去。换个位置抓锅柄能绕开水壶吗？还是得先把水壶挪走？

<!-- reading-guide -->

**任务与运动联合规划**（Task and Motion Planning，TAMP）把动作顺序和具体运动放在一起考虑。一次抓取能不能完成，取决于抓哪里、用哪个关节构型、沿什么路线搬运。这些选择也会反过来影响动作的先后顺序。

本文解读 Caelan Reed Garrett 等人的综述 *Integrated Task and Motion Planning*。

主要依据是 [2020 年 10 月的 arXiv v1](https://arxiv.org/abs/2010.01083v1)，共 30 页；[2021 年期刊版](https://www.annualreviews.org/content/journals/10.1146/annurev-control-091420-084139)发表于 *Annual Review of Control, Robotics, and Autonomous Systems*，卷 4，265–293 页。下面的 PDF 页码均指 arXiv 版。

这篇**问题建模与算法分类综述**把许多看起来不同的方法放进同一个框架：**搜索动作骨架，满足骨架引出的混合约束，并在两类搜索之间交换信息。** 理解这个框架后，再阅读具体求解器会更容易看清它们的假设与取舍。

## 阅读路线

| 想解决的问题 | 重点章节 |
| --- | --- |
| 为什么任务规划之后再调用一次运动规划还不够？ | [三类相互依赖的选择](#three-decisions)、[模式与切换](#modes) |
| 一个抓取动作到底包含哪些连续条件？ | [动作模型](#action-model)、[固定骨架的约束网络](#hybrid-csp) |
| 抓取和放置各有 IK，为什么仍可能搬不过去？ | [共享抓法的量词](#shared-grasp)、[平面臂与重新抓取算例](#kinematics-lab) |
| 优化、条件采样和符号搜索如何合作？ | [参数求解](#constraint-solving)、[搜索时序](#search-schedules) |
| IK 或 RRT 失败后能否直接剪枝？ | [失败反馈](#feedback)、[几何反例](#constraint-lab)、[网格分辨率对照](#grid-resolution) |
| 想先看流程，再运行一个小例子？ | [论文的两种搜索流程](#paper-search-orders)、[伪代码与 Python 外层搜索](#search-lab) |
| 怎样把规划接到真实机器人系统？ | [工程接口](#engineering)、[评估](#evaluation)、[扩展](#extensions) |
{.table-readable}

## 1. 三类选择共同决定可执行方案 {#three-decisions}

论文用一个锅和炉灶的例子说明耦合关系。任务层可能先提出：空手移动、抓锅、持锅移动、放锅。可是目标炉头上已经有水壶，或者能把锅从架子上拿下来的抓法无法把它放到炉灶上，这条动作骨架就未必能够完成。

TAMP 中需要区分三类决定：

1. **动作顺序与对象选择。** 先移动水壶还是直接拿锅？是否需要中间放置和重新抓取？
2. **连续选择。** 水壶放哪里，锅用什么抓法，抓取和放置分别采用哪些关节构型？这里既有放置和抓法等模式参数，也有切换构型。
3. **模式内的运动路径。** 在当前物体布局与持物关系下，怎样从一个构型连续到达下一个构型？

第二类尤其容易被略过。即使把符号顺序与路径规划器都实现好了，抓取、放置和 IK 之间仍有一组实值选择需要联合协调。反过来，只把所有物体的位置加入一台“大机器人”的配置向量也不够：机器人不能凭空改变远处物体的位置，必须先到达并建立合适的接触。[论文 §1–1.1，pp. 2–4](https://arxiv.org/pdf/2010.01083v1#page=2)

<figure class="article-figure" id="fig-tamp-refinement">
  {{< post-image src="assets/tamp-refinement-v2.png" alt="一种 TAMP 细化循环：动作顺序进入放置、抓取和 IK 参数选择，再验证各模式内运动路径；几何反馈可以触发更换参数或更换动作骨架，完整验证后返回方案" >}}
  <figcaption><span class="article-figure__number">图 1</span><span class="article-figure__text">三类选择与回退关系，IK 在其中用于选择切换构型。图中采用先提出骨架再细化的一种流程；后文还会介绍先生成参数以及交织搜索。虚线表示继续搜索的反馈，不表示一次求解失败就证明原骨架不可能实现。</span></figcaption>
</figure>

### 1.1 “任务层成功”为什么不保证“运动层成功” {data-short-id="section-1-1"}

论文讨论了 **downward refinement property**：如果每个高层解都能细化成一个低层解，两层才可以放心地完全分开。实际 TAMP 通常不满足这个条件。

“把三个物体都放进盒子”在忽略尺寸的符号模型中可能成立，盒子却装不下；“从架子抓出锅，再放到炉头”也可能需要两种互不兼容的抓法，且场景没有重新抓取的支撑面。因而先找任务骨架仍然是合理策略，但必须允许几何层影响后续搜索。[论文 §3.3.1，pp. 19–20](https://arxiv.org/pdf/2010.01083v1#page=19)

<figure class="article-figure" id="fig-tamp-paper-relocation">
  {{< post-image src="assets/paper-blocker-relocation.webp" alt="论文的四帧机器人操作：先抓起并移走遮挡蓝杯的绿块，再拿起蓝杯，最后将杯中内容物倒入碗里" >}}
  <figcaption><span class="article-figure__number">图 2</span><span class="article-figure__text">移开障碍物本身成为任务动作。来源：Garrett 等，Integrated Task and Motion Planning，原 Figure 1，PDF p. 3；按从左到右、从上到下阅读。原文的目标是把蓝杯中的内容物倒入白碗，绿块阻挡了可达抓法。</span></figcaption>
</figure>

读这组[论文原图](https://arxiv.org/pdf/2010.01083v1#page=3)时，可以顺着四步看：**抓绿块 → 放开绿块 → 抓蓝杯 → 倒入碗中**。绿块没有出现在最终目标里，却必须被操作；这正是“几何条件改变任务顺序”的直观例子。图中动作帧展示完成过程，不提供规划耗时或统计成功率。

## 2. 先看清综述的基本假设 {#scope}

主体讨论采用以下范围：动作确定、世界状态完全已知，机器人与物体是形状已知的刚体运动学机构，机器人满足完整约束意义下的 holonomic 假设，目标用终态要求表达。它覆盖抓放、重排、可移动障碍物中的导航等任务。[论文 §1.2，pp. 4–5](https://arxiv.org/pdf/2010.01083v1#page=4)

正文因此先解决已知几何下的抓放与路径问题。holonomic 是运动学假设，不是指定使用全向轮；非完整底盘、显著惯性、接触动力学和未知状态将在扩展问题中另行处理。带过程时序要求的 LTL 任务规范也超出本综述的主要范围。

这使后文可以集中讨论搜索如何耦合。接到真机时，还要补上感知误差、跟踪控制与执行反馈。

## 3. 模式内运动与模式切换 {#modes}

### 3.1 单纯运动规划先固定了什么

先固定物体布局与机器人的持物关系。用 $q$ 表示全部关节构型，$d$ 是自由度数，$\mathcal Q$ 是构型空间。判定 $F(q)=1$ 表示该构型满足当前几何条件，$\mathcal Q_*$ 是允许的目标构型集合。运动规划寻找：

$$
\begin{aligned}
\tau &: [0,1]\rightarrow\mathcal Q,\\
\tau(0)&=q_0,\qquad \tau(1)\in\mathcal Q_*,\\
F(\tau(u))&=1,\qquad \forall u\in[0,1].
\end{aligned}
$$

路径 $\tau$ 把进度 $u$ 映射为关节构型；它从 $q_0$ 出发，到达目标集合，并要求中间每一点都可行。这里 $u$ 只表示进度，尚未规定运动速度，因而也没有单凭这条式子检查加速度与力矩。

采样运动规划常讨论**概率完备性**：在鲁棒可行性、采样覆盖等算法条件成立时，若有解，持续计算仍找不到解的概率趋向零。有限预算内仍可能失败；后面将把这种未解状态与已证无解分开。

### 3.2 抓起物体会改变可行空间

拿锅之前，锅相对炉架不动；抓牢之后，锅相对手不动，会随关节运动一起移动。**模式记录的就是这些固定关系及其几何参数。** 同一个关节构型，空手时可能无碰，持锅时却可能碰到架子。

令 $w$ 汇总关节构型、物体位姿与机构配置，$\sigma$ 记录当前模式。满足该模式约束的世界配置组成：

$$
\mathcal W_\sigma
=\{w\mid F_\sigma(w)=1\}.
$$

其中 $F_\sigma$ 是该模式的可行性判定。论文把空手运动称为 **transit**，持物运动称为 **transfer**。`holding=A` 只指定“拿着 A”的**模式族**；再固定抓法 $g_A$ 和其余物体的放置 $p_B,p_C,\ldots$，才得到一个具体模式。关节构型 $q$ 则在这个模式内连续变化。

因此，换抓法是在改变模式参数，持物沿路移动是在同一模式内运动；把其他物体搬走还会改变后续模式。TAMP 要搜索的远不止有限个“拿着谁”的状态。[论文 §2.2，pp. 5–9](https://arxiv.org/pdf/2010.01083v1#page=5)

<figure class="article-figure" id="fig-tamp-mode-switch">
  {{< post-image src="assets/mode-switch.webp" alt="抓取前物体相对世界的放置位姿固定；抓取切换时满足同一接触构型；抓取后物体相对手的抓取变换固定，随后才随手提升" >}}
  <figcaption><span class="article-figure__number">图 3</span><span class="article-figure__text">抓取改变附着关系与约束。模式切换瞬间，机器人和物体的世界配置连续；右侧包含切换之后的提升运动。关系图只画出物体的固定关系，省略机器人关节和其他环境身体。</span></figcaption>
</figure>

### 3.3 切换必须发生在两个模式的交集中 {data-short-id="section-3-3"}

模式 $\sigma$ 内的路径终点不能任意跳到下个模式。切换构型必须满足：

$$
w_*\in\mathcal W_\sigma\cap\mathcal W_{\sigma'}.
$$

$w_*$ 是切换瞬间同一份物理配置：手已经到达接触位姿，物体还没有瞬移，附着表示在此处改变。IK 为选定抓法寻找相应关节构型；到达这个构型的路径仍需另求。

交集给出几何衔接要求，动作模型还要补充空手等前提、允许抓法和支撑条件。预期的手—物体接触也需被碰撞模型允许，否则抓取条件本身就会被排除。

### 3.4 为什么直接在大空间随机采样会失效 {data-short-id="section-3-4"}

抽屉把手上的刚性抓取，会把机械臂与抽屉的位置耦合起来。满足等式约束的集合可能是更高维环境中的低维流形。若从整个环境空间使用连续密度随机采样，**精确落在这一低维集合上的概率为零**。

因而需要解析参数化、投影、约束流形上的采样或其他条件生成方法。实际数值算法允许一定容差，但这并不消除约束结构本身。对于一般满秩六维抓取位姿条件，局部维数常由 $d$ 降到 $d-6$；更一般应看约束 Jacobian 的秩，且仍可能根本没有解。

运动学树有利于用关节值和 FK 推出其他身体姿态；抓抽屉或开门形成闭链时，还可能需要专门的约束运动规划器。不能把所有接触操作都简化成“把物体挂到手下面”。

## 4. 任务模型怎样容纳连续几何 {#action-model}

### 4.1 因子化状态、前提与效果

任务规划把状态写成多个变量的赋值，而不是列出整个巨大的状态图。例如：

```text
holding = None
atRob = q0
at[pot] = p0
cooked[pot] = False
```

动作的 **preconditions** 判断当前状态能否执行，**effects** 指定哪些变量改变。没有列入效果的变量保持原值。参数化动作模板可用于任意数量的对象，避免逐个手写“抓杯子”“抓锅”的全部规则。

`cooked` 也说明任务状态可以超出几何与运动学：食物是否煮熟，并不能只由物体当前在哪里确定。这是综述从多模式运动规划进入 TAMP 时明确保留的表达能力。

论文的离散例子中，五类变量的域大小为 $4,5,5,3,2$，相加只有 19 个域值，笛卡尔积却有 $4\times5\times5\times3\times2=600$ 种组合。这说明表示可以紧凑，组合空间仍然很大；600 也不意味着每个组合都可达或符合额外的状态不变量。[论文 §2.3，pp. 9–12](https://arxiv.org/pdf/2010.01083v1#page=9)

### 4.2 还需要连续参数约束 con

TAMP 在动作模板中加入连续参数及其约束 **con**。下面的 `pre` 检查当前状态，`con` 检查本次构型、放置与抓法是否相容，`eff` 描述执行后的状态变化：

```text
pick[A](q, p, g)
pre: holding = None, atRob = q, at[A] = p
con: Stable[A](p), Grasp[A](g), Kin[A](q, p, g)
eff: holding <- A, at[A] <- g
```

这个表示复用了同一变量名 `at[A]`，但它的几何含义依赖持物状态：未持物时是世界坐标中的放置位姿，持物时是相对手的抓取变换。实现中也可以用带类型的不同字段表达这种区别；关键是不要把两个坐标系中的数值混在一起。[论文 §3.1、Figure 7，pp. 12–14](https://arxiv.org/pdf/2010.01083v1#page=12)

### 4.3 用一个变换等式解释 Kin

令 $W,H,O$ 分别表示世界、手和物体坐标系。记 $p={}^WT_O$ 为物体世界位姿，$g={}^HT_O$ 为物体在手坐标中的抓取变换，$\operatorname{FK}(q)={}^WT_H(q)$ 为手的世界位姿。按从右到左的坐标变换，先由物体系进入手系，再进入世界系，得到：

$$
\operatorname{Kin}(q,p,g)
\quad\Longleftrightarrow\quad
p=\operatorname{FK}(q)g.
$$

给定物体目标 $p$ 和抓法 $g$，手的 IK 目标因此是 $pg^{-1}$。[平面臂算例](#kinematics-lab)沿用这一方向，并将 IK 解代回等式核对。若软件把 grasp 存成相反方向 $\,{}^OT_H$，需先转换后再组合。

### 4.4 路径是辅助参数，也受持物关系影响 {data-short-id="section-4-4"}

`moveF(q, τ, q')` 和 `moveH[A](g, q, τ, q')` 都需要端点连通与整段无碰。后者还要检查持物后的几何包络与其他物体。路径 $\tau$ 不一定成为任务状态变量：它可以只是证明某次状态转移可执行的辅助参数。

仅检查路径端点不够；两个端点都不碰，连线中间仍可能穿过物体。轨迹优化中检查了有限个节点，也不自动证明节点间的插值无碰。

### 4.5 用四个动作核对状态怎样变化 {#state-trace}

把“从初始放置 $p_0$ 搬到炉灶放置 $p_1$”展开一次，能看清状态与参数的分工。设起始状态为空手、机器人在 $q_0$、物体 A 在 $p_0$；暂不考虑其他可移动物体：

| 已完成的动作 | holding | atRob | at[A] 的含义 |
| --- | --- | --- | --- |
| 初态 | None | $q_0$ | 世界位姿 $p_0$ |
| `moveF(q0, τ1, q1)` | None | $q_1$ | 仍是 $p_0$ |
| `pick[A](q1, p0, g)` | A | $q_1$ | 改为相对手的抓法 $g$ |
| `moveH[A](g, q1, τ2, q2)` | A | $q_2$ | 仍是同一个 $g$ |
| `place[A](q2, p1, g)` | None | $q_2$ | 改为世界位姿 $p_1$ |
{.table-readable}

持物移动期间，`at[A]` 保存的 $g$ 不变，但物体的世界位姿随 $\operatorname{FK}(q)g$ 改变。`pick`／`place` 切换的是附着表示，物体不能在切换瞬间跳到另一个世界位姿；两端的 `Kin` 约束正是保证这种一致性。

目标还要单独检查。这个例子要求 `holding=None`，且物体 A 的最终放置满足炉灶目标条件：

$$
\operatorname{OnStove}[A](p_1)
$$

仅找到一处稳定放置并不够。如果目标还要求 `cooked[A]=True`，动作骨架也必须包含相应的烹饪动作，几何求解器不会自行补出这个任务效果。[论文动作模型与解的形式，pp. 13–14](https://arxiv.org/pdf/2010.01083v1#page=13)

## 5. 固定骨架之后，是混合约束满足问题 {#hybrid-csp}

现在固定“空手接近 A、抓 A、持物移动、放 A”这个动作骨架。骨架决定动作与对象，下面这些几何参数仍待求：

```text
moveF(q0, tau1, q1)
pick[A](q1, p0, g)
moveH[A](g, q1, tau2, q2)
place[A](q2, p1, g)
```

其中 $q_0,p_0$ 已知，需要决定 $q_1$、$g$、$\tau_1$、$q_2$、$p_1$ 和 $\tau_2$。抓取与放置共享同一个 $g$，两个运动段共享切换端点，这些关联使参数不能各自随意选取。

记全部待定参数为 $z$，固定骨架 $\pi$ 引出约束集合 $\mathcal C(\pi)$，细化问题可写成：

$$
\text{寻找 }z,
\qquad \bigwedge_{C\in\mathcal C(\pi)} C(z_C).
$$

其中 $z_C$ 表示约束 $C$ 实际使用的那部分参数，$\bigwedge$ 表示所有约束都要成立。例如，`Kin` 使用 $q,p,g$，而稳定放置检查不必读取整条路径。

这就是**混合约束满足问题（hybrid constraint satisfaction problem，H-CSP）**：“混合”指参数可以来自离散域、连续域和路径空间。论文用参数节点和约束节点组成的二部图表达这种局部依赖。[论文 §3.1.1–3.2、Figures 8–9，pp. 14–16](https://arxiv.org/pdf/2010.01083v1#page=14)

| 约束 | 关联参数 | 真正回答的问题 |
| --- | --- | --- |
| Stable | 放置 $p$ | 物体能否稳定放在这个位置？ |
| Grasp | 抓取 $g$ | 这个相对手位姿是否属于允许抓法？ |
| Kin | $q,p,g$ | 手、物体和抓法是否满足运动学关系？ |
| Motion | $q,\tau,q'$ | 连续路径是否连接指定端点并符合路径条件？ |
| CFree | 路径、物体位姿、抓法 | 当前布局与持物关系下是否无碰？ |
{.table-readable}

找到某个局部约束的解，只得到一个可复用片段。完整方案还必须满足动作前提、所有连续约束、状态转移和最终目标。

<figure class="article-figure" id="fig-tamp-paper-constraints">
  {{< post-image src="assets/paper-constraint-network.webp" alt="论文的约束网络：圆节点表示构型、放置、抓法和路径；矩形节点表示运动、运动学、抓取、稳定、炉灶位置及无碰约束，连线给出共享参数" >}}
  <figcaption><span class="article-figure__number">图 4</span><span class="article-figure__text">固定骨架的约束网络。来源：Garrett 等，原 Figure 9，PDF p. 16。圆形是参数，矩形是约束；连线表示约束关联哪些参数，没有指定求解方向。原图使用下标记录动作步骤，与上面的简化骨架编号不同。</span></figcaption>
</figure>

这张[原图](https://arxiv.org/pdf/2010.01083v1#page=16)可以分三遍读：

1. **先认参数。** 灰色 $q_0,p_0$ 是初始构型和放置，$g_2$ 是抓法，$q_1,q_3$ 是切换构型，$p_4$ 是最终放置，$\tau_1,\tau_3$ 是两段路径。
2. **再看共享。** 两个 `Kin[A]` 都连接同一抓法 $g_2$，所以抓取端和放置端不能各自随便选择一套抓法。
3. **最后看路径条件。** `Motion` 关联端点与路径，`CFree` 还关联对应的环境或物体参数。连上一个节点不等于整个网络已满足。

### 5.1 共享变量决定“各自有解”能否拼成一组解 {#shared-grasp}

固定初始与目标放置 $p_0,p_1$，暂时只看两端运动学。$\mathcal G$ 是全部允许抓法，$\mathcal G_{\mathrm{IK}}(p)$ 筛出在放置 $p$ 处至少有一个 IK 解的抓法：

$$
\mathcal G_{\mathrm{IK}}(p)
=\{g\in\mathcal G\mid\exists q:\operatorname{Kin}(q,p,g)\}.
$$

不重新抓取的搬运，需要**同一个** $g$ 同时适用于两端，因此至少要求：

$$
\mathcal G_{\mathrm{IK}}(p_0)\cap
\mathcal G_{\mathrm{IK}}(p_1)\ne\varnothing.
$$

抓取端若只支持 $g_a$，放置端只支持另一个 $g_b$，两次 IK 各自成功也拼不成直接搬运。**要找的是同一个抓法在两端都成立**。反过来，交集非空也只通过了两端 IK 这一关，尚未连接中间的持物路径。

这也是约束网络值得显式画出来的原因。若保持同一抓法确实无解，可以改放置、换允许抓法，或增加“中间放下—换抓法—再搬运”的动作骨架；新骨架也会引入新的支撑、空手移动与碰撞条件。[第 9.7 节](#kinematics-lab)用解析平面臂给出两端各有解、共享抓法却为空的数值例子。

若集合只来自有限采样或局部 IK 的本轮结果，交集为空首先说明**当前已生成的值无法拼接**。只有覆盖范围与不可行证据足够明确时，才可进一步排除相应问题。

## 6. 连续参数怎样求解 {#constraint-solving}

### 6.1 联合满足：把约束放进同一个优化问题

联合满足同时调整一组或全部参数，例如放置位姿、抓法、切换构型和离散化路径节点：

$$
\begin{aligned}
\min_z\;&\ell(z),\\
\text{满足 }&h_i(z)=0,\qquad c_j(z)\leq0.
\end{aligned}
$$

这里 $h_i=0$ 是等式约束，例如运动学关系；$c_j\leq0$ 是限位、间距等不等式，$\ell$ 可取路径长度等代价。改变抓法会同时改变两端 IK 和持物路径，联合求解让这些影响一起进入优化。IK、碰撞和接触切换通常带来非凸性；包含整数选择时还涉及混合整数求解。

局部优化返回一个点，不保证它满足硬约束，更不保证全局最优。若把约束违规加入罚函数，目标值下降也不等于违规归零。实际接受候选前应单独检查约束残差与完整几何；这一点可结合 [CasADi 的候选解核验]({{< relref "/posts/casadi" >}})阅读。

### 6.2 逐项满足：用专门的生成器组合参数 {data-short-id="section-6-2"}

另一条路线让每种约束使用合适的求解器：在支撑面上生成稳定放置、生成允许抓法、条件 IK 生成切换构型，再调用运动规划器连接它们。

```text
Stable(A) -> p
Grasp(A) -> g
IK(A, p, g) -> q1, q2, ...
Motion(q_start, q_goal, world, holding) -> tau
CollisionTest(tau, world, holding) -> True / False
```

这类**条件生成器**接收已定参数，再生成满足相关约束的候选值。给定 $p,g$，IK 只需找 $q$，避免同时盲猜物体位姿与关节值。上面的 $q_1,q_2,\ldots$ 是同一条件下的多个候选，不是抓取端与放置端的一对解；选中一个后还要连接到达路径。

这里 sampler 是接口角色，解析 IK、优化器或确定性枚举都可以实现它。碰撞节点则是只检查已有参数、不产生新参数的特例。

<figure class="article-figure" id="fig-tamp-paper-sampling">
  {{< post-image src="assets/paper-sampling-network.webp" alt="论文将同一约束网络定向为采样网络：从炉灶区域生成最终放置、从抓取生成器得到抓法，再结合已知放置求 IK，随后生成路径并进行碰撞测试" >}}
  <figcaption><span class="article-figure__number">图 5</span><span class="article-figure__text">为约束安排输入和输出。来源：Garrett 等，原 Figure 10，PDF p. 17。参数指向生成器表示输入，生成器指向参数表示输出；无新参数输出的碰撞节点只做测试。它表达参数生成依赖，不是机器人物理动作的因果图。</span></figcaption>
</figure>

对照[这张原图](https://arxiv.org/pdf/2010.01083v1#page=17)，沿一条链读即可：**目标炉灶区域 → 放置 $p_4$；允许抓法 → $g_2$；$(p_4,g_2)$ → IK 构型 $q_3$；再与 $q_1$ 一起生成持物路径 $\tau_3$**。同时，初始放置 $p_0$ 与相同抓法 $g_2$ 生成抓取构型 $q_1$。箭头选定的是一种生成顺序，同一个 `Kin` 关系也可能采用其他输入／输出划分。

这张网络中，抓法 $g_2$ 只生成一次，再交给两个 IK 节点；已知初值直接作为输入。生成器的分工没有解除共享约束，各节点仍须使用同一组参数。

### 6.3 “第一组局部可行参数”仍可能走不通

沿生成链遇到失败时，要能退回较早的选择：目标构型到不了，可以换 IK 分支；持物路径走不通，可以换抓法或放置。若生成器只交出第一组局部可行值后就关闭，后续失败便无法触发这些替代选择。

采样与优化也可以混用：先采样放置和抓取并求 IK，再联合优化路径。**联合／逐项满足**描述怎样处理约束，不等于后面讨论的**任务／参数搜索时序**。[论文 §3.2，pp. 15–18](https://arxiv.org/pdf/2010.01083v1#page=15)

## 7. 骨架搜索与参数搜索怎样交织 {#search-schedules}

论文按整体搜索时序区分三类策略。[论文 §3.3、Figure 11，pp. 18–21](https://arxiv.org/pdf/2010.01083v1#page=18)

| 时序 | 基本做法 | 主要取舍 |
| --- | --- | --- |
| 先骨架，后满足 | 先找候选动作顺序，再求它引出的 H-CSP | 把几何计算用于相关骨架，但需要回退和公平重访 |
| 先满足，后骨架 | 先产生放置、抓取、IK 等值及可行关系，再在离散化问题上规划 | 便于复用样本，但可能提前计算很多无用组合 |
| 交织 | 扩展部分动作时逐步生成参数，或延迟昂贵的运动检查 | 可提前发现冲突，但要处理连续分支和搜索持久性 |
{.table-readable}

### 7.1 先骨架不是只能尝试一次

任务搜索提出可行的符号顺序，几何层细化它。如果一条骨架迟迟没有结果，算法可以尝试别的骨架，同时保留以后继续求解的机会。对许多操作任务，动作顺序搜索较便宜，这种分解可以避免为明显不相关的动作做大量几何计算。

这里的调度要避免两个极端：把全部时间困在第一条骨架，或超时后永不重访。若细化器尚无结论，换分支只是在重新分配预算。

### 7.2 先满足也不等于一次离散化就结束

先采样一组放置和构型，将已知可行关系交给任务搜索，可以复用成熟的离散规划技术。不过当前样本不足，可能只是漏掉了一种关键抓法。离散问题无解后，仍需要扩充样本，而不是把有限样本集的无解结论推广到连续世界。

<span id="paper-search-orders" style="scroll-margin-top: calc(var(--hextra-navbar-height) + 1.5rem)"></span>
<figure class="article-figure" id="fig-tamp-paper-search-orders">
  {{< post-image src="assets/paper-search-orders.webp" alt="论文的两种搜索流程：上图先搜索动作骨架，再联合求解其混合约束；下图先生成约束样本，再用已有样本搜索方案，两者未成功时均回到下一轮搜索" >}}
  <figcaption><span class="article-figure__number">图 6</span><span class="article-figure__text">两种代表性控制流程。来源：Garrett 等，原 Figure 11，PDF p. 19。上图先骨架再联合满足，下图先逐项生成值再搜索；它没有画出全部交织策略。上图的失败回边应结合正文理解，求解器超时本身不是不可行证明。</span></figcaption>
</figure>

读[这张流程图](https://arxiv.org/pdf/2010.01083v1#page=19)时，先找每轮新增什么：上图新增**动作骨架**，下图新增**参数值及满足关系**。再看失败后回哪里：前者继续组织骨架细化，后者增加样本后重做离散搜索。只看两个图的最终 `Return Plan`，会漏掉它们计算资源分配上的差别。

### 7.3 交织搜索要同时处理“尽早失败”与“延迟昂贵检查”

便宜的可达性或约束松弛适合尽早检查，昂贵的精细网格碰撞可能适合延迟到更有希望的分支。固定非路径参数以后，某动作的路径子问题常可独立处理，这也是 semantic attachments 等策略的使用位置。

当某个部分骨架的约束已被证明不可满足，包含它的完整骨架也不可能成功。但连续参数让一个节点可能拥有无限多个后继，因此搜索还需要 **persistent**：持续重访旧节点，产生新参数，而不是只展开第一次采样的有限分支。

### 7.4 读算法分类表时应看两个轴

论文 Table 1 的行是“先满足／交织／先顺序”，列是“状态变量预离散化／逐项采样／联合优化”。其中预离散化类别仍可能在线求运动参数。正、负信息共享又是另一个可组合的维度。

所以“采用采样”不能直接推出“先做几何后做任务”，采用优化也不表示所有离散动作已经被放进同一个大优化器。Table 1 是该综述时期的代表性分类，不是按速度排名的榜单。

可以用论文引用的三个名字定位这些差异：

- **FFRob** 位于 Table 1 的先满足／采样类别，利用生成的几何值和可行关系支持符号规划。
- **Logic-Geometric Programming（LGP）** 相关方法位于先顺序／优化类别，对逻辑动作结构下的几何变量进行优化，并可用不同层次的几何检查引导搜索。
- **PDDLStream** 把符号规划与黑盒条件采样连接起来；focused 方法会利用已生成值及乐观占位值来组织细化。[作者项目页](https://github.com/caelan/pddlstream)提供语言与多种算法的实现入口。

这三个例子分别突出关系复用、几何优化和黑盒生成接口。读具体实现时，可据此追踪参数如何产生、何时调用几何求解器，以及哪些结果被下一轮使用。[论文 Table 1、参考文献 21、61、68、73](https://arxiv.org/pdf/2010.01083v1#page=23)

## 8. 子问题之间交换什么信息 {#feedback}

### 8.1 正信息：复用已经验证的约束元素

一组放置、抓法和 IK 解如果满足某些约束，就可以作为已知的 **constraint elements** 存下来，供其他骨架使用。先满足后搜索的方法直接利用这些关系构造动作实例；focused 一类方法还会结合已采样值与尚未生成的乐观占位值，先寻找值得具体求解的候选。

复用的单位是“参数及其满足的约束”，不是一个脱离输入条件的布尔值。比如 `IK(p,g)` 的结果与 `CFree(τ,world,holding)` 的结果，依赖的上下文不同。

### 8.2 负信息：找出导致矛盾的小约束集合

若某个约束子集已被证明不可满足，包含它的更大 H-CSP 也不可满足，因此可以排除很多尚未搜索的骨架。反例越小，通常可排除的重复工作越多。

但必须保留反例成立的条件。例如“这个高度上的物体不可达”与“这次 IK 初始化没收敛”完全不同；“给定抓法的包络过不了门”也不等于“这个物体永远不能搬过去”。诊断小反例本身还需要计算，并不是免费获得的。[论文 §3.4，pp. 21–22](https://arxiv.org/pdf/2010.01083v1#page=21)

### 8.3 工程上至少区分三种返回状态

| 返回状态 | 有什么证据 | 可以怎样使用 |
| --- | --- | --- |
| feasible | 有一份经过所需约束检查的参数与路径见证 | 接入完整方案，或按上下文复用 |
| infeasible | 有适用范围明确的不可行证据 | 只剪掉包含该矛盾条件的分支 |
| unknown | 超时、局部优化失败、当前样本不足或某条候选路径碰撞 | 调整预算、重采样、换候选或以后重访 |
{.table-readable}

这张表是本文采用的接口整理。综述也讨论了暂存反例、继续求解并在找到解后撤回反例的策略；因此负信息既要注明适用范围，也要区分已证矛盾与临时搜索判断。

输入错误另行处理：负半径、非有限坐标或无效尺寸会使后面的脚本抛出 `ValueError`，它们不进入上述三状态搜索。

<figure class="article-figure" id="fig-tamp-search-feedback">
  {{< post-image src="assets/search-feedback.webp" alt="有限候选队列的细化流程：已有适用证据则跳过；成功则验证搬运路径并返回见证；已证不可行则缓存对应范围的证据；未知则保留并在预算允许时再次尝试，预算耗尽仍报告未解决" >}}
  <figcaption><span class="article-figure__number">图 7</span><span class="article-figure__text">后文 Python 示例采用的三状态调度。不可行证据可以进入缓存，unknown 保留为未解决并按预算重访；预算耗尽时报告未解决候选。绿色分支只返回已核验的搬运段见证，抓放与阻挡物搬移仍是抽象动作。</span></figcaption>
</figure>

用文字记这张图的分支就足够：**有见证就核验，有证明才剪枝，没有结论就保留**。这里“见证”指一组具体参数和路径，读者可以重新代入约束检查；“证据”则要说明为何某个范围内不存在解。[第 9.5 节](#search-lab)把这个规则写成伪代码和可直接运行的 Python。

## 9. 可复算：门洞、抓法与阻挡物放置 {#constraint-lab}

下面构造一个二维**搬运段细化子问题**，把前面的依赖关系变成可核对数字。给定动作骨架已经安排了移走阻挡物，再搬运目标；本例只核对后一个搬运段，**不生成阻挡物搬移轨迹，也不求机械臂 IK、动力学或真机指令**。

墙位于 $x=0$，仅在 $y\in(-0.5,0.5)$ 留出 1.0 m 门洞；墙在图外沿竖直方向继续延伸。被搬运的机器人／物体组合用半径为 $r$ 的圆盘包络表示，两种构造抓法分别对应 $r=0.60$ m 和 $r=0.25$ m。阻挡物半径为 $R=0.40$ m，候选放置为：

- near：$(0,0.05)$ m，仍然留在门洞里；
- far：$(1,1)$ m，移到路径一侧。

这些半径和位姿仅定义本例，不是论文机器人参数或抓取性能数据。模式内路径从 $(-2,0)$ 到 $(2,0)$，接触按碰撞处理，脚本使用 $10^{-9}$ m 数值余量。

前半节用同一圆盘场景依次说明**几何判定、搜索调度、路径搜索**；最后的[平面臂](#kinematics-lab)另用独立模型说明共享抓法。这样可以一次只检查一类约束。

**圆盘在本例中就是待规划几何；若仅把它当真实物体的外包络，不可行结论不能反向推广。** 例如长 1.18 m、宽 0.10 m 的矩形能被半径 0.60 m 的圆盘包住，长边沿 x 轴时却只需 0.10 m 的横向净宽。圆盘过不了 1 m 门洞，不代表该矩形也过不了；圆盘无碰则可为始终包含在其中的形状提供保守碰撞结论。

### 9.1 先推出任何可行路径都必须满足的条件 {data-short-id="section-9-1"}

连续路径必须穿过墙平面。令中心穿过门洞时的高度为 $h$，则必要条件为：

$$
|h|+r<0.5.
$$

宽抓法的 $r=0.60$ m 已大于门洞半宽，因此在这个圆盘模型中，**不存在穿门路径**。这个证据只依赖当前门洞与抓法包络，与阻挡物采用哪种放置无关。

窄抓法允许 $h\in(-0.25,0.25)$。若阻挡物放在 near，穿墙时还必须满足：

$$
|h-0.05|>r+R=0.65.
$$

先由墙得到中心高度区间，再问这个区间能否避开阻挡物：左式即使取到上界 0.30，仍达不到所需的 0.65。因而 near 与窄抓法的组合已被必要条件排除，无需先搜索许多候选路线。

### 9.2 找到一条通过全部分段检查的见证

far 与窄抓法可以取 $h=0$，沿水平路径搬运。中心线到墙体的最小距离为 0.50 m，大于包络半径 0.25 m；到阻挡物中心的最小距离为 1.00 m，大于半径和 0.65 m。脚本核对整条分段线段，而非只检查路径端点。

<figure class="article-figure" id="fig-tamp-doorway">
  {{< post-image src="assets/doorway-refinement.png" alt="同一个一米门洞与半径零点二五米的搬运包络：阻挡物放在门洞内时不存在通过高度；移至坐标一米、一米后，水平中心线与墙和阻挡物均保持足够间距" >}}
  <figcaption><span class="article-figure__number">图 8</span><span class="article-figure__text">同一窄抓法下，两种放置改变搬运可行性。坐标与半径采用本节的二维构造值，墙在图外继续延伸；虚线是被拒绝的候选路径，实线是经整段距离检查的路径。包络替代了真实机械臂及持物几何，不能据此判断具体机器人的通过能力。</span></figcaption>
</figure>

| 阻挡物放置 | 抓法包络半径 | 结果与理由 |
| --- | ---: | --- |
| near | 0.60 m | 门洞宽度证据：包络直径大于洞宽 |
| near | 0.25 m | 穿墙高度约束与阻挡物间距矛盾 |
| far | 0.60 m | 同样被门洞宽度证据排除 |
| far | 0.25 m | 存在通过整段检查的水平路径 |
{.table-readable}

按此顺序枚举有四个组合。记录“当前宽抓法过不了此门”的证据后，第三个组合无需重复细化，实际调用由 4 次变为 3 次，仍保留同一个可行组合。**这只是固定四组合的计算过程，不是 TAMP 算法的速度基准。**

### 9.3 一条路线失败，不等于参数组合无解 {data-short-id="section-9-3"}

另把阻挡物放在 $(1,0)$ m。门洞处的高度约束允许 $h=0$，但水平候选路径会在门后撞上它。脚本把这次返回记为 `unknown`，没有据此学习永久禁止该放置的规则。

原因可以直接验证：沿下列折线路径绕到阻挡物上方，最小墙体中心线间距为 0.30 m，最小阻挡物中心线间距为 0.70 m，分别大于 0.25 m 与 0.65 m：

```text
(-2, 0) -> (-1, 0) -> (0.3, 0)
        -> (0.3, 1) -> (2, 1) -> (2, 0)
```

这给出了明确反例：如果把第一次直线路径的碰撞扩大成整个放置／抓取组合不可行，就会错误剪掉一个实际可行的解。

### 9.4 下载与运行

下载 [tamp_constraints.py](tamp_constraints.py)，只需 Python 标准库：

```bash
python3 -B tamp_constraints.py --check
python3 -B tamp_constraints.py --output constraint-results.json
```

[参考输出](assets/constraint-results.json)保存四组结果、复用后的调用记录，以及直线失败但绕行成功的对照。自检还用 500 组固定种子线段，对解析点到线段距离、线段到墙体距离和独立密集采样界进行比较，并覆盖线段穿过墙体、零长度线段和端点均安全但内部碰撞等情况。

[绘图脚本](make_figures.py)另需 Matplotlib，读取相同场景常量绘制门洞图，并用后文 A* 的搜索结果绘制绕行图。

将 `tamp_constraints.py`、`tamp_search.py`、`tamp_kinematics.py` 和 `make_figures.py` 放在同一目录，安装好 Matplotlib 后可重画三张几何与运动学图：

```bash
python3 -B make_figures.py --output-dir figures
```

### 9.5 从伪代码到可运行的外层搜索 {#search-lab}

上一份脚本细化的是给定搬运阶段。[tamp_search.py](tamp_search.py)再加一层有限搜索：先试直接搬运，再试先把阻挡物放到 near 或 far；每条骨架分别尝试宽、窄两种包络。`relocate-near` 保留了原来的阻挡位置，故意形成重复几何上下文，用来观察证据复用。

**先读控制流程：**

```text
把候选骨架与参数放入队列
循环取出一个候选：
  已有对当前上下文有效的不可行证据 → 跳过
  本轮细化预算耗尽 → 保留未处理候选，返回 unknown
  调用细化器
    feasible   → 再核验整段搬运路径，返回见证
    infeasible → 缓存证据及其依赖条件
    unknown    → 有剩余尝试次数则排到队尾，否则记为未解决
队列结束：
  仍有未解决候选 → unknown
  所有有限候选均有证据排除 → 仅报告该候选集合不可行
```

下面的 Python 只保留调度与状态校验，消费细化器已经分类的结果；几何核验、证据检查和缓存见下载文件中的完整实现：

```python
from collections import deque

def schedule(candidates, refine, next_attempt, max_calls=20):
    if type(max_calls) is not int or max_calls < 0:
        raise ValueError("max_calls must be a nonnegative integer")
    queue = deque(candidates)
    unresolved = []
    calls = 0
    while queue and calls < max_calls:
        candidate = queue.popleft()
        result = refine(candidate)
        calls += 1
        if not isinstance(result, dict) or result.get("status") not in {
            "feasible", "infeasible", "unknown"
        }:
            raise ValueError("refine must return one of the three declared states")
        if result["status"] == "feasible":
            return result
        if result["status"] == "unknown":
            retry = next_attempt(candidate)
            if retry is None:
                unresolved.append(candidate)
            else:
                queue.append(retry)
    return {
        "status": "unknown" if queue or unresolved else "finite_candidates_infeasible",
        "pending": len(queue) + len(unresolved),
    }
```

`queue` 放待尝试候选，`unresolved` 放已无本轮重试机会、但仍未解决的候选。因此预算结束时，只要任一集合非空，就保留 `unknown`；只有二者都空，才报告有限候选全部被排除。这个函数只组织搜索，完整脚本另查路径端点、整段无碰与缓存证据。排到队尾使其他分支先获得机会，一般 TAMP 的完备性还取决于候选覆盖和后续预算。

端点检查不可省略：从 $(-2,0)$ 到 $(-1,0)$ 的线段可以完全无碰，却根本没有搬到指定的 $(2,0)$。`CFree` 通过，只回答“这一段是否安全”；`Motion` 还必须核对是否连接本次动作要求的起终点。返回的 `feasible` 标签本身不替代这两类检查。

**直接运行完整例子：**下载 [tamp-lab.zip](tamp-lab.zip)，解压后进入该目录；包含几何、外层搜索、平面臂三份 Python 文件、说明和参考 JSON，不需要安装第三方包。

```bash
python3 -B tamp_constraints.py --check
python3 -B tamp_search.py --check --summary
python3 -B tamp_search.py --output my-search-results.json
```

单独下载时，将 [tamp_constraints.py](tamp_constraints.py) 与 [tamp_search.py](tamp_search.py) 放在同一目录。`--summary` 显示下面四组实验及三步重访过程；完整输出另含每次尝试的 `skeleton / grasp / attempt / status / reason` 和几何值。

| 场景与设置 | 细化调用 | 最终返回 | 读结果时看什么 |
| --- | ---: | --- | --- |
| 门洞被挡，不复用证据 | 6 | 搬运段见证 | 最终选择 relocate-far 与 narrow |
| 相同场景，复用证据 | 3 | 相同搬运段见证 | 两次宽包络和一次重复 near 几何被剪掉 |
| 门后有障碍，每个分支只试一次 | 2 | unknown | 窄包络的第一条直线碰撞，但没有无解证明 |
| 相同门后障碍，允许重访 | 3 | 搬运段见证 | 状态依次为 infeasible、unknown、feasible |
{.table-readable}

这些是固定候选的构造计数，不能用来宣称某种 TAMP 求解器加速一倍。前两行也比上一节的四组合枚举多了一条“直接搬运”骨架，因此调用数的分母不同。

**重点核对两处代码：** `context_key()` 保存门洞、阻挡物半径、数值余量、起终点、放置与包络；`width_key()` 只保存宽度证据实际依赖的门洞、余量与包络。更换放置可以复用宽度证据，更换门洞则必须重验。

### 9.6 用实际 A* 搜索生成第二条路线 {#grid-motion}

第一次细化先试由穿门高度得到的简单折线；如果没有结论，重访时调用 `grid_motion()`，在二维网格上实际搜索，而不是预先写好第二条路径：

- 网格分辨率为 **0.2 m**，中心坐标限定在 $x\in[-2,2]$ m、$y\in[-1.2,1.2]$ m，共 273 个候选格点；起终点与前面一致。
- 每个节点最多有八个邻居，边代价与启发函数都采用欧氏距离；启发函数不会高估剩余路径长度。
- 扩展邻居前，对**整条边**检查圆盘与墙、阻挡物的距离。允许斜向边不等于允许“抄近角”穿过障碍物。
- 到达终点后回溯出折线，再整体核验；耗尽网格或展开预算时返回 `unknown`。

可在同目录的 Python 会话直接调用：

```python
from tamp_search import grid_motion

result = grid_motion(parked=(1.0, 0.0), radius=0.25)
print(result["status"], result["expanded_nodes"])
if result["status"] == "feasible":
    print(result["path_m"])
    print(result["path_length_m"])
```

A* 搜索的是这张有限图，成功后再用连续线段距离核验各条边。它不必找回第 9.3 节的手工折线，只需找到另一份有效见证。若图中无路，网格外或节点之间仍可能有连续路径，所以外层不把 A* 的 `unknown` 当作几何剪枝证据。

<figure class="article-figure" id="fig-tamp-grid-detour">
  {{< post-image src="assets/grid-detour.png" alt="门后坐标一米零米处有阻挡物，最初的水平路线穿过它；实际 A* 搜索出的绿色折线先穿过门洞，再从阻挡物下方绕行，所有边均通过整段距离检查" >}}
  <figcaption><span class="article-figure__number">图 9</span><span class="article-figure__text">实际运行 A* 得到的搬运路径。灰点只标出通过碰撞判定的网格中心，不表示相邻点一定能直连；绿色边均另行核验。橙色虚线圆的 0.65 m 是两圆盘半径之和。网格限制的是中心坐标，墙在图外仍延伸，所有数值仍为本页构造场景。</span></figcaption>
</figure>

默认运行得到路径长约 **4.662742 m**，展开 114 个节点；路径中心线到墙和阻挡物中心的最小距离分别约为 0.353553 m 与 0.707107 m，满足 0.25 m 与 0.65 m 的严格间距要求。[数值与路径记录](assets/grid-results.json)可以直接核对；[绘图脚本](make_figures.py)根据这次搜索结果作图。这些数值只描述当前网格和固定搜索顺序，不能推广为机器人规划性能。

#### 改变网格分辨率，观察 unknown {#grid-resolution}

保持门洞、阻挡物、圆盘包络、物理搜索范围和整段碰撞判定不变，只改变网格间距：

```bash
python3 -B tamp_search.py --resolutions --summary
```

间距与路径长的单位均为米；格点总数包含未通过碰撞检查的中心，“展开”是本次搜索实际展开的节点数量。

| 间距 | 格点 | 展开 | 返回 | 路径长 |
| ---: | ---: | ---: | --- | ---: |
| 2 | 3 | 2 | unknown | — |
| 1 | 15 | 7 | feasible | 4.828427 |
| 0.4 | 77 | 32 | feasible | 4.662742 |
| 0.2 | 273 | 114 | feasible | 4.662742 |
| 0.1 | 1025 | 395 | feasible | 4.579899 |
{style="white-space: nowrap;"}

2 m 网格只有 $y=0$ 一行，无法绕开门后阻挡物；这张图含三个节点，可达前沿耗尽后返回 `unknown`。同一连续场景存在前文的有效折线，其他四张图也找到了通过核验的路径，因此这个失败不能作为连续空间无解的证据。

各行路径长是**对应八邻接有限图上的最短路**，不是连续空间最优值。更细网格增加了可表达的路线，也增加了本例展开的节点；不同间距的节点集合未必互相包含，不能据此断言路径长度总会随分辨率单调改善。这里的展开数也不等同于运行时间。

[完整分辨率记录](assets/grid-resolution-results.json)包含各行的路径坐标、间距和检查结果。直接调用时可用 `grid_motion(..., step=0.1)`；默认仍是 0.2 m。这个实现要求间距能使固定起终点落在节点上；不满足要求的间距（例如 0.3 m）属于输入错误，抛出 `ValueError`，不会被当作几何 `infeasible`。每行展开预算均为 1000；降低预算造成的中止仍是 `unknown`。

[完整参考输出](assets/search-results.json)对应缓存、预算和重访对照。返回的 `unverified` 仍列有抓放、阻挡物搬移、机械臂 IK、动力学与执行条件；这一层完成的是搬运路径见证。

### 9.7 解析平面臂：两端各有 IK，共享抓法却为空 {#kinematics-lab}

门洞例子把机器人折合为圆盘，适合核对 `CFree` 与证据作用范围。再看一个独立的 **`Kin` 端点约束例子**，说明第 5.1 节的共享变量为什么会改变任务骨架。

采用三关节平面臂，连杆长为 $(1,1,0.25)$ m，三个转动关节均不设限位。物体与手的位姿记为 $(x,y,\theta)\in SE(2)$，长度用米、角度用弧度。只允许两种相对抓法，两个框架原点重合，方向相差半圈：

$$
\begin{aligned}
g_{\mathrm{front}}&=(0,0,0),\\
g_{\mathrm{back}}&=(0,0,\pi).
\end{aligned}
$$

给定物体放置 $p$ 和有限集合中的抓法 $g$，分两步求 IK：先按第 4.3 节计算手目标 $H=pg^{-1}$，再扣除最后一根连杆。若手目标为 $(x_H,y_H,\phi)$，前两根连杆的腕点目标是：

$$
\begin{aligned}
u&=x_H-0.25\cos\phi,\\
v&=y_H-0.25\sin\phi.
\end{aligned}
$$

前两根连杆的总长只有 2 m，因此 $\sqrt{u^2+v^2}>2$ 就给出这个姿态的运动学不可达条件。物体中心本身在 2 m 处，并不意味着任意朝向都能到达。

| 物体放置 $(x,y,\theta)$ | front 的 IK 数 | back 的 IK 数 |
| --- | ---: | ---: |
| left：$(-2,0,0)$ | 0 | 2 |
| middle：$(0,1,0)$ | 2 | 2 |
| right：$(2,0,0)$ | 2 | 0 |
{style="break-inside: avoid;"}

例如，left 加 front 要求腕点在 $(-2.25,0)$，超出 2 m；left 加 back 要求腕点在 $(-1.75,0)$，存在两支解析 IK。right 的情况相反。脚本对每一组返回的关节值重新做 FK，分别检查位置残差不超过 $10^{-10}$ m、角度残差不超过 $10^{-10}$ rad。

<figure class="article-figure" id="fig-tamp-shared-grasp-ik">
  {{< post-image src="assets/shared-grasp-ik.png" alt="三列为左侧、中间和右侧物体放置，两行为 front 与 back 抓法。左侧仅 back 有两支 IK，右侧仅 front 有两支 IK，中间两种抓法均有 IK。虚线圆是前两连杆的两米腕点可达圆，叉号标出超界腕点；图中只核对静态端点运动学" >}}
  <figcaption><span class="article-figure__number">图 10</span><span class="article-figure__text">由解析 IK 和 FK 计算的六组端点条件。实线与虚线表示两支关节解，箭头表示要求的手坐标系 x 轴；浅蓝圆是前两连杆的腕点范围，不是整条机械臂的碰撞自由空间。此图没有生成连接路径，也没有检查自碰撞、物体碰撞或支撑稳定性。</span></figcaption>
</figure>

直接从 left 搬到 right，抓取端只能选 back，放置端只能选 front；**各自存在 IK，交集却为空**。保持同一抓法的直接骨架，无法满足本例两端的 `Kin` 条件。

若增加 middle 作为中间放置，端点约束可拆成两段：

```text
pick(left, back) -> transfer(back) -> place(middle, back)
                 -> moveF -> pick(middle, front)
                 -> transfer(front) -> place(right, front)
```

第一段共享 back，第二段共享 front；抓法在放下并释放之后改变。**这只消除了两端运动学的矛盾**，完整方案还要验证 middle 的支撑条件、两段持物路径、重新抓取前的空手移动与接近／退出动作。将两个端点 IK 直接线性插值，也不能替代这些检查。

下载 [tamp_kinematics.py](tamp_kinematics.py) 单独运行，或直接使用上述 ZIP：

```bash
python3 -B tamp_kinematics.py --check --summary
python3 -B tamp_kinematics.py --output my-grasp-results.json
```

[参考输出](assets/grasp-results.json)包含六组 IK、腕点半径和残差；`--check` 另用 500 组固定种子关节值与非零抓取平移，核对 FK 构造的目标仍有 IK 见证。

<details>
<summary>展开三关节平面臂的解析 IK</summary>

令前两连杆长为 $l_1,l_2$。腕点 $(u,v)$ 给出第二关节的余弦：

$$
\begin{aligned}
c_2&=\frac{u^2+v^2-l_1^2-l_2^2}{2l_1l_2},\\
q_2&=\pm\arccos(c_2).
\end{aligned}
$$

对每个分支继续求：

$$
\begin{aligned}
q_1&=\operatorname{atan2}(v,u)\\
&\quad-\operatorname{atan2}(l_2\sin q_2,l_1+l_2\cos q_2),\\
q_3&=\operatorname{wrap}(\phi-q_1-q_2).
\end{aligned}
$$

脚本先做腕点范围检查，再处理浮点边界并验证 FK 残差。这里的三个放置均不在奇异处，表中两个解对应两支肘部姿态；完全折叠的零半径腕点还可能有连续解族，脚本只返回代表解，不枚举该解族。真实机器人的关节限位、工具安装和三维抓取模型需要另外接入。

</details>

## 10. 从论文框架到可维护的软件接口 {#engineering}

下面是依据前述结构整理的工程建议。

### 10.1 把语义、坐标与见证一起保存

任务层负责动作模板、前提、效果与目标；几何层负责位姿、IK、碰撞与路径。两者之间最好传递带对象身份、坐标系、单位和约束上下文的参数，成功时连同见证返回。只有一个 `True` 无法说明究竟检查了哪些条件。

尤其要明确：放置位姿在哪个坐标系，grasp 变换指向哪一端，路径描述的是哪个模型的关节值，以及是否包含被抓物体的几何。生成器返回参数后，也要按约定容差检查它所声称满足的条件。

### 10.2 几何缓存必须包含依赖的世界版本 {data-short-id="section-10-2"}

一个 IK 解可能可在多个骨架间复用；一条无碰路径则可能依赖物体布局、抓法、附着几何和机器人模型。把挡路物体挪到另一个位置后，不能直接使用旧布局下的碰撞结论。

缓存键至少应覆盖该约束实际依赖的参数。可以分别保存运动学关系和碰撞关系，避免因为“以前算过这个 q”就跳过新的世界检查。负信息也一样：门洞变宽或包络模型改变后，旧的宽度反例需要失效。

### 10.3 预算耗尽后保留继续搜索的可能

可以直接对照[第 9.5 节的队列伪代码与运行记录](#search-lab)：一条候选没有结论时先排回队尾，让其他分支获得机会。示例会保留未解决标记并报告数量，但每次调用 `search()` 都重新开始，尚未实现跨调用恢复。长期运行的调度器还应保存局部求解器状态、已生成样本、待处理候选和有效证据，再设计预算增长及重访时机。采样覆盖、骨架枚举、公平调度和约束求解器能力，共同决定算法能够保证什么。

### 10.4 规划成功后还需要执行监测

规划器返回的是模型中的方案。实际执行应监测抓取是否建立、物体是否到位、环境是否改变，以及控制误差是否超出假设。一旦观测与计划不符，需要更新状态和几何，重新规划或进入已设计的恢复流程。

这与 [TO、MPC 和 WBC]({{< relref "/posts/planner/to_mpc_wbc" >}})的分工可以衔接：TAMP 决定操作结构及几何可行性，局部轨迹与控制模块落实运动；具体系统可能合并这些模块，不能把它们视为必须照搬的固定流水线。

## 11. 怎样评估一种 TAMP 方法 {#evaluation}

这篇综述的分类表不提供统一实测排行榜。比较具体实现时，需要固定问题分布、场景几何、机器人模型、计算预算与约束精度，再看以下方面：

- **解与约束。** 返回的动作前提、模式切换、碰撞、附着关系和目标是否全部通过核验？
- **时间与未解状态。** 在相同预算下多少实例有解，多少超时或仍未知，是否真有被证明无解的实例？
- **搜索工作。** 生成多少骨架、参数、IK 调用、运动规划调用与碰撞检查？不要把一次廉价测试与一次复杂规划等量相加。
- **方案代价。** 动作数、路径长度、执行时间或其他目标分别是什么？可行不等于最优。
- **复用条件。** 缓存是冷启动还是已有历史，是否允许跨场景学习，训练与测试如何分离？
- **执行结果。** 仿真几何成功率和真实机器人任务成功率分别统计，后者还受到感知、接触和控制的影响。

只在已经求解的实例上比较路径代价，会改变比较分母；只展示成功视频，也看不到搜索耗时与失败类型。这些评估要求是对工程实验的建议，不应被写成该综述已完成的结果。

## 12. 动力学、不确定性与学习怎样扩展框架 {#extensions}

### 12.1 从准静态到动力学

抛掷、快速接触、液体和可变形物体，不能仅用静态姿态与无碰路径完整描述。引入动力学后，速度、控制输入、接触力及状态演化都可能进入约束，求解器也需要相应的可行性模型。

这不意味着原来的任务与参数分解没有价值，而是说明每个动作可执行的条件发生了变化。仅把几何路径重新定时，也未必能处理所有接触动力学问题。

### 12.2 已知状态到 belief-space

论文区分未来状态的不确定性与当前状态的不确定性。前者需要考虑动作可能产生的多种结果，后者还要求显式处理“机器人知道什么”。信息收集动作可能因此成为计划的一部分，而不是只在运动前调用一次感知模块。

这种情况下，输出可能需要条件化的策略或带反馈的计划，而不只是确定的一串动作。不能继续把完全已知世界下的可行性结论不加修改地沿用。

### 12.3 学习可以补在哪些位置

论文列出三类主要作用：学习动作或约束模型、学习任务搜索的引导、学习连续参数采样的引导。它们改变的是不同环节，验证方式也不同。[论文 §4，pp. 22–24](https://arxiv.org/pdf/2010.01083v1#page=22)

一种生成模型可以更快提出可能的抓取，但仍要核对几何；一种排序策略可以优先尝试有希望的骨架，但若把其他分支永久删除，就改变了搜索的覆盖。学习到的可行性模型也会有分布外误差，需要把模型假设和执行监测一起考虑。

## 13. 与站内其他主题怎样衔接 {#connections}

| 已学主题 | 在 TAMP 中可以承担的角色 | 仍未解决什么 |
| --- | --- | --- |
| [A* 与几何搜索]({{< relref "/posts/ai/algorithms/Astar/Astar-introduction" >}}) | 在已定义状态图或离散路径图上搜索 | 状态、动作及几何约束仍需正确建模 |
| [Pinocchio 数值 IK]({{< relref "/posts/robotics/kinematics/pinocchio" >}}) | 为抓取与放置条件产生候选切换构型 | 不保证从当前构型存在无碰路径 |
| [CasADi]({{< relref "/posts/casadi" >}}) | 构造并求解一组连续约束与代价 | 不会自动生成正确的任务骨架与物理模型 |
| [TOPPRA]({{< relref "/posts/trajectory/toppra" >}}) | 对给定路径处理一类时间参数化问题 | 不替代物体选择、抓取、放置与接触顺序 |
| [Jev 的类型化决策]({{< relref "/posts/ai/jev-decision-layer" >}}) | 组织分层决策和执行接口 | 高层输出仍需具体的运动与状态验证 |
{.table-readable}

这些联系用于理解模块边界，不表示综述已经评估了站内这些系统。TAMP 的中心问题始终是：**离散动作结构、连续参数与模式内运动是否能共同组成一份满足目标的方案。**

## 抓得起也放得下，为什么仍找不到搬运方案？ {#worked-case}

设抓取端可行的握法为 A、B，放置端可行的握法为 B、C。若途中不能换手，两端必须选同一个握法，因此只剩 B。独立测试时返回 A 和 C 两个成功结果，拼起来仍然走不通。

再假设携物通过窄门只允许握法 A，三个集合的交集就为空。在这组离散候选和约束下，可以回到任务层考虑增加中转点。若只是运动规划器搜索超时，则还没有得到集合为空的证据。

## 阅读自测与验收 {#self-check}

### 离散骨架与连续选择 {#review-1 data-short-id="tamp-self-check-answers"}

<details class="blog-question">
<summary>1. TAMP 除了动作顺序与运动路径，还必须选择什么？</summary>

抓取、放置等模式参数，以及切换构型。这些值还需满足共享约束。

[回看三类规划变量](#three-decisions)

</details>

<details class="blog-question">
<summary>2. downward refinement property 在一般操作场景中为何不可靠？</summary>

符号模型可能忽略尺寸、可达性、抓法兼容性和重新抓取条件。

[回看任务计划的可细化性](#section-1-1)

</details>

<details class="blog-question">
<summary>3. transit 与 transfer 的模式参数有什么不同？</summary>

transit 固定物体的世界放置。transfer 还固定所持物体相对手的抓法及其他物体的放置。

[回看携物前后的可行空间](#32-抓起物体会改变可行空间)

</details>

<details class="blog-question">
<summary>4. 找到一个 IK 解，是否已经证明抓取动作可执行？</summary>

单个逆解只说明一个构型满足指定末端条件。还要检查该构型是否同时适合接近和抓取后的状态，是否满足限位、碰撞及抓法约束，以及能否沿合法路径从起点到达。

[回看两个模式的切换条件](#section-3-3)

</details>

<details class="blog-question">
<summary>5. 为什么在整个大空间均匀采样难以满足精确抓取约束？</summary>

在连续密度的环境采样下，低维等式约束集合通常具有零概率，需要利用结构。

[回看低维约束与直接采样](#section-3-4)

</details>

### 采样、搜索和失败证据 {#review-6}

<details class="blog-question">
<summary>6. 联合满足与先骨架后细化是同一个分类轴吗？</summary>

不是。一个描述约束如何求解，另一个描述骨架搜索与参数求解如何调度。

[回看算法分类的两个维度](#74-读算法分类表时应看两个轴)

</details>

<details class="blog-question">
<summary>7. 当前有限样本对应的离散问题无解，能推出连续问题无解吗？</summary>

不能。可能只是当前样本遗漏了关键的连续值。分辨率实验中，2 m 网格耗尽仍为 unknown，其他网格在同一连续场景找到了有效路径。

[回看分辨率实验](#grid-resolution)

</details>

<details class="blog-question">
<summary>8. 超时与不可行证据可以写入同一种永久剪枝规则吗？</summary>

超时只说明这次搜索用完预算，保留 `unknown` 并安排后续尝试。永久排除候选需要独立的不可行证据。证据应列明依赖的放置、抓法和几何条件，条件改变后重新判断。

[回看三种求解状态](#83-工程上至少区分三种返回状态)

</details>

<details class="blog-question">
<summary>9. 门洞例子里，宽抓法证据能否用于另一种放置？</summary>

在本例圆盘模型的门洞与包络不变时可以，因为宽度证据不依赖放置。换门或换包络需要重验。若圆盘仅为真实形状的外包络，其失败不能直接剪去真实几何问题。

[回看门洞宽度的必要条件](#section-9-1)

</details>

<details class="blog-question">
<summary>10. 一条直线碰撞，能否排除所有绕行路径？</summary>

一条线段失败只排除了这一条路线。随文例子保留相同的起点和终点，加入中间点后逐段核对距离，得到一条无碰折线。若只检查几个路径顶点，仍可能漏掉中间的相交。

[回看被挡住的直线与可行绕行](#section-9-3)

</details>

### 缓存与执行条件 {#review-11}

<details class="blog-question">
<summary>11. 物体布局改变后，为何不能直接复用旧碰撞缓存？</summary>

碰撞关系依赖障碍物布局和附着几何，必须保留对应上下文或使缓存失效。

[回看几何缓存的依赖项](#section-10-2)

</details>

<details class="blog-question">
<summary>12. 规划几何成功与真机任务成功之间还差哪些条件？</summary>

感知与模型误差、接触是否建立、跟踪控制、动态可行性、环境变化及恢复逻辑等。

[回看从规划到执行的检查](#104-规划成功后还需要执行监测)

</details>

<details class="blog-question">
<summary>13. 约束网络与条件采样网络的连线含义有何不同？</summary>

约束网络的无向连线只表示参数参与约束。采样网络的有向边明确参数是生成器的输入还是输出，不代表物理动作的因果顺序。

[回看条件采样的方向](#section-6-2)

</details>

<details class="blog-question">
<summary>14. 为什么外层示例的两种缓存键包含不同字段？</summary>

完整几何证据依赖放置、起终点与全部相关模型量。门洞宽度证据与阻挡物放置无关，但仍依赖门洞、包络和余量。缓存键按证据的实际依赖确定。

[回看外层搜索的缓存范围](#search-lab)

</details>

### 同一抓法能否连接两个端点 {#review-15}

<details class="blog-question">
<summary>15. 两端分别有 IK，为什么仍可能没有保持同一抓法的搬运方案？</summary>

设起点支持抓法 A、B，终点支持抓法 C。两端各有逆解，却没有共同抓法。允许中间放置再抓取后，动作骨架和约束都会改变。若集合来自有限采样，还需保留漏采的可能。

[回看平面臂的两端逆解](#kinematics-lab)

</details>

<details class="blog-question">
<summary>16. 平面臂增加中间放置后，已经得到完整的无碰计划了吗？</summary>

没有。只找到了两段各自共享抓法的端点 IK，还缺少支撑、抓取接触、空手与持物路径、碰撞及执行条件验证。

[回看平面臂的两端逆解](#kinematics-lab)

</details>

<details class="blog-question">
<summary>17. 从起点出发的一段无碰路径，为什么仍可能不满足搬运动作？</summary>

它可能没有连接指定终点，例如始终停留在墙左侧。要同时核对 `Motion` 的端点／连续性与 `CFree` 的整段无碰。

[回看路径的端点和连续性](#section-4-4)

</details>

**动手验收** 复算门洞余量、直线碰撞与折线绕行，再检查平面臂两端能否共用一种抓法。改变放置后核对缓存命中范围，分别记录约束冲突、搜索耗尽与仍待验证的执行条件。

## 参考资料与继续阅读

- Garrett 等，[Integrated Task and Motion Planning，arXiv v1](https://arxiv.org/abs/2010.01083v1)：本文的主要解读对象；[完整 PDF](https://arxiv.org/pdf/2010.01083v1)。
- [Annual Reviews 期刊页](https://www.annualreviews.org/content/journals/10.1146/annurev-control-091420-084139)：2021 年出版信息与参考文献入口。
- [论文 §2](https://arxiv.org/pdf/2010.01083v1#page=5)：运动规划、多模式运动规划与任务规划的基础。
- [论文 §3](https://arxiv.org/pdf/2010.01083v1#page=12)：混合约束、参数满足、搜索时序与信息共享；Table 1 在 p. 23。
- [论文 §4](https://arxiv.org/pdf/2010.01083v1#page=22)：动力学、不确定性与学习扩展。
- [完整示例下载](tamp-lab.zip)、[约束脚本](tamp_constraints.py)、[外层搜索](tamp_search.py)与[平面臂约束](tamp_kinematics.py)：复算本页构造的子问题；[绘图脚本](make_figures.py)另需 Matplotlib。参考数值分别见[门洞约束](assets/constraint-results.json)、[搜索记录](assets/search-results.json)和[共享抓法](assets/grasp-results.json)。
