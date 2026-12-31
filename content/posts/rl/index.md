---
title: "从悬崖行走到策略梯度，理解强化学习的更新与评估"
date: 2025-12-08
lastmod: 2026-12-30
draft: false
tags: ["Reinforcement Learning", "Artificial Intelligence"]
categories: ["人工智能"]
authors: ["chase"]
images: ["assets/sarsa-q-targets.webp"]
summary: "送货车该走哪条路？先算一趟的回报，再看 SARSA、Q-learning 和 DQN 怎样选路。用三个实验理解策略梯度、到站频率和 PPO 裁剪，再看连续动作怎样学习。"
searchSummaries:
  1-基本概念: "从一次送货理解强化学习（Reinforcement Learning）。小车看到了什么，选了哪个动作，环境给了多少奖励？"
  41-累计回报: "做一道强化学习入门题。两条路开头都要扣两次分，其中一条路在第三步能拿到 10 分。站在起点该怎样计分？"
showToc: true
TocOpen: true
hidemeta: false
comments: false
math: true
description: "送货车该走哪条路？先算一趟的回报，再看 SARSA、Q-learning 和 DQN 怎样选路。用三个实验理解策略梯度、到站频率和 PPO 裁剪，再看连续动作怎样学习。"
contentLanguage: "zh-CN"
reading_prerequisites: "会算加权平均就能开始。代码和推导会用到 Python、概率和导数。"
reading_focus: "先算眼前和未来的得分，再比较哪些动作会越来越常见。"
related_posts:
  - "/posts/ai/gymnasium/1"
  - "/posts/robotics/dynamics/analytic-policy-gradient"
  - "/posts/planner/to_mpc_wbc"
---

送货小车到了岔路口。往上走，扣 1 分，碰到栏杆就结束。往下走，也扣 1 分，但再走一步就能把货送到，拿 10 分。**眼前的分数一样，小车怎样学会选下面那条路？**

<!-- reading-guide -->

这就是强化学习要解决的一类问题。小车根据观察到的情况选择动作，环境给出结果。训练程序用这些经历改进下一次的选择。选择动作的规则叫作**策略**。动作的效果可能要过好几步才能看出来，学习时就要把后来的得分也算进去。

第一次读，先看[送货路线](#delivery-map)和[两份计分单](#delivery-returns)，再看[只走一步能学到什么](#delivery-td)。想先了解策略梯度，可以直接去[另一个岔路口](#policy-fork)。那里的规则更简单，选一次就结束，左转得 1 分，右转得 3 分。

| 想弄清的问题 | 从这里读起 |
| --- | --- |
| 相机拍到的就是完整状态吗？ | [观测和状态](#1-基本概念) |
| 同一个路口，每次都会走同一条路吗？ | [策略和轨迹](#3-策略函数-policy-function) |
| 哪个动作值得选，能提前知道吗？ | [从回报到动作价值](#delivery-returns) |
| 一边试路一边学习，会不会掉下悬崖？ | [SARSA 和 Q-learning](#62-sarsa-和-q-learning-的对比测试) |
| 策略和评分模型各学什么？ | [Actor 和 Critic](#policy-fork) |
| 按旧路线算有收益，为什么换了策略却掉分？ | [改变到站频率](#try-route-change) |
| PPO 的概率比全部越界，还能学吗？ | [试试 30% 和 70%](#try-ppo-ratio) |
| 损失在下降，任务做得更好了吗？ | [独立评估](#11-训练日志的最小集合) |
{.table-readable .table-compact}

## 1. 小车和环境怎样交互？ {#1-基本概念}

小车上负责选路的程序是**智能体**（Agent）。路网、路障和计分规则属于**环境**（Environment）。在一次选择中，双方交换三类信息。

1. **观测**（Observation）。摄像头拍到了岔路口，这就是程序此刻拿到的信息。
2. **动作**（Action）。程序发出“走下路”的指令。
3. **奖励**（Reward）。车到达中间站，环境扣 1 分，同时给出下一幅画面。下一步再决定怎么走。

![智能体把动作交给环境，环境把观测和奖励传回智能体](rl_interaction.png)

训练时还要记录任务是否结束。上路遇到栏杆，任务结束。下路到达中间站，任务仍在继续。两次都扣了 1 分，后面能拿到的分数却不同。

**状态**（State）要包含预测后续结果所需的信息。把送货游戏搬到真实仓库，摄像头可能拍不到电池还剩多少电。快没电的车可能走不到下一站。要预测车会不会停下，除了画面，还得看电量。

设计奖励也要小心。假设只按每走一步扣 1 分，送达没有额外奖励，车就可能学会尽早碰到栏杆。它确实少扣了分，货却没有送到。

## 2. 马尔可夫过程

### 2.1 马尔可夫性质

#### 2.1.1 知道过去还有用吗？ {#211-本质}

两台机器人此刻都在移动。一台刚结束充电，另一台已经走了很久。如果知道这些经历还能帮我们预测下一秒谁更可能停下，那么只用“移动”这个标签描述当前状态就不够了。

**给定当前状态后，再看过去的记录，下一步各种结果的概率都不变。** 这就是马尔可夫性质。

#### 2.1.2 数学定义 {#212-数学定义}

以离散状态为例。用 $X_t$ 表示时刻 $t$ 的随机状态，用小写的 $x_t$ 表示一次实际记录的值。所有可能状态组成**状态空间**。把从出发到现在的记录连起来，记成 $x_{0:t}$。

对每个有下一步的时刻、每段出现概率大于零的历史和每个候选状态 $y$，若下式都成立，就称这个过程满足马尔可夫性质。

$$
\begin{aligned}
&P(X_{t+1}=y\mid X_{0:t}=x_{0:t})\\
&\quad = P(X_{t+1}=y\mid X_t=x_t).
\end{aligned}
$$

竖线右边是已知信息。第一行给出全部历史，第二行只给出当前状态。两边都在问下一步到达 $y$ 的概率有多大。

#### 2.1.3 只看位置，漏掉了什么？ {#213-直观理解}

设两辆小车此刻都在同一条刻度线上，一辆向左开，另一辆向右开。即使下一秒受到相同的力，它们到达的位置通常也不同。只记录位置时，上一帧的照片能帮助我们推断行驶方向。若已记录位置和速度，在简单的力学模型中，上一帧就不再提供额外信息了。

先暂停选路，只观察机器人的工作状态。把空闲记为 S、移动记为 M、充电记为 C。假设过去五次记录是 C、M、M、S、M。要预测下一次去充电的概率，可以试着只看最后一个 M。这样做靠不靠谱，取决于更早的记录能否提供额外信息。

如果想先解决送货问题，可以跳到[有动作可选的情形](#delivery-map)。下面两组表格用来说明，保留多少历史会改变模型的大小。

### 2.2 马尔可夫链 {#22-马尔科夫链}

#### 2.2.1 只看当前状态，下一步会去哪？ {#221-一阶马尔科夫链-简单-强大}

##### 基本思路

先人为设定一张表。每行从同一个状态出发，三个数字是下一次出现在各状态的概率。每一行加起来都等于 1。

| 当前状态 | 变为空闲 | 变为移动 | 变为充电 |
| --- | ---: | ---: | ---: |
| 空闲 S | 0.5 | 0.4 | 0.1 |
| 移动 M | 0.3 | 0.5 | 0.2 |
| 充电 C | 0.8 | 0.1 | 0.1 |
{.table-compact .table-numeric}

刚才的记录以 M 结尾，查第二行，下一次充电的概率是 0.2。换一段同样以 M 结尾的记录，答案仍是 0.2。如果状态只需要看当前这一项，得到的就是一阶马尔可夫链。这里还假设这张表不随时间变化。

<details>
<summary>用标准库抽取一个可能的下一状态</summary>

```python
from random import Random

transitions = {
    "S": (0.5, 0.4, 0.1),
    "M": (0.3, 0.5, 0.2),
    "C": (0.8, 0.1, 0.1),
}
rng = Random(42)
current = "M"
for _ in range(5):
    current = rng.choices("SMC", weights=transitions[current])[0]
    print(current)
```

每次都用刚抽到的状态查下一行。单次记录只能显示一条可能的路线。要看两步之后各种结果的概率，可以直接做乘法。

</details>

##### 一阶模型省下了什么？ {#优点}

三个状态只需三行概率。若要区分“刚开始移动”和“已经连续移动”，可能得再看前一次记录。两个位置各有三种取值，查表就可能需要九行。多存一段历史，还得有足够的数据来估计每一行。

##### 状态转移矩阵

从空闲出发，两步之后正在充电的概率是多少？中间可能空闲、移动或充电。三条路径分别贡献 $0.5\times0.1$、$0.4\times0.2$ 和 $0.1\times0.1$，加起来是 **0.14**。

把这张表写成矩阵 $P$，第一行与第三列相乘再求和，正好是上面那三项。矩阵乘积 $P^2$ 的第一行给出了从空闲出发、两步后到达各状态的概率。

```python
import numpy as np

# 行是当前状态，列是下一状态，顺序均为 S、M、C。
P = np.array([
    [0.5, 0.4, 0.1],
    [0.3, 0.5, 0.2],
    [0.8, 0.1, 0.1],
])
np.testing.assert_allclose(P.sum(axis=1), 1)
two_steps = P @ P
np.testing.assert_allclose(two_steps[0], [0.45, 0.41, 0.14])
print(two_steps[0])
```

#### 2.2.2 多看一次记录有什么用？ {#222-高阶马尔科夫链把历史放进状态}

用天气做一个更小的例子。假设今天晴。若昨天也晴，明天下雨的概率是 0.2。若昨天有雨，明天下雨的概率是 0.4。现在只看今天已经不够了。把昨天和今天合在一起，就能查到正确的那一行。

这种设定叫作二阶马尔可夫链。四种历史都要有对应的概率。下面的数字是演示用的假设。现实中值得保留几天的历史，要看模型对新数据的预测表现。

##### 按历史抽样，再更新历史 {#通用高阶实现}

假设昨天和今天都晴。明天晴的概率是 0.8，雨的概率是 0.2。若总挑概率最大的结果，就永远不会从连续两个晴天走到下雨。下面按概率抽样。抽完丢掉最旧的一天，补入新的一天，历史长度始终为 2。

```python
import math
import random

# 所有 2 × 2 种历史均有定义；数值为构造示例。
weather_table = {
    ("晴", "晴"): {"晴": 0.8, "雨": 0.2},
    ("晴", "雨"): {"晴": 0.4, "雨": 0.6},
    ("雨", "晴"): {"晴": 0.6, "雨": 0.4},
    ("雨", "雨"): {"晴": 0.3, "雨": 0.7},
}

def sample_next(history, table, rng):
    history = tuple(history)
    if not history or history not in table:
        raise ValueError("Missing transition row for this history")
    row = table[history]
    probabilities = list(row.values())
    if (not probabilities
            or any(not math.isfinite(p) or p < 0 for p in probabilities)
            or not math.isclose(sum(probabilities), 1.0, rel_tol=0, abs_tol=1e-12)):
        raise ValueError("Transition probabilities must be finite, nonnegative and sum to 1")
    return rng.choices(list(row), weights=probabilities, k=1)[0]

rng = random.Random(42)
history = ("晴", "晴")
for _ in range(5):
    next_state = sample_next(history, weather_table, rng)
    print(history, "→", next_state)
    history = history[1:] + (next_state,)
```

表里缺少当前历史时，示例明确报错；不能悄悄返回一个状态或把缺失行当成全零概率。实际建模还要规定初始历史、未见过的历史如何处理，以及状态集合是否闭合。上面的三阶表只展示条件概率的写法，不是一张可直接长期模拟的完整表。

##### 把两次记录合成一个状态 {#高阶到一阶的转换技巧}

再看机器人的 S、M、C 三个标签。把最近两个标签放在一起，作为新的状态。例如，刚从空闲转为移动，状态就写成 `(S, M)`。于是只要按当前这一对查表，就能预测下一对。

下面用 NumPy 把二阶条件表改写成九行九列的一阶转移矩阵。先列出所有状态对，再填入能按顺序接上的转移概率。

```python
from itertools import product
import numpy as np


def convert_to_first_order(states, high_order_probs, order):
    """完整条件表 → 按历史元组索引的一阶转移矩阵。"""
    if not isinstance(order, int) or order < 1:
        raise ValueError("order must be a positive integer")
    if not states or len(set(states)) != len(states):
        raise ValueError("states must be nonempty and unique")
    histories = list(product(states, repeat=order))
    if set(high_order_probs) != set(histories):
        raise ValueError("Every history needs an explicit transition row")
    index = {history: i for i, history in enumerate(histories)}
    matrix = np.zeros((len(histories), len(histories)))
    for history, next_probs in high_order_probs.items():
        if not set(next_probs).issubset(states):
            raise ValueError("Unknown next state")
        probabilities = np.array(list(next_probs.values()), dtype=float)
        if (not np.isfinite(probabilities).all()
                or (probabilities < 0).any()
                or not np.isclose(probabilities.sum(), 1, atol=1e-12, rtol=0)):
            raise ValueError("Each row must be a probability distribution")
        for next_state, probability in next_probs.items():
            successor = history[1:] + (next_state,)
            matrix[index[history], index[successor]] = probability
    return histories, matrix


states = ["S", "M", "C"]
# 为全部 9 个历史提供一行，避免省略行变成概率总和为 0。
second_order_probs = {
    history: {"S": 0.5, "M": 0.3, "C": 0.2}
    for history in product(states, repeat=2)
}
second_order_probs[("S", "S")] = {"S": 0.6, "M": 0.3, "C": 0.1}
second_order_probs[("M", "S")] = {"S": 0.4, "M": 0.5, "C": 0.1}
histories, transition = convert_to_first_order(states, second_order_probs, 2)
np.testing.assert_allclose(transition.sum(axis=1), 1)
assert transition.shape == (9, 9)
assert transition[histories.index(("S", "S")), histories.index(("S", "C"))] == 0.1
print("composite states:", len(histories), "row sums:", transition.sum(axis=1))
```

复合状态必须按时间重叠连接。例如 `(S, M)` 后面收到 `C`，下一复合状态是 `(M, C)`；不可能直接变成 `(S, C)`。上面明确填满条件表，并检查每行概率和，防止用省略号留下全零转移行。

下面把二阶历史写成一个复合状态：原来需要查询最近两次状态，改写后只查询当前的“状态对”。这没有丢掉记忆，而是把记忆放进状态定义。图中 `S → M → C` 只表示一段可能的实现轨迹，并不表示这些转移是确定的。

<figure class="article-figure">
{{< post-image src="assets/markov-history.webp" alt="二阶过程把 S、M 组成当前状态对，收到 C 后移除 S 并得到 M、C，两个相邻状态对共享 M" >}}
<figcaption><span class="article-figure__number">图 1</span><span class="article-figure__text">从 <code>(S, M)</code> 更新到 <code>(M, C)</code>，保留的是历史窗口的重叠部分。有限阶过程可这样改写成一阶过程，但状态数会随历史长度增长；任意固定窗口也不保证足以描述真实环境。</span></figcaption>
</figure>

### 2.3 从预测到选路，马尔可夫决策过程 {#23-马尔科夫决策过程-markov-decision-process-mdp data-short-id="delivery-map"}

回到送货小车。每段路只能从左往右走。先数一数，从起点到栏杆要选几次动作？到收货点呢？

![送货车从左侧到达岔路口。上路到栏杆，下路先到一个中间站，还要再走一段才能到收货点。](assets/delivery-route.webp)

- 第一步都一样。小车从起点开到岔路口，扣 1 分。
- 第二步走上路，车到栏杆前，扣 1 分，送货失败，回合结束。
- 第二步走下路，车到中间站，也扣 1 分。第三步到收货点，得 10 分，回合结束。

这辆车在路口**有动作可选**。原来一张状态转移表里的一行，现在要按选择分开写。给定当前状态和动作，环境决定新的状态与奖励。这是[马尔可夫决策过程](https://en.wikipedia.org/wiki/Markov_decision_process)（MDP）的基本结构。

| 当前状态 | 动作 | 下一状态 | 奖励 |
| --- | --- | --- | ---: |
| 起点 | 前进 | 路口 | −1 |
| 路口 | 走上路 | 栏杆 | −1 |
| 路口 | 走下路 | 中间站 | −1 |
| 中间站 | 送达 | 收货点 | +10 |
{.table-compact .table-numeric}

到达栏杆或收货点就结束。中间站还有下一步。

表中每一行的结果都确定。若车轮有时打滑，同一个动作就可能到达不同位置。此时要给每种结果标上概率。只要给定当前状态和动作，新的状态与奖励的联合分布就能确定，无需再查更早的记录，这个模型就满足马尔可夫性质。

还得说明一件事。晚一步拿到的分数，放到现在算值多少？这由第 4 节的**折扣因子**决定。环境怎样运行和我们如何计分，共同决定了什么策略最合适。

## 3. 策略怎样决定下一步？ {#3-策略函数-policy-function}

每次到路口都选下路，是**确定性策略**。同样的输入总给出同样的动作，写作 $a=\mu(s)$。

每次到路口都抛一次公平硬币，正面走上路，反面走下路，是**随机策略**。用 $\pi(a\mid s)$ 表示在状态 $s$ 选动作 $a$ 的概率。两条路的概率都是 0.5。若动作是连续的转向角，通常用概率密度描述，求一段角度范围内的概率还要积分。

策略可以用一张表、一段程序或一个神经网络来表示。神经网络可以直接给出方向盘角度，也可以给出角度分布的参数。在[解析策略梯度的例子](/posts/robotics/dynamics/analytic-policy-gradient/#feedback)里，小车只用一个可调的比例来决定速度。

### 3.1 怎样记下一趟送货过程？ {#31-策略序列轨迹--trajectory}

假设刚才硬币落在反面。小车从起点出发，经过路口、中间站，最终送达。把这趟经历按时间写下来，就得到一条**轨迹**。

| 时刻 | 动作 | 奖励 | 到达 |
| ---: | --- | ---: | --- |
| 0 | 前进 | −1 | 路口 |
| 1 | 走下路 | −1 | 中间站 |
| 2 | 送达 | +10 | 收货点 |
{.table-compact .table-numeric}

这里有 3 个动作、3 个奖励和 4 个依次到达的状态，起点也算一个。把第 $t$ 步动作之后得到的奖励记作 $r_{t+1}$，一共执行 $T$ 步，就有

$$
\begin{aligned}
\tau=(&s_0,a_0,r_1,s_1,\ldots,\\
      &s_{T-1},a_{T-1},r_T,s_T).
\end{aligned}
$$

最后一个状态 $s_T$ 仍要记录。另记一个字段说明结束原因，区分到达终点和中途停止采样。

### 3.2 这条轨迹出现的概率有多大？ {#32-轨迹对应的概率-}

在送货游戏里，起点固定。第一步和最后一步都只有一个可选动作。选好动作后车一定到达对应的站点。唯一的不确定性是路口那次抛硬币，所以刚才那条轨迹出现的概率为 0.5。

换成另一张地图。小车第一步选到指定动作的概率为 0.6，选中后到达指定位置的概率为 0.8。第二步的这两个概率是 0.5 和 0.9。把条件概率乘起来，得到 $0.6\times0.8\times0.5\times0.9=0.216$。如果还有别的走法能成功，就要把所有互斥的成功路径的概率加起来。

<details>
<summary>写成任意步数的轨迹概率</summary>

先把奖励从记录中略去。对于离散状态、离散动作，记起点分布为 $p_0$，策略为 $\pi_\theta$，由环境决定的转移概率为 $P$。

每一步要乘两个数。先算选中这个动作的概率 $\pi_t$，再算做完动作到达这个位置的概率 $P_t$。把各步的结果连同起点概率乘在一起，就得到了整条轨迹的概率。

$$
\begin{aligned}
\pi_t&=\pi_\theta(a_t\mid s_t),\\
P_t&=P(s_{t+1}\mid s_t,a_t),\\
p_\theta(\tau)&=p_0(s_0)\prod_{t=0}^{T-1}(\pi_t P_t).
\end{aligned}
$$

若轨迹也记录了随机奖励，就把转移项换成联合概率 $P(s_{t+1},r_{t+1}\mid s_t,a_t)$。连续变量在存在密度时换用对应的密度。确定性的状态更新可以直接按规则推进。

后面求策略梯度时，假设环境规则没有显式使用策略参数 $\theta$。调节参数仍然会改变动作，进而改变小车经过哪些位置。

</details>

### 3.3 同一套策略，为什么会走出不同的路线？ {#33-确定性策略-vs-随机策略-的轨迹分布区别}

要想重走同一条路，先检查三件事。出发点有没有变？选动作时会不会抽签？执行同一个动作，环境会不会给出不同结果？

| 条件 | 路线会变吗？ |
| --- | --- |
| 起点固定，选动作和转移都确定 | 每次都走同一路线 |
| 只让起点随机 | 可能从不同位置出发 |
| 只让环境转移随机 | 相同动作也可能到达不同位置 |
| 策略本身随机 | 从同一位置出发也可能选中不同动作 |
{.table-compact .table-readable}

例如小车始终朝目标开，若起点在目标左侧，它就往右开。换到右侧出发，它就往左开。只要输入变了，确定性策略也可以给出不同的动作。

## 4. 一次得分、长期回报和价值 {#4-强化学习衡量-reward-的重要指标}

把两条路线的计分单并排放好。第一步都扣 1 分，第二步又都扣 1 分。区别只在于，走下路还能拿到第三步的 10 分。站在起点时，这笔奖励该算多少？

### 4.1 一趟送货的回报 {#41-累计回报 data-short-id="delivery-returns"}

先约定一个折扣。当前这一步收到的奖励原样算，下一步的打九折，再晚一步就打两次九折。这个 0.9 叫作**折扣因子**，记为 $\gamma$。从某一时刻开始，把之后的奖励按这个规则加起来，得到这次经历的**回报** $G_t$。

| 路线 | 依次收到的奖励 | 起点回报 |
| --- | --- | ---: |
| 上路 | −1，−1 | −1.9 |
| 下路 | −1，−1，+10 | 6.2 |
{.table-compact .table-numeric}

两条路线开头的扣分都折算成 $-1-0.9=-1.9$。下路最后拿到的 10 分折算成 $0.9^2\times10=8.1$。两笔合起来就是 6.2。

换个算法。从最后一步往回算下路的得分。站在中间站，下一步就能拿 10 分。在路口，先扣 1 分，再拿打过九折的 10 分，合起来有 8 分。在起点，把这 8 分再打九折，减去第一步的 1 分，就得到 6.2。

**每往前退一步，只需拿到这一步的奖励和后面那一段的回报。**

$$
G_t=R_{t+1}+\gamma G_{t+1},\qquad G_T=0.
$$

这里 $T$ 是回合真正结束的时刻。最后一次送达的 10 分已经记在 $R_T$ 里，之后没有新奖励，所以 $G_T=0$。用大写字母表示还没抽到的随机量，小写表示实际记录。后面有些程序把执行动作 $a_t$ 后收到的奖励存成 `rewards[t]`，记作 $r_t$。读代码时，按同一次动作来对齐下标。

<details>
<summary>一直走下去怎么办？</summary>

有限回合把奖励加到结束即可。若任务可以一直持续，常用 $0\le\gamma<1$。当每步奖励的绝对值有上界时，下面的和一定收敛。

$$
G_t=\sum_{k=0}^{\infty}\gamma^k R_{t+k+1}.
$$

取 $\gamma=0$，就只看当前这一步的奖励。上路和下路在路口都只得到 −1，价值相同。对这个每回合最多三步的游戏，也可以取 $\gamma=1$，直接把所有分数相加。

</details>

### 4.2 还没有出发，能预计拿几分？ {#42-状态价值}

如果每次到路口都抛公平硬币，走两条路的概率各为一半。站在起点，平均能拿到多少？

$$
0.5\times(-1.9)+0.5\times6.2=2.15.
$$

这就是当前策略在起点的**状态价值**，记为 $V^\pi(s)$。单次只可能拿到 −1.9 或 6.2，2.15 是重复许多次之后的平均水平。它取决于当前位置和以后采用的策略。

$$
V^\pi(s)=\mathbb E_\pi[G_t\mid S_t=s].
$$

### 4.3 如果先替小车选一条路呢？ {#43-动作价值}

把车放在路口，暂时收起硬币，替它指定下一步动作。走完这一步，以后再照原策略走。这样算出的预期回报就是**动作价值** $Q^\pi(s,a)$。

- 选上路，车到栏杆就结束，动作价值为 −1。
- 选下路，车先到中间站，之后还能送达，动作价值为 $-1+0.9\times10=8$。

这里从路口开始算，已经走过的第一段不再计分。两条路的后续结果都确定，所以每条路各算一次就够了。若后面还有随机事件，还要对那些可能性取平均。

下面用 $\mid s,a$ 简写“给定当前状态 $S_t=s$ 和当前动作 $A_t=a$”。下标 $\pi$ 表示之后仍按原策略选动作。

$$
Q^\pi(s,a)=\mathbb E_\pi[G_t\mid s,a].
$$

### 4.4 怎样区分回报、状态价值和动作价值？ {#44--的关系}

| 想问什么 | 所在位置 | 本例答案 |
| --- | --- | --- |
| 这一趟走了下路，实际拿了多少？ | 起点 | 回报 $G_0=6.2$ |
| 还没抛硬币，平时能拿多少？ | 路口 | 状态价值 $V^\pi=3.5$ |
| 指定先走下路，预计能拿多少？ | 路口 | 动作价值 $Q^\pi=8$ |
{.table-readable .table-compact}

路口的 3.5 来自两个动作价值的平均，即 $0.5\times(-1)+0.5\times8$。若走下路的概率改成 80%，同一个路口的价值就变成 $0.2\times(-1)+0.8\times8=6.2$。这里的 6.2 是路口的新预期，和起点出发成功一次的回报碰巧相同。

对离散动作，按策略给出的概率给每个动作价值加权，就得到该状态的价值。

$$
V^\pi(s)=\sum_a \pi(a\mid s)Q^\pi(s,a).
$$

### 4.5 从路口的价值推回起点 {#45-将--化成递推式bellman-方式}

先用公平硬币。到路口之前，车还得花 1 分开过去。直接借用路口的价值 3.5，起点的价值就是 $-1+0.9\times3.5=2.15$。和刚才把两条完整路线列出来算，结果一样。

这就是 **Bellman 方程**的用处。当很多路线都经过同一个地方，只要从那里开始的情况和策略相同，就能重复使用它的价值。送货游戏里，甚至可以把答案一层一层地填回去。

| 从哪里开始 | 接下来会怎样 | 价值 |
| --- | --- | ---: |
| 栏杆或收货点 | 回合已经结束 | 0 |
| 中间站 | 下一步送达 | 10 |
| 路口 | 两个动作各选一半 | 3.5 |
| 起点 | 先扣 1 分，再到路口 | 2.15 |
{.table-compact .table-readable}

这张地图没有回头路。遇到会重复经过同一状态的任务，价值可能相互依赖，需要解方程或逐轮更新。

### 4.6 Bellman 方程里的三个问题 {#46-价值递推核心bellman-方程}

下面用 $S'$ 表示下一状态，$R$ 表示这一步刚收到的奖励。若 $S'$ 已经终止，后续价值按零计算。为简洁起见，假设状态里已经包括作决定所需的时间信息。

#### 4.6.1 继续按原策略走，状态值多少？ {#461-bellman期望方程针对--值}

先按策略选动作，再按环境规则得到奖励和下一状态。这两层可能性都要计入期望。公式里的 $s$ 是当前状态。

$$
V^\pi(s)=\mathbb E_\pi[R+\gamma V^\pi(S')\mid s].
$$

在起点，只有“前进”一个动作，下一状态也总是路口。到了路口，期望里才会出现那枚硬币。

#### 4.6.2 先指定一个动作，之后照旧，值多少？ {#462-bellman期望方程针对--值}

这一次先把动作固定为 $a$。后面的 $V^\pi$ 已经包含了下一次按策略选动作的各种可能。

$$
\begin{aligned}
Y&=R+\gamma V^\pi(S'),\\
Q^\pi(s,a)&=\mathbb E[Y\mid s,a].
\end{aligned}
$$

如果下一状态 $S'$ 还没终止，用 $b$ 表示下一步可选的动作，把各个动作价值按选择概率加权平均。

$$
V^\pi(S')=\sum_{b}\pi(b\mid S')Q^\pi(S',b).
$$

对路口的“走下路”来说，$S'$ 是中间站。那里只有送达一个动作，值 10 分。因此这次的 $Y$ 一定是 $-1+0.9\times10=8$，动作价值也就是 8。

#### 4.6.3 如果之后每次都选最好的动作呢？ {#463-bellman最优方程}

起点的第一步没有选择。假设到了路口就能选价值最高的动作，应当用 8 代替硬币策略的平均值 3.5。于是最优的起点价值为 $-1+0.9\times8=6.2$。

在动作有限的情形下，把下一步的最优动作价值取最大，就得到 **Bellman 最优方程**。

$$
\begin{aligned}
V^*(S')&=\max_{a'}Q^*(S',a'),\\
Y^*&=R+\gamma V^*(S'),\\
Q^*(s,a)&=\mathbb E[Y^*\mid s,a].
\end{aligned}
$$

若已经终止，略过第一行，直接令下一状态的价值为零。即使未来每次都选最优动作，环境里的随机结果也可能改变回报，所以第三行保留了期望。可对照 [Spinning Up 的价值函数定义](https://spinningup.openai.com/en/latest/spinningup/rl_intro.html#value-functions)和 [CS 188 的价值迭代示例](https://inst.eecs.berkeley.edu/~cs188/textbook/mdp/value-iteration.html)。

**动手验证。** 只算这趟送货，下载 [delivery_value.py](delivery_value.py) 即可。想接着算后面的策略梯度、PPO 裁剪和到站频率，可以一次下载[选路练习包](fork-examples.zip)。解压后先看 `README.txt`，四份程序都只用 Python 标准库。

在文件所在目录运行下面两条命令。`--lower` 是走下路的概率，`--discount` 是折扣因子，都按整数百分比输入。

```bash
python3 delivery_value.py --check --lower 50 80
python3 delivery_value.py --lower 0 50 100 --discount 0
```

第一条命令把走下路的概率从一半提高到八成，起点价值从 2.15 变为 4.58。第二条把折扣设为零。此时无论下路概率是多少，起点只看第一步，价值都是 −1。

## 5. 看不到转移表，怎样用记录估计价值？ {#5-无模型的学习方法mc-与-td}

现在把送货地图和计分表交给环境保管。小车每次只能拿到自己经过的站点和收到的分数。它能跑很多趟，却不能事先查出每种选择的所有结果。下面两种**无模型**方法都能用这些记录学习。

### 5.1 蒙特卡洛方法，等一趟走完再算 {#51-mc-蒙特卡洛monte-carlo}

先固定公平硬币策略。假设试了四趟，前三趟都走下路，第四趟走上路。四次起点回报分别为 6.2、6.2、6.2 和 −1.9，平均是 **4.175**。

这个数字离刚才算出的 2.15 有点远。原因很简单，只有四次尝试，这次刚好有三次送达。多收集一些同一策略的完整记录，平均值才有机会稳定下来。

这就是回合式蒙特卡洛方法（Monte Carlo，MC）的思路。把从状态 $s$ 开始观察到的第 $i$ 个回报记为 $G^{(i)}(s)$。收集到 $N(s)$ 个回报后，用平均值估计状态价值。帽子表示这是用数据估出来的数。

$$
\widehat V(s)=\frac{1}{N(s)}\sum_{i=1}^{N(s)}G^{(i)}(s).
$$

这张地图上，小车不会在同一趟里经过一个地点两次。换成迷宫，一趟可能多次回到原地。首次访问 MC 每趟只记第一次到达该状态之后的回报，每次访问 MC 则每次都记。同一趟里的几次记录会共享后面的奖励，分析误差时要考虑这种相关性。

<details>
<summary>为什么估算圆周率和积分也叫蒙特卡洛？</summary>

**估算圆周率。** 在边长为 2 的正方形内均匀撒点。正方形中心有个半径为 1 的圆，面积占比为 $\pi/4$。把落在圆内记为 1，落在外面记为 0。取样本平均，再乘 4，就得到圆周率的估计。

```python
import random

def estimate_pi(num_samples, seed=42):
    if num_samples <= 0:
        raise ValueError("num_samples must be positive")
    rng = random.Random(seed)
    inside = sum(rng.uniform(-1, 1)**2 + rng.uniform(-1, 1)**2 <= 1
                 for _ in range(num_samples))
    return 4 * inside / num_samples

for n in [100, 1000, 10000, 100000]:
    estimate = estimate_pi(n)
    print(f"N={n}: pi={estimate:.6f}")
```

**估算积分。** 在区间 $[a,b]$ 上均匀抽取 $x$，记录 $f(x)$。把平均函数值乘上区间长度，就能估计函数在这个区间上的积分。

```python
import math
import random

def mc_integral(func, a, b, num_samples, seed=42):
    if num_samples <= 0 or not a < b:
        raise ValueError("need positive samples and a < b")
    rng = random.Random(seed)
    total = sum(func(rng.uniform(a, b)) for _ in range(num_samples))
    return (b - a) * total / num_samples

for n in [1000, 10000, 100000]:
    result = mc_integral(lambda x: math.exp(-x*x), 0, 1, n)
    print(f"N={n}: integral={result:.6f}")
```

三道题取平均的对象不同，分别是回报、是否落在圆内以及函数值。若样本独立同分布、标准差 $\sigma$ 有限，样本平均值的标准误差是 $\sigma/\sqrt N$。要把标准误差减半，样本量要扩大到四倍。即使是独立抽样，某一次实验的误差也可能在加样本后暂时增大。

</details>

MC 的目标用到了实际拿到的全部奖励。它不用猜下一站的价值，代价是要等到这一趟结束。如果某个任务一直持续下去，就得另外考虑何时停止收集，怎样处理后面还没看到的奖励。

### 5.2 时序差分，走一步就更新 {#52-td-时序差分-temporal-difference data-short-id="delivery-td"}

第一步刚走完，小车到达路口，收到 −1 分。这时还没抛硬币。假设它用之前的经验估计，站在路口平均能拿 5 分。那就可以先用 $-1+0.9\times5=3.5$ 作为起点这次的学习目标。

**用已有的估计补上还没看到的部分**，叫作自举（bootstrapping）。一步时序差分（Temporal Difference，TD）用到了这一步的真实反馈，也继承了下一站的估计误差。

假设起点原来估值为 2，学习率为 0.1，每次只朝目标走差距的十分之一。小车这趟最终送达。用相同的初始估计，分别试两种更新。

| 方法 | 何时能算 | 目标 | 新估计 |
| --- | --- | ---: | ---: |
| MC | 送达后 | 6.2 | 2.42 |
| 一步 TD | 到路口 | 3.5 | 2.15 |
{.table-compact .table-numeric}

MC 等到送达才知道这趟拿了 6.2 分。与原估计相差 4.2，给起点加上 0.42 分。一步 TD 到路口就能算出目标 3.5。与原估计相差 1.5，所以加上 0.15 分。

这里的 MC 也采用固定学习率，方便比较。前一节的简单平均相当于每得到第 $n$ 个样本，用 $1/n$ 作为这一步的学习率。

**TD 这一步就算对了吗？** 2.15 恰好是真实的起点价值，可路口的真实价值是 3.5，程序却把它估成了 5。若把这个估计改成更接近真实值的 4，这次目标变成 2.6，起点更新后是 2.06。一次结果碰巧吻合，说明不了估值已经学准。

<details>
<summary>MC、TD 和动态规划分别从哪里取数？</summary>

| 评估方式 | 看哪条路 | 后面的分数从哪里来 |
| --- | --- | --- |
| 回合式 MC | 实际走过的路线 | 一直看到本回合结束 |
| 一步 TD | 刚采到的一步 | 下一状态的价值估计 |
| 动态规划的一次完整更新 | 模型列出的所有可能转移 | 对下一状态的价值估计按概率加权 |
{.table-compact .table-readable}

前两种方式不用事先知道环境的转移概率。最后一种需要知道模型。三者都要说明采用的策略和终止条件。

</details>

#### 5.2.1 一步 TD 的更新公式 {#521-核心默认公式}

先算这次目标 $y_t$，再算目标与旧估计的差。这个差叫作 **TD 误差**。最后乘上学习率 $\alpha$。

$$
\begin{aligned}
y_t&=R_{t+1}+\gamma \widehat V(S_{t+1}),\\
\delta_t&=y_t-\widehat V(S_t),\\
\widehat V(S_t)&\leftarrow\widehat V(S_t)+\alpha\delta_t.
\end{aligned}
$$

遇到栏杆，任务真的结束了，目标只有 −1。若车还在中间站，只因采样时间用完才停止记录，后面仍有送达的机会。此时一般要用截断前最后一个观测对应的估值续上。可以对照 [Gymnasium 关于终止和截断的说明](https://gymnasium.farama.org/tutorials/gymnasium_basics/handling_time_limits/)。

#### 5.2.2 SARSA，下一步实际选了什么？ {#522-sarsa-更新动作价值on-policy-td控制算法}

若想学的是每个动作的价值，就要多记一项。SARSA 的名字来自依次取得的状态 $S_t$、动作 $A_t$、奖励 $R_{t+1}$、下一状态 $S_{t+1}$ 和下一动作 $A_{t+1}$。

站在起点，车刚开到路口。假设动作价值表已经知道，上路值 −1，下路值 8。按公平硬币策略抽出下一动作。

- 抽到上路，起点“前进”这次的目标是 $-1+0.9\times(-1)=-1.9$。
- 抽到下路，目标是 $-1+0.9\times8=6.2$。

这两种结果平均仍为 2.15。不同的是，SARSA 现在已经知道下一步准备走哪条路。它使用按行为策略实际选出的动作，因此属于同策略学习。

把表里刚用过的格子记作 $q_t=Q(S_t,A_t)$，下一步选中的格子记作 $q_{t+1}$。在更新前把两个数都读出来。第二行算出这次差多少，最后一行只往目标靠近其中的 $\alpha$ 倍。

$$
\begin{aligned}
y_t&=R_{t+1}+\gamma q_{t+1},\\
\delta_t&=y_t-q_t,\\
Q(S_t,A_t)&\leftarrow q_t+\alpha\delta_t.
\end{aligned}
$$

如果已经终止，就没有下一动作，直接令 $y_t=R_{t+1}$。若希望在更新时总是按最好的下一步来算，目标又会怎样变化？

## 6. 怎样用动作价值来选路？ {#6-价值函数算法}

### 6.1 Q-learning {#61-q-learning}

还是起点开到路口这一步。哪怕硬币让小车下一步去碰栏杆，Q-learning 也会问，**如果在路口挑表里分数最高的动作，能拿多少？** 只要表里上路是 −1、下路是 8，更新目标就用 8。这次的目标为 $-1+0.9\times8=6.2$。

实际走路的规则叫作行为策略，构造学习目标时依据的规则叫作目标策略。这里小车还在抛硬币探索，目标里却按当前估值最高的动作计算。这就是异策略（off-policy）学习的一个例子。

#### 6.1.1 一次样本更新 {#611-算法流程}

把这次记录简写为 $(s,a,r,s')$。当前状态是 $s$，这一步做了 $a$，拿到 $r$，抵达 $s'$。只有未终止时才去查下一个状态的动作价值。

$$
\begin{aligned}
y &= r+\gamma\max_{a'}Q(s',a'),\\
\delta&=y-Q(s,a),\\
Q(s,a)&\leftarrow Q(s,a)+\alpha\delta.
\end{aligned}
$$

若下一状态已经终止，把第一行直接换成 $y=r$。这样即使最后一步拿到 10 分，也会把这 10 分完整保留。

第 4 节的 Bellman 最优方程描述最优价值应当满足的关系。这里的 $Q$ 表可能还不准，每次更新也只看一条实际记录。要讨论表格 Q-learning 能否收敛，还得说明各状态和动作被访问多少次、学习率怎样变化以及任务的性质。

#### 6.1.2 学成以后，怎样用这张表？ {#612-查表决策}

评估时可以暂停随机探索，在当前位置选估值最高的动作。遇到并列，还要约定怎样打破平局。这样测到的是按表选路的表现。训练时若仍会随机试路，两种表现可能差得很远。下面把这个差别放到悬崖边看。

### 6.2 SARSA 和 Q-Learning 的对比测试

小车换到一张 4 行 12 列的网格上。起点和终点都在底行，中间隔着一排悬崖。贴着边走路程短，可训练时只要误选一次向下，就会跌落。比较前面的两种更新，看它们怎样处理这个风险。

```python
import numpy as np

# 4x12：起点 36，终点 47，悬崖 37..46。
# 掉崖奖励 -100 并回到起点，但 episode 不终止；到达终点才终止。
def step(state, action):
    row, col = divmod(state, 12)
    dr, dc = [(-1, 0), (0, 1), (1, 0), (0, -1)][action]
    row, col = np.clip(row + dr, 0, 3), np.clip(col + dc, 0, 11)
    next_state = int(row * 12 + col)
    if 37 <= next_state <= 46:
        return 36, -100.0, False
    return next_state, -1.0, next_state == 47

def epsilon_greedy(q, state, rng, epsilon):
    if rng.random() < epsilon:
        return int(rng.integers(4))
    choices = np.flatnonzero(q[state] == q[state].max())
    return int(rng.choice(choices))

def train(method, episodes=500, seed=42, alpha=0.5, gamma=1.0, epsilon=0.1):
    if method not in ("sarsa", "q_learning"):
        raise ValueError("unknown method")
    rng = np.random.default_rng(seed)
    q = np.zeros((48, 4))
    returns = []
    for _ in range(episodes):
        state, total = 36, 0.0
        action = epsilon_greedy(q, state, rng, epsilon)
        for _ in range(10000):
            next_state, reward, terminated = step(state, action)
            next_action = epsilon_greedy(q, next_state, rng, epsilon)
            bootstrap = (q[next_state, next_action] if method == "sarsa"
                         else q[next_state].max())
            target = reward + gamma * (0.0 if terminated else bootstrap)
            q[state, action] += alpha * (target - q[state, action])
            total += reward
            if terminated:
                break
            state, action = next_state, next_action
        else:
            raise RuntimeError("episode exceeded the demonstration step budget")
        returns.append(total)
    return q, np.array(returns)

if __name__ == "__main__":
    for method in ("sarsa", "q_learning"):
        _, returns = train(method)
        print(method, "last-100 mean return:", returns[-100:].mean())
```

先手算一次更新：下一状态尚未终止，奖励为 −1，折扣为 0.9；下一状态两个动作的 Q 值分别是 2、5，行为策略这次抽到了 Q=2 的动作。SARSA 的目标为 `−1 + 0.9 × 2 = 0.8`，Q-learning 的目标为 `−1 + 0.9 × 5 = 3.5`。如果当前 Q=1、学习率为 0.5，更新后分别得到 0.9 和 2.25。

<figure class="article-figure" id="fig-sarsa-targets">
{{< post-image src="assets/sarsa-q-targets.webp" alt="同一非终止转移下，SARSA 使用已抽到的下一动作价值 2，Q-learning 使用最大下一动作价值 5，得到目标 0.8 和 3.5；终止时两者只取奖励" >}}
<figcaption><span class="article-figure__number">图 2</span><span class="article-figure__text">差别在于更新目标如何使用下一动作。SARSA 下一轮必须继续执行这次抽到的动作；Q-learning 的最大值只用于目标计算，行为策略仍可探索。</span></figcaption>
</figure>

上面的单种子代码适合检查流程。比较算法时，还要把训练中的探索损失与部署时的策略表现分开。[完整对照脚本](cliff_comparison.py)复用同样的环境和训练函数，运行 `python cliff_comparison.py --output-dir cliff-results`：

- 训练种子取 0–19，每种算法每个种子训练 500 回合；学习率 0.5、折扣 1、探索率 0.1，Q 表从零开始。使用相同种子编号不意味着两种算法会经历同样的轨迹。
- 每张训练后的 Q 表冻结，分别用 ε=0 和 ε=0.1 各评估 100 回合；评估随机流与训练分开，不再更新 Q。相同最大 Q 的动作仍随机打破平局。
- 每个评估回合最多执行 200 步；超时保留已累计的回报，计为未成功，而不是删除该回合。训练另设 10,000 步保护上限，触发时直接报错。

NumPy 2.2.6 下的运行结果如下；回报越接近零越好，因为每步奖励为 −1，掉崖额外造成较大的负奖励。

第一行统计训练结束前 100 回合的平均回报。其余各行冻结策略后评估，ε 表示评估时的探索概率。回报写成“跨种子均值 ± 样本标准差”，成功率取跨种子平均。

| 指标 | SARSA | Q-learning |
| --- | ---: | ---: |
| 训练末期回报 | −26.54 ± 6.13 | −50.47 ± 7.65 |
| 回报，ε=0 | −35.50 ± 56.26 | −13.00 ± 0.00 |
| 成功率，ε=0 | 90.0% | 100.0% |
| 回报，ε=0.1 | −25.85 ± 10.38 | −47.72 ± 7.33 |
| 成功率，ε=0.1 | 99.95% | 100.0% |
| 平均掉崖次数／回合，ε=0.1 | 0.0325 | 0.3100 |

<figure class="article-figure">
{{< post-image src="assets/cliff-comparison.png" alt="20 个训练种子的悬崖行走结果：SARSA 在保持探索时回报较高，停止探索后部分策略循环失败；Q-learning 的贪心评估回报为负十三" >}}
<figcaption><span class="article-figure__number">图 3</span><span class="article-figure__text">左侧先对各种子作仅使用过去 25 回合的滑动平均，再画跨种子均值与正负一个标准差；右侧评估均值包含达到 200 步上限的失败回合。误差棒是种子间离散程度，不是置信区间，也不是回报的可能范围。</span></figcaption>
</figure>

这组结果能解释两个容易混淆的结论。第一，Q-learning 学到的贪心路线可以很短，但继续探索时仍可能掉崖；因此它的训练回报与贪心评估回报相差很大。第二，SARSA 在这组固定预算下有 2 个种子的纯贪心策略未到终点，导致评估方差很大；不能只凭训练均值较好就称其“收敛更快”或“部署更安全”。参数、训练预算和测试策略改变后，应重新实验，而不是把表格当作算法排行榜。

逐种子的回报、成功率和掉崖次数见[实验数据](assets/cliff-results.json)。这些是在离散悬崖环境中的结果，不是机器人安全性的验证。

### 6.3 取最大值，为什么容易高估？ {#63--值过估计overrstimation-bias}

#### 6.3.1 问题定义

有两条同样长的路，真实价值都为 0。每次估计可能高 1 分，也可能低 1 分，两种误差等可能，两条路的误差互相独立。单看任意一条路，平均分都是 0。

| 左路估计 | 右路估计 | 取较大值 |
| ---: | ---: | ---: |
| −1 | −1 | −1 |
| −1 | +1 | +1 |
| +1 | −1 | +1 |
| +1 | +1 | +1 |
{.table-numeric}

四种情况同样常见。只要有一条路被高估，取较大值就会选中高分。于是四个最大值的平均数是 $(-1+1+1+1)/4=0.5$。**先取最大值再平均，和先把每条路的分数平均再比较，结果可以不同。**

#### 6.3.2 产生原因

在 Q-learning 里，下一状态的最大估值还会进入上一步的更新目标。把每个动作的估计写成真实价值加上误差。

$$
\hat Q(s',a')=Q^*(s',a')+\epsilon_{a'}.
$$

当真实价值不同时，选中的是**两项之和**最大的动作。即使某条路的误差最大，另一条路也可能凭真实价值胜出。

<details>
<summary>为什么这种偏差可能为零？</summary>

固定下一状态 $s'$。把动作 $a'$ 的真实价值记成 $q_{a'}$，估计记成 $\hat q_{a'}$。假设每个动作单独估计都无偏。

每次取最大的估计值，结果都不会小于某个事先指定的动作的估计值。把这个动作选成真实价值最高的那个，再对不等式两边取平均，就得到

$$
\mathbb E\!\left[\max_{a'}\hat q_{a'}\right]
\geq\max_{a'}q_{a'}.
$$

如果左右两条路每次都一起高 1 分或一起低 1 分，最大值也只会整体平移。只要两种情况等可能，平均偏差就回到零。实际训练中每个动作的估计本身也可能有偏，上式的前提需要单独检查。

</details>

把选动作的 Actor 和打分的 Critic 分开之后，Actor 仍可能倾向于挑选 Critic 高估的动作。后面的 [TD3](#104-td3twin-delayed-deep-deterministic-policy-gradient) 会让两个 Critic 都打分，构造目标时取较小的值。

### 6.4 从最大化偏差到 Double Q-Learning

下面先隔离“同一组带噪声估计既选择又评估动作”这一机制。所有动作的真实价值设为零；这个统计实验不是完整的强化学习训练，也不能证明任意环境中 Double Q 的回报一定更高。

```python
import numpy as np

rng = np.random.default_rng(42)
selector = rng.normal(size=(100000, 10))
evaluator = rng.normal(size=selector.shape)
chosen = selector.argmax(axis=1)
coupled = selector[np.arange(len(selector)), chosen]
decoupled = evaluator[np.arange(len(selector)), chosen]
print("same estimator:", coupled.mean())
print("independent evaluator:", decoupled.mean())

def double_q_update(q1, q2, state, action, reward, next_state,
                    terminated, rng, alpha=0.1, gamma=0.99):
    """两个同形状二维 Q 表；随机更新其中一个，另一个负责评估。"""
    select, evaluate = (q1, q2) if rng.random() < 0.5 else (q2, q1)
    target = reward
    if not terminated:
        next_action = int(np.argmax(select[next_state]))
        target += gamma * evaluate[next_state, next_action]
    select[state, action] += alpha * (target - select[state, action])
```

训练时可用 `q1 + q2` 形成 ε-greedy 行为策略。两个表由同一条经验流学习，并不严格统计独立；Double Q 将动作选择与评估解耦，缓解最大化偏差，但仍可能低估，不能保证偏差永远为零。

[下载统计实验脚本](maximization_bias.py)，运行 `python maximization_bias.py --output-dir bias-results` 可生成下图和逐项 JSON 统计。NumPy 2.2.6、种子 42 下，固定一个动作的均值接近 0；在 10 个动作中用同一估计器选择并评估，均值约为 1.54；换成独立估计器评估所选动作，均值重新接近 0。

<figure class="article-figure">
{{< post-image src="assets/maximization-bias.png" alt="十个动作真实价值均为零时，同一估计器选择并评估的分布向正方向偏移，独立估计器评估的平均值接近零" >}}
<figcaption><span class="article-figure__number">图 4</span><span class="article-figure__text">100,000 次独立高斯误差试验；右侧误差棒是均值的 1.96 倍 Monte Carlo 标准误，不是训练种子间的标准差。实验隔离了选择偏差，没有模拟完整的强化学习训练。</span></figcaption>
</figure>

[Double Q-learning 原论文](https://papers.nips.cc/paper_files/paper/2010/hash/091d584fced301b442654dd8c23b3fc9-Abstract.html)讨论了双估计器以及可能出现的低估。这里独立生成两组随机误差，是为了清楚展示机制；真实训练中两张 Q 表共享经验，不能直接套用“均值必定回到零”的结论。

### 6.5 DQN 一次预测多个动作，该更新哪一个？ {#65-dqn-deep-q-network-使用神经网络的q-learning}

在 4 行 12 列的悬崖地图上，每个格子有 4 个候选动作，一张表用 $48\times4=192$ 个数就能记下所有动作价值。换成相机画面，光照或视角稍有变化，输入就不完全一样。逐张记分很难用上相似画面里学到的经验。

深度 Q 网络（Deep Q-Network，DQN）用神经网络估计动作价值。输入一个状态，输出一排数，每个数对应一个候选动作。训练时可以偶尔随机探索。想按当前估计做贪心选择，就挑分数最高的动作。

<figure class="article-figure" id="figure-dqn">
{{< post-image src="assets/dqn-action-value.webp" alt="小车来到岔路口，网络同时给出左转和右转的价值。只有实际执行的右转分支连到损失，另一个输入是训练目标" >}}
<figcaption><span class="article-figure__number">图 5</span><span class="article-figure__text">这条记录里小车右转了。双框标出的右转预测和目标一起决定本次损失。左转输出没有直接参与这个损失，两边共用的网络参数仍可能一起改变。</span></figcaption>
</figure>

把[图 2 的数字](#62-sarsa-和-q-learning-的对比测试)搬到岔路口。小车还要继续走，当前网络对左、右两条路分别打 4 分和 1 分。它在探索时选了右转，得到 −1 分。到达下一个路口后，另一份更新较慢的网络给左右两条路打了 2 分和 5 分。

1. **读出实际动作的预测。** 记录里写的是右转，所以取 1 分。左转的 4 分再高，也没有这次左转的结果可用。
2. **算这次右转的目标。** 折扣为 0.9。取下一状态的较大估值 5，得到 $-1+0.9\times5=3.5$。如果右转就真正结束了回合，目标只有 −1。
3. **让预测接近目标。** 用误差平方的一半衡量损失，右转预测的导数为 $1-3.5=-2.5$，左转预测的导数为 0。把右转的预测稍微调高一点，可以减小这条记录的损失。

<details>
<summary>用 PyTorch 查看两项输出的梯度</summary>

这里直接写出两份网络的输出，方便逐项检查。每行是一条记录，两列依次是左转、右转。`gather` 按记录里的动作编号取值，`no_grad` 让目标在这次求导时保持固定。

```python
import torch

current = torch.tensor([[4., 1.]], requires_grad=True)
future = torch.tensor([[2., 5.]], requires_grad=True)
chosen = torch.tensor([[1]])  # 左转为 0，右转为 1
prediction = current.gather(1, chosen)
with torch.no_grad():
    target = -1 + 0.9 * future.amax(dim=1, keepdim=True)
loss = 0.5 * (prediction - target).square().mean()
loss.backward()

torch.testing.assert_close(current.grad, torch.tensor([[0., -2.5]]))
assert future.grad is None
```

试着把动作编号改成 0，同时把断言里的预期梯度改成 `[[0.5, 0.]]`。这是另一条假设记录，恰好有相同的奖励和下一状态。对照 [PyTorch 的 DQN 教程](https://docs.pytorch.org/tutorials/intermediate/reinforcement_q_learning.html)时留意损失函数，换成平滑 L1 损失后，较大误差对应的梯度也会变。

</details>

训练时还有两件事容易混淆。

- **经验回放决定这次读哪些记录。** 连续拍到的画面常常很像。从许多旧记录里随机抽一批，可以减少相邻画面总被放在一起的情况。它们仍可能来自同一路线。
- **目标网络决定怎样给下一状态打分。** 每隔一段时间复制当前网络的参数，或让目标参数慢慢跟随它，可以减缓目标跟着预测一起变化的速度。两份网络仍可能把同一个动作估得过高。

回到 6.4 节的选择偏差。若目标网络对下一状态给出 `[2, 5]`，当前网络却给出 `[8, 6]`，普通 DQN 直接取 5。[Double DQN](https://docs.pytorch.org/rl/stable/_modules/torchrl/objectives/dqn.html) 先按当前网络的 8 选中左转，再取目标网络对左转的估值 2。更新目标随之从 3.5 变成 0.8。这个 0.8 恰好与[图 2](#fig-sarsa-targets) 的 SARSA 相同，挑动作的依据却不同。SARSA 用下一步实际抽到的动作。

## 7. 策略梯度怎样用回报调整动作概率？ {#7-策略梯度算法policy-gradient-pg}

在悬崖行走里，我们给每个位置上的每种动作记一个分数，再按分数选动作。也可以直接保存一条选动作的规则 $\pi_\theta(a\mid s)$。它给出小车在状态 $s$ 时选择动作 $a$ 的概率。改动参数 $\theta$，各个动作的概率就会改变。

怎样改，才能让许多回合的平均表现更好？下面的**策略梯度**（Policy Gradient，PG）用实际拿到的回报来回答。先看一个回合里每次拿了多少分，再看改动策略会让这条轨迹更常出现，还是更少出现。

### 7.1 一次动作该分到多少回报？ {#71-策略梯度的数学形式}

想象车从路口出发，先扣 1 分，下一步送达再得 10 分。每晚一步打九折，从路口看整趟值 8 分。从中间站看，第一笔扣分已经发生，送达的 10 分还没打折。**同一笔奖励，在两个时刻看有不同的分量。**

从这一节开始，按程序里的数组编号。第一个动作是 $a_0$，做完就收到 $r_0$，对应前几节的 $R_1$。执行 $T$ 个动作，最后到达 $s_T$。在时刻 $t$ 往后看得到回报 $G_t$。让策略多跑许多次，想提高的是从回合起点算的平均回报 $J$。

$$
\begin{aligned}
G_t&=\sum_{k=t}^{T-1}\gamma^{k-t}r_k,\\
J(\theta)&=\mathbb E_{\tau\sim p_\theta}[G_0].
\end{aligned}
$$

怎样调参数才会让刚才的动作更常出现？把这个动作的对数概率记成 $\ell_t$，它对参数的梯度记成 $z_t$。这个梯度也叫 score。它描述概率怎样变，和任务给的奖励是两个量。

$$
\begin{aligned}
\ell_t&=\log\pi_\theta(a_t\mid s_t),\\
z_t&=\nabla_\theta \ell_t.
\end{aligned}
$$

假设策略可微，起点分布和环境规则不含策略参数，求导与取期望满足下文的条件。把每次动作的 $z_t$ 按它后面的回报加权，再对轨迹取平均，就得到策略梯度。

$$
\nabla_\theta J=\mathbb E_\tau\!\left[
\sum_{t=0}^{T-1}\gamma^t G_t z_t\right].
$$

为什么 $G_t$ 前面还有 $\gamma^t$？第二步的回报 $G_1$ 是 10。站回路口看，只值 $0.9\times10=9$。这一次折扣用来把各步的数放在同一个时间起点上。若取 $\gamma=1$，这层权重自然消失。若采样时已按时间折扣加权，还要核对相应的归一化。读实现时，先看优化目标、回报下标和时间权重。

### 7.2 对动作概率求导，要知道环境内部的计算吗？ {#72-强化学习梯度的反向传播}

REINFORCE 可以只看一次尝试留下的记录。保留当时的状态、抽到的动作和得到的回报，问策略一个问题。微调参数以后，记录里的动作有多大可能再次出现？对这个概率取对数，再对参数求导，就能知道怎样让它更常发生。连续动作则使用概率密度。

例如，给每个状态一个参考分 $b(s_t)$，把这次得到的回报减去参考分。差额为正，这条记录就鼓励刚才的动作。差额为负，作用相反。我们可以把上面的加权更新写成一个供梯度下降使用的损失。

$$
\begin{aligned}
w_t&=\gamma^t(G_t-b(s_t)),\\
L_\pi(\theta)&=-\sum_t w_t\,\ell_t.
\end{aligned}
$$

这里用的是当前策略刚采到的记录。求导时把 $w_t$ 当常数，梯度只经过 $\ell_t$。在 PyTorch 里可以写成 `-(weight.detach() * log_prob).sum()`。负号让最小化损失朝着提高加权对数概率的方向走。若基线来自价值网络，就另用回归损失训练它。可以对照 [PyTorch 对两种采样梯度的说明](https://docs.pytorch.org/docs/stable/distributions.html)。

### 7.3 优化目标与学习信号的区别

| 维度 | 监督学习 | 本节的回合式 REINFORCE |
|---|---|---|
| 数据 | 输入与监督目标 | 策略交互得到的状态、动作、奖励 |
| 优化目标 | 例如预测误差的期望 | 策略诱导的期望回报 |
| 梯度路径 | 预测损失 → 模型参数 | 加权 log-probability → 策略参数 |
| 数据变化 | 取决于数据收集方式 | 改变策略会改变后续采集的数据 |
| 是否需要可微环境 | 通常不涉及环境 | 不需要 |

<figure class="article-figure">
{{< post-image src="assets/policy-gradient-training-flow.webp" alt="固定策略完成一回合采样，保存状态动作奖励，随后以回报加权 log-probability 更新策略参数；未结束时继续下一状态" >}}
<figcaption><span class="article-figure__number">图 6</span><span class="article-figure__text">采样期间沿环境返回的下一状态继续；回合结束后，优化器更新策略参数，再开始下一回合。回报是权重，环境不在这条反向传播路径上。</span></figcaption>
</figure>

在送货游戏里，监督学习可以拿司机当时选择的路线当标签。REINFORCE 只看到自己选了哪条路、最后得了几分。下一次选路概率变了，采集到的样本也会跟着变。

### 7.4 为什么按回报加权就能学？ {#74-reinforce算法和策略梯度定理}

#### 7.4.1 怎样从一趟送货推广到平均表现？ {#741-reinforce的核心突破}

把所有可能的路线写在一张表上，给每条路线填上概率和总回报。平均回报就是逐行相乘后求和。想知道平均回报怎样随参数改变，可以先对每条路线的概率求导。问题在于，长任务的路线太多，往往列不完。下面用一个恒等式把整张表上的求和，改写成能靠实际经历来估计的量。

#### 7.4.2 关键数学工具：对数导数技巧（Log-Derivative Trick）

当 $p_\theta(x)$ 为正且可微时，对数的导数给出

$$
\nabla_\theta p_\theta(x)=p_\theta(x)\nabla_\theta\log p_\theta(x).
$$

右边多出来的 $p_\theta(x)$ 正是采到这项的概率。这样，原先要逐项计算的和就可以用抽样平均来估计。这里假设支持集固定，能将求导移入求和或积分。若分布的边界随参数移动，还需要检查边界项。

#### 7.4.3 策略梯度定理的完整推导

先看有限条轨迹。第 $t$ 个动作之后，环境返回奖励 $r_t$ 和新状态 $s_{t+1}$。沿用[第 3.2 节的乘法](#32-轨迹对应的概率-)，这次把随机奖励也记进轨迹。令 $P_t$ 表示环境给出这对结果的条件概率。

$$
\begin{aligned}
P_t&=P(r_t,s_{t+1}\mid s_t,a_t),\\
p_\theta(\tau)&=p_0(s_0)\prod_{t=0}^{T-1}(\pi_t P_t).
\end{aligned}
$$

这里 $\pi_t$ 是当时选中 $a_t$ 的概率。对乘积取对数，得到一串加法。固定记录以后，起点概率和环境转移项不随策略参数变化。剩下的每一项求导，刚好是前面的 $z_t$。

$$
\nabla_\theta\log p_\theta(\tau)
=\sum_{t=0}^{T-1}z_t.
$$

令 $R(\tau)=G_0$。先把平均回报展开成求和，再用上面的对数导数恒等式。

$$
\begin{aligned}
\nabla_\theta J
&=\sum_\tau R(\tau)\nabla_\theta p_\theta(\tau)\\
&=\mathbb E_\tau\!\left[R(\tau)\sum_t z_t\right].
\end{aligned}
$$

最后，想想车刚到中间站时已经扣过的 1 分。现在才选的动作无法改变这笔扣分。用数学来检查，给定做决定前的历史，$z_t$ 对所有可能动作的平均值为零，因为所有动作的概率加起来恒为 1。

$$
\begin{aligned}
\mathbb E[z_t\mid s_t]
&=\sum_a\nabla_\theta\pi_\theta(a\mid s_t)\\
&=\nabla_\theta 1=0.
\end{aligned}
$$

这里的策略只看当前状态。已经发生的得分乘上 $z_t$，在给定历史的条件下平均也为零。于是第 $t$ 项只需保留从 $t$ 开始的奖励。把这些奖励折算到回合起点，得到 $\gamma^tG_t$，正好回到[第 7.1 节的公式](#71-策略梯度的数学形式)。也可以对照 [Spinning Up 的回报推导](https://spinningup.openai.com/en/latest/spinningup/rl_intro3.html)。

#### 7.4.4 Q-learning 和 REINFORCE 分别在学什么？ {#744-reinforce算法的理论价值矩阵}

| 比较 | Q-learning / DQN | REINFORCE |
| --- | --- | --- |
| 直接学什么 | 动作价值 | 策略参数 |
| 用什么更新 | 一步奖励和后续估值 | 回报加权的对数概率梯度 |
| 常见动作 | 能够逐个比较的离散动作 | 离散或连续动作 |
| 典型难点 | 估计误差会传回上一步 | 各回合的梯度波动较大 |
{.table-compact .table-readable}

这两种做法都能在不对环境求导的情况下学习，也都受数据覆盖范围影响。某条路从没去过，只看已有记录就很难判断换过去会怎样。

#### 7.4.5 因果性、基线与优势估计 {#745-reinforce算法的理论价值矩阵}

把前面的论证用在参考分上。固定当前状态后，基线 $b(s_t)$ 也固定。它与这一刻抽到的动作无关，于是

$$
\mathbb E[b(s_t)z_t\mid s_t]=0.
$$

因此，用 $G_t-b(s_t)$ 代替 $G_t$，平均梯度不变。一次估计的波动有多大，还和 $z_t$ 的大小有关。常用的状态价值 $V^\pi(s_t)$ 未必让这种波动最小。如果用同一批动作的回报去拟合和扣除参考分，还要检查参考分是否已经依赖了当前动作。

可以在[左右转实验](#try-policy-baseline)里看一个具体反例。把右转概率调到 90%，减去准确的平均得分，梯度的方差反而变大。

#### 7.4.6 从REINFORCE到现代方法的演变

| 方法 | 要解决的更新问题 | 不能直接推出的结论 |
|---|---|---|
| Reward-to-go | 删除与当前动作无关的过去奖励 | 方差从此很小 |
| 状态基线 | 减少回报中的公共波动 | 任意依赖动作的基线都无偏 |
| Actor-Critic / GAE | 用价值估计调整偏差与方差 | Critic 总比真实回报准确 |
| TRPO | 限制策略分布变化 | 有限样本实现每次回报都提高 |
| PPO | 裁剪代理目标、限制更新激励 | 概率比或 KL 被硬性限制 |
| SAC | 将熵奖励纳入异策略连续控制 | 最大熵目标等同原始奖励目标 |

PPO 的正负优势裁剪可以继续阅读 [PPO、DPO 与 GRPO](../ai/ppo-dpo-grpo/)。SAC 的重参数化与温度项见 10.5 节。

#### 7.4.7 附录：符号说明表

| 符号 | 含义 |
|---|---|
| $s_t,a_t,r_t$ | 动作前状态、动作、执行动作后获得的奖励 |
| $\theta,\pi_\theta$ | 策略参数及条件动作分布 |
| $\ell_t,z_t$ | 记录动作的对数概率，及它对策略参数的梯度 |
| $T$ | 回合动作数，最后状态为 $s_T$ |
| $\gamma$ | 从回合起点定义目标时的折扣因子 |
| $G_t$ | 从当前时刻起、以当前时刻为零点的折扣回报 |
| $R(\tau)$ | 从回合起点计算的折扣总回报 |
| $b(s_t)$ | 与当前动作无关的基线 |

## 8. 连续动作空间：动作优化与策略参数化

### 8.1 怎样学一个转向角？ {#81-连续动作空间为什么策略梯度算法更适合}

#### 8.1.1 决定多久转一次和每次转多少 {#811-问题的本质连续-vs-离散}

想象给小车写转向指令。我们可以每隔 0.1 秒更新一次方向，每次给一个角度。**多久更新一次**决定时间采样，**角度能取哪些值**决定动作空间。即使每次只在整秒发指令，允许选择任意角度时，仍然是连续动作问题。

假设一个关节能取 0° 到 180° 之间的角度。每 1° 设一档，连两端在内共有 181 个选择。如果每 0.1° 设一档，就有 1,801 个选择。两个关节独立选档，联合动作已经有 $1801^2=3{,}243{,}601$ 种。这里算的是可以下达的指令数，实际能否跟到这个精度要另测。

#### 8.1.2 输出动作，还是给候选动作打分？ {#812-连续动作空间的技术实现}

前面的 DQN 给每个离散动作输出一个分数。要是每种角度组合都占一个输出，上例的最后一层就得给出三百多万个数。可以换两种思路。

- **把动作也作为输入。** 给网络一个状态和一个候选角度，估计 $Q(s,a)$。这样就能给任意角度打分，选择最佳角度仍要搜索或优化。
- **让策略直接提出动作。** 例如只输出两个关节各自的平均角度和标准差。四个数就能描述一个两维、分量独立的高斯分布。这也限制了能表达的形状，两个相隔很远的峰很难靠一个高斯同时表示。

#### 8.1.3 抽到角度以后，梯度从哪里来？ {#813-策略梯度算法的优势}

下面用 PyTorch 演示第二种做法。一次看四个状态，每个状态有八个输入量。对每个状态，网络给出两组均值和标准差。每个状态抽两个角度，把两维的对数概率密度加起来，得到一个数。

```python
import torch
from torch import nn
from torch.distributions import Normal

class GaussianPolicy(nn.Module):
    """未压缩高斯策略，演示 REINFORCE 的 score-function 梯度。"""
    def __init__(self, state_dim, action_dim):
        super().__init__()
        self.net = nn.Sequential(
            nn.Linear(state_dim, 128), nn.ReLU(),
            nn.Linear(128, 64), nn.ReLU(),
            nn.Linear(64, action_dim * 2),
        )

    def forward(self, state):
        mean, log_std = self.net(state).chunk(2, dim=-1)
        return mean, log_std.clamp(-5, 2).exp()

    def sample_action(self, state):
        mean, std = self(state)
        normal = Normal(mean, std)
        # score-function：把抽到的动作视为固定样本。
        action = normal.sample()
        log_prob = normal.log_prob(action).sum(dim=-1)
        return action, log_prob

policy = GaussianPolicy(state_dim=8, action_dim=2)
action, log_prob = policy.sample_action(torch.zeros(4, 8))
assert action.shape == (4, 2) and log_prob.shape == (4,)
```

这里用 `sample()` 抽一个动作，随后在 `log_prob(action)` 中把该动作当作固定数据。要计算“就是这次转向让小车多前进了多少”，还需要知道动作怎样改变下一状态。可以接着看[可微仿真的两秒小车](/posts/robotics/dynamics/differentiable-simulation/#same-replay)。

若要让梯度穿过连续动作本身，常用 `rsample()`。把随机噪声固定下来，改变均值或标准差时，抽到的动作也跟着变。[SAC](#105-sacsoft-actor-critic) 会沿动作向价值模型求导，[APG](/posts/robotics/dynamics/analytic-policy-gradient/#apg-ppo) 可以继续穿过仿真器。两者都需要检查后续计算能否提供所需的导数。可对照 [PyTorch 的两种采样方式](https://docs.pytorch.org/docs/stable/distributions.html)和 [SAC 的策略更新](https://spinningup.openai.com/en/latest/algorithms/sac.html)。

这里的高斯动作没有边界。若要把它压缩、缩放到指定范围，还要相应修正对数概率密度。第 10.5.2 节会用数字核对这两次变换。

| 参数 | 物理意义 | 在强化学习中的作用 |
|--------|--------| --------|
| 均值 μ | 未压缩高斯的中心与众数 | 常用于确定性评估，但不保证是最优动作；tanh 变换后的密度众数也未必在 tanh(μ) |
| 标准差 σ | 分布的宽度，探索程度 | 探索：尝试均值附近的其他动作 |
{.table-compact}

## 9. 选动作和评估动作，分别学什么？ {#9-强化学习三大方法actor-critic架构的提出 data-short-id="policy-fork"}

小车到了岔路口。左转得 1 分，右转得 3 分，选一次就结束。我们知道两条路的分数，小车每次只能看到自己所选那条路的结果。

假设小车现在左右各有一半机会。**这次左转得了正分，下次就应该更常左转吗？** 先看三种学习方式怎么处理这条记录。

### 9.1 学习给动作打分 {#91-纯价值函数方法}

给左右两条路各记一个分数，记为 $Q(s,L)$ 和 $Q(s,R)$。这里 $s$ 是小车在岔路口的状态。左转一次，只更新左转这一项。两项都学准后，选分数较高的右转就能得 3 分。

这就是 Q-learning、SARSA、DQN 都会用到的思路。上面的选择立刻结束回合，所以更新目标就是收到的分数。换成还有下一个路口的地图，它们对后续回报的估计才会显出差别。动作只有左右两个时，比较两个数很容易。若输出是任意转向角度，怎样找到得分最高的角度也成了一个优化问题。

### 9.2 直接学习转向概率 {#92-纯策略梯度方法}

换一种做法。小车保存一个数 $\theta$，调大它，右转概率 $p$ 就增加。沿用第 7 节的 REINFORCE，用这次得分乘上所选动作的对数概率对 $\theta$ 的导数。正的结果鼓励右转，负的结果鼓励左转。

当两条路各占一半时，这个导数在左转时是 $-0.5$，右转时是 $+0.5$。

- 抽到左转，贡献 $1\times(-0.5)=-0.5$。这条记录会鼓励左转。
- 抽到右转，贡献 $3\times0.5=1.5$。这条记录更强地鼓励右转。

两种结果等可能，所以平均梯度是 $(-0.5+1.5)/2=0.5$。连续抽到几次左转时，短期更新方向却可能和平均方向相反。

<details>
<summary>左转和右转的导数为什么刚好是 −0.5 和 +0.5？</summary>

用 Sigmoid 把任意实数 $\theta$ 变成概率 $p=1/(1+e^{-\theta})$。它的导数是 $p(1-p)$。对数求导要再除以对应的动作概率，因此

$$
\begin{aligned}
\frac{d\log(1-p)}{d\theta}&=-p,\\
\frac{d\log p}{d\theta}&=1-p.
\end{aligned}
$$

在 $\theta=0$ 处，$p=0.5$。还可以从平均得分 $J=(1-p)\times 1+p\times 3=1+2p$ 直接求导，得到 $2p(1-p)=0.5$。这和按两种动作的概率取平均得到的结果一致。若直接对概率 $p$ 求导，答案是 2。

</details>

### 9.3 让 Critic 给出比较的起点 {#93-actor-critic方法}

回到左转的那次。按目前的策略，平均能拿 2 分。左转虽然得到 1 分，还是比预期少了 1 分。把这个差额当作权重，左转的贡献变成 $(-1)\times(-0.5)=0.5$。右转也给出 $1\times0.5=0.5$。**这次无论抽到哪条路，更新都鼓励右转。**

这里的 2 分叫作**基线**。本题能把所有可能的结果列出来，所以能准确算出当前策略的平均得分。在更大的问题里，可以让一个价值模型从经验里学习这个预期。

- **Actor** 根据观测选动作。在这个例子里，它决定右转概率。
- **Critic** 估计按当前策略能拿到的回报。若它估计的是状态价值 $V(s)$，就可以用它来衡量这次尝试比预期好多少。

这两种职责可以共享网络中的一部分计算。具体更新方式也有差别。常见的 [PPO](#102-ppoproximal-policy-optimization) 实现用状态价值估计优势，[DDPG](#103-ddpgdeep-deterministic-policy-gradient) 则借助动作价值 $Q(s,a)$ 对动作的导数来改进策略。

### 9.4 减去基线，哪些量会变？ {#94-actor-critic-思路}

<div class="blog-experiment" id="try-policy-baseline" tabindex="-1">

{{< policy-baseline >}}

</div>

选 **90%**。现在大多数时候右转，平均得分是 2.8。减去均分以后，常见的右转只贡献 0.02，偶尔抽到的左转却贡献 1.62。平均时要按各自的概率加权，得到 $0.9\times0.02+0.1\times1.62=0.18$。

两列的平均梯度都为 0.18，方差却从 0.1296 增加到 0.2304。**基线准确，不保证梯度的波动更小。** 把右转概率从 83% 调到 84%，看看哪一列的方差更小。

<details>
<summary>为什么正好在 83% 和 84% 之间换了顺序？</summary>

这道题只有两种结果。它们的梯度贡献分别记为 $g_L$ 和 $g_R$。用“平方的平均值减去平均值的平方”计算方差，可以整理为

$$
\operatorname{Var}(g)=p(1-p)(g_R-g_L)^2.
$$

设两边都减去同一个数 $b$。两种贡献分别是 $-(1-b)p$ 和 $(3-b)(1-p)$，右边减去左边得到 $3-2p-b$。

- 直接用分数时，差为 $3-2p$。
- 减去平均得分 $1+2p$ 时，差为 $2-4p$。

当 $p=5/6$ 时，一个差是另一个的相反数，平方相等。右转概率再增加，第二种估计的方差就更大了。这条分界只适用于这里的分数、策略参数化和单次抽样。

还可以反过来问，减掉多少能让两种贡献完全相同？令差为零，得到 $b=3-2p$。当右转概率为 90% 时，答案是 1.2 分。左转给出 $(1-1.2)\times(-0.9)=0.18$，右转给出 $(3-1.2)\times0.1=0.18$。这和减去平均得分 2.8 的结果相差很大。

为什么这个数更靠近左转的 1 分？左转虽然少见，对数概率的导数绝对值却是右转的 9 倍。把基线移到靠近 1 分的地方，恰好抵消了这种差别。换成随机得分或多步任务，通常没法用一个数消掉所有波动。

本例的基线在比较两个动作时保持不变，求策略梯度时也视为常数。若只拿刚抽到的这一个分数去算“平均分”，每次相减都是零，连更新信号也消失了。更多背景见 [Spinning Up 对状态基线的解释](https://spinningup.openai.com/en/latest/spinningup/rl_intro3.html#baselines-in-policy-gradients)。

</details>

[下载 policy_baseline.py](policy_baseline.py)，运行 `python policy_baseline.py --check --right 50 83 84 90`。看输出中的 `equal` 一行，比较它与 `centered` 的方差。脚本用分数精确枚举两条路，再微调 $\theta$，用平均得分的中心差分复核梯度。

#### 9.4.1 走很多步时，优势怎么估计？ {#941-优势函数的演进}

如果还要经过几个路口才能得分，走到岔路口时就有两个值得比较的预期。一个是**现在选定这个动作，之后照常走**能得多少分，记作 $Q^\pi(s,a)$。另一个是**从现在起都按原策略走**能得多少分，记作 $V^\pi(s)$。两者之差叫作优势。

$$
A^\pi(s,a)=Q^\pi(s,a)-V^\pi(s).
$$

两条路各占一半的单步例子里，左转优势为 −1，右转优势为 +1。多步任务中，同一个动作之后可能有许多种走法。单次回报减去预期，只提供一份带有随机波动的估计。

| 何时计算 | 用到的信息 | 还需留意 |
| --- | --- | --- |
| 刚走一步 | 即时奖励和下一状态的估值 | 下一状态的估值可能有偏差 |
| 走完回合 | 真实回报减去出发时的估值 | 路上其他选择也会影响得分 |
| 先走 $n$ 步 | 前 $n$ 步的奖励和之后的估值 | 遇到终止或采样边界时要提前停下 |
{.table-readable .table-compact}

假设这 $n$ 步都没有遇到边界。先把已收到的奖励加起来，让 Critic 补上剩下的回报，再减去出发时的预期。

$$
\begin{aligned}
\hat A_t^{(n)}={}&\sum_{k=0}^{n-1}\gamma^k r_{t+k}\\
&+\gamma^n V(s_{t+n})-V(s_t).
\end{aligned}
$$

```python
def n_step_advantage(rewards, values, terminated, t, n, gamma):
    """单条、不跨 reset 的轨迹；values 长度 T+1，其他数组长度 T。"""
    if len(values) != len(rewards) + 1 or len(terminated) != len(rewards):
        raise ValueError("inconsistent trajectory lengths")
    if not 0 <= t < len(rewards) or n < 1 or not 0 <= gamma <= 1:
        raise ValueError("invalid t, n or gamma")
    total = 0.0
    end = min(t + n, len(rewards))
    for index in range(t, end):
        total += gamma**(index - t) * rewards[index]
        if terminated[index]:
            return total - values[t]  # 真终止：不 bootstrap。
    # 采样片段/时间限制截断：用最后一个真实 observation 的价值。
    total += gamma**(end - t) * values[end]
    return total - values[t]
```

取 $n=1$ 时，只要这一步没有真正终止，就要用到下一状态的估值。增大 $n$ 可以把这次估值推迟，但也会把沿途更多的随机奖励算进来。

#### 9.4.2 广义优势估计（GAE），把后几步的意外也算进来 {#942-广义优势估计gae黄金标准}

假设 Critic 预计这段路能拿 3 分。走一步，立刻得到 1 分，下一状态的估值为 4，折扣为 0.9。用新信息重算，预期变成 $1+0.9\times4=4.6$ 分。比刚才多出来的 1.6 分，就是这一步的 **TD 残差**。

再走一步，若发现下一段路的价值也估低了，第一步的评价就值得修正。广义优势估计（GAE）把后续的残差加到当前残差上。每往后看一步，权重多乘一次 $\gamma\lambda$。在一段连续的轨迹中，可以从末尾向前递推。

$$
\begin{aligned}
\delta_t&=r_t+\gamma V(s_{t+1})-V(s_t),\\
\hat A_t&=\delta_t+\gamma\lambda\hat A_{t+1}.
\end{aligned}
$$

取 $\lambda=0$ 就只看这一步。取 $\lambda=1$ 且一直算到真正终止时，中间时刻的价值项会互相抵消，剩下完整回报减去起点估值。若数据只收集到半路，末尾还要保留一项对后续回报的估计。

实际批次可能拼接多个回合。这时要分别回答两个问题。

- **还能用下一帧估计未来吗？** 真正终止时不再有后续回报。仅因外部时间上限而截断时，仍要用重置前的最后一帧估值。
- **能接着用下一条残差吗？** 一旦发生重置，下一条记录来自新回合，要在回合边界停止向前递推。

令 $b_t$ 在真正终止时为 0，其他时候为 1。令 $c_t$ 在终止或截断时为 0，其他时候为 1。用 $s'_{t}$ 表示这次动作产生的下一状态，得到

$$
\begin{aligned}
\delta_t&=r_t+\gamma b_tV(s'_t)-V(s_t),\\
\hat A_t&=\delta_t+\gamma\lambda c_t\hat A_{t+1}.
\end{aligned}
$$

下面第 0 步的残差正好是 1.6。第 1 步在外部时限处截断，最后一帧的估值为 20。第 2 步已经属于新回合。先猜猜，最后那次得到的 100 分会不会传回第 0 步。

```python
def gae_advantages(rewards, values, next_values, terminated, truncated,
                   gamma=0.99, lam=0.95):
    """按时间顺序存储转移；next_values 对应每次转移的真实下一观测。"""
    count = len(rewards)
    if any(len(x) != count for x in
           (values, next_values, terminated, truncated)):
        raise ValueError("inconsistent transition lengths")
    if not 0 <= gamma <= 1 or not 0 <= lam <= 1:
        raise ValueError("gamma and lam must be in [0, 1]")
    advantages = [0.0] * count
    following = 0.0  # 本批次末尾没有更多 TD 残差，仍可由 next_values bootstrap。
    for t in reversed(range(count)):
        bootstrap = 0.0 if terminated[t] else next_values[t]
        delta = rewards[t] + gamma * bootstrap - values[t]
        continuation = not (terminated[t] or truncated[t])
        following = delta + gamma * lam * continuation * following
        advantages[t] = following
    return advantages

advantages = gae_advantages(
    rewards=[1.0, 2.0, 100.0], values=[3.0, 4.0, 8.0],
    next_values=[4.0, 20.0, 0.0],
    terminated=[False, False, True], truncated=[False, True, False],
    gamma=0.9, lam=0.8,
)
assert all(abs(a - b) < 1e-10
           for a, b in zip(advantages, [13.12, 16.0, 92.0]))
print(advantages)
```

第 1 步的残差是 $2+0.9\times20-4=16$。把它带回第 0 步，就得到 $1.6+0.9\times0.8\times16=13.12$。新回合的残差是 $100-8=92$，只影响新回合。如果把重置后的 8 当成刚才最后一帧的 20，第 1 步的残差就会被错算成 5.2。

这里的时限由采样器从外部施加。若“在规定时间内完成”本身就是任务定义的一部分，到时可能构成真正终止。具体区别见 [Gymnasium 的时间限制说明](https://gymnasium.farama.org/tutorials/gymnasium_basics/handling_time_limits/)。

最后只看一条足够长的轨迹。换一组参数，算算 10 步以后的残差还有多少权重。

```python
gamma, lam = 0.99, 0.95
weights = {lag: (gamma * lam)**lag for lag in range(11)}
print(weights[10])  # 约 0.5415
```

<figure class="article-figure">
{{< post-image src="assets/gae-residual-weights.png" alt="固定 gamma 为 0.99 时，lambda 取 0、0.5、0.95 和 1 的 GAE 残差权重随滞后步数的衰减曲线" >}}
<figcaption><span class="article-figure__number">图 7</span><span class="article-figure__text">曲线只表示残差的数学权重，不表示训练得分、估计方差或推荐参数。λ 越大，较远处残差保留的权重越多。</span></figcaption>
</figure>

图中数值由 $(\gamma\lambda)^l$ 直接计算，可用 [gae_weights.py](gae_weights.py) 复现。

固定 $\gamma=0.99$ 后，第 10 步残差的权重如下。

| λ值 | 10步后权重 | 权重含义 |
|--------|--------|--------|
| 0.0 | 0% | 只看当前步 |
| 0.5 | (0.99×0.5)^10 ≈ 0.088% | 快速衰减 |
| 0.95 | (0.99×0.95)^10 ≈ 54.1% | 缓慢衰减 |
| 1.0 | (0.99)^10 ≈ 90% | 衰减仍由 γ 决定 |

看到训练曲线波动时，可以按下表逐项排查。

| 观察到的现象 | 先查什么 |
| --- | --- |
| 曲线波动大 | 对照多次随机初始化，检查 TD 残差、价值损失和回报方差。再单独调整学习率。 |
| 收敛慢 | 检查状态覆盖和每轮更新量。固定评估预算比较不同的 $\lambda$，同时记录价值误差。 |
| 很少尝试新动作 | 看奖励出现频率和动作分布，再单独检查 Critic 估计。 |
| 优势很小 | 查原始得分、结束标记和估值误差。不同动作也可能确实相差不大。 |
{.table-readable .table-compact}

## 10. 学会选动作以后，每次该改多少？ {#10-actor-critic算法}

送货车过去几乎都走上路。它常常碰到栏杆，很少见到下路的中间站。假如更新一次策略，小车就改走下路，到了中间站，评分模型能给出多可靠的估计？**从旧记录里找到改进方向，和决定沿着这个方向走多远，是两个问题。**

先看两种做法。TRPO 给新旧策略之间的差异设一个预算。PPO-Clip 改变每条记录的计分规则。想直接动手，可以跳到[左右转的 PPO 实验](#try-ppo-ratio)。

### 10.1 TRPO 怎样衡量策略变化？ {#101-trpotrust-region-policy-optimization}

信赖域策略优化（Trust Region Policy Optimization，TRPO）会在同一个路口比较两套策略。假设原来左右各占一半。把右转调到 55%，和调到 95%，都在鼓励右转，变化程度却相差很远。

可以用 [KL 散度](https://en.wikipedia.org/wiki/Kullback%E2%80%93Leibler_divergence) 来量化这种变化。把旧策略放在前面，用自然对数计算，上面两次变化对应的 KL 约为 0.005 和 0.830。以右转 55% 为例，先算左转的旧概率除以新概率，得到 50 ÷ 45。右转同理，得到 50 ÷ 55。分别取自然对数，再按旧策略各占一半的权重求平均。两个分布相同时它为零。交换新旧顺序，结果一般会变。

实际算法通常用旧策略采到的状态估计平均 KL。在这个预算内，尽量提高旧记录给出的估计收益。一个很少经过的路口可能变化很大，平均值却仍然很小，因此还需要在新路线实际评估。

**旧路线究竟会把收益算错多少？** 回到[送货地图](#delivery-map)。这次从路口开始计分，两条路都先扣 1 分。上路到栏杆就结束。下路多一次选择，在中间站扫码送达得 10 分，按错门铃扣 2 分。只走这一个回合，不打折。

旧策略有 25% 的机会走下路。到了中间站，有 75% 的机会扫码。进站后平均得 $0.75\times10-0.25\times2=7$ 分。于是从路口看，平均分是 $-1+0.25\times7=0.75$。

现在小车更爱走下路，却更容易按错门铃。假设同一处参数调整让走下路的概率上升、扫码的概率下降，两个概率变化的百分点相同。

<div class="blog-experiment" id="try-route-change" tabindex="-1">

{{< route-change >}}

</div>

看默认的 50 个百分点。先只改选路，仍按进站后平均得 7 分算。下路概率从 25% 提高到 75%，于是每趟多得 $0.5\times7=3.5$ 分。

接着算站内的损失。扫码概率降到 25%，进站后平均只得 $0.25\times10-0.75\times2=1$ 分。每次进站都比以前少得 6 分。**关键是，有多少趟会进站？**

- **按旧频率估。** 每四趟平均有一趟进站，平均每趟损失 1.5 分。和选路的收益合起来，预计多得 2 分。
- **按新频率算。** 每四趟平均有三趟进站，平均每趟损失 4.5 分。和选路的收益合起来，反倒少得 1 分。直接算新策略的平均分也是 $-1+0.75\times1=-0.25$。

两列都用了新策略在两处选择动作的概率。差的是站内损失要按多少次进站来算。即使知道精确的奖励和概率，按旧频率估算依然有误差。这里刻意试了一次大改动，并未按 TRPO 的约束选步长。

<details>
<summary>少改一点会怎样？用三条完整路线核对分界点</summary>

把改动的百分点除以 100，得到 $h$。下路概率为 $p$，进站后的扫码概率为 $q$。只有三种结局。

| 结局 | 概率 | 总分 |
| --- | ---: | ---: |
| 到栏杆 | $1-p$ | −1 |
| 扫码 | $pq$ | 9 |
| 按错门铃 | $p(1-q)$ | −3 |
{.table-compact .table-numeric}

把每项总分乘上概率再相加，得到从路口算起的平均分 $J$。

$$
\begin{aligned}
p&=0.25+h,\\
q&=0.75-h,\\
J&=-1+p(12q-2)\\
 &=0.75+4h-12h^2.
\end{aligned}
$$

按旧频率估计的增量只有 $4h$。漏掉的 $-12h^2$，来自多走下路的概率 $h$ 乘上每次到站少得的 $12h$ 分。改 5 个百分点，预计多得 0.20 分，实际多得 0.17 分。改动超过三分之一，站内损失就会超过选路的收益。把滑块停在 33 和 34，看最后一行怎样变号。

下载 [route_change.py](route_change.py) 可以逐条核对。脚本还让两处选择的概率分开变化，检查 441 组策略，再对照滑块的 76 个位置。只用 Python 标准库。

```bash
python3 -B route_change.py --check --shift 5 33 34 50
```

</details>

<details>
<summary>展开看状态访问频率、理论改进界和实际求解的区别</summary>

上面的一趟送货至多两步。下面推广到可以一直走的任务，取 $0\leq\gamma<1$。令 $\eta(\pi)$ 为策略 $\pi$ 从起点出发的期望折扣回报。把各时刻到达状态 $s$ 的概率打折后相加，得到访问频率 $\rho_\pi(s)$。再乘 $1-\gamma$，才得到总和为 1 的分布 $d_\pi$。

$$
\begin{aligned}
\rho_\pi(s)&=\sum_{t=0}^{\infty}\gamma^t P(s_t=s\mid\pi),\\
d_\pi(s)&=(1-\gamma)\rho_\pi(s).
\end{aligned}
$$

如果改用 $d_\pi$ 写下面的加权和，记得补回 $1/(1-\gamma)$。设 $\pi$ 是旧策略，$\tilde\pi$ 是新策略。到了状态 $s$，按新策略选动作，用旧策略的优势函数打分，记平均结果为 $B(s)$。

$$
B(s)=\sum_a\tilde\pi(a\mid s)A_\pi(s,a).
$$

这正对应前面分开算的选路收益和到站损失。接下来只换各个状态的访问频率。第一式是性能差恒等式，给出真实增量。第二式给出代理目标 $L_\pi$ 相对原回报的增量。

$$
\begin{aligned}
&\eta(\tilde\pi)-\eta(\pi)\\
&\quad=\sum_s\rho_{\tilde\pi}(s)B(s),\\
&L_\pi(\tilde\pi)-\eta(\pi)\\
&\quad=\sum_s\rho_\pi(s)B(s).
\end{aligned}
$$

当两套策略相同，每个状态的平均优势都是 0。小幅改变策略时，访问频率和平均优势同时改变，两者相乘才产生两列之间的差。可微条件下，真实回报与代理目标在旧参数处有相同的值和一阶导数。送货例子里，这恰好是 $-12h^2$ 在 $h=0$ 时的性质。

**理论上能控制多大的误差？** 在有限状态、有限动作和有界奖励下，先找新旧策略差异最大的那个状态。用总变差距离量出差异 $D$。下式里 $\Delta_s(a)$ 是动作概率之差。

$$
\begin{aligned}
\Delta_s(a)&=\tilde\pi(a\mid s)-\pi(a\mid s),\\
D&=\max_s\frac12\sum_a|\Delta_s(a)|.
\end{aligned}
$$

令 $\epsilon_A$ 为所有状态、动作上优势绝对值的最大值。按[以回报为目标的 TRPO 推导，第 3 页定理 1](https://arxiv.org/pdf/1502.05477#page=3)，可以把误差上界写成 $CD^2$。

$$
\begin{aligned}
C&=\frac{4\epsilon_A\gamma}{(1-\gamma)^2},\\
\eta(\tilde\pi)&\ge L_\pi(\tilde\pi)-CD^2.
\end{aligned}
$$

利用总变差和 KL 的不等式，还能把 $D^2$ 换成所有状态中的最大 KL，得到更保守的下界。要保证回报提高，得让整个下界超过原回报。仅提高代理目标或仅满足一个 KL 阈值都不够。

**实际代码怎样近似？** 从旧策略的状态分布取 $s$，再按旧策略抽取 $a$。用 $\pi_0$ 表示旧策略，$\pi_\theta$ 表示候选策略。对记录中的动作，算出新旧概率比 $r_\theta$。对记录中的状态，比较两个完整动作分布的 KL。

$$
\begin{aligned}
r_\theta&=\frac{\pi_\theta(a\mid s)}{\pi_0(a\mid s)},\\
K_s&=D_{\mathrm{KL}}(\pi_0\parallel\pi_\theta).
\end{aligned}
$$

这里的 KL 在同一状态 $s$ 下计算。用样本平均估计目标和约束。目标要尽量高，平均 KL 要留在预算 $\delta$ 内。

$$
\begin{aligned}
&\max_\theta\;\hat{\mathbb E}[r_\theta\hat A(s,a)],\\
&\hat{\mathbb E}[K_s]\leq\delta.
\end{aligned}
$$

概率比改变给定状态下各动作的权重。状态仍按原来的频率出现。实际采样时还要检查时间权重、动作分布的支持集和优势估计。

在旧参数附近，对代理收益做一阶展开，对平均 KL 做二阶展开，得到局部问题。

$$
\begin{aligned}
&\max_{\Delta\theta}\;g^\top\Delta\theta,\\
&\tfrac12\Delta\theta^\top F\Delta\theta\leq\delta.
\end{aligned}
$$

$g$ 是旧参数处的代理目标梯度，$F$ 是该处平均 KL 的 Hessian。[TRPO 的求解步骤](https://spinningup.openai.com/en/latest/algorithms/trpo.html)用 Hessian 与向量的乘积配合共轭梯度法近似求解，再通过回溯线搜索检查候选步长。平均约束、有限样本和近似求解都会影响最终结果。

</details>

#### 10.1.1 采样与优化：常见训练循环

看一段训练代码时，先找出两处。第一处用行为策略采集转移，记下状态、动作、奖励与下一状态。第二处从一批记录里取样，更新策略或价值模型。这两个环节可以交替进行，也可以并行。

**数据是不是刚采到的，和数据由哪条策略采到的，是两个问题。** 比如 DQN 边玩边存数据，也会抽出旧策略留下的记录来更新当前的动作价值。常规 PPO 则先固定一份策略采样，在这一批数据上做有限次更新，再重新采样。

| 学习方式 | 如何使用记录 | 例子 |
| --- | --- | --- |
| 同策略（on-policy） | 使用与被评估或改进的策略相符的数据 | SARSA、A2C、PPO、TRPO |
| 异策略（off-policy） | 允许行为策略和学习的目标策略不同 | DQN、DDPG、TD3、SAC |
{.table-readable .table-compact}

是否在训练过程中继续与环境交互，区分的是在线学习和离线学习。可以对照 [Spinning Up 的算法分类](https://spinningup.openai.com/en/latest/spinningup/rl_intro2.html)，从所学对象、所用模型和数据来源分别判断。

### 10.2 PPO 怎样限制一次更新？ {#102-ppoproximal-policy-optimization}

回到[只有一次选择的岔路口](#policy-fork)。左转得 1 分，右转得 3 分。小车原来左右各选一半，平均得 2 分。假设这次正好录到一左一右两条记录，减去 2 分后，左转的优势是 **−1**，右转的优势是 **+1**。

既然右转更好，干脆把右转概率从 50% 提到 100%？在这个规则已知的小例子里，这确实能拿满分。实际训练中，一次右转得高分也许碰上了好运气。策略一旦大改，还会把小车带到旧记录很少覆盖的地方。

近端策略优化（Proximal Policy Optimization，PPO）的一种常用做法是，**先奖励有利的改变，改变足够大后，这条记录就不再为同方向的变化加分。** 下面试试看，反方向的变化会怎样。

**怎样读一条记录？** 假设新策略把右转概率调到了 70%。

1. 右转的概率变成原来的 $0.7/0.5=1.4$ 倍。乘上优势 $+1$，原本能记 $1.4$ 分。
2. 另算一遍，先把比值限制在 $[0.8,1.2]$ 内，再乘优势，得到 $1.2$ 分。两次取较小值，右转这条记 **1.2**。
3. 左转概率降到 30%，比值是 $0.6$。乘上 $-1$ 后两次分别是 $-0.6$ 和 $-0.8$。仍然取较小值，左转这条记 **−0.8**。

把两条记录的贡献平均，策略目标是 **0.2**。这和小车按新策略实际能拿到的平均分 $0.3\times1+0.7\times3=2.4$ 是两个量。再提高右转概率，小车还能多拿分，这批记录给出的策略目标已经不再上升。

[上一个实验](#try-policy-baseline)会改变采样时的左右转概率。这里固定旧策略和两条记录，**只改新策略**。先选 70%，再选 30%，看最后一行。

<div class="blog-experiment" id="try-ppo-ratio" tabindex="-1">

{{< ppo-ratio >}}

</div>

**右转降到 30% 会怎样？** 小车更常选得分低的左路。左转这条取 $-1.4$，右转这条取 $0.6$，平均是 **−0.4**。把右转调回 31%，目标就能升到 −0.38。两条记录仍在鼓励纠正这次改动。

再试一题。把右转概率放在 [60% 的边界上]({{< relref "/cart-practice" >}}#clipping)，分别往上和往下调一个百分点，目标变化的幅度还相同吗？

看训练日志时，留意 `clip_fraction` 的定义。[Stable-Baselines3 的实现](https://stable-baselines3.readthedocs.io/en/master/_modules/stable_baselines3/ppo/ppo.html)统计新旧概率比超出区间的样本比例。这里 30% 和 70% 两次都是 **100% 越界**，前一次没有一项被截平，后一次两项都被截平。只看这列数字，判断不了策略梯度还有多大。

换成连续动作，同一件事也会发生。打开 [APG 和 PPO 的连续动作实验](/posts/robotics/dynamics/analytic-policy-gradient/?lab=clipping&mu=-0.3&width=0.2#try-clipping)，比较「反向越界」和「还原初值」。那里用概率**密度**之比，还能看到每个样本对均值的导数。

<details>
<summary>从表格写出 PPO-Clip 公式，检查 40% 和 60% 两个边界</summary>

固定状态 $s_t$ 和当时实际选的动作 $a_t$，以新策略给它的概率除以采样时的概率，得到比值 $r_t$。这里的 $r_t$ 表示比值，和前面表示奖励的记号分开看。把优势估计 $\hat A_t$ 也固定下来。

$$
r_t(\theta)=\frac{\pi_\theta(a_t\mid s_t)}
{\pi_{\mathrm{old}}(a_t\mid s_t)}
$$

给定裁剪半径 $\epsilon$，PPO-Clip 要**最大化**下面各项的平均值。实验取 $\epsilon=0.2$，直接使用上面两条优势，不再做标准化。

$$
\begin{aligned}
\bar r_t&=\operatorname{clip}(r_t,1-\epsilon,1+\epsilon),\\
L_t^{\mathrm{CLIP}}&=\min(r_t\hat A_t,\;\bar r_t\hat A_t).
\end{aligned}
$$

![正优势的曲线在右侧变平，负优势的曲线在左侧变平。横轴是新旧概率比，纵轴是单条记录对目标的贡献](PPO_CLIP.png)

令 $p$ 为新策略的右转概率。左转的比值为 $2(1-p)$，右转的比值为 $2p$。代入两条记录，取平均后得到

$$
\begin{aligned}
L_{L} &= \min(2p-2,-0.8),\\
L_{R} &= \min(2p,1.2),\\
F(p)&=\tfrac12(L_{L}+L_{R})\\
&=\min(2p-1,0.2).
\end{aligned}
$$

在 40% 处，两个比值正好是 1.2 和 0.8，目标左右两边的斜率都是 2。在 60% 处，比值刚好对调，左斜率为 2，右斜率为 0。这里是折点，没有唯一的普通导数。按严格越界的定义和精确算术，这两处的越界比例都是零。

[下载 ppo_clip.py](ppo_clip.py)，用 Python 标准库的分数运算复算。`outside` 数有几条记录越界，`reduced` 数有几项的值被压低，`objective` 是平均目标，`slopes` 是它对 $p$ 的左右斜率。这个例子只算固定数据的策略目标。

```bash
python3 ppo_clip.py --check --right 30 40 50 60 70
```

</details>

<details>
<summary>用 NumPy 写出单条贡献，检查负优势的符号</summary>

先把两个候选比值分别乘上优势，最后取较小值。如果先挑小的比值再乘，负优势的两种情形都会算错。

```python
import numpy as np

def ppo_surrogate(ratio, advantage, epsilon=0.2):
    ratio, advantage = np.asarray(ratio), np.asarray(advantage)
    if not 0 < epsilon < 1 or ratio.shape != advantage.shape:
        raise ValueError("invalid epsilon or shapes")
    if (not np.isfinite(ratio).all() or not np.isfinite(advantage).all()
            or np.any(ratio <= 0)):
        raise ValueError("ratio must be positive and inputs finite")
    clipped = np.clip(ratio, 1 - epsilon, 1 + epsilon)
    return np.minimum(ratio * advantage, clipped * advantage)

np.testing.assert_allclose(ppo_surrogate([1.4, 0.6], [1.0, -1.0]), [1.2, -0.8])
np.testing.assert_allclose(ppo_surrogate([0.6, 1.4], [1.0, -1.0]), [0.6, -1.4])
```

</details>

#### 为什么 PPO 能把同一批数据用几轮？ {#ppo是on-policy学习}

1. **先采样。** 固定本轮的旧策略，保存观测、动作、奖励、回合边界和当时动作的对数概率，再计算优势与价值目标。
2. **再更新。** 把这批数据分成小批次，用 SGD 或 Adam 等一阶优化器更新几轮。新策略在变，分母始终来自采样记录。每次都用最新策略重算分母，会让比值始终等于 1。
3. **换一批记录。** 本轮结束，用更新后的策略重新采样。标准 PPO 属于同策略学习（on-policy），允许本轮有限复用数据。隔了许多轮的旧记录还涉及状态访问分布的变化，单靠动作概率比无法校正。

例如 8 个环境各收集 128 步，共 1,024 条转移。每小批 64 条，完整遍历一次就有 16 次更新。收集长度 128、批大小 64 和一局游戏的时长互相独立。片段结束时，若任务还在继续，通常还要用最后观测估计后续价值。可回看[终止和截断](#delivery-td)。

PPO-Clip 没有强制把新旧策略的概率比锁在区间内。别的样本、共用的参数、优化器的动量都可能继续推动策略变化。训练时可以同时看近似 KL 散度、策略熵和独立评估回报。[Spinning Up 的 PPO 教程](https://spinningup.openai.com/en/latest/algorithms/ppo.html)还演示了在 KL 过大时提前结束本轮策略更新。

<details>
<summary>读实现时，怎样核对策略、价值和熵三项的正负号？</summary>

策略目标希望越大越好，价值误差希望越小越好，熵奖励鼓励保留一些随机性。把三项写成一个要**最小化**的损失，一种常见约定是

$$
\begin{aligned}
e_t &= V_\theta(s_t)-V_t^{\mathrm{target}},\\
\mathcal L(\theta)&=\hat{\mathbb E}_t\big[
-L_t^{\mathrm{CLIP}}+c_1e_t^2\\
&\qquad -c_2\mathcal H(\pi_\theta(\cdot\mid s_t))\big].
\end{aligned}
$$

$c_1,c_2\geq 0$ 分别调节价值误差和熵奖励。Actor 和 Critic 共用特征提取层时，两项梯度都会改变共享参数，方向也可能冲突。上面的岔路口实验只展示了第一项取负号前的策略目标。

</details>

<details>
<summary>另一种做法是让平均 KL 散度过大时付出代价</summary>

自适应 KL 惩罚是 PPO 的另一种形式。固定一条记录的状态 $s_t$，用 $P_t$ 和 $Q_t$ 分别表示旧策略和候选策略在这个状态下的完整动作分布。两者的 KL 记作 $D_t$。更新时，选择让下面的目标尽量大的参数。

$$
\begin{aligned}
D_t&=D_{\mathrm{KL}}(P_t\parallel Q_t),\\
L^{\mathrm{KLPEN}}&=\hat{\mathbb E}_t[r_t\hat A_t-\beta D_t].
\end{aligned}
$$

设这一批的平均 KL 为 $d$，参考值为 $d_{\mathrm{target}}$。一种调节方法是在 $d<d_{\mathrm{target}}/1.5$ 时把 $\beta$ 减半，在 $d>1.5d_{\mathrm{target}}$ 时翻倍，其余情况保持不变。这样能调节对变化的惩罚力度，实际 KL 仍可能超出参考值。

</details>

### 10.3 DDPG 怎样给连续动作打分？ {#103-ddpgdeep-deterministic-policy-gradient}

把送货车的任务换成调油门。左转、右转可以逐一比较，油门从 0 到 1 之间却有无穷多个值。现在踩到 0.2，想知道再多踩一点值不值得，能向谁问？

[DDPG](https://spinningup.openai.com/en/latest/algorithms/ddpg.html) 用 Actor 提出一个具体动作，再请 Critic 估计这个动作的长期价值。只要 Critic 对动作可微，就可以顺着局部斜率改 Actor。这里可以和 [APG](/posts/robotics/dynamics/analytic-policy-gradient/#feedback) 对照着看。APG 的例子从终点穿过仿真步骤往回算。DDPG 可以直接对学出来的评分函数求导，不需要对环境求导。

训练中，Actor 和 Critic 各有一份更新较慢的副本。先用下面这张表区分谁在提建议，谁在给学习目标提供参考。带横线的参数来自副本。

| 网络 | 读入什么 | 给出什么 |
| --- | --- | --- |
| 当前 Actor $\mu_\theta$ | 当前状态 | 提议动作 |
| 当前 Critic $Q_\phi$ | 当前状态和待评动作 | 预测价值 |
| 目标 Actor $\mu_{\bar\theta}$ | 下一状态 | 下一步动作 |
| 目标 Critic $Q_{\bar\phi}$ | 下一状态和目标 Actor 的动作 | 后续价值 |
{.table-compact .table-readable}

**先收集经验。** Actor 单独运行时，给定相同输入就给出相同动作。训练时可以加一点噪声探索附近的动作。先把噪声 $\epsilon_t$ 加到提议上，再把结果限制在执行范围内。

$$
\begin{aligned}
u_t&=\mu_\theta(s_t)+\epsilon_t,\\
a_t&=\operatorname{clip}(u_t,a_{\min},a_{\max}).
\end{aligned}
$$

[最初的 DDPG](https://arxiv.org/abs/1509.02971) 用的是随时间相关的噪声，实践中也常用独立高斯噪声。回放池保存实际执行的动作 $a_t$ 和结果。以后即使策略变了，仍能用这些旧记录更新网络。这是离策略学习，训练期间仍然可以持续收集新数据。

**再教 Critic 打分。** 先抽一条记录。它写着刚才得 1 分，任务还没结束。假设两个目标网络估计下一步起还能拿 2 分。打九折加回来，学习目标就是 $1+0.9\times2=2.8$。如果当前 Critic 给记录里的动作打了 0.7 分，平方误差就是 $2.1^2=4.41$。若这一步已经真正结束，目标只有 1 分。

对一批 $N$ 条记录重复这个过程。先在下一状态 $s_i'$ 用两个目标网络算出动作和分数。$d_i$ 表示任务是否真正结束，结束时取 1。**算出 $y_i$ 后把它当常数。**

$$
\begin{aligned}
a_i'&=\mu_{\bar\theta}(s_i'),\\
q_i'&=Q_{\bar\phi}(s_i',a_i'),\\
y_i&=r_i+\gamma(1-d_i)q_i'.
\end{aligned}
$$

再回到当前状态 $s_i$ 和记录中实际执行的动作 $a_i$，让当前 Critic 的估计靠近 $y_i$。这些目标包含对未来的估计，可能有误差。

$$
\begin{aligned}
e_i&=Q_\phi(s_i,a_i)-y_i,\\
L_Q(\phi)&=\frac1N\sum_i e_i^2.
\end{aligned}
$$

**接下来改 Actor。** 还用刚才那批状态。这回把记录里的动作换成当前 Actor 重新提出的动作，让它的预测价值尽量高。优化器最小化带负号的平均分。

$$
L_\mu(\theta)=-\frac1N\sum_iQ_\phi\bigl(s_i,\mu_\theta(s_i)\bigr).
$$

试着手算一次。假设只有一个状态 $s=0.5$，Actor 用 $a=\theta s$。参数是 0.4，油门就踩到 0.2。另取一个方便手算的 Critic，让它给动作打分。

$$
Q(s,a)=2-(a-0.7)^2.
$$

- 油门在 0.2 时，打分曲线的斜率是 1。油门稍微加大，估值会上升。
- 参数增加一点，油门只增加它的一半。再计入损失前的负号，参数梯度是 $-1\times0.5=-0.5$。
- 学习率取 0.1，新参数是 0.45，油门变成 0.225。预测价值从 1.75 升到 1.774375。车在环境中能否拿到更多回报，还要另跑一次评估。

<details>
<summary>动作有多个分量时，哪两段导数要乘起来？</summary>

令 $J_i$ 表示 Actor 的动作对参数的雅可比矩阵，每个动作分量占一行。令 $g_i$ 表示 Critic 对动作的梯度列向量。先把动作固定在当前 Actor 的输出 $u_i$ 处求斜率，再沿着 Actor 的计算往回传。

$$
\begin{aligned}
u_i&=\mu_\theta(s_i),\\
J_i&=\partial u_i/\partial\theta,\\
g_i&=\left.\nabla_a Q_\phi(s_i,a)\right|_{a=u_i},\\
\nabla_\theta L_\mu&=-\frac1N\sum_i J_i^\top g_i.
\end{aligned}
$$

</details>

写代码时，**冻结 Critic 参数，保留从分数到动作的梯度**。把整个 `Q(s, actor(s))` 放进 `no_grad()`，或对 Actor 的动作调用 `detach()`，都会切断这条路径。

**最后更新两个目标网络。** 每次只混入一点当前网络的新参数，让下一轮的学习目标变化得慢一些。

$$
\begin{aligned}
\bar\phi&\leftarrow\tau\phi+(1-\tau)\bar\phi,\\
\bar\theta&\leftarrow\tau\theta+(1-\tau)\bar\theta.
\end{aligned}
$$

这里 $\tau$ 是当前参数的权重。若当前参数为 2，目标参数为 1，取 $\tau=0.001$，目标参数只升到 1.001。有些代码把旧副本的权重命名为 `polyak`，同一设置就要填 0.999。看数值之前先认清系数乘在哪一项上。

同一条经验可以多次使用。随机抽样有助于减少一个批次里连续相邻记录的相关性，整份数据仍可能高度相关。目标网络能让学习目标变得平稳一些。至于没怎么见过的动作值多少，Critic 仍可能猜错。

### 10.4 TD3 为什么要让两位 Critic 都打分？ {#104-td3twin-delayed-deep-deterministic-policy-gradient}

假设评分曲线错把油门 0.8 附近的一小段估得特别高。Actor 沿着斜率调整，可能很快就盯上这一小段。TD3 让两位 Critic 分开学习，算目标时取较低的分。同时，它查看目标动作附近的表现，并让 Actor 少更新几次。先在图里找出三条计算路径，再看每一步读的是哪个动作。

<figure class="article-figure">
{{< post-image src="assets/td3-update-paths.webp" alt="TD3 的目标值停止梯度；两个 Critic 用回放中的动作回归；Actor 用当前动作经过 Q1 更新，并延迟软更新目标网络" >}}
<figcaption><span class="article-figure__number">图 8</span><span class="article-figure__text">Critic 回归使用回放中实际执行过的动作；Actor 更新才使用当前策略新算出的动作。构造目标值时整条路径停止梯度。</span></figcaption>
</figure>

**先构造同一个目标。** 从回放池取 $(s,a,r,s',d)$。设油门范围是 0 到 1，目标 Actor 提议 0.95。抽到噪声 0.3，规定最多加 0.1，那就先得到 1.05。再按油门的上限裁到 1。这里限制了两次，一次限制噪声，一次限制最后的动作。

对一般动作，先抽取高斯噪声 $\epsilon$，每个分量独立，均值为零、标准差为 $\sigma$。用 $c$ 限制每个分量的幅度。

$$
\begin{aligned}
e&=\operatorname{clip}(\epsilon,-c,c),\\
u&=\mu_{\bar\theta}(s')+e,\\
\tilde a&=\operatorname{clip}(u,a_{\min},a_{\max}).
\end{aligned}
$$

两位目标 Critic 都给同一个 $\tilde a$ 打分。假如打了 4 分和 2 分，选 2 分。刚才得 1 分、折扣为 0.9 且任务未结束时，目标就是 2.8。计算到 $y$ 为止都不向这些网络反传。

$$
\begin{aligned}
q'&=\min_{i=1,2} Q_{\bar\phi_i}(s',\tilde a),\\
y&=r+\gamma(1-d)q'.
\end{aligned}
$$

这次加噪声只影响学习目标。采集数据时另外加的探索噪声才会改变实际执行的动作。

**再更新两位 Critic。** 从回放池 $\mathcal D$ 采样，两位 Critic 都用记录里的动作 $a$ 去拟合同一个 $y$。它们分别最小化

$$
L_{Q_i}=\mathbb E_{\mathcal D}[(Q_{\phi_i}(s,a)-y)^2].
$$

取较小值可以减轻过高估计，也可能让估计偏低。如果两位 Critic 恰好犯了同一个错，取小也消除不了它。可以回看[两位评委的例子](#63--值过估计overrstimation-bias)。

**隔几次再更新 Actor。** 例如每做两次 Critic 更新，才改一次 Actor。按[作者的实现](https://github.com/sfujim/TD3/blob/master/TD3.py)，这一步只用第一位当前 Critic 的评分。Actor 的损失是

$$
L_\mu=-\mathbb E_{s\sim\mathcal D}[Q_{\phi_1}(s,\mu_\theta(s))].
$$

改 Actor 时，保留第一位 Critic 对动作的梯度。随后再慢慢更新两位目标 Critic 和目标 Actor。上面的“两次”按 Critic 更新轮数算。环境每走一步可以做多轮优化，两个计数器可能不同。可对照 [TD3 的伪代码](https://spinningup.openai.com/en/latest/algorithms/td3.html)和[原始说明](https://proceedings.mlr.press/v80/fujimoto18a.html)。

计算 $y$ 时，遇到外部时间限制要先检查任务是否真的结束。若只是采样中断，可能仍需用最后的观测继续估值。

### 10.5 SAC 为什么给随机性也打分？ {#105-sacsoft-actor-critic}

还是那个路口。假设左转得 1 分、右转得 3 分，而且现在只选一次。如果唯一目标是得分，次次都右转最划算。如果还希望保留尝试其他动作的机会，怎样给这种选择留一点分数？

[SAC](https://spinningup.openai.com/en/latest/algorithms/sac.html) 在平均回报之外，也奖励策略的**熵**。对离散选择来说，把机会均分给多个动作，熵就大。只选一个动作，熵为零。温度 $\alpha$ 控制每单位熵值多少分。先用这道二选一算术题看它的作用。

| 温度 | 最优右转概率 |
| ---: | ---: |
| 只计原得分 | 100% |
| 1 | 约 88.1% |
| 2 | 约 73.1% |
{.table-compact .table-numeric}

这里每个温度都从头求最优概率。温度升高，右转仍更常见，但左转也分到了更多机会。这张表只解释目标函数。实际训练中的动作分布还取决于模型、采到的经验和学到的价值。

<details>
<summary>88.1% 是怎么算出来的？</summary>

固定一个状态。右转概率为 $p$。把每个动作的概率取自然对数，乘以它自己的概率再求和，最后取负，就得到熵 $H$。在概率为零的端点，按极限把那一项记为零。

$$
\begin{aligned}
H(p)&=-p\log p\\
&\quad-(1-p)\log(1-p),\\
J(p)&=1+2p+\alpha H(p).
\end{aligned}
$$

右转增加一点，原得分的斜率是 2。只要 $0<p<1$，总目标的斜率就是

$$
J'(p)=2+\alpha\log\frac{1-p}{p}.
$$

温度为正时，随着 $p$ 增大，这个斜率一直在降。令它为零，就得到最大值的位置。把温度取成 1，结果约为 0.8808。

$$
p=\frac{1}{1+\exp(-2/\alpha)}.
$$

</details>

<details>
<summary>从两个动作推广到软价值函数和策略改进</summary>

取固定温度 $\alpha>0$。下面用 $Q$ 和 $V$ 简写当前策略对应的软动作价值和软状态价值。约定当前动作的熵奖励计入 $V$。$Q$ 通过下一状态价值包含以后各步的熵奖励。用 $\ell$ 简写当前动作的对数概率或对数密度。

$$
\begin{aligned}
\ell&=\log\pi(a\mid s),\\
V(s)&=\mathbb E_{a\sim\pi}[Q(s,a)-\alpha\ell],\\
Q(s,a)&=r(s,a)+\gamma\mathbb E_{s'}[V(s')].
\end{aligned}
$$

$r(s,a)$ 是给定状态与动作的期望即时奖励。固定策略求这两个量是在做策略评估。接着还要让策略利用这些估值来改进。[SAC 的推导](https://proceedings.mlr.press/v80/haarnoja18b.html)区分了这两步。神经网络近似和有限样本会带来额外误差。

固定 $Q$ 和状态 $s$。如果动作可以连续取值，先把分数变成正权重 $w(a)$，再把总权重归一化。假设积分存在且有限。

$$
\begin{aligned}
w(a)&=\exp(Q(s,a)/\alpha),\\
Z(s)&=\int w(a)\,da,\\
p_Q(a\mid s)&=w(a)/Z(s).
\end{aligned}
$$

离散时把积分改成求和。用 1 分和 3 分试试，右转的权重除以总权重，正是上一题算出的 $p$。如果能任意选择动作分布，最优分布就是 $p_Q$。为什么可以这样归一化？

记候选分布为 $\pi_\phi$，它的对数密度为 $\ell_\phi$。在相同状态下，把 $p_Q$ 代入 KL 的定义。期望按候选分布计算。

$$
\begin{aligned}
&\alpha D_{\mathrm{KL}}(\pi_\phi\parallel p_Q)\\
&=\mathbb E[\alpha\ell_\phi-Q(s,a)]\\
&\quad+\alpha\log Z(s).
\end{aligned}
$$

KL 的最小值为零，在两分布一致时取得。对一个只能表达部分分布的策略网络，可以尽量减小右边的期望项。最后一项与网络参数 $\phi$ 无关，所以这一步不必先求出 $Z(s)$。

</details>

**连续动作抽出来以后，怎样更新策略？** 例如让策略给油门生成一个高斯分布。先抽一份标准正态噪声 $\epsilon$，再用网络给出的均值和标准差把它变成样本 $u$。用 $\tanh$ 把结果压到有界区间，再按动作范围缩放。$\odot$ 表示逐分量相乘。

$$
\begin{aligned}
u&=\mu_\phi(s)+\sigma_\phi(s)\odot\epsilon,\\
a&=c+b\odot\tanh(u).
\end{aligned}
$$

固定这次的噪声，调整网络参数仍然会改变样本。这就是重参数化。梯度可以从 Critic 对动作的评分传回 Actor。用 PyTorch 时，支持这条路径的分布可以调用 `rsample()`。直接调用 `sample()` 会断开这段计算图。

| 环节 | 固定什么 | 更新什么 |
|---|---|---|
| 计算 TD 目标 | 下一步目标值停止梯度 | 此处不更新网络 |
| Critic 回归 | 回放中的状态、动作与 TD 目标 | 两个在线 Q 网络 |
| Actor 更新 | 回放状态、一次基础噪声样本与 Q 权重 | 策略参数；保留 Q 对动作的梯度 |
| 目标网络更新 | 更新后的在线参数 | 通过软更新修改目标参数 |

SAC 可以从回放池抽取更早的经验。PPO 也可以在同一轮新采集的数据上更新多次，通常会在下一轮换用新策略收集的数据。比较时要看一条记录来自哪一版策略、后来又用在哪些更新里。

#### 10.5.1 代码里为什么找不到单独的 V 网络？ {#1051-区分早期-sac-与无独立-v-网络的版本}

软状态价值 $V$ 可以由策略和 $Q$ 算出来。早期 SAC 用单独的网络拟合它，另有一份目标 V 网络。接下来用另一种常见做法。保留一个随机 Actor、两位当前 Critic 和两位目标 Critic。这里 $\phi$ 表示策略参数，$\theta_i$ 表示第 $i$ 位 Critic 的参数。

从回放里读出下一状态 $s'$。用当前策略重新采样 $a'$，求它的对数密度 $\ell'$。让两位目标 Critic 分别打分，取较低的分数 $q'$。然后计入熵奖励。若 $d=1$ 表示真正终止，就只保留当前奖励。

$$
\begin{aligned}
\ell'&=\log\pi_\phi(a'\mid s'),\\
q'&=\min_{j=1,2}Q_{\bar\theta_j}(s',a'),\\
y&=r+\gamma(1-d)(q'-\alpha\ell').
\end{aligned}
$$

把 $y$ 当作常数，两位当前 Critic 分别用记录里的动作 $a$ 回归这个目标。

$$
L_{Q_i}=\mathbb E\left[(Q_{\theta_i}(s,a)-y)^2\right].
$$

更新 Actor 时回到当前状态 $s$，从策略中重新抽取动作 $\tilde a$。它已经在动作范围内，通常和记录里的 $a$ 不同。策略的损失使用两位当前 Critic 给出的较低分数。

$$
\begin{aligned}
\tilde a&=a_\phi(s,\epsilon),\\
\ell&=\log\pi_\phi(\tilde a\mid s),\\
q&=\min_i Q_{\theta_i}(s,\tilde a),\\
L_\pi&=\mathbb E_{s,\epsilon}[\alpha\ell-q].
\end{aligned}
$$

求导时保留 $\ell$ 和 $q$ 通往 Actor 的两条路径。这里按给定温度更新策略。若代码使用自适应温度，还需要单独的温度更新步骤。

#### 10.5.2 tanh 改变动作，也改变概率密度

想象把一条刻度均匀的橡皮带拉长两倍。每一小段所带的概率不变，单位长度分到的概率却只剩一半。$\tanh$ 在各个位置拉伸或压缩的比例还不一样。要计算动作的概率密度，得把这两次变形都算进去。

对每个动作维度，令 $b$ 等于上下限之差的一半，$c$ 等于上下限的平均值，并要求每个 $b_i>0$。动作由 $a=c+b\odot\tanh(u)$ 得到。设原始高斯样本的各维独立，令 $\ell_i$ 表示第 $i$ 维原始对数密度，$j_i$ 表示变换在这里的斜率。

$$
\begin{aligned}
\ell_i&=\log\mathcal N(u_i;\mu_i,\sigma_i^2),\\
j_i&=b_i(1-\tanh^2u_i),\\
\log\pi(a\mid s)&=\sum_i(\ell_i-\log j_i).
\end{aligned}
$$

例如把动作映射到 $[-2,2]$，在 $u=0$ 处斜率为 2。此处的概率密度要除以 2，对数密度就要减去 $\log 2$。下面的代码分别减去缩放和 $\tanh$ 的对数斜率。用 `softplus` 计算后一项，可以避开接近饱和时直接取零的对数。

```python
import math
import torch
from torch.nn import functional as F
from torch.distributions import Normal

torch.manual_seed(42)
mean = torch.zeros((4, 2), dtype=torch.float64, requires_grad=True)
log_std = torch.full((4, 2), -0.5, dtype=torch.float64, requires_grad=True)
low = torch.tensor([-2.0, -1.0], dtype=mean.dtype)
high = torch.tensor([2.0, 3.0], dtype=mean.dtype)
scale, center = (high - low) / 2, (high + low) / 2
distribution = Normal(mean, log_std.exp())
raw = distribution.rsample()
action = center + scale * torch.tanh(raw)
log_tanh_jacobian = 2 * (math.log(2) - raw - F.softplus(-2 * raw))
log_prob = (distribution.log_prob(raw) - scale.log()
            - log_tanh_jacobian).sum(dim=-1)

assert torch.all((action >= low) & (action <= high))
assert torch.isfinite(log_prob).all()
(-log_prob.mean()).backward()  # 只验证计算图，不代表实际 SAC 的策略损失。
assert torch.isfinite(mean.grad).all()
assert torch.isfinite(log_std.grad).all()
```

代码检查了一次采样的范围、变换后的密度和反传结果。真正的 Actor 更新还要算上面的 $L_\pi$。如果在 $\tanh$ 之后再硬裁剪，落在边界外的一整段样本可能堆到同一个值上，原先的连续密度公式就不再覆盖这种情况。

## 11. 训练日志的最小集合

至少同时记录 episode 回报、长度、终止/截断比例、价值损失、策略熵与实际动作范围。PPO 增加 KL 与[概率比越界比例](#try-ppo-ratio)，SAC 增加温度及双 Q 的统计量。日志只能帮助定位问题，不能由单个损失下降推断策略一定变好。

固定评估策略、环境版本和评估预算，报告多个随机种子的分布。不要把探索期回报、关闭探索后的回报以及不同 episode 终止规则的结果直接比较。

### 11.1 用四条轨迹核对梯度与更新路径

下载 [rl_update_checks.py](rl_update_checks.py)，在安装了 PyTorch 的环境运行 `python -B rl_update_checks.py`。脚本仅在 CPU 上检查公式与计算图，不执行环境训练。

**先查两条路的分数。** 输出里的 `selection` 枚举了两人给两条路打分的所有组合。让选路的人自己评分，平均为 0.5。交给独立的评委则是 0。两种规则各用一半，会得到[文末的抛硬币题](#worked-case)。

**再查一次更新。** `dqn` 把[第 6.5 节](#65-dqn-deep-q-network-使用神经网络的q-learning)的右转记录和两种改法排在一起。换成左转，梯度从右列移到左列。仍然右转，但在这一步就结束，预测还是 1，目标却从 3.5 降到 −1，梯度从 −2.5 变为 +2。现在该把右转的估值调低。

**用四条轨迹查策略梯度。** `reinforce` 包含两个独立的二选一动作，$r_0=a_0$、$r_1=2a_1$，动作取 1 的概率为 $p_t=\operatorname{sigmoid}(\theta_t)$。取 $\gamma=0.9$，把两步回报相加就能直接求出期望和梯度。

$$
\begin{aligned}
J&=p_0+2\gamma p_1,\\
\frac{\partial J}{\partial\theta_0}&=p_0(1-p_0),\\
\frac{\partial J}{\partial\theta_1}&=2\gamma p_1(1-p_1).
\end{aligned}
$$

脚本穷举四条轨迹，将解析梯度、中心差分、带外层折扣的对数概率梯度估计和加入状态基线后的估计互相比较。取 $\theta=[0.4,-0.2]$ 时，正确结果约为 `[0.240261, 0.445530]`。漏掉外层折扣后，第二项变成 `0.495033`。这个差异来自公式的权重，和采样噪声无关。

**检查 TD3 的梯度传给了谁。** `td3` 先确认终止样本的目标等于即时奖励，再检查从 Critic 的损失反传时，Actor 和目标网络有没有意外收到梯度。最后冻结 Critic 的参数，看看 Actor 能否通过动作获得非零梯度。这里还没有调用优化器。策略能否在环境中完成任务，需要实际评估。

**再查温度和动作范围。** `sac` 用左右转的两种得分检查最优概率，又对同一组高斯样本使用两种油门范围。把范围扩大一倍，检查密度是否减半，再观察接近饱和时对数斜率是否仍为有限数。


## 平均估计都没偏，取最大值后会怎样？ {#worked-case}

在[第 6.3 节的两条路](#63--值过估计overrstimation-bias)里，每条路的真实价值都是 0，第一次打分选出的高分平均为 0.5。现在请另一位评委给选中的路打分。每次抛一枚公平硬币，正面时他照抄第一位评委的分数，反面时他独立地打 +1 或 −1，两种分数等可能。最终的平均分是多少？

<details>
<summary>先按硬币的两面分别算</summary>

照抄时，第二位评委把选路时的偏差一起抄了过来，平均分仍是 0.5。独立评分时，无论选中哪条路，平均分都是 0。两种情况各占一半，合起来是 $0.5\times0.5+0.5\times0=0.25$。

两位评委单独给一条**事先指定**的路打分都无偏。第二位评委和第一位共用部分判断后，给**选中的**路打分依然偏高。回到 [Double DQN](#65-dqn-deep-q-network-使用神经网络的q-learning)，目标网络的参数来自当前网络，两份打分可能一起出错。这个例子里的 0.25 只适用于上面的抛硬币规则。

</details>

## 阅读自测与验收

<details class="blog-question">
<summary>1. 裁剪范围是 0.8 到 1.2，优势取 2 或 −2，概率比取 0.7 或 1.3。四种情况下最大化的单样本目标各是多少？</summary>

按概率比从小到大排列。优势为 2 时，两个分支取小得到 1.4 和 2.4，后者被截平。优势为 −2 时得到 −1.6 和 −2.6，前者被截平。若实现最小化负目标，记录的损失还要反号。

[回看 PPO 的裁剪目标](#102-ppoproximal-policy-optimization)，把实验里的右转概率从 70% 调到 30%。两次的概率比都越界，为什么只有一次出现平台？

</details>

<details class="blog-question">
<summary>2. 一维策略先做 tanh，再把动作乘以 3。已经修正了 tanh 的对数密度，还要改什么？</summary>

乘以 3 把同一小段概率质量摊到三倍长的区间上，密度再除以 3，对数密度再减去 `log(3)`。各维独立缩放时，减去各维绝对缩放系数的对数之和。

[回看动作变换后的密度](#1052-tanh-改变动作也改变概率密度)

</details>

<details class="blog-question">
<summary>3. 即时奖励为 1，折扣为 0.9，最后一帧的价值估计为 4。真正终止与外部时间限制分别给出什么目标？</summary>

真正终止时目标为 1。持续任务仅被外部时间限制截断且保留了最后观测时，可继续自举，目标为 `1 + 0.9 × 4 = 4.6`。自动重置后新一局的第一帧不能替代最后观测。

[回看不同边界下的优势递推](#942-广义优势估计gae黄金标准)

</details>

<details class="blog-question">
<summary>4. 边采集边训练，更新时随机抽旧轨迹，能据此说是同策略学习吗？</summary>

边采边学说明是在线采集。还要看产生旧轨迹的行为策略和更新所针对的策略是否一致。评估时固定环境与动作采样规则，另跑独立轨迹，跨随机种子报告回报或成功率。

[回看行为策略与更新目标](#1011-采样与优化常见训练循环)

</details>

<details class="blog-question">
<summary>5. 同样是左转得 1 分、右转得 3 分，右转概率从 50% 改为 90%，减去平均分对梯度方差的影响会怎样变化？</summary>

右转概率为 50% 时，减去均分后左右两种样本都贡献 0.5，方差从 1 降到 0。右转概率为 90% 时，减去均分后左转贡献 1.62，右转只贡献 0.02，方差从 0.1296 增至 0.2304。固定任一概率，两种算法的平均梯度相同。

[回看单步转向实验](#94-actor-critic-思路)

</details>

**动手验收** 把四个 PPO 数值与实现逐项对照，检查 SAC 的两次密度修正。分别构造终止和截断样本，记录目标值，再把独立评估结果与训练损失分栏报告。
