---
title: "Gymnasium 入门，区分回合终止与时间截断"
date: 2025-03-20
lastmod: 2026-12-27
draft: false
tags: ["Reinforcement Learning", "Gymnasium", "Python"]
categories: ["人工智能"]
authors: ["chase"]
summary: "使用 Gymnasium 运行随机交互与录像，讲清 reset、step 和随机种子，并用 TD 算例解释终止与截断的差别。"
showToc: true
TocOpen: true
hidemeta: false
comments: false
description: "使用 Gymnasium 运行随机交互与录像，讲清 reset、step 和随机种子，并用 TD 算例解释终止与截断的差别。"
contentLanguage: "zh-CN"
reading_prerequisites: "Python 循环与强化学习基本概念"
reading_focus: "在无窗口环境跑一次随机动作，检查终止和截断怎样影响回报。"
related_posts:
  - "/posts/rl"
  - "/posts/python/tqdm"
math: true
---

调用 `action_space.sample()`，屏幕上的着陆器就能动起来。多跑一百局，它会学会着陆吗？如果每一步仍然从动作空间随机采样，前一局的奖励就没有参与下一局的决策。

<!-- reading-guide -->

## Gymnasium 提供环境接口，不自动训练策略

Gymnasium 负责把智能体选出的动作交给环境，返回下一步观测、奖励和回合状态。怎样利用这些反馈更新策略，由学习算法决定。

![智能体、动作、环境与奖励之间的交互关系](am.jpg)

观测不一定包含环境完整状态。编写算法时应检查 `observation_space` 和 `action_space`，不要仅凭变量名推断可观测性或数据类型。

## 安装与最小运行

本文使用 Gymnasium 的五返回值 step API 和 `LunarLander-v3` 环境。在独立 Python 环境中安装：

```bash
python -m pip install swig
python -m pip install "gymnasium[box2d]==1.3.0"
python -c "import gymnasium; print(gymnasium.__version__)"
```

Box2D 的构建条件取决于平台和可用 wheel；安装失败时保留第一条编译错误，核对 Python 版本与编译工具，不反复混用不同环境的 pip。

用 [rollout.py](rollout.py) 做一次无窗口检查。脚本采集 1,000 个环境步，只打印走到结束标记的完整回合。最后一段如果还没结束，就保留为未完成的采样，别把它算进平均回报。

```python
import gymnasium as gym

env = gym.make("LunarLander-v3")
try:
    observation, info = env.reset(seed=42)
    env.action_space.seed(42)
    episode_return = 0.0
    steps = 0
    for _ in range(1000):
        action = env.action_space.sample()
        observation, reward, terminated, truncated, info = env.step(action)
        episode_return += reward
        steps += 1
        if terminated or truncated:
            print(f"{steps=}, return={episode_return:.2f}, {terminated=}, {truncated=}")
            observation, info = env.reset()
            episode_return = 0.0
            steps = 0
finally:
    env.close()
```

需要实时画面时，将创建环境的语句改为 `gym.make("LunarLander-v3", render_mode="human")`，并确认有可用图形会话。渲染模式在创建时指定。

## reset 与 step 的返回值

| 调用 | 返回 | 含义 |
| --- | --- | --- |
| `reset(seed=42)` | `observation, info` | 开始回合并初始化环境随机数 |
| `step(action)` | `observation, reward, terminated, truncated, info` | 推进一步，返回观测、奖励与两种结束标记 |
| `close()` | 无 | 释放窗口、视频或环境资源 |
{.table-readable}

`reset(seed=42)` 不会自动为 `action_space.sample()` 的随机数生成器设种子，所以示例分别设置两者。固定种子有助于同一实现下复现，但不保证跨平台、跨依赖版本逐位一致。后续回合一般调用无 seed 的 `reset()`，避免每回合重播同一个初始随机序列。

## terminated 和 truncated 为什么必须分开

- `terminated`：到达任务定义的终止状态，例如成功或失败；它是布尔值，不是正负奖励。
- `truncated`：因为任务定义之外的条件停止，例如外部时间限制。

两者任一为真都需要结束当前回合并 reset。但在价值学习的目标中，通常只在真正终止时取消下一状态的 bootstrap：

$$
y_t=r_t+\gamma(1-\mathrm{terminated}_t)V(s_{t+1}).
$$

这要求使用结束前的真实下一观测；自动重置的向量环境可能另行提供 final observation，不能用新回合的初始观测替代。具体还需遵循环境的有限时域建模方式。

### 用一笔 TD 目标看清区别

假设本步奖励为 1，折扣 $\gamma=0.9$，结束前下一观测的价值估计为 5。若是任务真正终止，目标就是 1；若只是训练器在这一步达到外部步数上限，任务本来还可以继续，目标通常是 $1+0.9\times5=5.5$。把两种情况都压成一个 `done` 并统一清零，会让后者少算 4.5。

再假设自动重置后，新回合初始观测的估值为 20。误用它会得到 19，而不是 5.5：虽然公式里的 `terminated` 用对了，数据仍串到了另一条轨迹。可按下表分别处理“环境要不要重置”和“价值要不要继续估计”。

| 本步结果 | 当前回合之后是否重置 | 本步价值目标 |
| --- | --- | --- |
| 普通非终止步 | 否 | 奖励 + 下一观测的折扣价值 |
| 真正终止 | 是 | 只有本步奖励 |
| 外部时间截断 | 是 | 使用截断前观测继续 bootstrap |
| 两标记同时为真 | 是 | 真正终止成立，不 bootstrap |

这里讨论的是任务定义之外的截断。若任务本身规定“在 30 秒内完成，否则失败”，倒计时可能就是状态的一部分，到时结束也可能属于任务终止。应先定义 MDP，再映射 API 标记，不能只凭“由计时器触发”来分类。[Gymnasium 的时间限制说明](https://gymnasium.farama.org/tutorials/gymnasium_basics/handling_time_limits/)

## 保存视频

以下是独立示例。`gymnasium[box2d]` 提供环境依赖，不等于已经安装录像编码依赖；本文的 Gymnasium 1.3.0 示例使用 MoviePy 2.2.1 验证，先在同一解释器环境安装并检查：

```bash
python -m pip install "moviepy==2.2.1"
python -m pip show gymnasium moviepy
```

[record_episode.py](record_episode.py) 让环境通过 `rgb_array` 返回图像，再交给 `RecordVideo` 编码。每次运行都创建独立目录，保留前一次录像，方便比较。

```python
from pathlib import Path
from tempfile import mkdtemp

import gymnasium as gym
from gymnasium.wrappers import RecordVideo

folder = Path(mkdtemp(prefix="rollout-", dir=".")) / "videos"
env = gym.make("LunarLander-v3", render_mode="rgb_array")
try:
    env = RecordVideo(
        env,
        video_folder=str(folder),
        episode_trigger=lambda episode: episode == 0,
    )
    observation, info = env.reset(seed=42)
    env.action_space.seed(42)
    for _ in range(1000):
        observation, reward, terminated, truncated, info = env.step(
            env.action_space.sample()
        )
        if terminated or truncated:
            break
finally:
    env.close()
print(folder.resolve())
```

![LunarLander 环境运行效果的历史演示](LunarLander.gif)

运行后到打印的目录打开 MP4，从头播放到尾。这里录的是第 0 回合，第一帧来自 `reset()`。把后续画面数与 `rollout.py` 第一行的步数对照，结束画面也应在内。环境的 `close()` 负责完成录像收尾。

在 Linux x86-64、Python 3.10.12、Gymnasium 1.3.0、Box2D 2.3.10 和 MoviePy 2.2.1 下，我用种子 42 做了三次对照。

| 检查 | 这次观察到的结果 |
| --- | --- |
| 无渲染和逐步调用 `render()` | 首回合都走了 123 步，动作、观测、奖励和结束标志逐步相同 |
| 把 `max_episode_steps` 设为 10 | 前 10 步的动作、观测和奖励不变，第 10 步只有 `truncated` 为真 |
| 连续两次运行录像程序 | 两个独立目录，各有一段能解码出 124 帧的 600 × 400 视频 |

换平台时先在同一环境做对照，无需追求正好 123 步。这组实验检查的是环境交互与录像。评价学习效果还需要独立的评估种子、回合长度、回报和结束原因。

参考：[Gymnasium Env API](https://gymnasium.farama.org/api/env/)、[终止与截断的设计说明](https://farama.org/Gymnasium-Terminated-Truncated-Step-API)。


## 倒计时归零时，目标值是 1 还是 5.5？ {#worked-case}

假设当前奖励为 1，折扣为 0.9，价值网络给最后一帧估值 5。若任务已经终止，一步目标就是 1。若只是外部采样时限到了，底层任务仍可继续，一步目标为 1 + 0.9 × 5 = 5.5。

两种情况下这段采样都要结束。若包装器自动重置，先找回截断前的最后观测。把下一局的初始画面送进价值网络，会把两局的回报接在一起。

### 只改变一步时限，检查四种组合

下载 [time_limit.py](time_limit.py)，安装 `gymnasium==1.3.0` 后运行 `python time_limit.py`。这个小环境只有一个动作，每走一步，观测就加 1，奖励恒为 1。把终点设在第 1 或第 2 步，再把外层 `TimeLimit` 设为 1 或 2 步。下表只看第一步。

| 终点 | 时限 | terminated | truncated | 是否重置 | 一步目标 |
| ---: | ---: | --- | --- | --- | ---: |
| 2 | 2 | 否 | 否 | 否 | 5.5 |
| 2 | 1 | 否 | 是 | 是 | 5.5 |
| 1 | 2 | 是 | 否 | 是 | 1 |
| 1 | 1 | 是 | 是 | 是 | 1 |
{.table-numeric}

先比较前两行。外部时限改变了采样过程，价值目标没变。再比较第二行和最后一行。同一个时限下，如果这一步恰好走到终点，就要去掉后续价值。脚本还故意算了一次错误的目标，用重置后的初始观测得到 19，方便定位读错帧的错误。

## 阅读自测与验收

<details class="blog-question">
<summary>1. 两次 reset 使用相同种子，第一条随机动作却不同。还漏了哪个随机源？</summary>

环境和动作空间各有随机状态。用 `env.reset(seed=...)` 设置环境，另给 `env.action_space.seed(...)` 传入固定种子。在相同版本与确定性设置下，先比较动作序列，再比较每一步的观测、奖励和结束标记。

[回看环境初始化与动作采样](#安装与最小运行)

</details>

<details class="blog-question">
<summary>2. 回合被外部时限截断，包装器又自动重置。计算价值目标时应该取哪一份观测？</summary>

取重置前最后一步的实际观测。在任务本身尚未终止的约定下，可以用这份观测估计后续价值。把新初态拿来计算会混入下一回合。若同一步已达到任务的终止条件，就按终止处理，去掉后续价值项。

[回看终止与截断的 TD 目标](#用一笔-td-目标看清区别)

</details>

**动手验收** 用同一动作序列各跑一次有渲染和无渲染的短回合，再缩短外部时限。分别记录两个结束标志和价值目标采用的观测。
