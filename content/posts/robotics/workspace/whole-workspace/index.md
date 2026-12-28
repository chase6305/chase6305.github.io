---
title: 蒙特卡罗估计机器人位置工作空间：采样、覆盖与灵巧度
date: 2025-02-27
lastmod: 2026-12-27
draft: false
tags: ["Robotics", "Workspace Analysis", "Monte Carlo"]
categories: ["机器人技术"]
authors: ["chase"]
images: ["assets/workspace-sampling.png"]
summary: "通过关节随机采样与 FK 估计机器人位置工作空间，给出可复现二连杆示例，并区分覆盖、密度和可达性。"
showToc: true
TocOpen: true
hidemeta: false
comments: false
description: "通过关节随机采样与 FK 估计机器人位置工作空间，给出可复现二连杆示例，并区分覆盖、密度和可达性。"
contentLanguage: "zh-CN"
reading_prerequisites: "FK、NumPy 与随机采样"
reading_focus: "指定末端姿态后重新判断可达性，检查点云中的空洞和采样偏差。"
related_posts:
  - "/posts/robotics/kinematics/jacobian"
  - "/posts/robotics/kinematics/pinocchio"
math: true
---

假设要判断一台机械臂能否覆盖桌面上的几个放置区域。先随机抽取许多合法关节配置，用正运动学算出对应的末端位置，把这些位置画成点云，就能得到工作空间的初步估计。

<!-- reading-guide -->

## 蒙特卡罗方法简介

蒙特卡罗方法（Monte Carlo Method）用有限样本观察一个难以直接枚举的集合。这里的每个样本是一组关节配置。

看点云时，可以指着同一处桌面问两个问题。附近有点，是否就能竖直放下杯子？附近没点，是否就一定够不到？

有点只说明**至少有一个采到的关节配置到过附近**，还要检查夹爪朝向、路径是否绕开桌沿、姿态是否接近奇异位形。没点也可能是样本太少，或者这片区域对应的关节配置很难采到。

| 想回答的问题 | 本文的位置采样能提供什么 | 还需要什么 |
| --- | --- | --- |
| 大致能伸到哪里？ | 给定关节范围下的位置覆盖估计 | 边界定向采样、解析几何或 IK 验证 |
| 能否以指定夹爪方向抓取？ | 只保留位置时无法回答 | 保留姿态，并求满足目标位姿的 IK |
| 从当前位置能否安全到达？ | 一个终点不包含到达过程 | 碰撞检测与路径规划 |
| 哪个区域更容易控制？ | 点云密度只反映采样与映射 | 对应构型的 Jacobian、限位裕量和任务指标 |
{.table-readable}

阅读时先运行二连杆例子，确认内外半径；再比较两种采样的点云和径向分布，理解“覆盖集合相同，密度却不同”的原因。

## 估计范围与限制

本文估计的是位置可达工作空间，有限随机采样不能穷尽“全工作空间”，也不能证明空白区域一定不可达。位置点云不包含每点可实现的姿态范围；加入碰撞和任务约束后，可行集合还会缩小。

关节空间均匀采样不会产生工作空间均匀点云，局部点密度也不直接等于灵巧度。应固定随机种子，比较不同样本量下的覆盖变化，并在边界处增加定向采样或 IK 验证。

### 采样流程 {#制作流程}

- 定义机械臂模型：确定机械臂的关节数、关节类型（旋转或平移）、关节角度范围等参数。
- 随机采样关节配置：在关节角度范围内随机生成大量的关节配置。
- 正向运动学计算：对于每个随机生成的关节配置，计算末端执行器的位置和姿态。
- 记录可达位置：将所有计算得到的末端执行器位置记录下来，形成机械臂的可达空间的估计。
- 可视化可达空间：将记录的可达位置进行可视化，展示机械臂的工作范围。

## 可复现的二连杆模型 {#案例代码}

下面是平面二连杆教学模型，长度单位为米、角度为弧度，没有障碍物或自碰撞检测。无关节限位时，其位置到原点的距离应落在 `abs(L1 - L2)` 到 `L1 + L2` 之间，可作为 FK 与采样结果的基本检查。

```python
import numpy as np
import matplotlib.pyplot as plt

# 定义机器人的参数
L1 = 1.0  # 第一个连杆的长度
L2 = 0.6  # 第二个连杆的长度；不等长才能清楚看到内部不可达圆孔
num_samples = 10000  # 随机采样的数量

def forward_kinematics(theta1, theta2):
    """
    计算正向运动学，得到末端执行器的位置
    :param theta1: 第一个关节的角度
    :param theta2: 第二个关节的角度
    :return: 末端执行器的位置 (x, y)
    """
    x = L1 * np.cos(theta1) + L2 * np.cos(theta1 + theta2)
    y = L1 * np.sin(theta1) + L2 * np.sin(theta1 + theta2)
    return x, y

# 随机采样关节配置
rng = np.random.default_rng(42)
theta1_samples = rng.uniform(0, 2*np.pi, num_samples)
theta2_samples = rng.uniform(0, 2*np.pi, num_samples)

# 计算末端执行器的位置
x, y = forward_kinematics(theta1_samples, theta2_samples)
positions = np.column_stack((x, y))  # NumPy 批量计算，不逐点进入 Python 循环
radii = np.linalg.norm(positions, axis=1)
assert positions.shape == (num_samples, 2)
assert np.isfinite(positions).all()
assert np.all(radii >= abs(L1 - L2) - 1e-12)
assert np.all(radii <= L1 + L2 + 1e-12)
# 两个确定性边界姿态，不能依靠随机采样恰好命中边界。
np.testing.assert_allclose(forward_kinematics(0.0, 0.0), [1.6, 0.0], atol=1e-12)
np.testing.assert_allclose(forward_kinematics(0.0, np.pi), [0.4, 0.0], atol=1e-12)
print("samples:", num_samples, "observed radius range:", radii.min(), radii.max())

# 绘制可达空间
plt.figure(figsize=(8, 8))
plt.plot(positions[:, 0], positions[:, 1], 'b.', markersize=1)
plt.title('Monte Carlo Simulation of Robot Workspace')
plt.xlabel('X [m]')
plt.ylabel('Y [m]')
plt.axis('equal')
plt.grid(True)
plt.show()
```


## 为什么不能直接取点云凸包

本例的解析集合是内半径 0.4 m、外半径 1.6 m 的圆环，面积为 $\pi(1.6^2-0.4^2)$。点云凸包会填满中间不可达圆孔，因而不能作为可达性的判据。

比较覆盖率时，应固定体素或栅格分辨率，再改变样本数和 seed。分辨率、样本量、关节限制与碰撞筛选条件应一并记录；只报告“点云看起来很密”无法复现实验。

## 点云更密，为什么反而可能更接近奇异位形

对上述二连杆，末端到基座的距离满足：

$$
r^2=L_1^2+L_2^2+2L_1L_2\cos q_2.
$$

当 $q_2$ 在 $[0,2\pi)$ 均匀分布时，$r$ 的分布既不均匀，也不是圆环面积的均匀分布。对 $|L_1-L_2|\le r\le L_1+L_2$，其累积分布为：

$$
F_{\mathrm{joint}}(r)=1-\frac1\pi\arccos\left(\frac{r^2-L_1^2-L_2^2}{2L_1L_2}\right).
$$

完整 CDF 还包括区间两侧：阈值不大于内半径时为 0，达到外半径时为 1。负阈值虽然不是距离样本，仍可用于查询累积概率，此时 $P(R\le r)=0$；不能先把负数平方，再把它当作相应正半径的概率。配套函数在平方之前截取阈值的有效区间，并显式处理两端，避免负阈值和极大查询值改变概率含义。

相反，如果在解析圆环内按面积均匀采样，则在同一区间内：

$$
F_{\mathrm{area}}(r)=\frac{r^2-r_{\min}^2}{r_{\max}^2-r_{\min}^2},\qquad
r=\sqrt{U(r_{\min}^2,r_{\max}^2)}.
$$

直接均匀抽取半径也不对，因为外侧同宽圆环的面积更大。这里的面积采样只适用于已知解析集合的这个二连杆案例，不能原样推广到带障碍的六轴机械臂。

<span id="制作案例"></span>

<figure class="article-figure">
  {{< post-image src="assets/workspace-sampling.png" alt="二连杆关节均匀采样在圆环边界附近更密，面积均匀采样密度更均衡；经验径向分布与解析曲线吻合" >}}
  <figcaption><span class="article-figure__number">图 1</span><span class="article-figure__text">每种分布采样 20,000 个点，seed 为 42。两种点云具有相同解析可达集合，局部密度不同；右图用累积分布核对采样实现。</span></figcaption>
</figure>

在 $r\ge1.5$ m 的外侧薄环里，关节均匀采样的解析占比约 **23.40%**，面积均匀采样仅约 **12.92%**；本次固定种子运行分别得到 **23.38%** 和 **12.81%**。因此“外圈采到的点更多”主要反映采样映射，不能单独用于比较两台机器人在那里工作是否灵巧。

这个模型的位置 Jacobian 还满足：

$$
\det J=L_1L_2\sin q_2.
$$

完全伸直或折叠时，末端落在外边界或内边界，$\det J=0$，恰好是位置速度映射退化的位形。对这个 $2\times2$ Jacobian，$|\det J|$ 等于两个奇异值的乘积；高维或混合平移、旋转任务应先明确任务空间和尺度，再谈可操作度。可结合 [Modern Robotics 的工作空间说明](https://modernrobotics.northwestern.edu/nu-gm-book-resource/2-5-task-space-and-workspace/)与[可操作度椭球](https://modernrobotics.northwestern.edu/nu-gm-book-resource/5-4-manipulability/)理解集合边界和局部运动能力的区别。

### 复现图与数字

[下载采样与绘图脚本](workspace_sampling.py)，安装 NumPy、Matplotlib 后执行：

```bash
python workspace_sampling.py --output-dir workspace-sampling
```

脚本写出图像与 JSON 结果，检查半径边界，并将经验 CDF 与解析 CDF 比较。当前运行的最大差约为 0.00833。[本次结果文件](assets/workspace-sampling.json)记录种子、样本数和区间占比，可用于核对复现结果。

单独导入 `joint_radial_cdf` 只需要 NumPy；Matplotlib 在运行绘图入口时才加载。对默认连杆，`joint_radial_cdf(-1)` 返回 0，`joint_radial_cdf(1.6)` 返回 1，数组输入保留原形状。

最终报告至少分开三项：**可达集合的估计边界、指定分辨率下的采样覆盖、选定任务 Jacobian 的局部运动能力**。这三项回答不同问题，不应压缩成一个“点云密度分数”。

## 点云的凸包为什么会把不可达区域包进去？ {#worked-case}

两根平面连杆分别长 0.6 m 与 0.4 m，关节允许整周转动。最远能到 1 m，完全折回仍离基座 0.2 m。位置工作空间在中心留了一个半径 0.2 m 的孔。

取最外圈左右两点 (−1, 0) 和 (1, 0)，单位为米。任何包含这两点的凸集也必须包含它们的中点，而原点恰好不可达。即便采样无限密，这个孔也不会在凸包里重新出现。

## 阅读自测与验收

<details class="blog-question">
<summary>1. 两杆长 1 m 和 0.6 m，关节可以整周转动。末端距基座 0.3 m 的点能到达吗？</summary>

两杆完全折回时半径最小，为 0.4 m。完全伸直时半径最大，为 1.6 m。0.3 m 位于内孔中。即使周围点云很密，解析下界也没有改变。

[回看二连杆圆环的解析边界](#案例代码)

</details>

<details class="blog-question">
<summary>2. 增加样本数后，凸包面积已经很稳定，为什么仍然高估工作空间？</summary>

凸包会把圆环中央的孔填满。极限情况下这部分面积为`π × 0.4²`平方米。换多个随机种子可观察采样波动，但消不掉凸包带来的几何偏差。

[回看点云凸包的反例](#为什么不能直接取点云凸包)

</details>

<details class="blog-question">
<summary>3. 查询半径不超过 −1 m 的概率，能先把阈值平方再和距离平方比吗？</summary>

距离非负，所以这个事件不可能发生。平方会错误地把它变成半径不超过 1 m 的事件，后者在本例中有正概率。应先用原阈值判断所在区间。

[回看径向累积概率](#案例代码)

</details>

**动手验收** 在多个随机种子和样本数下记录最小、最大半径与凸包面积。核对半径阈值 −1、0.4、1、1.6 处的累积概率，检查内孔是否仍被错误填入。
