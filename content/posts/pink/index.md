---
title: "Pink 微分逆运动学：任务、约束与控制周期"
math: true
date: 2026-02-14
lastmod: 2026-12-27
draft: false
tags: ["Pink", "Inverse Kinematics", "Optimization"]
categories: ["机器人技术"]
authors: ["chase"]
summary: "用一致的残差与 Jacobian 解释 Pink 微分 IK，运行二连杆位置跟踪，验证速度、关节限位和独立停止条件。"
showToc: true
TocOpen: true
hidemeta: false
comments: false
description: "用一致的残差与 Jacobian 解释 Pink 微分 IK，运行二连杆位置跟踪，验证速度、关节限位和独立停止条件。"
contentLanguage: "zh-CN"
reading_prerequisites: "Jacobian、QP 与 Pinocchio"
reading_focus: "把末端位移换成单周期关节速度，检查任务冲突和速度上限。"
related_posts:
  - "/posts/robotics/kinematics/jacobian"
  - "/posts/robotics/kinematics/pinocchio"
---

让机械臂一边接近目标，一边尽量保持手腕朝向。如果两个要求在当前姿态下无法同时满足，这一个控制周期里各个关节该怎么动？

<!-- reading-guide -->

## Pink 求的是带约束的微分 IK

Pink 用 Pinocchio 计算运动学，把多个任务在当前位置附近的一阶近似组合成二次规划（QP）。求解得到关节速度或切空间增量，更新配置后再求下一步。每一步处理局部问题，最终能否到达目标还要检查整段迭代。

[官方文档](https://pink-kinematics.github.io/pink/)和[源码仓库](https://github.com/pink-kinematics/pink)是接口与版本的核对入口。具体求解器由 qpsolvers 及已安装的后端提供，不是所有后端都默认可用。

## 残差、Jacobian 与符号必须成对使用

设任务残差为 $e(q)$，其对切空间增量的导数为 $J_e$：

$$
e(q\oplus\Delta q)\approx e(q)+J_e(q)\Delta q.
$$

一个教学形式的目标是：

$$
\min_{\Delta q}\frac12\|J_e\Delta q+\alpha e\|_W^2
+\frac{\lambda}{2}\|\Delta q\|^2,
\quad A\Delta q\le b.
$$

其展开为 $H=J_e^\top WJ_e+\lambda I$、$c=\alpha J_e^\top We$。若选择 $e=q^*-q$，欧氏空间中的导数是 $-I$；不能一边使用“目标减当前”的残差，一边直接把其导数写成 $+I$ 而不改变方程符号。

这是解释 QP 的简化模型，不是逐项复刻 Pink 的任务成本和 LM 阻尼实现。实际调用应使用同一个 Task 提供的 error 与 Jacobian，避免混用其他库的约定。

### 手算一个只含一个关节的周期

设一个转动关节当前为 $q=0.2$ rad，目标为 $q^*=0.5$ rad，选残差 $e=q-q^*=-0.3$ rad，因此 $J_e=1$。暂不加阻尼、令权重为 1，并取离散增益 $\alpha=0.2$，则本周期求解

$$
\min_{\Delta q}\frac12(\Delta q-0.06)^2.
$$

无约束解为 $\Delta q=0.06$ rad，更新后为 0.26 rad，误差从 −0.3 缩小到 −0.24。若周期只有 0.01 s，这个增量对应 6 rad/s；再加入 $|\dot q|\le1$ rad/s，等价增量约束为 $|\Delta q|\le0.01$ rad，本周期最优解就只能前进 0.01 rad。

这说明局部求解同时受“想消掉多少误差”和“这段时间允许移动多少”约束。QP 成功返回 0.01 rad，并不表示已经到达 0.5 rad；它只表示这一周期找到了满足已建模约束的折中。实际 Pink 接口返回速度，仍需乘以 `dt` 通过 `integrate` 推进，后文示例会验证这个单位关系。

## FrameTask 与 PostureTask

| 任务 | 用途 | 边界 |
| --- | --- | --- |
| FrameTask | 跟踪指定 frame 的位置与姿态 | SE(3) 误差与几何 Jacobian 不可随意互换 |
| PostureTask | 将受控关节拉向参考姿态，提供正则化 | 不直接约束浮动基座，也不自动保证参考姿态无碰撞 |
| 约束/Barrier | 限位、速度或显式配置的几何条件 | 没添加的约束不会因使用 QP 自动存在 |
{.table-readable}

位置与姿态有不同单位，应明确 cost 的缩放。任务权重越高表示违反该任务的代价越大，**不构成严格优先级保证**；多个任务冲突时仍会折中。需要严格层级时，应采用相应的层级求解方案或硬约束，而不只是无限增大权重。

## 一个控制周期如何接起来

1. 用当前配置更新 FK，设置目标和必要任务。
2. 给出实际时间步长 `dt`，求解局部 QP。
3. 检查求解状态、速度上限、当前配置是否越界。
4. 使用配置流形上的 integrate 更新，不能对含四元数的配置直接 `q += v * dt`。
5. 重新计算非线性任务误差并决定继续、减速、重规划或安全停止。

离散任务增益与连续速度反馈增益的单位不同，修改 `dt` 后不能假设同一数值仍产生相同的闭环响应。姿态任务和阻尼有助于改善数值行为，但不能保证不可达目标下的全局收敛或硬件安全。

## 无需下载机器人模型的二连杆实验

[下载完整示例](pink_planar_ik.py)。它用 Pinocchio 构造长度为 1.0 m 和 0.6 m 的平面二连杆，使用 Pink 4.4.0、Pinocchio 4.1.0 与 quadprog，在离线循环中跟踪一个可达位置目标。

```bash
python3 -m venv .venv-pink
source .venv-pink/bin/activate
python -m pip install "pin==4.1.0" "pin-pink==4.4.0" quadprog
python pink_planar_ik.py
```

Python 包名为 `pin-pink`，导入名为 `pink`；Pinocchio 的 PyPI 包名为 `pin`。不要按导入名猜测并安装一个无关的同名包。

本例只给 `FrameTask` 的位置项设置非零 cost，并用很小的 `PostureTask` cost 维持参考姿态偏好。两关节不足以独立指定任意三维位置和三维朝向，因此不把姿态误差也设成必须消除的目标。

每轮的核心调用是：

```python
# configuration、tasks 和目标均先在完整脚本中建立。
velocity = pink.solve_ik(configuration, tasks, dt, solver="quadprog")
configuration.integrate_inplace(velocity, dt)
```

对旋转关节，返回的 `velocity` 单位为 rad/s。若 `dt=0.01` s、速度为 1 rad/s，这一步只应积分 0.01 rad。不要把返回速度直接加到关节位置；浮动基座还需要正确的流形积分。

| 验收项 | 本次离线结果 | 说明 |
| --- | --- | --- |
| 步长与迭代次数 | 0.01 s，88 次 | 模拟推进 0.88 s，不是实测求解器耗时或实时性指标 |
| 最终位置误差 | 约 $7.02\times10^{-6}$ m | 无传感器噪声的几何结果，不代表实机精度 |
| 各轴速度 | 不超过 1.2 rad/s，允许浮点容差 | 每个周期独立检查 |
| 关节位置 | 保持在 $[-2.6,2.6]$ rad 内 | 使用模型中声明的限位 |
| 姿态与碰撞 | 未约束、未检查 | 不能把“位置到达”解释为完整任务可执行 |
{.table-readable .table-compact}

这里的停止条件是重新计算 FK 后的位置误差。若每次 QP 都返回解，但误差不再下降，应检查目标可达性、任务冲突和限位，而不是只增加迭代次数。若把 `limits` 显式设为空列表，还会覆盖接口默认的限位集合；传参前应核对 [solve_ik 的参数语义](https://pink-kinematics.github.io/pink/inverse-kinematics.html)。

## 与 Pinocchio + CasADi 的分工

Pink 提供现成的微分 IK 任务框架。Pinocchio + CasADi 则用于构建更自由的非线性优化问题，可扩展到轨迹优化或 MPC，但需要自行选择残差、约束、初始化与求解流程。

选择标准应是问题结构：单周期、多任务微分控制可先验证 Pink；跨时间约束、动力学或复杂非线性目标则需要更完整的优化建模。

参考：[Pink 逆运动学接口](https://pink-kinematics.github.io/pink/inverse-kinematics.html)、[任务定义](https://pink-kinematics.github.io/pink/tasks.html)。


## 两个末端任务要求相反，求解器会选哪边？ {#worked-case}

把局部问题缩成一个速度 v。两个任务分别希望它达到 +1 和 −1，目标写为 3(v − 1)² + (v + 1)²。展开后得到 4v² − 4v + 4，无约束最小值在 v = 0.5。

若再把速度限制在 −0.2 到 +0.2，最优值变成 +0.2。第一个任务权重更高，仍有 0.8 的误差。这里的 3 是平方项前的系数。若接口先给残差乘权重再平方，要先换算到同一种写法。

## 阅读自测与验收

<details class="blog-question">
<summary>1. 把任务误差从“当前减目标”改成“目标减当前”，原来的任务 Jacobian 还能原样使用吗？</summary>

若 Jacobian 描述的是这个残差对关节增量的导数，残差取反后，导数也要取反。给一个关节正向小扰动，把残差的实际变化与线性预测比较，同时核对坐标系、单位和列顺序。

[回看小扰动与残差符号](#残差jacobian-与符号必须成对使用)

</details>

<details class="blog-question">
<summary>2. 位置任务和姿态偏好冲突，把位置权重设得很大，能得到严格的优先级吗？</summary>

有限权重仍允许两个软任务交换误差。要保证较低层任务不破坏较高层结果，需要显式的层级或约束设计。即使当前 QP 有解，也只说明已建模的问题可解，未加入的碰撞、力矩或设备约束仍须另行检查。

[回看末端任务与姿态任务的权重](#frametask-与-posturetask)

</details>

**动手验收** 用小扰动核对一次残差预测，再改变冲突任务的权重并记录各项残差。列出求解器实际施加的硬限制和仍需单独检查的条件。
