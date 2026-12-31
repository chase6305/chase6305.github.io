---
title: 'Ruckig 轨迹生成：jerk 约束下的最短时间推导与多轴同步'
date: 2025-03-15
lastmod: 2026-12-30
draft: false
tags: ["Trajectory Generation", "Ruckig", "Motion Planning"]
categories: ["机器人技术"]
authors: ["chase"]
summary: "从七段 jerk 积分推导 Ruckig 三阶位置 Step 1 的最短时间，用倒车算例解释不可行时间区间，再用 Python 验证多轴同步和终点状态。"
showToc: true
TocOpen: true
hidemeta: false
comments: false
images: ["assets/ruckig-synchronization.png"]
description: "从七段 jerk 积分推导 Ruckig 三阶位置 Step 1 的最短时间，用倒车算例解释不可行时间区间，再用 Python 验证多轴同步和终点状态。"
contentLanguage: "zh-CN"
reading_prerequisites: "位置、速度、加速度与离散采样"
reading_focus: "用速度曲线的面积核对位移，再找出各轴都能达到的同步时长。"
related_posts:
  - "/posts/trajectory/toppra"
  - "/posts/robotics/control/robot-filters"
math: true
---

机械臂还在向前运动，目标突然改到了身后。要先减速再折返，怎样安排每一刻的位置和速度，让加速度也平稳地变化？

<!-- reading-guide -->

## 先分清输入是什么

Ruckig 从当前与目标的 **位置、速度、加速度** 出发，在速度、加速度和 jerk 限制下生成状态到状态轨迹。它不自动规划避障路径，也不保证末端沿笛卡尔直线运动。已有必须严格跟随的关节路径时，应先阅读 [TOPP-RA 的时间参数化]({{< relref "/posts/trajectory/toppra" >}})。

想看曲线如何变化，可以先试[行程与限速实验](#step1-lab)。想理解同步时长为什么突然跳变，可以直接看[倒车算例](#step1-gap)。调试程序时可对照[逐周期更新](#一个函数验证一轴与七轴)和[离线计算](#step1-check)。

本文只使用本地状态到状态接口，不设置中间路径点。Community 与 Pro 的中间点、跟踪等功能不同；使用前查看[官方教程的版本与实时性说明](https://docs.ruckig.com/tutorial.html)，不要把可能使用远端服务的功能直接放进控制周期。

## 安装与单位

```bash
python -m pip install "ruckig==0.19.4" numpy matplotlib
```

本文脚本在 Ruckig Community 0.19.4 上验证；官网文档和商业版功能可能对应其他版本，复现时先打印 `ruckig.__version__`。旋转关节采用 rad、rad/s、rad/s²、rad/s³，时间采用秒。移动关节应对应使用米。下面的限制只是教学值，不是任何实机的安全配置。

| 输入 | 作用 |
| --- | --- |
| current / target position、velocity、acceleration | 完整边界状态；目标速度不一定为零 |
| max_velocity、max_acceleration、max_jerk | 各轴运动学上限，不包含力矩、碰撞和位置限位 |
| delta_time | `update` 的离散周期，不等于求出的总时长 |
| synchronization | 轴间时间/相位同步策略，不能据此推断末端路径形状 |

### jerk 限制的是加速度改变有多快

速度是位置的变化率，加速度是速度的变化率，jerk 则是加速度的变化率。以转动关节为例，若一个 10 ms 周期内加速度从 0 变为 1 rad/s²，该区间平均 jerk 为 $1/0.01=100$ rad/s³；加速度本身不大，并不代表加速度变化温和。

若 jerk 上限仅为 10 rad/s³，从 0 提升到 1 rad/s² 至少要 0.1 s。假定这段始终使用正的最大 jerk、初速度为零，则加速度线性上升，速度增加 0.05 rad/s，位置增加约 0.001667 rad。这只是一个加速阶段，还不是满足指定终点的完整轨迹；完整轨迹要继续安排加速、巡航、减速等适用阶段。

因此 `max_jerk` 不是让曲线“看起来圆滑”的绘图选项，而是约束可执行状态随时间变化的方式。单位中的三次方也不能省略：把控制周期从秒误当成毫秒，差分估计会出现数量级错误。

## 三阶位置 Step 1 怎样求最短时间？

一根直线轴从静止出发，到终点再次静止。设速度上限为 2 m/s，加速度范围为 $[-1,1]$ m/s²，jerk 的绝对值不超过 2 m/s³。把行程从 8 m 缩短到 3 m，再缩到 0.256 m，最快的走法会发生两次变化。

| 行程 | 匀速段 | 两侧恒加速度段 | 峰值速度 | 最短时间 |
| --- | --- | --- | ---: | ---: |
| 8 m | 1.5 s | 各 1.5 s | 2 m/s | 6.5 s |
| 3 m | 无 | 各 1 s | 1.5 m/s | 4 s |
| 0.256 m | 无 | 无 | 0.32 m/s | 1.6 s |

决定分支的关键是**哪些限制能达到并维持一段时间**。匀速时速度已知，剩余位移决定匀速时间。没有匀速段时，连中间速度也要解出来。行程再短，加速度可能还没升到上限就得开始回落。

[PositionThirdOrderStep1](https://github.com/pantor/ruckig/blob/v0.19.4/src/ruckig/position_third_step1.cpp) 对每一轴分别求解，保存最短时间和不能到达的时间区间。各轴选好共同的到达时间后，Step 2 再为需要调整的轴求定时轨迹。

读源码时可以先认三个标签。`ACC0` 和 `ACC1` 分别指前后两侧的加速度限制，`VEL` 指速度限制，`NONE` 表示不预设上述平台。数字 0、1 表示轨迹的两侧，和轴号无关。

1. **能保持速度上限吗？** 可以的话，剩下要算的是匀速时间 $t_3$。对应函数是 `time_all_vel`。
2. **没有匀速段，两侧都能保持一段极限加速度吗？** 如果能，就求中间速度 $W$。对应函数是 `time_acc0_acc1`。
3. **至多只有一侧能保持极限加速度呢？** 在没有匀速段的前提下，改求某段斜坡的时长。对应函数是 `time_all_none_acc0_acc1`。

下文依次求解匀速时间、中间速度和斜坡时长。实际搜索还要看目标速度和加速度是否为零，具体顺序见[多轴同步算例](#step1-block)。

### 从一段恒定 jerk 算到七段

记起点为 $(p_0,v_0,a_0)$，终点为 $(p_f,v_f,a_f)$，位移 $d=p_f-p_0$。若求解器先做了制动修正，这里的起点取修正结束时的状态，计算总时长时还要加上制动时间。

第 $i$ 段从 $(p_i,v_i,a_i)$ 出发，持续 $t_i$ 秒。把 $\dot a=j_i$、$\dot v=a$、$\dot p=v$ 依次积分，在段内任意时刻 $0\le\tau\le t_i$ 有

$$
\begin{aligned}
a(\tau)&=a_i+j_i\tau,\\
v(\tau)&=v_i+a_i\tau+\tfrac12j_i\tau^2,\\
p(\tau)&=p_i+v_i\tau+\tfrac12a_i\tau^2
          +\tfrac16j_i\tau^3.
\end{aligned}
$$

代入 $\tau=t_i$ 就得到下一段的起点。这样拼接时位置、速度和加速度都连续，jerk 可以在分界处跳变。下文按正向搜索记 $J>0$，加速度上、下限分别为 $A>0$、$B<0$，速度上限为 $V>0$。反向搜索交换方向相关的上下限，并改变 jerk 的符号。

`UDDU` 表示四次加速度斜坡依次上升、下降、下降、上升。斜坡之间可以保持加速度不变，于是有七个时间槽，编号与 `Profile.t` 一致。把七个时段的 jerk 按照 $j_0$ 到 $j_6$ 的顺序排成一行，记为 $\mathbf j$。

$$
\begin{gathered}
\mathbf j=(J,0,-J,0,-J,0,J),\\
T=\sum_{i=0}^{6}t_i,\qquad t_i\ge0.
\end{gathered}
$$

<figure class="article-figure" id="fig-ruckig-seven">
{{< post-image src="assets/step1-seven.png" alt="8 米行程的七段 jerk、加速度、速度和位置曲线，2.5 秒到 4 秒保持每秒 2 米" >}}
<figcaption><span class="article-figure__number">图 1</span><span class="article-figure__text">沿竖线读同一时刻的四个量。三个浅色区间的 jerk 都为零，只有中间一段的加速度也为零。速度曲线下的三块面积相加恰好是 8 m。</span></figcaption>
</figure>

### 8 米：已知限速，求匀速时间

先假定三个平台都存在，即 `ACC0_ACC1_VEL`。加速度从 $a_0$ 升到 $A$，再回到零，后半程从零降到 $B$，最后回到 $a_f$。四段斜坡的时间直接由高度差除以斜率得到。

$$
\begin{aligned}
t_0&=(A-a_0)/J,\\
t_2&=A/J,\\
t_4&=-B/J,\\
t_6&=(a_f-B)/J.
\end{aligned}
$$

速度增量等于加速度曲线的有向面积。前两条斜坡合计贡献 $(2A^2-a_0^2)/(2J)$，后两条合计贡献 $(a_f^2-2B^2)/(2J)$。扣掉这些面积，剩余部分由两个矩形补齐。

$$
\begin{aligned}
t_1&=\frac{V-v_0}{A}-\frac{2A^2-a_0^2}{2JA},\\
t_5&=\frac{v_f-V}{B}-\frac{a_f^2-2B^2}{2JB}.
\end{aligned}
$$

用分段积分算出前、后三段的位移 $D_L,D_R$。中间保持速度 $V$，所以

$$
\begin{aligned}
d&=D_L+Vt_3+D_R\\
t_3&=\frac{d-D_L-D_R}{V}.
\end{aligned}
$$

[图 1](#fig-ruckig-seven) 中四条斜坡各用 0.5 s，两个加速度平台各用 1.5 s。加速部分关于中点对称，平均速度为 1 m/s，走了 2.5 m。减速部分也走了 2.5 m，于是 $t_3=(8-5)/2=1.5$ s。**5 m 恰好是这组静止边界下能达到限速的最短行程。**

如果算出 $t_1<0$，说明第一侧用斜坡就已超过所需速度增量。令 $t_1=0$，把第一侧峰值加速度改成未知数 $x$。第二侧同理，用 $y$ 表示谷值。由两个三角形或梯形的面积可得

$$
\begin{aligned}
V-v_0&=\frac{2x^2-a_0^2}{2J},\\
x&=\sqrt{J(V-v_0)+a_0^2/2},\\
v_f-V&=\frac{a_f^2-2y^2}{2J},\\
y&=-\sqrt{J(V-v_f)+a_f^2/2}.
\end{aligned}
$$

只去掉第一侧平台得到 `ACC1_VEL`，只去掉第二侧得到 `ACC0_VEL`，两侧都去掉得到 `VEL`。每次都要重算斜坡时间和两侧位移。若 $t_3<0$，该候选无法满足位移，简单地把负时间截成零会错过终点。

同样取 $V=2$ m/s，改走 6 m。把一端的速度设为 1.875 m/s，那一侧只差 0.125 m/s 就碰到限速，所需峰值加速度为 $\sqrt{2\times0.125}=0.5$ m/s²。两条斜坡各用 0.25 s，走过 $(1.875+2)\times0.5/2=0.96875$ m。另一端若为静止，仍需 2.5 m。这就能手算出其余三种限速分支。

| 起速 → 终速（m/s） | 保留的平台 | 匀速时间（s） |
| --- | --- | ---: |
| 1.875 → 0 | `ACC1_VEL` | 1.265625 |
| 0 → 1.875 | `ACC0_VEL` | 1.265625 |
| 1.875 → 1.875 | `VEL` | 2.03125 |

### 3 米：没有匀速段，求中间速度

现在 $t_3=0$。若两边仍能保持极限加速度，就得到 `ACC0_ACC1`。记加速度经过零时的速度为 $W$，用它替换上式中的 $V$。对于本例的对称限制和静止边界，四个斜坡仍各为 0.5 s，两个平台各为 $W/A-A/J$。单侧耗时 $W/A+A/J$，平均速度为 $W/2$，所以

$$
\begin{aligned}
d&=2\cdot\frac W2\left(\frac WA+\frac AJ\right)\\
&=\frac{W^2}{A}+\frac{AW}{J}.
\end{aligned}
$$

代入 SI 单位下的数值，$W^2+0.5W=3$，两根为 $1.5$ 和 $-2$。负根会给出负的平台时间。正根对应 $t_1=t_5=1$ s，总时长 4 s。继续缩短行程，直到 $W=A^2/J=0.5$ m/s 时，两个平台恰好同时消失，此时 $d=2A^3/J^2=0.5$ m。

初末速度非零时，不能按根的正负筛选。设两端速度同为 $u$，两端加速度仍为零，且 $B=-A$。单侧速度增量变为 $W-u$，平均速度变为 $(u+W)/2$。记单侧时长为 $h$。两侧时长相同，把平均速度乘以 $2h$ 就得到位移。

$$
\begin{aligned}
h&=\frac{W-u}{A}+\frac AJ,\\
D(W)&=(u+W)h.
\end{aligned}
$$

取 $u=-1.5$ m/s，目标位移为 $-2.8125$ m。代入后 $D(W)=W^2+0.5W-3$，解得 $W=-0.75$ 或 $0.25$ m/s。两根分别给出 0.25 s 和 1.25 s 的单侧平台，**两条轨迹都成立**。前者一直倒车，后者中途短暂向前。下面会看到，这两个解正好决定了另一根轴能否在 4 s 时与它同步。

<details>
<summary>初末加速度不同、两侧限制不对称时，为什么仍是二次方程？</summary>

保留两个加速度平台，取 $t_3=0$。四条斜坡时间由边界加速度确定，只有 $t_1,t_5$ 随 $W$ 改变。记 $v_2$ 为第一侧平台结束的速度，$v_5$ 为第二侧平台开始的速度。由加速度三角形的面积得

$$
\begin{aligned}
v_2&=W-\frac{A^2}{2J}\\
v_5&=W-\frac{B^2}{2J}.
\end{aligned}
$$

第一侧平台开始的 $v_1$ 和第二侧平台结束的 $v_6$ 都是常量。把两个平台的位移写成速度平方差除以两倍加速度，再加上两条内侧斜坡中随 $W$ 改变的位移，有

$$
\begin{aligned}
D(W)&=\frac{v_2^2-v_1^2}{2A}+v_2\,\frac AJ\\
&\quad+\frac{v_6^2-v_5^2}{2B}-W\,\frac BJ\\
&\quad+C_0.
\end{aligned}
$$

$C_0$ 收集与 $W$ 无关的项。展开并配方，可把整条抛物线写成

$$
\begin{aligned}
k&=\tfrac12(1/A-1/B),\\
W_c&=\frac{AB}{2J},\\
D(W)&=D(W_c)+k(W-W_c)^2.
\end{aligned}
$$

$D(W_c)$ 是抛物线顶点的函数值。即使这个顶点对应的平台时间为负，配方仍然成立。要找到位移为 $d$ 的解，可以想象在高度 $d$ 处画一条水平线。

当 $d\ge D(W_c)$ 时，交点到对称轴的水平距离为

$$
h_1=\sqrt{\frac{d-D(W_c)}{k}}.
$$

所以候选速度为 $W_c\pm h_1$。若水平线恰好经过顶点，两根重合。把 $W_c$ 代入两侧平台时间公式，分别记结果为 $h_2,h_3$。再代入候选速度，得到

$$
\begin{aligned}
t_1&=h_2\pm h_1/A\\
t_5&=h_3\mp h_1/B.
\end{aligned}
$$

这就是 `time_acc0_acc1` 里 `h1`、`h2`、`h3` 的几何含义。开方后的 `h1` 是速度差，另外两个量才是时间。倒车例中 $W_c=-0.25$ m/s，$h_1=0.5$ m/s，两个解恰好分居顶点两侧。

**非零加速度算例。** 设起点速度、加速度分别为 0 m/s、0.5 m/s²，终点要求 0.125 m/s、−0.5 m/s²。保持 $V=2$、$J=2$、$A=1$，将下限改为 $B=-1.5$，取 $d=577/192$ m。从速度面积求出两个平台时间，再代入位移式。按 SI 单位化简得

$$
\begin{aligned}
t_1&=W-7/16,\\
t_5&=(W-19/16)/1.5,\\
D(W)&=\frac56\left(W+\frac38\right)^2-\frac{63}{512}.
\end{aligned}
$$

两根是 $25/16$ 和 $-37/16$。后者会给出负的平台时间。前者对应的七个时长（秒）为

$$
\begin{aligned}
(t_0,t_1,t_2)&=(0.25,1.125,0.5),\\
t_3&=0,\\
(t_4,t_5,t_6)&=(0.75,0.25,0.5).
\end{aligned}
$$

总时长为 3.375 s。用 `ruckig_step1.py --case MIXED` 可以逐行复算。到第 2 段末，速度为 1.5625 m/s、加速度为零；第 4 段末已达到 −1.5 m/s²；最后一段只需回升到 −0.5 m/s²。若把末段误写成回到零，终点速度和位置也会跟着改变。

</details>

### 0.256 米：为什么会出现四次方程？

当 $t_3=0$ 时，第 2、4 段的 jerk 都是 $-J$，可以合并为一段，时长记作 $t$，存入 $t_2$，令 $t_4=0$。此时加速度可能在段内穿过零。若两个加速度平台也消失，就得到 `NONE`，只剩下 $+J,-J,+J$ 三段。

设中间段从加速度 $x$ 降到 $y$。由斜率得到 $x-y=Jt$，三段加速度的有向面积给出

$$
\begin{aligned}
v_f-v_0&=\frac{x^2-a_0^2}{2J}+\frac{x^2-y^2}{2J}\\
&\quad+\frac{a_f^2-y^2}{2J},\\
H&=v_f-v_0+\frac{a_0^2-a_f^2}{2J}\\
&=\frac{x^2-y^2}{J}.
\end{aligned}
$$

当 $t>0$ 时，用平方差得到 $x+y=H/t$。把和与差联立，再将加速度换成时间，

$$
\begin{aligned}
t_0&=\frac t2+\frac{H}{2Jt}-\frac{a_0}{J},\\
t_6&=\frac t2-\frac{H}{2Jt}+\frac{a_f}{J}.
\end{aligned}
$$

现在只剩位移条件。把三段时间依次代回位置积分，按 $t$ 的次数整理，得到

$$
\begin{aligned}
D_N(t)&=\frac J4t^3+Ct+K-\frac{H^2}{4Jt},\\
C&=v_0+v_f-\frac{a_0^2+a_f^2}{2J},\\
K&=\frac{a_0^3-a_f^3}{3J^2}\\
&\quad+\frac{a_fv_f-a_0v_0}{J}.
\end{aligned}
$$

将 $D_N(t)-d=0$ 乘以 $4t/J$ 消去分母，就得到首一四次方程

$$
t^4+\frac{4C}{J}t^2+\frac{4(K-d)}{J}t=\frac{H^2}{J^2}.
$$

本例从静止到静止，$H=C=K=0$。消去零根后，$d=Jt^3/4$，所以 $t=\sqrt[3]{4d/J}=0.8$ s。两侧各用 0.4 s，总时长是 **1.6 s**。峰值加速度为 $Jt/2=0.8$ m/s²，峰值速度为 $Jt^2/4=0.32$ m/s，两者都低于限制。乘以 $t$ 得到的零根无法产生所需位移。

<figure class="article-figure" id="fig-ruckig-newton">
{{< post-image src="assets/step1-newton.png" alt="短行程加速度在正负 0.8 之间切换，位移残差曲线在 0.8 秒过零，0.9 秒处切线在约 0.8107 秒过零" >}}
<figcaption><span class="article-figure__number">图 2</span><span class="article-figure__text">上图横轴是运动时钟，下图横轴是待求的中段时长。上图从 0.4 s 到 1.2 s 的整条下降斜坡，对应下图的根 0.8 s。</span></figcaption>
</figure>

## 静止到静止，如何直接算出最短时间？

把前面三个行程放回同一个问题。设 $d>0$、$B=-A$，两端的速度与加速度均为零。记单侧加速过程的斜坡时长为 $r$，恒加速度时长为 $b$，中间匀速时间为 $c$。从加速度图读出峰值速度 $W$，从速度图读出位移 $d$：

$$
\begin{aligned}
W&=Jr(r+b),\\
h&=2r+b,\\
d&=W(h+c),\\
T&=2h+c.
\end{aligned}
$$

这里 $h$ 是加速一侧的总时长。加速和减速各走 $Wh/2$。于是只要知道峰值速度，就能反算其余时间。

**第一步，试着跑到限速。** 要达到某个速度 $w>0$，先看能否把加速度升到 $A$。把分界速度记作 $w_A=A^2/J$。当 $w=w_A$ 时，三角形恰好顶到上限。两种形状给出同一条连续的时间函数：

$$
\begin{gathered}
h(w)=2\sqrt{w/J}\quad(w\le w_A),\\
h(w)=w/A+A/J\quad(w>w_A).
\end{gathered}
$$

因此刚好触及限速所需的行程是 $d_V=Vh(V)$。若 $d\ge d_V$，取 $W=V$，剩余行程留给匀速段，$c=(d-d_V)/V$。等号处只有一个时刻达到限速。

**第二步，行程不够时反求峰值。** 令 $c=0$，解 $d=Wh(W)$。用 $d_A=2A^3/J^2$ 表示刚好触及加速度上限所需的行程，得到

$$
\begin{gathered}
S=\sqrt{w_A^2+4Ad},\\
W=\begin{cases}
\sqrt[3]{Jd^2/4},&d\le d_A,\\[4pt]
\dfrac{S-w_A}{2},&d>d_A.
\end{cases}
\end{gathered}
$$

已知 $W$，就可以还原每条斜坡和每个加速度平台的宽度。

$$
\begin{aligned}
r&=\min\left(A/J,\sqrt{W/J}\right),\\
b&=h(W)-2r.
\end{aligned}
$$

当 $b=c=0$ 时，中间两段负 jerk 相连，源码把它们合成 $t_2=2r$，令 $t_4=0$。与[图 1](#fig-ruckig-seven) 对照时，要区分**时间槽的存法**和**加速度曲线的形状**。

### 改变行程和限速，观察平台怎样消失 {#step1-lab}

<div class="blog-experiment" id="try-ruckig" tabindex="-1">

{{< ruckig-step1 >}}

</div>

试着把限速降至 0.32 m/s。此时 $h(V)=0.8$ s，跑到限速再回到静止只需 0.256 m。即使继续加长行程，也只会增加匀速时间，加速度峰值一直是 0.8 m/s²。可见 $d_A$ 只有在限速允许达到相应速度时，才是实际的分界点。

<details>
<summary>为什么这组分段时间已经最短？</summary>

固定总时长 $T$，先求这段时间内最远能走多少。任何一条满足静止边界的速度曲线 $v(s)$，都可以与 $v(T-s)$ 取平均。对称的加速度和 jerk 限制在取平均后仍成立，速度曲线下的面积也没有变化。因此只需考虑速度关于中点对称的轨迹，半程结束时加速度必为零。

设 $L=T/2$。前半程加速度受三道上界约束：从零出发最多升到 $Js$，任何时刻不超过 $A$，还得来得及在 $L$ 时回到零。因此

$$
\begin{gathered}
0\le s\le L,\\
a(s)\le\min\{Js,A,J(L-s)\}.
\end{gathered}
$$

如果沿这条上界积分还没超过 $V$，它就逐点给出了最大的速度。若会超速，改用时长 $h(V)$ 的加速段，随后保持 $V$。为什么别的轨迹不能在到达 $V$ 前多走一点？

在最后一条下降斜坡之前，这组解已经用尽可用加速度。下降斜坡上，设别的速度减去该解为 $g(s)$，则 $g''(s)=j(s)+J\ge0$。斜坡左端有 $g\le0$，右端受限速约束也有 $g\le0$。凸函数不高于两端连线，所以整条斜坡上 $g\le0$。进入匀速段后同样无法超过 $V$。

将前半程镜像，就得到了固定 $T$ 下的最大位移。它随时间严格增加，因此反过来解出给定位移的时间就是最短时间。这个证明用到了静止边界和对称加速度限制，不能直接套到任意终态。

</details>

## 只剩一侧平台时，时间变量怎么选？

若边界不对称，两个平台通常不会同时消失。保留一侧平台后，先由加速度确定斜坡，再用速度差求平台宽度。下面两式中的 $t$ 对应不同的数组下标。

- **ACC0** 保留第一侧平台，取 $t=t_2$。此时 $x=A$、$y=A-Jt$，速度面积多出 $At_1$。解 $H=(x^2-y^2)/J+At_1$ 得

$$
\begin{aligned}
t_0&=(A-a_0)/J,\\
t_1&=H/A-2t+Jt^2/A,\\
t_6&=t+(a_f-A)/J.
\end{aligned}
$$

- **ACC1** 保留第二侧平台，取 $t=t_0$。此时 $x=a_0+Jt$、$y=B$，速度面积多出 $Bt_5$。同理可得

$$
\begin{aligned}
t_2&=t+(a_0-B)/J,\\
t_5&=\frac{H}{B}-\frac{(a_0+Jt)^2-B^2}{JB},\\
t_6&=(a_f-B)/J.
\end{aligned}
$$

两种情况下平台宽度都是 $t$ 的二次式，恒加速度段的位移含有平台宽度的平方，展开后仍需求解四次方程。三个分支都由 `time_all_none_acc0_acc1` 处理，未列出的时间槽为零。

用同一段 **1.4453125 m** 的行程做一次对照。两端加速度为零，速度从 0 变到 1 m/s 时，取 $A=1,J=2$，得到 $t_1=1-2t+2t^2$、$t_6=t-0.5$。把各段宽度代回位置积分，得到下面第一行。再交换起止速度，用 $B=-1$ 和第二组时间式得到第二行。各量按 SI 单位代入。

$$
\begin{aligned}
D_0(t)&=2t^4-2t^3+2.5t^2\\
&\quad+0.25,\\
D_1(t)&=2t^4+2t^3+2.5t^2\\
&\quad+2t+0.75.
\end{aligned}
$$

令 $D_0(t)=d$ 得 $t_2=0.75$ s，令 $D_1(t)=d$ 得 $t_0=0.25$ s。下表按程序下标从 0 到 6 列出各段的持续时间，单位为秒。例如时间槽 2 对应 $t_2$。数值为 0 表示该段没有持续时间。

| 时间槽 | ACC0（秒） | ACC1（秒） |
| --- | ---: | ---: |
| 0 | 0.5 | 0.25 |
| 1 | **0.625** | 0 |
| 2 | 0.75 | 0.75 |
| 3 | 0 | 0 |
| 4 | 0 | 0 |
| 5 | 0 | **0.625** |
| 6 | 0.25 | 0.5 |
{.table-compact .table-numeric}

<figure class="article-figure" id="fig-ruckig-asymmetric">
{{< post-image src="assets/step1-asymmetric.png" alt="单侧加速度平台的两条轨迹，第一条先保持正加速度，第二条后保持负加速度。速度曲线关于总时长中点互为镜像" >}}
<figcaption><span class="article-figure__number">图 3</span><span class="article-figure__text">交换起止速度后，蓝色实线与橙色虚线的速度曲线左右翻转，加速度还要变号。两次运动都用 2.125 s，平台都宽 0.625 s。</span></figcaption>
</figure>

这里可以用镜像关系检验推导。若第一条轨迹是 $p(t)$，从零出发，第二条就可以写成 $\tilde p(t)=d-p(T-t)$。求导得到 $\tilde v(t)=v(T-t)$、$\tilde a(t)=-a(T-t)$。两条轨迹的速度峰值都是 1.125 m/s，比两个端点速度都大。

### 从实根到可执行的分段时间 {#step1-extrema}

`solve_quart_monic` 给出候选根。以 `NONE` 为例，$t_0+t_6\ge 0$ 和 $x-y\le A-B$ 要求

$$
\frac{a_0-a_f}{J}\le t\le\frac{A-B}{J}.
$$

这个范围只筛掉一部分根。还要还原每段时间，分别检查非负性。通过范围检查后，可以用原始位移残差 $F(t)=D_N(t)-d$ 做 Newton 修正，避免把消分母后的多项式误差直接当成米数。

$$
\begin{aligned}
F'(t)&=\frac{3Jt^2}{4}+C+\frac{H^2}{4Jt^2},\\
t_{\rm new}&=t-\frac{F(t)}{F'(t)}.
\end{aligned}
$$

[图 2](#fig-ruckig-newton) 刻意从 $t=0.9$ s 开始画切线。此时 $F(t)=0.5t^3-0.256=0.1085$ m，$F'(t)=1.215$ m/s，一步后得到 $0.9-0.1085/1.215\approx0.8107$ s。这个起点用来展示误差怎样缩小。0.19.4 中 `NONE` 和 `ACC0` 对通过筛选且大于机器精度的根做一次修正，`ACC1` 还会根据剩余误差追加修正，最多三次。

<details>
<summary>四次方程怎么拆成两个二次方程？</summary>

[roots.hpp](https://github.com/pantor/ruckig/blob/v0.19.4/include/ruckig/roots.hpp) 中的 `solve_quart_monic` 接收最高次系数已经归一的多项式。记另外四个系数为 $\alpha,\beta,\gamma,\delta$，尝试分解

$$
\begin{gathered}
P(t)=t^4+\alpha t^3+\beta t^2+\gamma t+\delta\\
=(t^2+p_1t+q_1)(t^2+p_2t+q_2).
\end{gathered}
$$

设 $z=q_1+q_2$，比较系数有 $p_1+p_2=\alpha$、$p_1p_2=\beta-z$、$q_1q_2=\delta$ 和 $p_1q_2+p_2q_1=\gamma$。利用 $(p_1-p_2)(q_1-q_2)=\alpha z-2\gamma$，两边平方得到

$$
\begin{gathered}
(\alpha^2-4\beta+4z)(z^2-4\delta)\\
=(\alpha z-2\gamma)^2.
\end{gathered}
$$

这是关于 $z$ 的三次方程。取合适的实根，先用和与积还原 $q_1,q_2$，再解出 $p_1,p_2$，最后分别解两个二次方程。当 $q_1=q_2$ 时，直接由 $p_1+p_2$ 和 $p_1p_2$ 恢复它们，避免除以零。[图 2](#fig-ruckig-newton) 的 $t^4-0.512t=0$ 还可以直接提取公因子 $t$，再开立方。

</details>

最后，[Profile::check](https://github.com/pantor/ruckig/blob/v0.19.4/include/ruckig/profile.hpp) 逐段积分，核对时间非负、平台条件、运动限制和末端的 $p,v,a$。尤其要检查**段内的速度极值**。若 $j_i\ne0$ 且 $0<-a_i/j_i<t_i$，还要检查

$$
\begin{aligned}
\tau_*&=-a_i/j_i\\
v(\tau_*)&=v_i-\frac{a_i^2}{2j_i}.
\end{aligned}
$$

例如[图 2](#fig-ruckig-newton) 中间段两端的速度都是 0.16 m/s，只看端点会漏掉中间的 0.32 m/s。

## 数值退化时还可以尝试哪些形状？

一般分支没有找到合法候选时，`get_profile` 再按下表的顺序尝试正反两个方向。函数名中的 `two_step` 并不限定轨迹恰有两段。这些函数固定部分时间或切换状态，减少待求变量，仍须校验完整终态。

| 函数 | 直接确定的条件 |
| --- | --- |
| `time_none_two_step` | 只保留两条斜坡，或一条斜坡直接到达 $a_f$ |
| `time_acc0_two_step` | 先保持 $a_0$、固定或反求平台高度，或固定跨越两侧极限的斜坡时间 |
| `time_vel_two_step` | 选用正或负 jerk 把 $a_0$ 拉回零，再接匀速和末端斜坡 |
| `time_acc1_vel_two_step` | 省去第一侧上升和平台，直接回到零加速度，保留匀速和第二侧平台 |

<details>
<summary>一个退化算例：只用两段 jerk，怎样判断是否已经到达？</summary>

只保留 $+J$ 和 $-J$ 两段，设切换处的加速度为 $x$。由加速度面积可知

$$
v_f-v_0=\frac{2x^2-a_0^2-a_f^2}{2J}.
$$

在正向分支求出峰值和两段时间：

$$
\begin{aligned}
\Delta v&=v_f-v_0,\\
x&=\sqrt{J\Delta v+\tfrac12(a_0^2+a_f^2)},\\
t_0&=(x-a_0)/J,\\
t_2&=(x-a_f)/J.
\end{aligned}
$$

此时已经没有自由变量，位移由积分唯一确定。

例如从静止加速到 0.5 m/s，$a_f=0$，仍取 $J=2$ m/s³。算得 $x=1$ m/s²，两段各 0.5 s，总位移正好 0.25 m。若目标改为 0.26 m，速度和加速度仍吻合，但这条候选必须舍弃。其他分支也可能算出同一组分段时间，仅凭曲线形状不能断定执行了哪一个函数。

</details>

还有一种情况在一般搜索之前就会处理。若 $J$ 或某一侧加速度限值为零，0.19.4 走 `time_all_single_step`，检查恒加速度运动。此时要求 $a_f=a_0$，并同时满足

$$
\begin{aligned}
d&=v_0T+\tfrac12a_0T^2\\
v_f&=v_0+a_0T.
\end{aligned}
$$

将 jerk 上限设为零，取 $v_0=-1$ m/s、$a_0=1$ m/s²、$d=-0.375$ m。位置方程给出 0.5 s 和 1.5 s，速度却分别为 $-0.5$ 和 $+0.5$ m/s。指定终点速度就能区分去程和回程。若 $a_0=0$，则按匀速关系求解，静止时只能保持原位。

## 为什么两轴各自最快只要 1.678 秒和 4 秒，同步却要 4.5 秒？ {#step1-block}

回到倒车算例。轴 1 从 0 走到 $-2.8125$ m，两端速度均为 $-1.5$ m/s。轴 2 从静止走到 3 m 后停下。两轴的初末加速度均为零，限制与[图 1](#fig-ruckig-seven) 相同。

0.19.4 的 `get_profile` 对两轴采用不同的搜索顺序：

- **轴 2 的终点静止。** 到达后可以原地等待。常规非零限制下，先沿位移方向依次试限速分支、至多一个加速度平台的分支、双加速度平台分支，必要时再反向搜索。找到合法解即可提前返回。
- **轴 1 的终点仍在倒车。** 停在终点等待会改变速度。先在两个方向求至多一个加速度平台的候选，再分别求双加速度平台和限速候选，保留多个解来确定时长边界。这里的正反方向指第一段 jerk 的符号，不能据此判断全程速度的方向。

<figure class="article-figure" id="fig-ruckig-block">
{{< post-image src="assets/step1-block.png" alt="位移抛物线与目标相交于负 0.75 和正 0.25，两条速度曲线分别持续 2.5 和 4.5 秒。轴 2 最早的 4 秒落在轴 1 的不可行区间" >}}
<figcaption><span class="article-figure__number">图 4</span><span class="article-figure__text">上图的两个交点对应中图的两条速度曲线。下图实线表示可选时长，轴 1 在 2.5 s 和 4.5 s 都能到达，但中间的开区间不可行。</span></figcaption>
</figure>

### 直接算出不可行区间 {#step1-gap}

为什么两条曲线之间没有第三条用时 4 s 的解？可以先不看求根器，直接问：**给定 4 s，轴 1 最多能把倒车距离缩短多少？**

把速度写成 $v(s)=u+w(s)$，其中 $u=-1.5$ m/s。匀速倒车贡献 $uT$，相对速度 $w$ 的初末值均为零，初末加速度也为零。因此上面证明过的静止到静止位移上界，恰好可以用来计算这项修正。

在 $2.5\le T\le4.5$ s 内，半程时长足够保持一段最大加速度，把相对速度峰值 $A(T/2-A/J)$ 记为 $W_r$。最大值为 1.75 m/s，加回 $u$ 后仍未碰到正向限速。两半程的相对位移之和等于峰值乘以半程时长。把它加到匀速倒车的位移上，得到这段时间内最大的有向位移。再减去目标位移 $d$，看看还差多少，记为 $e(T)$。

$$
\begin{aligned}
W_r&=A(T/2-A/J),\\
D_{\max}(T)&=uT+W_rT/2\\
&=T^2/4-1.75T,\\
e(T)&=D_{\max}(T)-d\\
&=\frac{(T-2.5)(T-4.5)}4.
\end{aligned}
$$

在两个根之间，$e(T)$ 为负，连**最大的有向位移**都小于 $-2.8125$ m。以 $T=4$ s 为例，若匀速倒车会走 $-6$ m，尽力向前修正也只能补回 3 m，仍然多退了 0.1875 m。两个根处恰好能达到目标，对应[图 4](#fig-ruckig-block) 的两条速度曲线。

再看最短时间。向反方向用尽 jerk 时，两侧加速度都是三角形，峰值相对速率为 $JT^2/16$，额外倒车距离为 $JT^3/32$。因此在本例的短时区间 $0\le T\le 2$ s 内，

$$
D_{\min}(T)=-1.5T-\frac{T^3}{16}.
$$

解 $D_{\min}(T)=-2.8125$ 得 $T\approx1.678101$ s。此时速度最低约为 $-1.852$ m/s，加速度幅值约为 0.839 m/s²，均在限制内。这也解释了为什么只求前面两个平台解会漏掉最快的那条轨迹。

### 从单轴 Block 选出共同时间

把这三个边界按时长排列，依次为 $1.6781,2.5,4.5$ s。[Block](https://github.com/pantor/ruckig/blob/v0.19.4/include/ruckig/block.hpp) 保存最短时长以及后两个边界夹出的不可行区间。一般情况下，每轴最多有两个这样的区间。

记第 $i$ 轴最短时间为 $T_{i,\min}$，不可行区间的并集为 $\mathcal B_i$。在连续时间、没有额外最小时长要求时，同步要找的是

$$
\begin{gathered}
L=\max_i T_{i,\min},\qquad\mathcal B=\bigcup_i\mathcal B_i,\\
T_*=\min\{T\ge L\mid T\notin\mathcal B\}.
\end{gathered}
$$

先试 4 s，它落在轴 1 的 $(2.5,4.5)$ 内。跳到右端点 4.5 s，两轴都可行。Step 2 让轴 2 用足 4.5 s，轴 1 则采用[图 4](#fig-ruckig-block) 中短暂向前的那条轨迹。**若任务禁止途中换向，还需要单独检查速度符号。**

单独规划轴 1 时，`minimum_duration` 也只是时长下界。设为 2.5 s 可以恰好用 2.5 s；设为 2.500001 s 时，下一次可行的到达时间已经是 4.5 s。若使用离散时长，求解器还要将候选时长向上对齐控制周期，并重新检查是否落进任意一轴的不可行区间。

### 逐段检查 12 组算例

下载 [ruckig_step1.py](ruckig_step1.py)。前两条命令只需 Python 3.10 或更高版本，最后一条需要安装 Ruckig 0.19.4。

```bash
python -B ruckig_step1.py --case ACC0
python -B ruckig_step1.py --check
python -B ruckig_step1.py --check --ruckig
```

- `--case ACC0` 逐段打印时长、累计时间和段末状态。改成 `ACC1`，对照[图 3](#fig-ruckig-asymmetric)，检查为什么速度镜像后加速度还要变号。
- `--check` 用分数精确积分，检查 8 种常规分支、低限速、两条倒车轨迹和非零加速度算例。它还逐项比较正文的位移多项式与分段积分。对静止算例则在总时间上做二分搜索，用固定时间内的最大位移反查最短时间。
- `--ruckig` 另外核对求解器的分段时长、切换点和段内速度极值，并检查单轴时长下界与双轴同步结果。

这组检查可以验证给出的轨迹满足边界和运动限制。仅将时长代回积分，不能证明任意初末状态下已经找全所有更短的解。

若要重绘图 1 至图 5，把 [plot_ruckig_step1.py](plot_ruckig_step1.py) 与 `ruckig_step1.py` 放在同一目录。绘图需要 NumPy、Matplotlib 和支持中文的字体。图 1 至图 4 使用经过逐段积分核对的时长，图 5 直接绘制速度与加速度的边界。

```bash
python -B plot_ruckig_step1.py --output-dir figures
```

## 一个函数验证一轴与七轴

保存为 `check_ruckig.py`。脚本在仿真中传递预测状态，不连接设备；包含精确终点、速度/加速度上限和采样区间平均 jerk 检查。

```python
import numpy as np
import ruckig


def simulate(target, dt=0.01):
    target = np.asarray(target, dtype=float)
    if target.ndim != 1 or target.size == 0 or not np.isfinite(target).all():
        raise ValueError("target must be a nonempty finite vector")
    if not np.isfinite(dt) or dt <= 0:
        raise ValueError("dt must be positive and finite")

    dofs = target.size
    otg = ruckig.Ruckig(dofs, dt)
    inp = ruckig.InputParameter(dofs)
    out = ruckig.OutputParameter(dofs)
    inp.current_position = [0.0] * dofs
    inp.current_velocity = [0.0] * dofs
    inp.current_acceleration = [0.0] * dofs
    inp.target_position = target.tolist()
    inp.target_velocity = [0.0] * dofs
    inp.target_acceleration = [0.0] * dofs
    inp.max_velocity = [1.0] * dofs
    inp.max_acceleration = [1.0] * dofs
    inp.max_jerk = [1.0] * dofs
    otg.validate_input(inp, True, True)

    # 包含 t=0，不能把第一次 update 后的状态标为初始状态。
    times = [0.0]
    positions = [inp.current_position.copy()]
    velocities = [inp.current_velocity.copy()]
    accelerations = [inp.current_acceleration.copy()]
    trajectory = None
    for _ in range(100000):
        result = otg.update(inp, out)
        if result not in (ruckig.Result.Working, ruckig.Result.Finished):
            raise RuntimeError(f"Ruckig failed: {result}")
        if trajectory is None:
            trajectory = out.trajectory
            duration = float(trajectory.duration)
        times.append(float(out.time))
        positions.append(out.new_position.copy())
        velocities.append(out.new_velocity.copy())
        accelerations.append(out.new_acceleration.copy())
        out.pass_to_input(inp)
        if result == ruckig.Result.Finished:
            break
    else:
        raise RuntimeError("Simulation step budget exceeded")

    t = np.asarray(times)
    q, dq, ddq = map(np.asarray, (positions, velocities, accelerations))
    for values in (t, q, dq, ddq):
        assert np.isfinite(values).all()
    np.testing.assert_allclose(q[-1], target, atol=1e-8)
    np.testing.assert_allclose(dq[-1], 0, atol=1e-8)
    np.testing.assert_allclose(ddq[-1], 0, atol=1e-8)
    assert np.max(np.abs(dq)) <= 1.0 + 1e-8
    assert np.max(np.abs(ddq)) <= 1.0 + 1e-8
    average_jerk = np.diff(ddq, axis=0) / np.diff(t)[:, None]
    assert np.max(np.abs(average_jerk)) <= 1.0 + 1e-7

    # Finished 所在的离散 tick 可能超过总时长；另查精确终点。
    q_end, dq_end, ddq_end = trajectory.at_time(duration)
    np.testing.assert_allclose(q_end, target, atol=1e-8)
    np.testing.assert_allclose(dq_end, 0, atol=1e-8)
    np.testing.assert_allclose(ddq_end, 0, atol=1e-8)
    print(f"{dofs} DoF: duration={duration:.6f}s, ticks={len(t)-1}")
    return t, q, dq, ddq, average_jerk


if __name__ == "__main__":
    simulate([1.0])
    simulate([1.0, 0.5, 0.25, 0.0, -1.0, -0.5, -0.25])
```

`validate_input` 检查输入可行性，但调用仍可能抛出异常或返回错误状态。实机需要独立故障处理与停机策略；不能将失败结果继续下发。

### 用 calculate 复核分段时间和同步结果 {#step1-check}

前面的 `simulate` 用转动关节演示逐周期更新。下面单独用直线轴和[图 1](#fig-ruckig-seven) 的限制，调用 `calculate` 一次求完整轨迹。读取 `profiles[0][0].t` 可以直接核对第一段路径中第一根轴的七个时长，无需从采样点猜切换时刻。

```python
import numpy as np
import ruckig


def plan(distances, speeds):
    n = len(distances)
    inp = ruckig.InputParameter(n)
    inp.current_position = [0.0] * n
    inp.target_position = distances
    inp.current_velocity = inp.target_velocity = speeds
    inp.current_acceleration = inp.target_acceleration = [0.0] * n
    inp.max_velocity = inp.max_jerk = [2.0] * n
    inp.max_acceleration = [1.0] * n
    inp.synchronization = ruckig.Synchronization.Time
    traj = ruckig.Trajectory(n)
    result = ruckig.Ruckig(n).calculate(inp, traj)
    if result != ruckig.Result.Working:
        raise RuntimeError(result)
    np.testing.assert_allclose(traj.at_time(traj.duration),
                               [distances, speeds, [0.0] * n], atol=1e-9)
    return traj


for d, expected in [
    (8.0, [0.5, 1.5, 0.5, 1.5, 0.5, 1.5, 0.5]),
    (3.0, [0.5, 1.0, 0.5, 0.0, 0.5, 1.0, 0.5]),
    (0.256, [0.4, 0.0, 0.8, 0.0, 0.0, 0.0, 0.4]),
]:
    traj = plan([d], [0.0])
    np.testing.assert_allclose(traj.profiles[0][0].t, expected, atol=1e-9)
    print(f"{d} m: {traj.duration:.3f} s")

pair = plan([-2.8125, 3.0], [-1.5, 0.0])
np.testing.assert_allclose(pair.independent_min_durations, [1.67810115546, 4.0])
np.testing.assert_allclose(pair.duration, 4.5)
print(pair.independent_min_durations, pair.duration)
```

## 绘图是观察工具，不替代断言

将以下片段接在定义 `simulate` 的脚本末尾，或从 `check_ruckig` 导入 `simulate` 后使用。前面的数值测试本身不需要图形窗口。

```python
import matplotlib.pyplot as plt

t, q, dq, ddq, average_jerk = simulate([1.0])
fig, axes = plt.subplots(4, 1, figsize=(9, 8), sharex=True)
for ax, values, label in zip(
    axes, (q, dq, ddq), ("Position [rad]", "Velocity [rad/s]", "Acceleration [rad/s²]")
):
    ax.plot(t, values)
    ax.set_ylabel(label)
axes[3].step(t[1:], average_jerk, where="pre")
axes[3].set_ylabel("Mean jerk [rad/s³]")
axes[3].set_xlabel("Time [s]")
for ax in axes:
    ax.grid(True)
fig.tight_layout()
plt.show()
```

差分得到的是每个采样区间的 **平均 jerk**，跨过分段切换点时不等于瞬时 jerk；首个区间也应使用初始加速度，而不是人为补零。离散采样不能独立证明连续时间约束成立，应结合求解器保证与边界验证。

![原一轴示例的位置、速度、加速度与 jerk 图](ruckig_1.jpg)
![原七轴示例的同步运动结果](ruckig_2.jpg)

两张旧图展示单轴与七轴的曲线形状。核对本次运行的时长和终态时，以脚本打印结果和断言为准。

## 预测状态与测量状态

`pass_to_input` 适合“下一步确实到达预测状态”的理想仿真。真实系统存在跟踪误差，重规划时应使用经过状态估计和单位转换的真实当前位置、速度与加速度，同时评估噪声、延迟和重新规划频率。不要每个周期盲目将任意噪声测量替换进去，也不要把预测状态等同于传感器反馈。

即使伺服环每 1 ms 运行一次，上层目标也可能每 10 ms 才更新。记录轨迹命令时要同时保存目标的生成时刻和下发时刻。不同控制层如何衔接，可看[轨迹优化、MPC 与全身控制的分工]({{< relref "/posts/planner/to_mpc_wbc" >}})。

非零目标速度时，`Finished` 不表示机器人已经静止，越过终点后的状态也不必仍是目标位置。本例使用零目标速度和加速度，因此才断言最后一帧停在目标处。

输入校验、返回状态及 `at_time` 的定义见 [Ruckig 官方教程](https://docs.ruckig.com/tutorial.html)。

## 当前状态各项未超限，为什么仍然不可行？

只分别判断 $|v|\le v_{\max}$、$|a|\le a_{\max}$ 还不够。假设当前速度朝上限运动、加速度 $a>0$，即使立即施加最大的负 jerk $-j_{\max}$，也需要 $a/j_{\max}$ 秒才能把加速度降到零。这段时间中至少还会增加

$$
\begin{aligned}
\Delta v&=\int_0^{a/j_{\max}}(a-j_{\max}t)\,dt\\
&=\frac{a^2}{2j_{\max}}.
\end{aligned}
$$

若要先把加速度降到零且全程不超速，必要条件是 $v+a^2/(2j_{\max})\le v_{\max}$。例如 $v=0.99$ rad/s、$a=0.5$ rad/s²、$j_{\max}=1$ rad/s³，无法避免的速度峰值为 $1.115$ rad/s，已经超过 1 rad/s 的限制。这里初始速度和初始加速度本身都没有单独超限。

方向同样重要：保持 $v=0.99$，改为 $a=-0.5$ 时，机器人正在减速，不能把这个例子与正加速度混为一谈。随文脚本验证前者被拒绝、后者通过输入检查。`validate_input(inp, True, True)` 的两个布尔量控制当前与目标状态检查；在本例中显式开启两者。接口语义见[官方输入校验说明](https://github.com/pantor/ruckig#input-validation)。

### 把同一状态放在终点，检查方向会反过来

在起点要问“从现在开始，消掉加速度至少还会走到多快”。到终点时则要往前回看。若 $a_f<0$，到达前正在减速，终点之前的速度可能比 $v_f$ 更大。沿时间反向积分，起点和终点的上限条件分别是

$$
\begin{aligned}
v_0+\frac{\max(a_0,0)^2}{2J}&\le v_{\max},\\
v_f+\frac{\min(a_f,0)^2}{2J}&\le v_{\max}.
\end{aligned}
$$

同理，靠近速度下限时要检查

$$
\begin{aligned}
v_0-\frac{\min(a_0,0)^2}{2J}&\ge v_{\min},\\
v_f-\frac{\max(a_f,0)^2}{2J}&\ge v_{\min}.
\end{aligned}
$$

<figure class="article-figure" id="fig-ruckig-viability">
{{< post-image src="assets/step1-viability.png" alt="速度上限附近的起点与终点校验区域。速度为 0.99 时，正加速度 0.5 作为起点被拒绝，作为终点通过；负加速度时恰好相反" >}}
<figcaption><span class="article-figure__number">图 5</span><span class="article-figure__text">蓝线是速度上限对应的校验边界，左侧浅绿色区域满足该条件。圆点和叉号的速度均为 0.99 rad/s。加速度幅值为 0.5 rad/s² 时，要预留的速度余量是 0.125 rad/s。</span></figcaption>
</figure>

这也解释了为什么一个合法终点未必能作为下一段的合法起点。以 $(v_f,a_f)=(0.99,0.5)$ 为例，沿途可以从较低的速度加速到这里，下一段却来不及在超速前把加速度消掉。若两条轨迹要连续拼接，应按两种角色分别验证交接状态，并核对完整区间的约束。`ruckig_step1.py --check --ruckig` 同时检查[图 5](#fig-ruckig-viability) 中的四个点和负速度一侧的四个镜像点。

## Time 与 Phase：在哪个空间里“走直线”？

时间同步让各轴按同步时长到达各自边界状态；这不要求各轴的归一化运动进度始终相等。相位同步在条件允许时建立共同进度，得到规划坐标中的直线；本文的规划坐标是**关节角**，经过非线性 FK 后仍可能是弯曲的 TCP 路径。相位同步无法满足边界条件时，还需核对实际采用的同步策略，不能只看设置枚举。

把相位同步写成一个标量进度 $s(t)$，设 $\Delta q=q_f-q_0$。若各轴确实沿同一条关节直线前进，就有

$$
\begin{aligned}
q(t)&=q_0+s(t)\Delta q,\\
\dot q(t)&=\dot s(t)\Delta q,\\
\ddot q(t)&=\ddot s(t)\Delta q.
\end{aligned}
$$

这给出了一个快速检查。对于 $\Delta q_i\ne0$ 的轴，各轴起点速度与位移之比必须相同，终点速度和两端加速度也要分别满足同样的比例。若某轴位移为零，沿直线运动时这根轴应保持不动。

例如 $\Delta q=(1,0.4)$ rad，若终点速度为 $(0.3,0)$ rad/s，第一轴要求 $\dot s(T)=0.3$ s⁻¹，第二轴却要求它为零。两轴可以同时到达，但不可能全程共用上述标量进度。将第二个终点速度改成 0.12 rad/s 才满足这条必要条件。

在 0.19.4 中，把两轴的速度、加速度和 jerk 上限均设为 1（各自的 SI 单位），从静止出发，两次都指定 `Phase`，终点加速度为零。两轴从零角度出发，取 1001 个等间隔时刻，计算 $q_2-0.4q_1$ 的最大绝对值。

| 终点速度（rad/s） | 规划时间 | 最大绝对偏差 |
| --- | ---: | ---: |
| $(0.3,0)$ | 2.695913 s | 约 0.06068 rad |
| $(0.3,0.12)$ | 2.695913 s | 小于 $10^{-12}$ rad |

即使在关节空间中精确走直线，二连杆末端也要经过三角函数映射。令 $q_{12}=q_1+q_2$，两根连杆长度分别为 1 m 和 0.6 m，则

$$
\begin{aligned}
x&=\cos q_1+0.6\cos q_{12},\\
y&=\sin q_1+0.6\sin q_{12}.
\end{aligned}
$$

下面保持目标角度 $[1,0.4]$ rad 和各轴的限制不变，改为静止到静止，分别用 `Time` 和 `Phase` 规划。

<figure class="article-figure" id="fig-ruckig-synchronization">
{{< post-image src="assets/ruckig-synchronization.png" alt="两轴 Ruckig 时间同步与相位同步的关节空间轨迹，以及经过二连杆正运动学后弯曲的 TCP 路径" >}}
<figcaption><span class="article-figure__number">图 6</span><span class="article-figure__text">两种设置的时长均约为 3.1748 s。Phase 在关节平面形成直线，但右图 TCP 路径偏离起终点连线；改变时间规律和改变空间路径是两件事。</span></figcaption>
</figure>

[图 6](#fig-ruckig-synchronization) 取 $q_0=(0,0)$，因此直线方程是 $q_2=0.4q_1$。在 1001 个等间隔采样点上，Time 的最大 $|q_2-0.4q_1|$ 约为 0.03484 rad，而 Phase 为数值舍入量级。Phase 对应的 TCP 到起终点连线的最大采样距离仍约为 0.262 m。

这个反例说明“到达时间相同”不自动推出“中间路径相同”，并不表示每一条 Time 轨迹都会偏离关节直线。官方同步选项可查[输入参数说明](https://github.com/pantor/ruckig#input-parameter)。

## 非零终点速度与 Finished 的时间含义

一轴从静止的 0 rad 运动到 1 rad，指定终点速度 0.3 rad/s、终点加速度零，控制周期为 10 ms。下面是 0.19.4 中同一脚本的一次离线结果：

| 读数 | Continuous | Discrete |
| --- | ---: | ---: |
| 规划时长（s） | 2.695913 | 2.700000 |
| 记录时间（s） | 2.700 | 2.710 |
| 记录位置（rad） | 1.001226 | 1.003000 |
{.table-compact .table-numeric}

第一项是规划时长 $T$。后两行取自控制循环第一次返回 `Finished` 时的记录。连续模式下，首次记录比 $T$ 晚约 4.09 毫秒。离散模式下，恰好晚一个 10 毫秒的周期。

`trajectory.at_time(T)` 在两种情况下都返回目标状态 $[1,0.3,0]$。离散循环到达 $T+\varepsilon$ 后，零目标加速度下的位置继续按 $1+0.3\varepsilon$ 推进。

`Discrete` 约束规划时长为周期的整数倍，但这个版本的累计浮点时间可能在数学上相等的 tick 略小于 $T$，于是下一 tick 才报告 `Finished`；表中的具体 tick 不应当被写成跨版本保证。

因此，“目标状态已到达”“当前循环拿到 Finished”“目标要求静止”是三个不同条件。若要在非零速度的边界衔接下一段，需明确边界时刻与状态传递；若任务要求停止，应把目标速度与加速度设为零，并另外验证执行器反馈。

下载 [ruckig_boundary_checks.py](ruckig_boundary_checks.py)，运行：

```bash
python -B ruckig_boundary_checks.py --output-dir results
```

脚本核对上述可行性反例、精确终点、越过终点后的状态、两种同步方式及二连杆 FK，并输出[图 6](#fig-ruckig-synchronization) 和 [ruckig-boundary-results.json](assets/ruckig-boundary-results.json)。其中 `phase_request_moving_target` 记录了两种终点速度的结果。这些检查没有使用中间路径点，也没有调用远程规划服务。数值一致性不包含碰撞、驱动力矩或实时截止时间验证。

## 轨迹在两次采样之间结束，日志该记哪个时间？ {#worked-case}

设离线轨迹时长 23 ms，控制周期 5 ms，从 0 ms 开始取样。最后一个严格早于终点的采样在 20 ms，下一个周期边界已经是 25 ms。两者都不能替代轨迹定义的 23 ms。

验证终态时单独在 23 ms 求值，验证调度时另记首次跨过终点的周期。若终点速度为 0.2 m/s，假设随后匀速延续，额外 2 ms 就会多走 0.4 mm。比较位置之前应先对齐时间和终点后的延拓规则。

## 阅读自测与验收

<details class="blog-question">
<summary>1. 轨迹终点速度为 0.3 m/s，首次收到 Finished 时已越过规划终点 2 ms。匀速延续时位置会多出多少？</summary>

零终点加速度下，多走`0.3 × 0.002 = 0.0006`米，即 0.6 mm。保留这次返回的状态，再用`at_time(T)`单独检查规划终点。只有在目标要求静止时才把零速度列为验收项。

[回看精确终点与循环返回值](#非零终点速度与-finished-的时间含义)

</details>

<details class="blog-question">
<summary>2. 移动途中换目标，反馈位置落后于预测。新一段应该从哪里开始？</summary>

先把位置、速度和加速度对齐到同一时刻，再用可信的当前状态重新规划。旧终点和假设静止的初值都会掩盖段间跳变。记录返回码并分别检查三种导数的峰值。

[回看预测状态与测量状态](#预测状态与测量状态)

</details>

<details class="blog-question">
<summary>3. 行程正好为 5 m，速度触及 2 m/s，为什么匀速时间仍为零？</summary>

升到限速和从限速减到零各走 2.5 m，已经用完行程。速度只在中点触及上限。多走 0.2 m 才会多出 0.1 s 的匀速段。

[回看行程与限速实验](#step1-lab)

</details>

<details class="blog-question">
<summary>4. 轴 1 在 2.5 s 和 4.5 s 都能到达，为什么不能把时长插值成 4 s？</summary>

4 s 内匀速倒车会走到 −6 m。即使用尽允许的正向加速度和 jerk，也只能补回 3 m，离目标 −2.8125 m 还差 0.1875 m。两条边界轨迹之间的所有时长都不可行。

[回看可达位移上界](#step1-gap)

</details>

<details class="blog-question">
<summary>5. 短行程的中间段两端速度都是 0.16 m/s，能否据此认定限速 0.2 m/s 足够？</summary>

不能。中间一段的加速度从正变负，在过零点取得速度峰值 0.32 m/s。只看两端会漏掉 0.12 m/s 的超限量。

[回看段内极值的计算](#step1-extrema)

</details>

**动手验收** 保持限速 2 m/s，分别计算 0.5 m 和 5 m 在分界点上及两侧的分段时间。再将倒车算例的最小时长从 2.5 s 调到 2.500001 s，检查规划时长是否跳到 4.5 s，并单独核对终点状态。
