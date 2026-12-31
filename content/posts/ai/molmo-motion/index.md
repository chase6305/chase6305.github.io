---
title: "MolmoMotion 详解：从三维点轨迹预测到机器人运动先验"
date: 2026-09-25T03:14:26+08:00
lastmod: 2026-12-30
draft: false
tags: ["MolmoMotion", "Motion Forecasting", "World Model", "Robotics", "Flow Matching", "Paper Notes"]
categories: ["人工智能"]
authors: ["chase"]
summary: "从输入坐标系、点轨迹表示、AR 与 Flow Matching、视频标注和两阶段训练，理解 MolmoMotion 的机器人迁移价值，并核对论文指标与开源复现边界。"
description: "从输入坐标系、点轨迹表示、AR 与 Flow Matching、视频标注和两阶段训练，理解 MolmoMotion 的机器人迁移价值，并核对论文指标与开源复现边界。"
contentLanguage: "zh-CN"
math: true
toc: true
images: ["assets/motion-contract.png"]
imageZoom: true
reading_prerequisites: "相机坐标系、Transformer 和监督学习基础。"
reading_focus: "把像素轨迹放回相机坐标系，区分相机运动与物体运动。"
related_posts:
  - "/posts/ai/vla-evolution"
  - "/posts/ai/vla-world-model-data"
  - "/posts/ai/diffusion-models"
  - "/posts/robotics/control/robot-filters"
---

“把杯子移到盘子旁边。”假设在杯口和杯底各做一个记号，能不能根据眼前这张图，预测两个记号接下来在空间里的轨迹？

<!-- reading-guide -->

**MolmoMotion 学习的是：给定现在的场景和一句动作描述，物体表面的若干点接下来会怎样在三维空间中移动。** 例如，把“将杯子放到盘子旁边”变成杯子上几个点的未来 XYZ 轨迹。它提供了一种介于视觉理解与机器人控制之间的运动表示。

理解它时，先分清三个任务：**追踪**是在已经发生的视频中找到同一个点；**预测**是在未来尚未出现时估计这个点会去哪里；**控制**还必须决定机器人怎样施力、怎样避障、怎样实现这个变化。MolmoMotion 的核心任务是第二个，训练数据依靠第一个，下游应用再连接第三个。

本文分析 [allenai/molmo-motion](https://github.com/allenai/molmo-motion) 与论文 [*MolmoMotion: Forecasting Point Trajectories in 3D with Language Instruction*](https://arxiv.org/abs/2606.18558)。资料核对日期为 **2026-09-25**；代码固定到提交 [`61f5b21`](https://github.com/allenai/molmo-motion/tree/61f5b21b694ad8f854ec7ecd2400005acc73f685)，论文使用 2026-06-17 的 v1。以下用“论文报告”“公开实现”“本文推导”区分证据来源。

## 阅读路线

| 想解决的问题 | 建议入口 |
| --- | --- |
| 它与 VLA、世界模型有什么关系 | [任务与表示](#representation) |
| 一次推理究竟输入、输出什么 | [数据接口与坐标](#interface) |
| 为什么可以把三维轨迹写成文字 | [AR 与连续生成](#architecture) |
| 普通视频如何变成三维训练样本 | [数据构建](#data) |
| 训练配方与公开代码是否一致 | [预训练与迁移](#training)、[实现核对](#release-audit) |
| ADE、FDE、PWT 和成功率怎样读 | [评估](#evaluation)、[机器人实验](#robotics) |
| 怎样开始动手，哪些地方容易算错 | [最小复现](#reproduce)、[随文算例](#lab) |

## 1. 为什么选择物体上的三维点 {#representation}

<figure class="article-figure" id="fig-motion-contract">
  {{< post-image src="assets/motion-contract.png" alt="历史图像、查询点及三维历史和动作描述进入 MolmoMotion，得到固定参考系中的未来点轨迹，再由下游规划与控制模块连接机器人" >}}
  <figcaption><span class="article-figure__number">图 1</span><span class="article-figure__text"><strong>先预测物体怎样移动，再讨论机器人怎样实现。</strong>下方给出一种使用轨迹的模块化接法；论文的机器人实验另有主干权重迁移路线，见后文。坐标轴画法用于表达固定参考系，实际接口应遵守数据的轴向约定。 <a href="assets/motion-contract.png">查看原图</a></span></figcaption>
</figure>

设一个杯子从桌面左侧移动到右侧。不同机器人可能用不同的关节角、末端轨迹和抓取方式完成它，但杯子本身的位移可以很相近。**将预训练目标放在被操作物体上，可以减少对某一种机器人动作空间的依赖。** 这是一种迁移思路，并不意味着机器人形态、接触方式和动力学从此不再重要。

几种未来表示的差别如下。

| 表示 | 容易保留的信息 | 接到机器人系统时还缺什么 |
| --- | --- | --- |
| 未来 RGB 视频 | 外观、遮挡、背景和场景变化 | 从像素恢复几何、尺度与可执行运动 |
| 未来二维点轨迹 | 紧凑的图像运动 | 深度、相机运动补偿、真实尺度 |
| 刚体六自由度位姿 | 整体平移和旋转 | 物体模型／坐标约定；非刚体运动难以用单个位姿表达 |
| 三维物体点轨迹 | 任意查询点的空间运动，可描述刚体、关节物体与形变 | 接触、受力、完整几何、机器人可达性 |
| 机器人动作序列 | 与特定执行接口直接对应 | 跨具身重映射与环境变化后的反馈修正 |

点表示的优势是接口统一：杯子、抽屉、衣料可以都用若干三维点来描述。代价是**稀疏点不等于完整物体**。八个点可能足够表达杯子的整体移动，却不足以表示衣物所有褶皱；预测点之间也不自动满足刚体距离、碰撞和受力约束。

### 1.1 它与 VLA 是互补关系

[VLA](/posts/ai/vla-evolution/) 通常学习从视觉、语言和可选本体状态到机器人动作。MolmoMotion 的主要监督则是物体点的未来位置：

$$
\begin{gathered}
\text{视觉、语言、点历史}\\
\Downarrow\\
\text{未来物体点轨迹}
\end{gathered}
$$

因此，可以把它视为**具有明确几何输出的运动先验**。它并不是一个完整的、能够对任意机器人动作进行物理仿真的世界模型：输入的动作描述主要是语言，输出也没有覆盖环境全部状态。将它称为“世界模型方向的几何预测模块”较为准确。

点轨迹还能有两种不同的用途。一种是把预测结果交给规划器，作为目标或代价；另一种是只迁移经过轨迹预测训练的主干权重，再训练机器人动作头。**论文中的机器人闭环结果主要支持后者，不能将两条路线混为一谈。**

## 2. 一次预测的数据接口 {#interface}

以公开的 H3-F30 模型为例，$H=3$ 表示三帧历史，$P=8$ 表示每次查询八个点，$F=30$ 表示三十个未来位置。

| 字段 | 形状或形式 | 含义 |
| --- | --- | --- |
| RGB 历史 | 3 张图像 | 按时间排列，最后一张是参考时刻 $t_0$ |
| 二维查询点 | $(P,2)$ | 这些点在 $t_0$ 图像中的像素坐标 |
| 三维历史 | $(H,P,3)$ | 同一批点的历史 XYZ，单位米 |
| 动作描述 | 一段文字 | 希望发生的物体运动 |
| 预测结果 | $(P,F,3)$ | 从 $t_0+1$ 开始的未来位置，不包含 $t_0$ |

这里的点身份必须连续：历史中的第 3 个点，与输出中的第 3 条轨迹，必须对应同一个物体表面位置。不能在每帧重新随机选八个点，再把它们当成同一组历史。

[公开 processor](https://github.com/allenai/molmo-motion/blob/61f5b21b694ad8f854ec7ecd2400005acc73f685/src/molmo_motion/processor.py) 会检查历史长度与张量形状。H1-F32 的历史长度为 1、未来长度为 32；不能只替换 checkpoint 名字而保留三帧输入。

### 2.1 坐标系固定在参考相机上

所有历史点与预测点应表达在**同一个固定参考系**中：参考时刻的相机坐标系 $C_0$。这里“固定”指参考系不随后续相机运动更新。

假设第 $t$ 帧已知深度 $z_t$、内参 $K_t$ 和相机到世界的变换 $T_{W\leftarrow C_t}$，像素点 $q_t=(u_t,v_t)$ 的变换可写为：

$$
\begin{aligned}
p_t^{C_t}&=z_t K_t^{-1}[u_t,v_t,1]^\top,\\
\bar p_t^{C_0}&=T_{C_0\leftarrow W}\,
T_{W\leftarrow C_t}\,\bar p_t^{C_t}.
\end{aligned}
$$

$\bar p$ 表示在三维坐标后补上 1。第一行先用 $K_t^{-1}$ 得到 Z 分量为 1 的相机射线，再乘 Z 轴深度 $z_t$；若数据给的是沿射线的距离，则要先将射线单位化。第二行从右向左，依次把该点从本帧相机搬到世界、再搬到固定的 $C_0$；最后这一步使用参考相机到世界变换的逆。

**错误做法**是把每一帧自身相机系的 XYZ 直接堆叠起来：相机向前走，静止桌子也会在这个数组里“后退”。统一到 $C_0$，才可能区分物体运动与相机运动。

论文将这种不随未来相机移动的参考系称为 world frame，并不意味着它自动等于机器人基座坐标系。要接入机械臂，还需要相机到机器人基座的标定变换。公开 processor 的可选 `c2w_at_t0` 接收的是**相机到世界**变换，并在内部求逆，将世界系输入转回 $C_0$；矩阵方向不能反过来传。

### 2.2 减去一个共同锚点，再按毫米编码 {data-short-id="section-2-2"}

模型并非给每个点各减去自己的初始位置。共同锚点是**第一个查询点在 $t_0$ 的位置**：

$$
\begin{aligned}
a&=p_{t_0}^{(1)},\\
\delta_t^{(i)}&=p_t^{(i)}-a,\\
q_t^{(i)}&=\operatorname{round}(1000\delta_t^{(i)}).
\end{aligned}
$$

这样，第一点在 $t_0$ 的相对位置为零，其他点仍保留相对它的空间布局。若所有点各自减去起点，初始点间几何关系就会丢失。

举例：锚点是 $(0.4,0.1,0.8)$ 米，某点未来的位置（单位 m）为：

$$
p=(0.412,0.097,0.806).
$$

逐轴相减，得到以米为单位的偏移：

$$
(0.012,-0.003,0.006).
$$

乘 1000 后编码为 $(12,-3,6)$。解码按相反顺序：先除以 1000，再加**同一个**锚点，就恢复原位置；其他点也使用这一个锚点，不会各自重新归零。

逐轴四舍五入最多偏离 0.5 mm，所以三维欧氏量化误差满足：

$$
e_{\mathrm{quant}}\le
\sqrt{0.5^2+0.5^2+0.5^2}
=\frac{\sqrt3}{2}\ \mathrm{mm}.
$$

这只约束量化回环；深度、标定、目标歧义与预测误差仍在外部，因此 **1 mm 间隔不等于 1 mm 预测精度**。

公开 `predict_trajectory` 已经加回锚点，返回的是 $C_0$ 中的绝对位置。使用这个高级接口后，**不要再加一次锚点**。

### 2.3 三个时间概念要分开

文本中的 `0.0、1.0、2.0…` 是样本内部的帧索引；不能仅因它写成小数，就把相邻项解释为相隔一秒。物理时长还取决于帧率和数据采样方式。

模型卡把 H3-F30 描述为 15 fps 下约两秒的未来，但数据卡中不同来源的 fps 不完全相同。训练数据的原始帧率、窗口取帧方式、输出索引、可视化播放速度，都应分别检查。尤其是演示视频的播放帧率，不是模型推理速度，也不是机器人控制频率。

当前 processor 也没有让调用者传入每帧真实时间间隔的参数；它为图像历史构造内部等间隔索引。异步采集或不规则掉帧的数据，应先按清楚的取帧策略整理，再评估其与训练时间尺度是否匹配。仅改变视频播放速度，不会改变模型学到的运动时间关系。[时间索引的实现](https://github.com/allenai/molmo-motion/blob/61f5b21b694ad8f854ec7ecd2400005acc73f685/src/molmo_motion/processor.py)

## 3. 同一运动任务，两种输出方式 {#architecture}

论文比较了自回归模型 **AR** 和连续轨迹生成模型 **FM**。两者共享视觉语言条件与查询点的局部视觉信息，差别主要在三维坐标如何进入模型、未来轨迹如何生成。**当前仓库发布的主模型是 AR；不能把论文中的 FM 实验当成已经提供了同等开箱即用的 checkpoint。**

<figure class="article-figure" id="fig-ar-fm">
  {{< post-image src="assets/ar-fm-architecture.png" alt="AR 按时间生成坐标文本；FM 用轨迹专家预测向量场，经十次 Euler 更新得到连续的整段未来轨迹" >}}
  <figcaption><span class="article-figure__number">图 2</span><span class="article-figure__text"><strong>AR 解码数字序列，FM 迭代更新轨迹状态。</strong>图中局部查询特征按论文架构表示，发布配置的差异见第 6 节；FM 的 velocity field 是生成空间中的更新方向，不能直接当成物体的物理速度。为突出数据流，省略流时间嵌入等内部细节。 <a href="assets/ar-fm-architecture.png">查看原图</a></span></figcaption>
</figure>

### 3.1 视觉语言主干为什么还需要查询点特征

全图视觉 token 能表达场景，但“预测哪个物体上的哪个点”需要更具体的定位。论文在 $t_0$ 的视觉特征图中，根据每个二维查询点的位置做双线性采样，再把局部特征作为点条件传入语言主干。

这个操作可类比为：先读懂整张桌面，再对你指定的杯沿、杯柄和杯底分别取局部描述。它不等于把未来位置提前告诉模型，也不是把二维像素直接当三维坐标。

论文主干基于 Molmo2-4B；附录描述视觉编码器、连接器与 Qwen3-4B 语言模型。讨论“4B”时，需要明确它是模型系列的规模名称，不应把它直接换算成固定下载大小、峰值显存或延迟。

### 3.2 AR：把未来位置写成结构化坐标文本

AR 将相对坐标量化为整数，按未来时间顺序生成结构化文本。下面只展示**两个点、两帧**的编码形状，不是默认八点接口的完整输入：

```text
<tracks coords="3.0 1 12 0 0 2 32 5 0;4.0 1 24 0 0 2 44 5 0">3d object trajectories</tracks>
```

每个分号分隔一个时刻；时刻后每四个数是点 ID、X、Y、Z。三帧历史占索引 `0、1、2`，所以文本中的 `3、4` 是两帧未来。点 ID 从 1 开始，数组索引从 0 开始：先按 ID 找到点，再按未来序号填入数组，而不是照文本顺序直接 `reshape`。

将这段文本解码成单位米、形状 $(P,F,3)=(2,2,3)$ 的**相对位置数组** $R$，两条轨迹分别为：

$$
\begin{aligned}
R[0,:,:]&=\frac1{1000}
\begin{bmatrix}12&0&0\\24&0&0\end{bmatrix},\\
R[1,:,:]&=\frac1{1000}
\begin{bmatrix}32&5&0\\44&5&0\end{bmatrix}.
\end{aligned}
$$

这里每行是一个未来时刻，每列是 XYZ。若沿用第 2.2 节的锚点 $(0.4,0.1,0.8)$ 米，第一点的首个未来位置就是 $(0.412,0.1,0.8)$ 米；另一点也加同一锚点。低层文本需完成这一步，高级 `predict_trajectory` 已返回加锚后的数组。

训练目标是答案 token 上的交叉熵，记这些位置的集合为 $\mathcal A$：

$$
\mathcal L_{\mathrm{AR}}
=-\sum_{\ell\in\mathcal A}
\log p_\theta(y_\ell\mid y_{<\ell},\mathcal C).
$$

前面的图像、指令和历史坐标属于条件 $\mathcal C$，不能不加区分地把整段 prompt 都当未来监督。输出是文字形式，但语义是数值几何，不是“先往右、再放下”这类自由文本计划。

时间顺序的自回归依赖让后续位置可以利用已经生成的轨迹，但**不保证平滑或物理有效**。生成模型仍可能输出不完整字段、不合理跳变或互相矛盾的点位置。

AR 的成本也很直观：点数 $P$ 和未来长度 $F$ 增加，坐标数字、分隔符和点 ID 都要继续解码。一个三维点并不只消耗一个 token，毫米整数也不一定各对应一个 token。

### 3.3 FM：在连续坐标空间中生成整个未来

FM 用连续轨迹张量作为预测对象。设真实的未来相对轨迹为 $X_1\in\mathbb R^{P\times F\times3}$，高斯噪声为 $X_0$，取流时间 $\tau\in[0,1]$：

$$
\begin{aligned}
X_\tau&=(1-\tau)X_0+\tau X_1,\\
v^*&=X_1-X_0,\\
\hat v_\tau&=v_\theta(X_\tau,\tau,\mathcal C),\\
\mathcal L_{\mathrm{FM}}&=\mathbb E\left[\|\hat v_\tau-v^*\|^2\right].
\end{aligned}
$$

轨迹专家读取带噪的未来、干净的历史／初始点条件，以及视觉语言主干提供的特征。训练时，真实未来用于构造带噪训练样本；推理时没有真实未来，只从噪声开始，沿模型预测的向量场逐步更新。

论文采用 10 次 Euler 更新。把生成迭代记为 $k$，与轨迹内的未来帧轴 $F$ 分开；等步长的计算可写为：

$$
\begin{aligned}
\tau_k&=k/10,\qquad k=0,\ldots,9,\\
X^{[0]}&=X_0,\\
X^{[k+1]}&=X^{[k]}\\
&\quad+\frac1{10}v_\theta(X^{[k]},\tau_k,\mathcal C).
\end{aligned}
$$

若沿用第 2 节的八点、30 帧尺寸，整张状态始终是 $8\times30\times3$，每轮同时修改这 720 个坐标，而非轮到一个未来帧才更新它。最后 $X^{[10]}$ 才是生成结果；10 数的是内部网络调用，30 数的是未来位置，两者都还不是控制器的执行次数。

FM 固定积分次数后，串行生成轮数不再像 AR 那样随文本长度增长；但更长的轨迹会增大轨迹 token 张量和注意力计算。因而不能将“积分步数固定”进一步解释为**计算和显存完全与预测长度无关**。

### 3.4 该如何比较 AR 与 FM

AR 在论文的点预测指标上整体更强；FM 的连续输出避免了逐个数字解码，论文测得它更快。两者都可以描述不确定的未来，不能简单说“AR 只能确定性预测、FM 才能表达多峰”。实际表现取决于训练目标、采样策略和评估方式。

如果一句“把杯子移过去”允许绕左侧或右侧，两种合理路线的逐点平均可能穿过障碍。确定性平均误差、候选覆盖率和机器人可执行性，衡量的是不同能力。更复杂的生成头是否值得采用，应由任务的多解性与运行预算决定。

## 4. 普通视频怎样成为训练数据 {#data}

原始视频没有直接附送“物体未来八个点的真实三维位置”。MolmoMotion 的数据工作，是把已有动作描述、目标定位、分割、跟踪和三维重建连接起来，得到可以训练的运动监督。

<figure class="article-figure" id="fig-data-pipeline">
  {{< post-image src="assets/data-pipeline-v2.png" alt="带动作描述的视频分别生成物体二维轨迹与相机深度几何，合成为固定参考系三维轨迹，再经过可信度过滤、射线深度平滑和运动切片形成训练窗口" >}}
  <figcaption><span class="article-figure__number">图 3</span><span class="article-figure__text"><strong>二维对应关系与三维几何在反投影处汇合。</strong>该图概括需要从 RGB 视频重建轨迹的路径；已有几何的数据源可使用自身标注。训练窗口的未来段来自离线标注，推理时提供的是历史图像、点历史与语言条件。 <a href="assets/data-pipeline-v2.png">查看原图</a></span></figcaption>
</figure>

### 4.1 从动作描述到物体表面点

论文的数据流水线先确定动作涉及的对象，再定位和分割它。文中使用语言模型提取目标短语，MolmoPoint 定位目标点，SAM 3 生成物体掩码，在掩码内选取分布较均匀的查询点。

“桌上的杯子”有时不足以定位；“被手拿起的杯子”包含动作线索。这解释了为什么定位时仍要利用动作描述。物体掩码解决的是“哪些像素属于这个对象”，查询点随后才定义需要追踪的局部位置。

构建数据时可以先取较多候选点，训练时再从有效点中抽取八个。**标注点数、单个训练样本点数和评估累计点数不是同一个数字。**

### 4.2 从二维对应关系到三维轨迹

AllTracker 建立跨帧二维对应关系；ViPE 提供深度、相机内参与相机位姿估计；反投影和坐标变换将点搬到统一三维参考系。对于已经具有三维数据的来源，还可以利用其已有几何信息。

这套流程把大规模 RGB 视频转成几何监督，但它仍包含**伪标签误差**。一个点可能跟到背景、深度可能在边缘跳变、相机轨迹可能漂移。以米为单位保存结果，也不代表每个视频的尺度都已经经过实际测量校准。

### 4.3 轨迹清洗不是简单套一个低通

论文利用同一物体点之间的运动一致性筛除不可信轨迹，并沿相机射线修正保留点的深度。其目标同时包含“接近可信原始几何”和“抑制不合理的时间变化”，属于结合几何先验的离线清洗。

这与直接对 XYZ 每轴套一个 Butterworth 有明显区别：沿射线调整深度，可以尽量保留已经建立的二维对应关系；可信度权重允许不可靠帧被更大幅度地调整。多时间跨度的平滑项则处理不同速度的深度漂移。

用更紧凑的记号表示[附录 B.4 的优化](https://arxiv.org/html/2606.18558v1#A2.SS4)：设 $c_t$ 是相机中心，$r_{t,i}$ 是单位观察射线，二者已表达在同一个固定坐标系中。优化的变量是射线上的深度距离 $\lambda_{t,i}$，而点的位置为 $p_{t,i}=c_t+\lambda_{t,i}r_{t,i}$：

$$
\begin{aligned}
d_{t,i}^{\Delta}&=p_{t+\Delta,i}-2p_{t,i}\\
&\quad+p_{t-\Delta,i},\\
\mathcal L_{\mathrm{pin}}&=\sum_{t,i}w_{t,i}^{2}\|p_{t,i}-\tilde p_{t,i}\|^2,\\
\mathcal L_{\mathrm{smooth}}&=\sum_{i,\Delta,t}\|d_{t,i}^{\Delta}\|^2,\\
\min_{\lambda}\;&\mathcal L_{\mathrm{pin}}+\eta\mathcal L_{\mathrm{smooth}}.
\end{aligned}
$$

$\tilde p$ 是原始三维点，$w$ 是可信度，$\Delta$ 取 1、3、5 帧。固定相机、射线与可信度以后，每个 $p=c+\lambda r$ 都是深度标量的仿射函数；pin 与 smooth 的残差也因此是关于这些标量的仿射式。平方后求和，在 $\eta\ge0$ 时构成一个凸二次目标。优化只允许点沿已知射线滑动，保持二维对应关系。

pin 项中的 $w^2$ 来自将残差先乘 $w$ 再平方，可信度低的帧受原位置束缚较小。smooth 则不要求点停住。匀速序列在任一跨度的二阶差分都为零：

$$
\begin{aligned}
p_t&=p_0+t v,\\
p_{t+\Delta}-2p_t+p_{t-\Delta}&=0.
\end{aligned}
$$

它惩罚的是速度变化的离散量；式子没有除以物理间隔的平方，更换帧率后需重新考虑正则强度，不能直接读成 m/s² 控制约束。

离线构建监督可以读取完整视频。部署时若三维历史也来自估计器，还应单独验证**只使用已观测历史**的输入路径：全片重建、双向跟踪或居中平滑所利用的信息，不一定能在当前机器人时刻获得。用因果历史重新评测，是本文建议的部署对照实验。

代价也来自这些先验。近似刚体的一致性对杯子有帮助，对真正形变的衣物可能过强；平滑项可能削弱真实的碰撞或急转。数据清洗必须在去除标注错误与保留真实运动之间做取舍。相关方法可继续阅读[机器人滤波方法](/posts/robotics/control/robot-filters/)。

### 4.4 数据规模应按统计对象理解

论文从约 116 万段来源视频构建数据，并报告丰富的动作与物体覆盖。来源视频、运动切片、对象条目和训练窗口是不同层级；同一视频可以切成多个运动区间，再抽取多个起始时刻。不能把这些数字都当成互不重复的机器人示范数。

公开数据集目录涉及七个来源，但[默认训练注册表](https://github.com/allenai/molmo-motion/blob/61f5b21b694ad8f854ec7ecd2400005acc73f685/src/molmo_motion/data/get_dataset.py) 的 human 配方只选择五个：EgoDex、YT-VIS、HD-EPIC、Xperience、Stereo4D。DROID 和 MolmoSpaces 服务于机器人相关数据与后续适配，不能因为它们出现在数据根目录，就认定默认预训练已经混入它们。

下表整理[论文附录的数据来源表](https://arxiv.org/html/2606.18558v1#A2.T3)，数量是四舍五入后的**运动切片数**，最后一列则来自公开配方核对。

| 来源 | 运动切片约数 | 主要场景 | 默认 human 配方 |
| --- | ---: | --- | --- |
| EgoDex | 160K | 第一视角人类操作 | 是 |
| HD-EPIC | 21K | 第一视角人类操作 | 是 |
| Xperience | 500K | 第三视角人类操作 | 是 |
| YT-VIS | 2K | 开放场景视频 | 是 |
| Stereo4D | 70K | 第三视角、室外与形变主体 | 是 |
| MolmoSpaces | 185K | 模拟机器人操作 | 否；用于下游实验 |
| DROID | 27K | 真实机器人视频 | 否；用于下游实验 |
{.table-readable}

这些近似数的总和与“约一百万”名称属于规模描述，不能据此反推一次训练恰好访问了多少独立样本。一个运动切片还可能贡献不同起点的窗口，实际采样受混合权重和训练步数影响。

[数据卡](https://huggingface.co/datasets/allenai/molmo-motion-1m) 还明确区分可下载的标注与需要从上游重建的视频。不同来源的数据布局并不完全一致，有的三维数组以点为第一维，有的以时间为第一维；也有来源仅提供轨迹索引。读取前先看对应子集说明，不能用一个 `reshape` 猜所有格式。

## 5. 两阶段训练：先学运动，再延长未来 {#training}

公开 README 给出的主要课程如下，表中的 H／F 按配方名称记录。

| 阶段 | 初始化 | 每例查询点 | 历史／未来 | 优化步数 |
| --- | --- | ---: | --- | ---: |
| 短轨迹预训练 | Molmo2-4B-Pretrain | 8 | H3／F8 | 40,000 |
| 长轨迹训练 | 上一阶段 checkpoint | 8 | H3／F30 或 H1／F32 | 10,000 |
| 机器人适配 | 运动预训练后的权重 | 依任务而定 | 轨迹或机器人动作 | 依实验而定 |
{.table-readable}

第二阶段继续使用相同的五来源 human 混合，只改变预测窗口和相应配置。它不是直接从原始视觉语言模型重新开始，也不等于已经完成面向某台机械臂的后训练。

这里还有一处容易被命名掩盖的实现细节：公开训练注册表没有覆盖数据集的 `mixed_history` 默认值，而该值为 true；训练采样器因此按 50%／50% 在一帧与三帧三维历史间选择。**配方名中的 H、训练样本实际的历史长度、视觉预处理的帧数上限和推理接口要求，是需要分别核对的四项。** 第 2 节的三帧要求描述的是发布 H3 processor 的输入契约。[训练采样逻辑](https://github.com/allenai/molmo-motion/blob/61f5b21b694ad8f854ec7ecd2400005acc73f685/src/molmo_motion/data/trajectory_3d_dataset.py)

### 5.1 混合概率为什么取样本数的平方根

设第 $i$ 个来源有 $N_i$ 个可用条目，平方根混合可写为：

$$
p_i=\frac{\sqrt{N_i}}{\sum_j\sqrt{N_j}}.
$$

如果两个来源规模之比是 $100:1$，按条目均匀抽样会使来源概率近似为 $100:1$；平方根混合则约为 $10:1$。它缓解大来源完全主导训练，又没有将非常小的来源机械地提高到与大来源相同的权重。这只是混合策略，不会自动消除数据重复、质量差异和任务偏差。

### 5.2 计算训练量时要同时记录什么

“训练 40K steps”本身信息不足。至少还要记录全局 batch、梯度累积、有效 token 数、每次窗口的点数与长度、参数更新范围。增加未来长度后，答案更长；相同步数并不意味着相同训练 token 数或计算量。

公开入口还启用了动态序列打包，一个输入序列可能包含多个训练条目。因此，`steps × global batch` 也不能直接当作独立视频数或原始轨迹窗口数；应从日志另行统计打包前条目数与有效监督 token。[打包配置与实现](https://github.com/allenai/molmo-motion/blob/61f5b21b694ad8f854ec7ecd2400005acc73f685/src/molmo_motion/data/dynamic_packer.py)

公开脚本使用 bf16 混合精度和 FSDP2；这描述计算与参数分片方式，不等于模型文件一定以 bf16 保存，也不能据此直接推断单卡推理需要多少显存。下一节列出版本核对中影响复现的具体差异。

论文附录说明视觉语言主干端到端参与训练。因此，这里的运动预训练会改变主干表征；不能把它理解成冻结 VLM 后仅训练一个小输出层。公开 `sft.py` 将语言主干的峰值学习率设为 `1e-5`，视觉编码器和连接器设为 `5e-6`，采用 AdamW，最大梯度范数为 1。它还保留了训练框架的辅助 logits 正则项；前文交叉熵公式用于说明主要监督目标，并没有展开所有优化细节。[训练脚本](https://github.com/allenai/molmo-motion/blob/61f5b21b694ad8f854ec7ecd2400005acc73f685/launch_scripts/sft.py)、[论文训练设置](https://arxiv.org/html/2606.18558v1#A4.SS3)

README 的示例启动八个进程，发布配方表另写过两节点共 16 张 GPU。若采用脚本默认全局 batch 128、每设备 microbatch 2，并且八个进程都参与数据并行，则一次优化更新需要八个累积 microbatch；16 个同类进程时则为四个。

改变卡数不必然改变全局 batch，却会影响并行方式、速度和每卡内存。还应区分“从上阶段权重初始化”与“恢复包括优化器在内的训练状态”：该入口通过 `initial_model_checkpoint` 设置阶段初始权重，不能仅因传入 checkpoint 路径就断言完整恢复了上一阶段优化器。

### 5.3 训练中的 test loss 是否来自独立数据 {data-short-id="section-5-3"}

这个发布版本在训练模式下，将各来源 split JSON 中的 `train` 与 `test` 条目合并使用；而 `trajectory_3d_test_human...` 仍读取原 `test` 条目。

`sft.py` 的内部评估名称由当前训练来源派生，因此默认 human 配方中的这条监控路径**不能当成独立留出集成绩**。这一点与单独运行的 PointMotionBench 评估需要分开。[条目装载逻辑](https://github.com/allenai/molmo-motion/blob/61f5b21b694ad8f854ec7ecd2400005acc73f685/src/molmo_motion/data/trajectory_3d_dataset.py)

本文用只含一条 train、一条 test 的合成清单执行原构造函数，验证了训练清单包含两条、评估清单仍包含原 test 的行为；轨迹文件过滤与窗口展开使用桩函数，没有加载完整数据集。若要做自己的泛化消融，应先按原始视频、场景或采集任务明确划分，再检查实际训练条目与验证条目是否重叠。文件夹叫 `test`，并不能替代这项检查。

## 6. 论文、README 与实现怎样对齐 {#release-audit}

研究仓库可能同时保留论文实验描述、发布配方和更新后的入口。复现时应记录**实际解析出来的配置**，不能把不同文档里的数字拼成一个不存在的设置。

| 项目 | 论文／说明中的表述 | 固定提交中的公开实现 |
| --- | --- | --- |
| 输出头 | AR 与 FM 均有实验 | 主模型与公开 checkpoint 为 AR |
| 长预测窗口 | 论文正文统一写到 32 步 | H3-F30 与 H1-F32 两种发布配置 |
| 历史长度 | 配方名称写 H3 或 H1 | 训练采样默认混合一帧／三帧；推理 processor 按发布配置约束输入 |
| 预训练数据源 | 附录存在不同统计口径 | `_human` 明确展开为五个来源 |
| 内部 test loss | 名称看似表示留出评估 | 训练合并来源 train／test 条目；默认内部监控不构成独立留出验证 |
| 全局 batch／warmup | 附录写 256／1,000 steps | `sft.py` 默认 128／200 steps，可被配置覆盖 |
| 长序列 | 附录讨论 4,096 上下文限制 | README 的第二阶段命令设置 6,144 |
| <span class="table-term">best-of-5</span> | 正文使用 <span class="table-term">best-of-5</span>，README 提到参数 | 当前评估入口不接受 `--n_samples=5` |
| 查询点局部特征 | 论文有该分支及消融 | 数据名需启用 `_2d`；已核对的发布 YAML 未设置该开关，类默认值为 false |
{.table-readable}

`--n_samples=5` 这一项已在本地实际调用命令行解析器确认，返回 `unrecognized arguments`，没有下载权重或启动模型。它说明的是**该提交的接口缺口**，不意味着论文结果因此无效；但不能声称直接执行当前 README 就已严格复现论文协议。

此外，源码注释也可能落后于代码。例如生成长度的 docstring 仍提到旧预算，实际代码已改为更大的未来长度相关预算。阅读顺序应是：checkpoint 配置、运行入口、实际分支、日志，最后再用注释辅助理解。

二维点特征尤其需要检查完整路径：**输入参数接受了二维点，不等于该 checkpoint 已经启用了局部特征注入。** 公开数据注册表、`Molmo2TrajectoryConfig.use_2d_point_features` 与实际 prompt 中的特征占位符需要相互匹配。以上是对配置与源码的静态核对，没有据此替作者补写未公开的实验设置。[分支实现](https://github.com/allenai/molmo-motion/blob/61f5b21b694ad8f854ec7ecd2400005acc73f685/src/molmo_motion/models/molmo2/molmo2_trajectory.py)、[发布配置](https://huggingface.co/allenai/MolmoMotion-4B-H3-F30/blob/3f5e790a511ff2cdf21c8d2a14cb4d8409c94629/config.yaml)

### 6.1 按数据流阅读仓库

不必从最深的 Transformer 层开始。先顺着一个样本从输入到指标的路径，确定每个边界的责任。

| 要回答的问题 | 优先阅读的入口 |
| --- | --- |
| 最少提供哪些数据 | `examples/01_quickstart.py`、`src/molmo_motion/processor.py` |
| 坐标文本怎样生成、怎样返回米制坐标 | `src/molmo_motion/modeling.py`、预处理与轨迹模型分支 |
| checkpoint 默认启用了什么 | 模型仓库 `config.yaml`、本地模型配置类 |
| 哪些数据源真正进入训练 | `src/molmo_motion/data/get_dataset.py` |
| 两阶段训练怎样启动 | `launch_scripts/sft.py` 与 README 的对应命令 |
| 预测怎样滚动、选点、落盘 | `src/molmo_motion/eval/full_rollout.py` |
| 最后怎样聚合分数 | `launch_scripts/eval_pointmotionbench.py` |
| 轨迹预训练怎样接机器人动作 | `robotics/README.md` 与适配配置 |

公开仓库还把 Hugging Face 转换路径放在 `hf_model/`，把视频与标注重建说明放在 `dataset_recipes/`。它们分别解决模型格式兼容与数据恢复，不能用“模型能导入”代替“训练数据已经就绪”。[固定版本目录](https://github.com/allenai/molmo-motion/tree/61f5b21b694ad8f854ec7ecd2400005acc73f685)

## 7. 评估：轨迹误差、阈值命中与候选选择 {#evaluation}

### 7.1 PointMotionBench 的三个来源

PointMotionBench 覆盖 HOT3D、WorldTrack 与 DAVIS。前两者能够利用已有的三维捕获或轨迹信息；DAVIS 原本没有三维真值，论文通过标注流水线构建轨迹，再进行人工检查。因此，这些子集的“真值”来源并不完全相同。

发布数据卡列出 2,475 个 HOT3D、155 个 WorldTrack、90 个 DAVIS 条目，共 2,720 个。论文附录中的 HOT3D 数量还出现过不同口径。复现实验应记录具体索引文件、筛除条件和有效样本数，不能只凭“约 2.7K”就认定使用了相同评估集。[发布数据卡](https://huggingface.co/datasets/allenai/PointMotionBench)

### 7.2 ADE：整个未来的平均位置误差

设 $\mathcal V$ 是参与评估的可见“点、未来时刻”集合，三维欧氏误差为 $e_{i,t}=\|\hat p_{i,t}-p_{i,t}\|_2$：

$$
\mathrm{ADE}=\frac{1}{|\mathcal V|}
\sum_{(i,t)\in\mathcal V}e_{i,t}.
$$

它的单位是米，越小越好。平均方式很重要：将所有有效点帧放在一起平均，与先对每段视频平均、再对视频等权平均，并不总是相同。长视频、可见点多的视频，在前一种方式里权重更高。

### 7.3 FDE：末端误差还要说明“末端”是哪一帧

论文附录按**共同的最终时刻**计算可见点的 FDE。发布评估汇总脚本则对每个点找它的**最后一个可见时刻**，再平均误差。物体点中途被遮挡时，这两个定义会产生不同结果。

例如，两条轨迹各有三帧未来：第一条全程可见，第二条仅前两帧可见。共同最终时刻只评价第一条；逐点最后可见时刻则会再评价第二条的第二帧。两种数字不能只因都叫 FDE 就直接比较。[汇总实现](https://github.com/allenai/molmo-motion/blob/61f5b21b694ad8f854ec7ecd2400005acc73f685/launch_scripts/eval_pointmotionbench.py)

### 7.4 PWT：有多少预测落在容许范围内

对阈值 $r$，计算误差没有超过阈值的点帧比例，再在 1、2、5、10、20 cm 五个阈值上平均。记这组阈值为 $\mathcal R$，计算时统一换成米：

$$
\begin{aligned}
\mathrm{PWT}(r)&=\frac{1}{|\mathcal V|}
\sum_{(i,t)\in\mathcal V}\mathbf1[e_{i,t}\le r],\\
\overline{\mathrm{PWT}}&=\frac15\sum_{r\in\mathcal R}\mathrm{PWT}(r).
\end{aligned}
$$

上式按发布汇总代码的 `<=` 写法；论文公式使用 `<`。通常边界点很少，但可复现计算仍应固定约定。

**PWT 是无量纲比例，不是米。** 0.444 可以写成 44.4%，不能写成 0.444 m。它也不是抓取成功率，因为轨迹距离达标与机器人完成任务之间还隔着控制、接触和碰撞等因素。

### 7.5 论文结果支持哪些判断

下面摘取主表中的 ADE，单位为米，均为**论文主文所述 best-of-5 协议下的报告结果**，不是本文重新运行模型得到的分数。候选选择的含义及公开入口的差异在第 7.6 节单独说明。

| 方法 | HOT3D | WorldTrack | DAVIS |
| --- | ---: | ---: | ---: |
| 静止基线 | 0.180 | 0.167 | 2.281 |
| MolmoMotion-FM，H3 | 0.135 | 0.158 | 1.480 |
| MolmoMotion-AR，H1 | 0.157 | 0.148 | 1.146 |
| MolmoMotion-AR，H3 | 0.109 | 0.143 | 1.227 |

这些数字提示三个具体结论。第一，简单静止基线值得保留，学到复杂模型并不保证胜过它。第二，增加历史并非在每个子集、每个指标上都更好，DAVIS 的 AR-H1 ADE 就低于 AR-H3。第三，不同来源的运动尺度和标注质量不同，不能把 DAVIS 的较大绝对误差直接解释成某种统一的能力下降比例。[论文主表](https://arxiv.org/html/2606.18558v1#S4.T1)

“AR 最强”也需要限定指标。例如 HOT3D 上 AR-H3 的 FDE 是 0.217 m，而表中的刚体专用方法有更低 FDE；后者需要特定物体信息，也没有在所有子集提供结果。通用性、输入条件和单项精度应一起读。

### 7.6 Best-of-5 的数字包含候选选择能力

Best-of-5 通常先生成五个候选，再借助真实未来选出表现最好的候选。它描述候选集合的覆盖能力；部署时真实未来不可用，还需要独立的候选评分或决策机制。

论文正文使用 best-of-5，而公开入口默认是单条生成，附录又描述了 greedy 解码。复现时仍需确认五个候选怎样产生、按什么指标选优，以及其他指标是否使用同一个被选候选。**重复五次确定性的 greedy 输出，不会自然变成有意义的 best-of-5。**

### 7.7 选点、随机性与有效样本数也是评估协议

公开评估中的 `--all_points` 并不保证每个可见点都被计分。默认 `--max_points_per_clip=24`，按八点分组时最多三个查询组，而且实现只保留完整组：20 个候选点只评价 16 个，不足八点的片段会跳过。在顶层评估入口将上限改为 0 可以取消数量上限，**不会改变丢弃余数组的行为**。三个点组与五个候选未来也不是一回事。[选点与分组实现](https://github.com/allenai/molmo-motion/blob/61f5b21b694ad8f854ec7ecd2400005acc73f685/src/molmo_motion/eval/full_rollout.py)

超过上限时，代码用片段 ID 的 Python `hash()` 与 `--seed` 组合生成抽样种子。因此，只固定 `--seed=42` 还不充分；应在进程启动前固定 `PYTHONHASHSEED`，并保存实际选中的 `point_indices`、片段清单和跳过原因。本文用相同片段名与数值种子做过独立进程检查，不同哈希种子确实会选出不同子集。

有效样本数还会影响如何解释零误差。汇总脚本会跳过形状不匹配的记录，空结果则返回 ADE、FDE、PWT 全为 0，同时 `n_clips=0`、`n_records=0`。这组零表示**没有有效评估记录**，不能视为完美预测。本文使用合成 JSONL 实际调用该汇总函数，核对了正常、空文件与形状不匹配三种情况；没有运行模型推理。报告分数时应同时给出片段数、点帧数、跳过率与解析失败率。[指标汇总实现](https://github.com/allenai/molmo-motion/blob/61f5b21b694ad8f854ec7ecd2400005acc73f685/launch_scripts/eval_pointmotionbench.py)

## 8. 消融实验：哪些设计真的有帮助 {#ablation}

论文的消融保留 AR 主干与基本训练流程，再分别改变局部点特征、坐标原点、语言条件和查询点数。以 HOT3D 的 ADE 为例：

| 设置 | ADE／m | 可以支持的解释 |
| --- | ---: | --- |
| 默认 AR-H3 | 0.109 | 该组消融的参考设置 |
| 去掉二维局部点特征 | 0.118 | 局部定位信息有增益 |
| 不减共同锚点 | 0.165 | 坐标参数化对学习难度影响明显 |
| 去掉动作语言 | 0.158 | 视觉历史无法完全替代动作条件 |
| 查询点从 8 增至 16 | 0.106 | 更密查询有小幅收益，也增加输出成本 |

这里 0.109 到 0.165 是误差增加约 51.4%，不是“准确率降低 51.4%”。误差、准确率和百分点属于不同量，写结论时不能交换。[论文消融表](https://arxiv.org/html/2606.18558v1#A4.T6)

还应区分“某个设计有帮助”与“已经解释了全部原因”。例如，减去锚点可能缩小坐标数字范围、降低场景原点差异，并保留点间布局；这几种因素在同一次消融中同时变化，不能据此宣称其中某一种机制已被完全隔离。

小幅差异还需要重复实验来判断是否稳定。上表中增加点数带来的 ADE 差值是 0.003 m，表格本身没有给出这项差值的置信区间。后续复现可以在相同视频上做配对比较，并以视频或对象为单位重采样；同一物体的相邻点帧高度相关，不能把它们全部当作独立试验，从而得到过于乐观的不确定性估计。

如果继续研究，可以设计更细的对照：保持量化间隔但改变坐标原点；保持总 token 预算再比较点数与时间长度；在固定可见点集合上比较单候选与多候选；分刚体、关节物体和形变物体报告结果。这些是后续实验建议，并非论文已经给出的结论。

## 9. 机器人迁移：从运动表征到动作策略 {#robotics}

### 9.1 MolmoSpaces 验证的是抓取后的模拟闭环

论文将经过轨迹预测预训练的主干接入 MolmoBot 动作策略，与从 Molmo2 初始化的同结构策略比较。下游输出是机器人关节与夹爪动作，训练监督也已经切换为机器人动作目标。

<figure class="article-figure" id="fig-robot-transfer">
  {{< post-image src="assets/robot-policy-transfer.png" alt="运动轨迹预训练的主干初始化机器人策略，新的连续动作头接受机器人示范监督；模拟执行先由既有策略抓取，再由适配策略抬起、移动和放置" >}}
  <figcaption><span class="article-figure__number">图 4</span><span class="article-figure__text"><strong>迁移主干，再训练动作策略。</strong>上半部分是权重初始化与动作训练，下半部分是模拟中的策略交接；AR 坐标输出头没有直接连接机器人电机。 <a href="assets/robot-policy-transfer.png">查看原图</a></span></figcaption>
</figure>

适配策略接收两路相机的历史图像和当前机器人状态，新接入的 Flow Matching 动作头生成 16 步绝对目标：每步包含七个机械臂关节和一个夹爪量。它使用 10 次生成更新，执行前八个动作后重新观测。在这项实验中，生成迭代数、动作块长度和实际执行长度分别是 **10、16、8**；它们描述不同层次，不能互换。动作监督来自约 20K 条模拟示范的抓取后片段，训练 100K 步。[论文机器人训练设置](https://arxiv.org/html/2606.18558v1#A6.SS1)

这里有一个关键实验条件：**原始 MolmoBot 策略负责靠近与抓取，随后才交给被比较的策略完成抬起、运输和放置。** 因此，实验主要检验抓取后的迁移收益，不能读成从任务开始到结束的整套抓取策略都由新模型承担。

论文报告训练到 10K 步时成功率为 51% 对 19%，最终平均成功率为 76.3% 对 56.0%。最后一组对应 **20.3 个百分点**提升；若写相对提升，则约为 36.3%，必须说明分母是 56.0%。这些是指定模拟任务与 hybrid rollout 条件下的结果。[论文机器人实验](https://arxiv.org/html/2606.18558v1#S4.SS2)

### 9.2 DROID 验证的是机器人视频上的轨迹适配

DROID 实验仍以物体三维点轨迹为监督，在留出的机器人视频片段上比较预测误差与收敛速度。它不是实际机械臂闭环成功率测试。论文也明确将闭环真机验证留作后续工作。

这两组实验形成互补证据：模拟闭环观察任务完成，DROID 视频观察表征能否适应真实机器人视觉分布。它们尚不能替代目标机器人的长时间运行、失败恢复和接触任务测试。

### 9.3 从点轨迹到控制仍需要明确桥梁

假设已经有一组刚体点的预测，如果点对应可靠、点集不退化，可以拟合一个刚体变换；再结合抓取变换，构造末端目标，经过逆运动学、碰撞检查与时间参数化，才得到机器人可跟随的参考。

但这只是一个可能的工程方案，不是所有物体的通用答案。形变物体不能用一个刚体变换概括；点预测若互相不一致，拟合只是选择某种折中；没有接触状态或质量信息，也不能从位置轨迹直接推断需要多大力矩。

在真实系统中还要反复重新观测。先预测两秒未来，并不表示可以两秒不看环境。重新定位、抓取滑移和外部干扰都会改变接下来的可执行路径。

## 10. 权重、显存和延迟：把“4B”拆开看 {#cost}

核对 H3-F30 的固定模型版本 [`3f5e790`](https://huggingface.co/allenai/MolmoMotion-4B-H3-F30/tree/3f5e790a511ff2cdf21c8d2a14cb4d8409c94629) 时，发布目录同时包含原生 `model.pt` 和转换后的四片 safetensors。以下为仓库元数据中的文件大小，使用十进制 GB：

| 项目 | 元数据／推算值 | 含义 |
| --- | ---: | --- |
| 原生 `model.pt` | 17.848 GB | 一种 checkpoint 格式 |
| 四片 safetensors 合计 | 19.404 GB | 另一种转换后的权重格式 |
| safetensors 浮点元素 | 4,850,869,200 | 元数据显示为 F32 存储 |
| 上述元素转为 bf16 的纯权重体积 | 9.702 GB | 元素数 × 2 字节，不含运行开销 |

这两种格式通常对应不同加载路径，不能相加后声称“模型本体需要 37 GB 权重”。但当前原生加载器对远端 ID 调用 `snapshot_download` 时没有筛选文件，**下载目录可能同时包含两种格式**，磁盘预算仍要考虑这一点。[加载器](https://github.com/allenai/molmo-motion/blob/61f5b21b694ad8f854ec7ecd2400005acc73f685/src/molmo_motion/util.py)

格式大小差异也有代码原因：原生配置共享输入嵌入与输出头，转换脚本则将输出头另存。不能将 safetensors 元素总数不加说明地等同于原生网络的独立可训练参数数。本文只下载了配置和文件元数据，**没有加载完整权重测量峰值显存**。[转换逻辑](https://github.com/allenai/molmo-motion/blob/61f5b21b694ad8f854ec7ecd2400005acc73f685/src/molmo_motion/hf_model/convert_molmo_motion_to_hf.py)

真实推理显存还包括 KV cache、视觉与语言中间张量、算子工作区和加载临时副本。训练时又增加梯度、优化器状态与分布式通信开销。更完整的口径可参考[模型与训练指标](/posts/ai/llm-training-metrics/)。

论文在单张 A100、H3、八点的设置下报告：AR 预测 8 步约 37.2 s，预测 32 步约 148.4 s；FM 预测 32 步约 1.1 s。这些是作者指定实验条件中的数值，不能当成本地当前代码的实测，也不能因为输出按 15 fps 排列，就把它叫作 15 Hz 在线预测。

对系统设计最重要的区分是：**未来轨迹的采样间隔、整块预测完成的墙钟时间、机器人执行频率，各有自己的时钟。** 一个预测器可以输出密集的未来轨迹，同时计算很慢；控制器也可以高速执行已经准备好的轨迹，而没有以同样的频率运行大模型。

## 11. 从哪里开始复现 {#reproduce}

可以按三个产物推进：先得到一份能还原坐标与点身份的缓存预测，再得到一个输入、输出和失败记录都完整的单样本推理，最后得到协议固定的留出集报告。每一步都应能独立检查；仅生成一段看起来连贯的视频，还没有核对有效点、尺度和误差口径。

### 11.1 先验证数据与可视化，不下载大模型

仓库随例子提供已保存的预测。可以先运行 CPU 路径，核对数组形状和投影过程：

```bash
git clone https://github.com/allenai/molmo-motion.git
cd molmo-motion
git checkout 61f5b21b694ad8f854ec7ecd2400005acc73f685

# 在自己的隔离环境中安装；完整模型另需仓库列出的依赖
python -m pip install numpy torch pillow matplotlib 'imageio[ffmpeg]'
python -B examples/01_quickstart.py \
  --from-prediction --example davis_car_turn \
  --output davis-car-cached.mp4
```

本文运行过这条缓存预测路径，读到 $(8,30,3)$ 的数组并成功写出 MP4。初次运行缺少 `imageio-ffmpeg` 时，视频后端选择导致编码参数不兼容；补齐该可视化依赖后通过。**这是对缓存读取与可视化的验证，不是重新执行了神经网络推理。**

画面使用固定的 $t_0$ 图像作为背景，再把预测三维轨迹投影回该相机。它能帮助看清轨迹与对象关系，但不能显示真实未来相机的运动，也不自动表示每个投影点在未来都可见。

这一阶段可以先跟踪同一个查询点：确认它在参考图中的像素位置、$C_0$ 中的历史位置和输出轨迹使用同一身份；再检查输出首项对应 $t_0+1$。这两项都通过后，再观察其余点。若画面整体偏移，先回查第 2 节的变换方向、单位和锚点，通常比立刻调整生成参数更有针对性。

### 11.2 再核对完整推理的资源与接口

完整推理前，先检查所选 checkpoint 的 H／F、数据尺度、相机变换、依赖版本和运行设备。仓库提供的基础调用如下，`history_frames` 与点张量应由已经对齐的数据构造：

```python
import torch
from molmo_motion import MolmoMotion, MolmoMotionProcessor

checkpoint = "/path/to/local/MolmoMotion-4B-H3-F30"
processor = MolmoMotionProcessor.from_pretrained(checkpoint)
model = MolmoMotion.from_pretrained(checkpoint)
model._internal = model._internal.to(torch.bfloat16).cuda().eval()

# history_frames: 3 张 RGB PIL 图像
# points_2d: (8, 2)，t0 图像的像素坐标
# points_3d_history: (3, 8, 3)，同一个 C0 坐标系，单位米
inputs = processor(
    history_frames=history_frames,
    points_2d_at_t0=points_2d,
    points_3d_history=points_3d_history,
    action="move the cup to the right",
    future_horizon=30,
)
inputs = {
    key: value.cuda() if torch.is_tensor(value) else value
    for key, value in inputs.items()
}
with torch.inference_mode(), torch.autocast("cuda", dtype=torch.bfloat16):
    output = model.predict_trajectory(**inputs)
print(output.future_3d.shape)  # (8, 30, 3)
print(output.future_text)     # 同时保留原始解码文本用于完整性检查
```

这是接口示例，需要真实输入与模型资源；本文没有运行这一完整模型路径。`_internal` 是当前官方例子采用的内部接口，后续版本可能调整。

### 11.3 有形状，不代表有完整有效的预测

当前包装器在完全解析失败时可以返回全零数组，部分缺失的点帧也会经过默认填充值处理，而其高级输出没有直接暴露完整的有效性掩码。仅检查 `shape == (8,30,3)` 或“所有值有限”不足以证明解码成功。

生成预算也会影响完整性。固定版本实际使用 `160 × future_horizon` 作为默认最大生成 token 数，30 帧对应 4,800；同一函数的说明字符串仍写着较早的 `48 × future_horizon`，应以执行分支为准。这是解码上限，不是保证每次恰好生成这么多 token，也不是未来帧数。若手工缩小预算，输出可能在坐标属性的闭合引号之前截断，解析器便无法恢复该轨迹块。

接入评估或下游系统时，应同时保存原始输出文本，核对时刻和点 ID 覆盖，区分缺失项与合法零坐标，记录解析失败率。失败预测不能通过从分母中删掉难点而悄悄提高分数。[解析与返回逻辑](https://github.com/allenai/molmo-motion/blob/61f5b21b694ad8f854ec7ecd2400005acc73f685/src/molmo_motion/modeling.py)

## 12. 随文算例：不用权重也能检查接口 {#lab}

随文脚本使用合成坐标检查共同锚点、毫米量化、坐标变换、可见性掩码与指标定义。它用于把本文的公式变成可运行检查，不会产生 MolmoMotion 的模型成绩。

下载 [trajectory_contract_lab.py](trajectory_contract_lab.py)，在 Python 3.10+ 环境中运行：

```bash
python -m pip install numpy matplotlib
python -B trajectory_contract_lab.py --output-dir trajectory-lab-output
```

只运行数值检查可以省略 `--output-dir`，此时不需要 Matplotlib。脚本不下载权重、不访问数据集，也不需要 GPU。当前输出可查看 [检查结果 JSON](assets/trajectory-lab-results.json)。

### 12.1 两个点就能看清 FDE 的差别

设两个点在三个未来时刻的三维欧氏误差如下；第二个点在最后一帧不可见，可见性由评估数据提供。

| 点 | 第 1 帧 | 第 2 帧 | 第 3 帧 |
| --- | ---: | ---: | ---: |
| A | 15 mm | 25 mm | 35 mm |
| B | 45 mm | 85 mm | 不计入：不可见 |

ADE 使用五个有效点帧，得到 `(15+25+35+45+85)/5 = 41 mm`。如果 FDE 只评估共同最后一帧，就只剩 A，结果为 35 mm；如果取每个点的最后可见时刻，就使用 A 的 35 mm 和 B 的 85 mm，结果为 60 mm。**预测完全没有改变，仅端点定义改变，FDE 就不同。**

<figure class="article-figure" id="fig-metric-mask">
  {{< post-image src="assets/metric-mask-example.png" alt="两个点的可见帧误差及 ADE、共同最后一帧 FDE、逐点最后可见帧 FDE 的数值对照" >}}
  <figcaption><span class="article-figure__number">图 5</span><span class="article-figure__text"><strong>先确定计分集合，再比较指标。</strong>方形标记表示每个点最后可见的时刻；右侧 41、35、60 mm 来自同一组合成误差。 <a href="assets/metric-mask-example.png">查看原图</a></span></figcaption>
</figure>

五个 PWT 阈值下，命中率依次为 0、0.2、0.8、1、1，平均为 0.6。这里既没有把每个点先平均后再做阈值判断，也没有把不可见点当作零误差；两种改法都会改变问题本身。

### 12.2 把接口错误拦在模型评测之前

脚本还检查三个容易被形状检查遗漏的条件：

- **合法零与缺失不同。** 相对坐标 `(0,0,0)` 表示位置恰好等于共同锚点；缺失点帧保留 NaN 和独立覆盖掩码。示例严格解析器会拒绝截断文本与重复 ID，它不是原仓库解析器的替代实现。
- **有效点上的失败必须显式报错。** 在计分位置写入 NaN 会让实验失败，而不会缩小可见性掩码、让分数变好。真实基准如何处理失败样本，应在评估协议中事先约定。
- **坐标变换必须同时作用于预测与真值。** 同一个刚体变换不会改变欧氏误差；相机运动却可以让静止物体在逐帧相机系中产生位移。先对齐参考系，再计算运动与误差。

量化回环另验证每轴误差不超过 0.5 mm，三维距离误差不超过约 0.866 mm。这是最近整数舍入的编码误差上界，仍然与模型的实际预测误差无关。

## 13. 下游拓展与后续研究 {#extensions}

### 13.1 更密的点与更长的未来

增加点数可以覆盖更多几何，增加未来长度可以表达更长任务，但 AR 输出预算会同时增长。可以研究更紧凑的坐标编码、分层轨迹、连续头或粗到细预测。比较时应控制总计算量，否则无法分辨收益来自表示还是更多资源。

### 13.2 从几何合理到物理可执行

刚体一致性、接触保持、关节限制和碰撞可以作为预测后的检查，也可以进入训练目标或下游规划。它们对应不同假设：对刚体加入距离约束有意义，对衣物直接强制所有点间距离固定则不合适。

### 13.3 让候选选择面对部署条件

若模型产生多个可能未来，需要在不知道真实未来的情况下选择。可探索任务条件评分、可达性代价、碰撞代价或短时闭环执行反馈，并同时报告候选覆盖与实际选中候选的成绩。

### 13.4 论文还展示了轨迹条件视频生成

MolmoMotion 先预测物体上各点的移动轨迹。DaS 再把这些轨迹交给 CogVideoX-5B，生成后续画面。这是论文已经展示的下游实验，与前面提出的后续研究建议分开看。下表将这套组合与单独生成视频的 CogVideoX-5B 和 Wan-14B 对比。[视频生成实验](https://arxiv.org/html/2606.18558v1#S4.SS3)

| 指标 | CogVideoX | Wan | DaS＋MolmoMotion |
| --- | ---: | ---: | ---: |
| 主体一致性 | 0.939 | 0.940 | 0.950 |
| 运动平滑性 | 0.988 | 0.983 | 0.990 |
| 动态程度 | 0.861 | 0.908 | 0.876 |
{.table-numeric .table-compact}

轨迹条件方案在表中的主体一致性和运动平滑性更高，动态程度则低于 Wan。完整表还包含背景一致性和时间一致性；附录说明时间一致性另由相邻帧 CLIP 特征计算，不能把五项都当作同一种运动误差。[论文表 2](https://arxiv.org/html/2606.18558v1#S4.T2)、[指标定义](https://arxiv.org/html/2606.18558v1#A6.T8)

这些分数评价视频外观与时序性质，没有直接测量机器人动作可行性。动作越大也不必然越正确：静止片段中的错误运动可以提高动态程度，却违背任务。若要进一步证明运动控制能力，还应比较生成视频中的物体轨迹与输入条件是否一致，并报告误差和失败案例。这个检查比仅观察“视频看起来流畅”更贴近三维轨迹接口的目的。

### 13.5 与相邻论文一起阅读

比较相邻工作时，先看**给定条件是什么、输出表示是什么**，再看模型大小和指标。

| 工作 | 关键条件 | 输出与用途 |
| --- | --- | --- |
| [Track2Act](https://homangab.github.io/track2act/) | 当前图像与目标图像等视觉条件 | 预测二维点轨迹，得到运动计划，再用机器人残差策略修正 |
| [ObjectForesight](https://objectforesight.github.io/) | 参考帧几何、物体掩码与过去位姿 | 预测刚体未来六自由度位姿，强调对象几何与多种可能运动 |
| MolmoMotion | 历史观测、查询点三维历史与动作语言 | 预测指定物体点的未来三维位置，可迁移主干或提供运动条件 |
| [PointWorld](https://point-world.github.io/) | RGB-D 观测与候选机器人动作，动作也表示成三维点流 | 预测动作条件下的场景三维点流，供 MPC 比较候选动作 |
{.table-readable}

PointWorld 尤其适合帮助理解“运动先验”与“动作条件动力学”的接口差别。给定“把杯子推过去”，与给定一段具体的机械臂运动、询问场景将怎样响应，提供的信息并不相同；即使输出都包含三维点，也不是同一个预测问题。

[ViPE](https://research.nvidia.com/labs/toronto-ai/vipe/) 解释从普通视频得到相机几何与近似度量深度的路径，适合继续理解伪标签的来源；[MolmoBot](https://github.com/allenai/molmobot) 对应本文的动作策略迁移背景；[Diffusion as Shader／DaS](https://arxiv.org/abs/2501.03847) 则解释三维轨迹怎样成为视频生成的控制条件。

把这些工作连起来看，问题会更具体：上游几何误差怎样传给轨迹预测，运动预训练究竟帮助了动作学习的哪一部分，以及在线执行是否能够修正预测失误。每一个问题，都比单纯比较模型名字或参数量更接近系统实际表现。

## 图像上的轨迹向右移了 20 像素，物体动了吗？ {#worked-case}

在两帧图像中同时追踪杯沿和桌面固定标记。杯沿向右移动 20 px，标记也向右移动 20 px。若两者深度相近，且局部相机运动近似为共同平移，相减后的相对位移接近零。

换成杯沿右移 20 px、标记右移 5 px，局部残差约为 15 px。这个差值适合做初筛。遇到相机旋转、明显视差或遮挡，还要恢复几何和可见性，不能直接把像素残差送给末端控制器。

## 阅读自测与验收

<details class="blog-question">
<summary>1. MolmoMotion 的主要输出是关节动作吗？</summary>

不是，是固定参考系中的物体点三维轨迹。机器人执行还需要适配。

[回看物体点轨迹的作用](#representation)

</details>

<details class="blog-question">
<summary>2. 共同锚点是每个点自己的起点吗？</summary>

所有点共享第一个查询点在参考时刻的位置。例如参考点在 1.0 m、第二个点在 1.3 m，减去共同锚点后，第二个点仍有 0.3 m 的偏移。若分别减去各自起点，就丢掉了这一相对位置。

[回看共同锚点与毫米量化](#section-2-2)

</details>

<details class="blog-question">
<summary>3. 毫米量化是否意味着毫米级预测精度？</summary>

毫米是表示的量化间隔。若真实位置是 120 mm，预测是 160 mm，两者都可精确编码为整数，实际误差仍有 40 mm。还应对齐参考坐标、单位和有效点掩码。

[回看共同锚点与毫米量化](#section-2-2)

</details>

<details class="blog-question">
<summary>4. 10 次 Flow Matching 更新是否表示 10 个未来动作？</summary>

每轮更新修改整张未来轨迹张量。未来包含多少时刻由输出形状决定，覆盖多长时间还取决于采样间隔。迭代次数只记录生成过程做了多少轮更新。

[回看生成和预测的时间轴](#23-三个时间概念要分开)

</details>

<details class="blog-question">
<summary>5. 论文 best-of-5 与当前默认评估可直接比较吗？</summary>

先查两边是否都生成五个候选、用同一指标选优，并在相同起点和有效点上聚合。若选择时用了未来真值，还要区分离线择优结果和部署时能自行选出的轨迹。

[回看轨迹评估的采样条件](#evaluation)

</details>

<details class="blog-question">
<summary>6. 训练日志里的 test loss 是否必然来自独立留出集？</summary>

不是。当前默认 human 训练已合并原 train／test 条目，需要核对实际清单。

[回看测试损失的数据来源](#section-5-3)

</details>

<details class="blog-question">
<summary>7. 机器人迁移成功率是否证明真实机械臂已经闭环验证？</summary>

不证明。模拟闭环与 DROID 视频轨迹评估需要分开阅读。

[回看机器人迁移的实验设置](#robotics)

</details>

**动手验收** 选两个参考点，保留共同锚点、长度单位、有效掩码和未来时刻，往返恢复原轨迹。核对训练与留出集的来源，把生成步数、量化间隔和候选选择规则分开报告。

## 参考资料

1. [MolmoMotion 论文 v1](https://arxiv.org/html/2606.18558v1)：任务定义、模型、实验与附录。
2. [MolmoMotion 固定版本仓库](https://github.com/allenai/molmo-motion/tree/61f5b21b694ad8f854ec7ecd2400005acc73f685)：本文核对的实现快照。
3. [H3-F30 模型卡](https://huggingface.co/allenai/MolmoMotion-4B-H3-F30)与[H1-F32 模型卡](https://huggingface.co/allenai/MolmoMotion-4B-H1-F32)：发布接口。
4. [MolmoMotion-1M 数据卡](https://huggingface.co/datasets/allenai/molmo-motion-1m)与[PointMotionBench](https://huggingface.co/datasets/allenai/PointMotionBench)：数据组织与重建。
5. [机器人迁移配方](https://github.com/allenai/molmo-motion/tree/61f5b21b694ad8f854ec7ecd2400005acc73f685/robotics)：动作策略适配与模拟评估。
