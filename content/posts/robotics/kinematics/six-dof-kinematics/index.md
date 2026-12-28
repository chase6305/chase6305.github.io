---
title: "六轴机器人正逆运动学与工具坐标变换"
date: 2021-12-07
lastmod: 2026-12-27
draft: false
tags: ["Kinematics", "Inverse Kinematics", "C++"]
categories: ["机器人技术"]
authors: ["chase"]
images: ["assets/frame-chain.webp"]
summary: "从 World、Base、Flange、TCP 坐标链建立六轴 FK，串联 Elfin05 历史 DH 模型、腕心分解与数值验证，说明解析解的适用边界。"
showToc: true
TocOpen: true
hidemeta: false
comments: false
description: "从 World、Base、Flange、TCP 坐标链建立六轴 FK，串联 Elfin05 历史 DH 模型、腕心分解与数值验证，说明解析解的适用边界。"
contentLanguage: "zh-CN"
reading_prerequisites: "DH 参数、矩阵变换与 C++"
reading_focus: "从工具目标反推法兰位姿，再把六轴逆解逐个代回正运动学。"
related_posts:
  - "/posts/robotics/kinematics/seven-dof-kinematics"
  - "/posts/robotics/kinematics/jacobian"
math: true
---

给六轴机械臂指定一个工具位姿，肩、肘和手腕可能有好几种摆法。怎样从机械臂的几何尺寸出发，逐个找出这些关节角组合？

<!-- reading-guide -->

## 简介

本文保留 Elfin05 的历史模型分析与 C++ 算法片段。下方数值描述的是示例坐标系，不是厂商当前标定参数；真实设备必须以对应型号手册、URDF 和控制器零位约定核对。

C++ 部分依赖原工程的 `Kinematics`、`Pose`、矩阵类型及辅助函数，不是独立可编译程序。阅读重点是腕心分解、候选分支与 FK 验证；如需独立数值 IK 示例，可继续阅读 Pinocchio 文章。

## 机器人正运动学

先把问题分成两个方向：**正运动学（FK）**给定关节角，计算工具在哪里；**逆运动学（IK）**给定工具目标，寻找可以实现它的关节角。同一个关节向量只有一个确定的 FK 结果，但同一目标可能没有逆解，也可能对应多个构型。

### 先读懂变换矩阵的两个坐标系

本文用 $ {}^AT_B$ 表示“B 坐标系在 A 中的位姿”，同时把 B 中的点坐标换算到 A 中。它包含旋转 $ {}^AR_B$ 和 B 原点在 A 中的位置 $ {}^Ap_B$：

$$
\begin{bmatrix}{}^Ap\\1\end{bmatrix}
=\underbrace{\begin{bmatrix}{}^AR_B&{}^Ap_B\\0&1\end{bmatrix}}_{{}^AT_B}
\begin{bmatrix}{}^Bp\\1\end{bmatrix}.
$$

例如 B 相对 A 绕 z 轴转过 90°，且 B 原点位于 A 的 $(1,0,0)$ m。B 中的点 $(0.2,0,0)$ m，换到 A 中是 $(1,0.2,0)$ m：先按坐标轴朝向旋转，再加原点平移。直接给三个坐标各加一个偏移会漏掉旋转。

变换链按相邻坐标系连接：$ {}^0T_2={}^0T_1{}^1T_2$。中间的 1 对应同一个坐标系，所以可以接起来；乘法顺序倒过来通常表示另一个变换。逆矩阵为

$$
({}^AT_B)^{-1}={}^BT_A=
\begin{bmatrix}R^T&-R^Tp\\0&1\end{bmatrix},
$$

其中 $R={}^AR_B$、$p={}^Ap_B$。平移部分是 $-R^Tp$，不是只把 $p$ 改成负号。可以用[这个可运行的坐标变换例子](frame_chain_check.py)核对点变换、逆变换以及后文的基座—法兰—工具换算；[Modern Robotics 的齐次变换说明](https://modernrobotics.northwestern.edu/nu-gm-book-resource/3-3-1-homogeneous-transformation-matrices/)给出了同一乘法规则。

<figure class="article-figure">
{{< post-image src="assets/frame-chain.webp" alt="机械臂上世界、基座、法兰与工具中心点四个坐标系的位置，以及基座外参、正运动学和工具外参组成的关系链" >}}
<figcaption><span class="article-figure__number">图 1</span><span class="article-figure__text">World 是外部参考系，Base 是机器人基座，Flange 是法兰，TCP 是工具中心点。下方连线表示坐标系关系；工具外参固定时，法兰转动也会改变 TCP 的位置。图中机械臂只说明这些位置关系，不对应下文的具体 DH 尺寸。</span></figcaption>
</figure>

### DH 表如何变成一次 FK

每一行 DH 参数定义相邻两节坐标系之间的变换 $ {}^{i-1}T_i(q_i)$，六个矩阵依次相乘得到 $ {}^0T_6$。如果还装了夹爪，需要再乘固定的工具变换 $ {}^6T_{\mathrm{tcp}}$。因此“第六轴法兰到达目标”与“夹爪指尖到达目标”通常不是同一个要求。

阅读下面的图、表和代码时，按“关节轴方向 → 相邻变换 → 连乘 → 工具外参”的顺序核对。DH 只是一种建模约定；得到相同物理运动的其他坐标系定义，参数表可以看起来很不一样。

![六轴机械臂尺寸与各关节坐标轴的对应示例](Elfin05_DH.png "Elfin05_DH")

各关节坐标系确定的通用方法：

 1. 坐标系的Z轴，与各关节的旋转中心轴线重合
 2. 坐标系的X轴，与沿着相邻两个Z轴的公垂线重合
 3. 坐标系的Y轴，可以通过右手定则来确定

相邻 Z 轴相交时，公法线长度为零，可选择垂直于两轴所在平面的 X 方向；相邻轴平行时，公法线存在选择自由，需要固定原点与正方向。Y 轴始终按右手系由 Z 与 X 确定，不存在通用的“沿下一个 X 轴延长线取 Y”规则。

本文 MATLAB 段采用标准 DH：`RotZ(theta) TransZ(d) TransX(a) RotX(alpha)`。以下表格已统一到该段模型；机械零位偏置需单独明确，不把旋转变量、sigma 与 offset 混在同一列。


本例的非零长度参数是 `d1=220 mm`、`a2=455 mm`、`d4=495 mm` 和 `d6=-155 mm`；负号来自所选坐标轴方向。表中所有关节角均为变量 `qi`，没有额外添加 90° 零位偏置。换用另一套 DH 坐标系时，应重新核对参数和关节偏置，不能混用不同来源的表格。

### DH 参数表

| 关节(*i*) | 扭角(*α*) | 连杆长度(*a*) | 关节偏距(*d*) | 关节角(*θ*) | 工作范围 |
|-----------|-----------|---------------|---------------|-------------|-----------|
| 1 | 90° | 0 | 220mm | q1 | 示例 ±360° |
| 2 | 0° | 455mm | 0 | q2 | 示例 ±360° |
| 3 | 90° | 0 | 0 | q3 | 示例 ±360° |
| 4 | 90° | 0 | 495mm | q4 | 示例 ±360° |
| 5 | 90° | 0 | 0 | q5 | 示例 ±360° |
| 6 | 0° | 0 | -155mm | q6 | 示例 ±360° |

**参数说明：**

- *α*: 关节扭转角，相邻两连杆之间的角度（绕 X 轴）
- *a*: 连杆长度，相邻两关节轴线间的垂直距离
- *d*: 关节偏距，沿关节轴线的位移
- *θ*: 关节角度，相邻两连杆间的夹角（绕 Z 轴）


### MATLAB 模型

代码长度单位为米，角度为弧度，依赖 Peter Corke Robotics Toolbox 的 Link/SerialLink 接口。

```matlab
% Link函数调用格式： L（i）=Link( [theta，D，A，alpha，sigma]，‘convention’)
% 其参数与D-H参数相对应
% 前四个参数依次表示：参数‘theta’代表关节角，参数‘D’代表横距，
% 参数‘A’代表杆件长度，参数‘alpha’代表扭转角，参数‘sigma’代表关节类型：0代表旋转关节，非0代表移动关节，默认值为0。
% 参数 ‘convention’ 表示使用D-H参数法创建机器人模型的类型：
% ‘standard’表示采用标准D-H参数法创建机器人模型；‘modified’表示采用该改进D-H参数法创建机器人模型，默认值为'standard'，代码中使用默认值。
clear;
clc;
%建立机器人模型
%       theta    d        a        alpha     sigma
L1=Link([0       0.220     0        pi/2       0     ],'standard'); %定义连杆的D-H参数
L2=Link([0       0         0.455     0         0     ],'standard');
L3=Link([0       0         0        pi/2       0     ],'standard');
L4=Link([0       0.495     0        pi/2       0     ],'standard');
L5=Link([0       0         0        pi/2       0     ],'standard');
L6=Link([0       -0.155    0         0         0     ],'standard');
L = [L1 L2 L3 L4 L5 L6];
L(1).qlim =[-2*pi, 2*pi];
L(2).qlim =[-2*pi, 2*pi];
L(3).qlim =[-2*pi, 2*pi];
L(4).qlim =[-2*pi, 2*pi];
L(5).qlim =[-2*pi, 2*pi];
L(6).qlim =[-2*pi, 2*pi];
robot=SerialLink(L,'name','manman'); %连接连杆，机器人取名manman
figure(1);
robot.display();
teach(robot);
```


### 六自由度机器人逆运动学求解步骤

下面先统一在上面的标准 DH 模型中讨论，目标写成齐次矩阵 $ {}^0T_6$。如果输入是世界坐标中的 TCP 位姿，必须先用基座外参和工具外参换算：

$$
\phantom{}^0T_6=({}^wT_0)^{-1}\,{}^wT_{\mathrm{tcp}}\,({}^6T_{\mathrm{tcp}})^{-1}.
$$

同一个欧拉角数组可以对应不同的轴序、内旋/外旋约定；进入几何求解前先得到约定明确的旋转矩阵。

| 步骤 | 输入/输出 | 操作 | 说明 |
|------|-----------|------|------|
| 输入 | 基座中的末端矩阵 $ {}^0T_6$ | 先完成坐标与工具换算 | 长度使用米，旋转属于 SO(3) |
| 输出 | [*q1,q2,q3,q4,q5,q6*] | - | 6个关节角度值 |
| 1 | 提取位置 $p_{06}$ 与旋转 $R_{06}$ | 分离位置和姿态 | 不是直接把任意欧拉角当作后三轴角度 |
| 2 | $p_w=p_{06}-d_6R_{06}e_z$ | 求腕心 | 本 DH 表的 $d_6=-0.155$ m；负号必须保留 |
| 3 | 由腕心求前三轴候选 | 几何求解 | 分支数受可达性和退化情况影响 |
| 4 | 用前三轴计算 $R_{03}$ | 正运动学 | 与上述 DH 约定一致 |
| 5 | $R_{36}=R_{03}^{T}R_{06}$ | 提取腕部相对旋转 | 这是旋转矩阵关系，不是完整位姿逆变换 |
| 6 | 按后三轴的 DH 旋转关系求解 | 腕部分支 | 处理腕部奇异，不能直接套任意欧拉角反解 |
| 7 | 周期展开、限位筛选、FK 回代 | 验证与选解 | 最后才按连续性、碰撞或其他任务目标选择 |
{.table-readable}

**注意事项：**

- 步骤 3 在常见非退化构型下枚举最多 4 类前三轴候选
- 步骤 6 对每个有效候选枚举最多 2 类腕部候选
- 非奇异且几何可达时最多枚举 8 类候选；奇异、限位或分支重合会改变有效解数量
- 最后步骤选取关节角范围内的最近解

### 无需 MATLAB 的 DH 验收

下载 [dh_fk_check.py](dh_fk_check.py)，安装 NumPy 后运行 `python -B dh_fk_check.py`。脚本直接使用上表参数，先核对零角度位姿，再随机抽取 100 组关节角，用关节轴叉积得到的位置 Jacobian 与中心差分比较，同时检查上述腕心公式。

在这套**无额外零位偏置**的模型中，$q=0$ 得到 $R_{06}=I$，末端位置为：

$$
p_{06}=[0.455,0,-0.430]^T\ \mathrm{m}.
$$

它不是机器人厂家定义的“零位姿态”；如果另一段程序给出不同结果，应先比较 DH 约定、长度符号和 offset，而不是先调逆解参数。

这里验证的是 DH 表、数值实现和腕心关系的内部一致性。它没有复现下面依赖原工程的 C++ 逆解，也不能替代独立测量、碰撞检查或实机标定。



### C++ 工程片段

以下片段使用原项目常量与工具外参，不与上面的教学 DH 表自动等价。 其中 `M_PI_set` 表示 π，关节角为弧度；`lim` 假定有限输入和有效的有限限位区间。

腕部按 `Rz(q4) Rx(π/2) Rz(q5) Rx(π/2) Rz(q6)` 分解，奇异时保留当前 q4，用带象限的 `atan2` 求耦合角，并只按 2π 周期展开 q6。先验证三角不等式和三角函数定义域，单独处理腕部奇异，再筛选限位；最后对每个候选执行 FK，检查位置与旋转角残差。无效候选不可因“距离当前角度最近”而被返回。



```cpp
/**
 * @description: 计算逆运动学，即计算不正确的角度，将有8个解决方案（但并非所有解决方案都有效）
 * 				 tcp.position tcp位置 ；  tcp.orientation tcp方向....
 * @param[in] tcp: 机器人位置+姿态[x,y,z,ox,oy,oz]
 * @param[in] current: 机器人当前关节角
 * @param[in & out] solutions:记录有效的解决方案
 */
void Kinematics::computeInverseKinematicsCandidates(const Pose& tcp, const JointAngles& current, std::vector<KinematicsSolutionType> &solutions)
{
    solutions.resize(8); // 后续按 0..7 写入，调用方无需预先分配八个元素
    // 1. 逐步计算Angle 0,在TCP 外计算Transformations Matrix T06,通过手腕长度->手腕中心点 沿着TCP方向转换TCP
    // 通过手腕中心点到地面的投影的arctan计算angle 0 ,产生两个可能的解决方案，称为前向解决方案和后向解决方案
    double sinx = sin(tcp.orientation[X]);
    double cosx = cos(tcp.orientation[X]);
    double siny = sin(tcp.orientation[Y]);
    double cosy = cos(tcp.orientation[Y]);
    double sinz = sin(tcp.orientation[Z]);
    double cosz = cos(tcp.orientation[Z]);
    // 设置转换矩阵 T06 ，左上3X3部分是zyx模型中是那个欧拉角中的旋转矩阵
    // （实际上只需要第三列和第四列 除了计算所有内容以调试）  x-y-z固定角 (http://www-home.htwg-konstanz.de/~bittel/ain_robo/Vorlesung/02_PositionUndOrientierung.pdf)
    HomMatrix T06 ;
    // 绕动轴X-Y-Z旋转（固定角）
     T06  <<
            cosz*cosy,	cosz*siny*sinx-sinz*cosx,	cosz*siny*cosx+sinz*sinx,	tcp.position[0],
            sinz*cosy,	sinz*siny*sinx+cosz*cosx,	sinz*siny*cosx-cosz*sinx,	tcp.position[1],
            -siny,		cosy*sinx,					cosy*cosx,					tcp.position[2],
            0,			0,							0,							1 ;

    T06 *= view2Hand.inverse();

    HomVector wcp_from_tcp_perspective = { 0,0, HandLength,1 }; // 第三个是末端到腕部的距离
    HomVector wcp = T06 * wcp_from_tcp_perspective; // 腕部的位置
    // 通过手腕位置计算在XOY平面下的投影--底角，我们有两种可能的解决方案，向前看和向后看;
    // 根据tcp x 坐标的符号，我们将两个解决方案分配给向前和向后的角度
    double angle0_solution1 = atan2( wcp[Y],  wcp[X]);
    double angle0_solution2 = atan2(-wcp[Y], -wcp[X]);
        // singularity check: if we are right above the origin, keep angle0
    // 奇异性检测: 如果我们在原点上方，则保持角度0
    if ((fabs(wcp[Y]) < floatPrecision) &&  (fabs(wcp[X]) < floatPrecision)) {
        angle0_solution1 = current[0];
        angle0_solution2 = M_PI_set_2 - current[0];
    }
    // 初始化向前和向后的角度值
    double angle0_forward = 0;
    double angle0_backward = 0;

    //判断 X 是否为非负值
    bool tcpXPositive = tcp.position[X] >= 0;

    if (tcpXPositive) {
        angle0_forward =  angle0_solution1;
        angle0_backward = angle0_solution2;
    } else {
        angle0_forward =  angle0_solution2;
        angle0_backward = angle0_solution1;
    }

    // 2.计算anlge1和anlge2，使用joint1 , joint2 和joint3 的三角形
    // 三角形的边 a= 前臂长，b=上臂长 ，c = 距离（wcp和base）,用余弦定理计算角度

    // 计算关节1和wcp的高度差
    double z_distance_joint1_wcp = wcp[Z] - HipHeight; // TCP - 220
    // 计算基座和wcp的俯视图的斜边长
    double distance_base_wcp_from_top = hypothenuseLength(wcp[X],wcp[Y]); // 求解平方和

    // 计算三角形的c边（门字形） z_distance_joint1_wcp 和 distance_base_wcp_from_top
    double c = hypothenuseLength( z_distance_joint1_wcp , distance_base_wcp_from_top );		// 机器人J0-J1轴线相交点到机器人腕部的距离
    double b = UpperArmLength;																// 机器人J1-J2的轴线长
    double a = TotalForearmLength;															// 机器人J2-J3的轴线长
    double alpha = triangleAlpha(a,b,c); 			// 计算TotalForearmLength对应的夹角
    double gamma = triangleGamma(a,b,c);			// 计算三角形的c边对应的夹角

    // 翻转标志: 三角形是出于翻转位置还是非翻转位置
    double flipFlag_forward = tcpXPositive ? 1.0 : -1.0;
    double flipFlag_backward = tcpXPositive ? -1.0 : 1.0;

    // 计算J2肘部在下和肘部在上的角度
    double delta_forward = atan2(z_distance_joint1_wcp, flipFlag_forward * distance_base_wcp_from_top);
    double delta_backward = atan2(z_distance_joint1_wcp, flipFlag_backward * distance_base_wcp_from_top);

    // 计算angle1的4种可能 已知三边长c/b/a求角度
    double angle1_forward_sol1  = - (M_PI_set_2 - ( delta_forward + alpha));
    double angle1_forward_sol2  = - (M_PI_set_2 - ( delta_forward - alpha));
    double angle1_backward_sol1 = - (M_PI_set_2 - ( delta_backward + alpha));
    double angle1_backward_sol2 = - (M_PI_set_2 - ( delta_backward - alpha));

    // 记录angle2两种可能
    double angle2_sol1 = gamma - M_PI_set;
    double angle2_sol2 = M_PI_set  - gamma;

    // 3.计算angle3 /angle4 /angle5
    // 先计算旋转矩阵R03，再计算Inverse R03 （等于转置矩阵）
    // 最后取出T06的R06，通过计算逆R03 × R06 得出 R36，通过求解R36 计算angle3-4-5
    computeIKUpperAngles(tcp, current, PoseConfigurationType::PoseDirectionType::FRONT, PoseConfigurationType::PoseFlipType::NO_FLIP,
            angle0_forward, angle1_forward_sol1, angle2_sol1, T06, solutions[0], solutions[1]);

    computeIKUpperAngles(tcp, current, PoseConfigurationType::PoseDirectionType::FRONT, PoseConfigurationType::PoseFlipType::FLIP,
            angle0_forward, angle1_forward_sol2, angle2_sol2, T06, solutions[2], solutions[3]);

    computeIKUpperAngles(tcp, current, PoseConfigurationType::PoseDirectionType::BACK, PoseConfigurationType::PoseFlipType::NO_FLIP,
            angle0_backward, angle1_backward_sol1, angle2_sol1, T06, solutions[4], solutions[5]);

    computeIKUpperAngles(tcp, current, PoseConfigurationType::PoseDirectionType::BACK, PoseConfigurationType::PoseFlipType::FLIP,
            angle0_backward, angle1_backward_sol2, angle2_sol2, T06, solutions[6], solutions[7]);

}

/**
 * @description: 计算TCP的最后三个角度和前三个角度（2种解）
 * @param[in] tcp:机器人位置+姿态
 * @param[in] current:机器人当前关节角
 * @param[in] poseDirection:肘部在上还是在下
 * @param[in] poseFlip:翻转或非翻转
 * @param[in] angle0:所计算的关节角J0
 * @param[in] angle1:所计算的关节角J1
 * @param[in] angle2:所计算的关节角J2
 * @param[in] T06:转换矩阵T06
 * @param[in & out] sol_up:解决方案（因存在两种解，分别存储）
 * @param[in & out] sol_down:解决方案（因存在两种解，分别存储）
 */
void Kinematics::computeIKUpperAngles(
        const Pose& tcp, const JointAngles& current,
        PoseConfigurationType::PoseDirectionType poseDirection,
        PoseConfigurationType::PoseFlipType poseFlip,
        double angle0, double angle1, double angle2, const HomMatrix &T06,
        KinematicsSolutionType &sol_up, KinematicsSolutionType &sol_down)
{

    // UP
    sol_up.config.poseFlip = poseFlip;						// 翻转或非翻转，根据输入而定
    sol_up.config.poseDirection = poseDirection;			// 肘部在上或在下，根据输入而定
    sol_up.config.poseTurn = PoseConfigurationType::UP;		// 向上
    sol_up.angles[0] = angle0;
    sol_up.angles[1] = angle1;
    sol_up.angles[2] = angle2;

    // DOWN
    sol_down.config.poseFlip = poseFlip;					// 翻转或非翻转，根据输入而定
    sol_down.config.poseDirection = poseDirection;			// 肘部在上或在下，根据输入而定
    sol_down.config.poseTurn = PoseConfigurationType::DOWN;	// 向下
    sol_down.angles[0] = angle0;
    sol_down.angles[1] = angle1;
    sol_down.angles[2] = angle2;

    // 先计算旋转矩阵R03，再计算Inverse R03 （等于转置矩阵）
    // 最后取出T06的R06，通过计算Inverse R03 × R06 得出 R36，通过求解R36 计算angle3-4-5

    HomMatrix T01, T12, T23;
    // 计算矩阵 T01-T12-T23
    computeDHMatrix(HIP, 		angle0, 					T01);
    computeDHMatrix(UPPERARM, 	(angle1 - radians(90.0)), 	T12);
    computeDHMatrix(FOREARM, 	(angle2 - radians(90.0)), 	T23);

    for (int  i = 0; i < 3; ++i)
    {
        for (int j = 0; j < 3 ;++j)
        {
            if( fabs(T01(i,j)) > 0.0   && fabs(T01(i,j)) < (0.0 + floatPrecision) )
            {	T01(i, j) = 0.0;}
            if( fabs(T12(i,j)) > 0.0   && fabs(T12(i,j)) < (0.0 + floatPrecision) )
            {	T12(i, j) = 0.0;}
            if( fabs(T23(i,j)) > 0.0   && fabs(T23(i,j)) < (0.0 + floatPrecision) )
            {	T23(i, j) = 0.0;}
        }
    }

    // 根据矩阵T01-T12-T23 ，提取其姿态矩阵 R01-R12-R23
    RotationMatrix R01 = T01.topLeftCorner(3,3);
    RotationMatrix R12 = T12.topLeftCorner(3,3);
    RotationMatrix R23 = T23.topLeftCorner(3,3);

    // 求姿态矩阵 R02-R03
    RotationMatrix R02 = R01*R12;
    RotationMatrix R03 = R02*R23;
    RotationMatrix R03_inv = R03;
    // 通过手动转置来计算R03的逆 R03_inv = R03.inverse();
    swap(R03_inv(0,1), R03_inv(1,0));
    swap(R03_inv(0,2), R03_inv(2,0));
    swap(R03_inv(1,2), R03_inv(2,1));

    // 提取T06的姿态矩阵R06
    RotationMatrix R06 = T06.topLeftCorner(3,3);
    RotationMatrix R36 = R03_inv * R06;

    // 本片段的腕部约定满足 R36(2,2) = -cos(q5)。
    // hypot 保留两个 sin(q5) 分量；包括 Rzz=+1 时的 q5=pi 分支。
    sol_up.angles[4] = atan2(std::hypot(R36(1,2), R36(0,2)), -R36(2,2));
    sol_down.angles[4] = -sol_up.angles[4];

    // atan2 返回弧度，范围 [-pi, pi]。


    // 判断象限

    double sin_angle4_1 = sin(sol_up.angles[4]);
    double sin_angle4_2 = - sin_angle4_1;

    double cos_angle4_1 = cos(sol_up.angles[4]);
    // 5-6.计算angle4和angle6
    // q5 为 0 或 pi 时腕部奇异，需要固定一个角，再解耦合角。
    if ( pow(sin_angle4_1 , 2) < floatPrecision)
    {
        // 保持angle4（弯头）稳定，仅移动其他角度 或 直接为零
        sol_up.angles[3] = current[3] == 0 ? 0 : current[3];
        sol_down.angles[3] = current[3] == 0 ? 0 : current[3];

        // q5=0 时 q4-q6 耦合；q5=pi 时 q4+q6 耦合。
        double coupled_angle;
        if( cos_angle4_1 > 0 ) 	// angle5 = 0
        {
            coupled_angle = atan2(R36(1, 0), R36(0, 0)); // q4-q6，保留象限
            sol_up.angles[5] = sol_up.angles[3] - coupled_angle;
            sol_down.angles[5]= sol_down.angles[3] - coupled_angle;
        }
        else		// q5 = pi（180度）
        {
            coupled_angle = atan2(-R36(1, 0), -R36(0, 0)); // q4+q6，保留象限
            sol_up.angles[5]  = coupled_angle  - sol_up.angles[3];
            sol_down.angles[5]= coupled_angle  - sol_down.angles[3];
        }
        // 只按完整 2pi 周期寻找更接近当前值的代表；pi 会改变姿态
        while ((abs( sol_up.angles[5] - current[5]) > abs( sol_up.angles[5] + (2 * M_PI_set) - current[5]))
            && (sol_up.angles[5] + (2 * M_PI_set) <= actuatorConfigType[5].maxAngle))
        {
            sol_up.angles[5]   += (2 * M_PI_set);
            sol_down.angles[5] += (2 * M_PI_set);
        }
        while ((abs( sol_up.angles[5] - current[5]) > abs( sol_up.angles[5] - (2 * M_PI_set) - current[5]))
           && (sol_up.angles[5] - (2 * M_PI_set) >= actuatorConfigType[5].minAngle))
        {
            sol_up.angles[5]   -= (2 * M_PI_set);
            sol_down.angles[5] -= (2 * M_PI_set);
        }
    }
    else
    {
        // 在这里开始，sin_angle_4_x不接近 0  则
        sol_up.angles[5]   = atan2( - R36(2,1)/sin_angle4_1, R36(2,0)/sin_angle4_1);
        sol_down.angles[5] = atan2( - R36(2,1)/sin_angle4_2, R36(2,0)/sin_angle4_2);

        sol_up.angles[3]   =  atan2( R36(1,2)/sin_angle4_1, R36(0,2)/sin_angle4_1);
        sol_down.angles[3] =  atan2( R36(1,2)/sin_angle4_2, R36(0,2)/sin_angle4_2);
    }
    // 6轴串联关节机器人有三种奇点：腕部奇点，肩部奇点，肘部奇点。
    //   1、腕部奇点发生在4轴和6轴重合(平行)时。
    //   2、肩部奇点发生在腕部中心位于1轴旋转中心线时。
    //   3、肘部奇点发生在腕部中心和2轴3轴一条线 。
    // 解决办法：
    //  1.在规划路径中尽可能的避免机器人经过奇异点。
    //  2.结合机器人运动学，优化机器人反解算法，确保在奇异点附近伪逆解的稳定性 。
    //  3.
}
}
```

求多解



```cpp
/**
 * @description: 根据所计算机械手逆解,生成更多的解
 * @param joints[in]:各关节角度
 * @param ik[in]:中间处理结果
 * @param new_ik[out]:所有的解
 */
void Kinematics::generate_all_ik(const std::vector<std::vector<double>> &joints, std::vector<double> &ik, std::vector<std::vector<double>> &new_ik)
{
    size_t i = ik.size();

    if (i == joints.size())
    {
        new_ik.push_back(ik);
        return;
    }
    //
    for (auto &j : joints[i])
    {
        ik.push_back(j);
        generate_all_ik(joints, ik, new_ik);
        ik.pop_back();
    }
}


/**
 * @description: return all possible joint value in [min_position, max_position)
 * @param[in] max_position: 最大关节角
 * @param[in] min_position: 最小关节角
 * @param[in] joint: 关节角
 * @return[out] results :所有在关节角范围的可能存在的关节角数值
 */
std::vector<double> Kinematics::lim(const double &max_position,const double &min_position, double joint)
{
    std::vector<double> results;

    // 判断关节角越界问题,将越界的解 正负2 PI 缩回到关节角范围内
    if (joint >= max_position)
    {
        while (joint >= max_position)
        {
            joint -= 2 * M_PI_set;
        }

        while (joint >= min_position)
        {
            results.push_back(joint);
            joint -= 2 * M_PI_set;
        }
    }
    else if (joint < min_position)
    {
        while (joint < min_position)
        {
            joint += 2 * M_PI_set;
        }

        while (joint < max_position)
        {
            results.push_back(joint);
            joint += 2 * M_PI_set;
        }
    }
    else    // 在关节角范围内
    {
        // 把原先的结果放进results
        results.push_back(joint);

        double joint_tmp = joint - 2 * M_PI_set;
        while (joint_tmp >= min_position)
        {
            results.push_back(joint_tmp);
            joint_tmp -= 2 * M_PI_set;
        }
        joint_tmp = joint + 2 * M_PI_set;
        while (joint_tmp < max_position)
        {
            results.push_back(joint_tmp);
            joint_tmp += 2 * M_PI_set;
        }
    }
    return results;
}


/**
 * @description: return all possible joint value in [min_position, max_position) 根据关节角范围求更多的解 std::vector<KinematicsSolutionType>
 * @param[in] Solution: 机械比逆接所得的8组解
 * @param[out] MoreSolutions: 所有在关节角范围的可能存在的关节角数值
 */
void Kinematics::ToLimits(const std::vector<KinematicsSolutionType> &Solution, std::vector<KinematicsSolutionType> &MoreSolutions)
{
    // 新的解
    std::vector<std::vector<double>> new_ik;


    for (size_t i = 0; i < Solution.size(); ++i)
    {
        auto &ik = Solution[i];
        // 分配内存
        std::vector<std::vector<double>> ik_joints( (NumberOfActuators-1) , std::vector<double>());

        for (size_t j = 0; j < NumberOfActuators-1; ++j)
        {
            // 求解每个轴可用的关节角
            auto joints = lim(actuatorConfigType[j].maxAngle,actuatorConfigType[j].minAngle, ik.angles[j]);
            ik_joints[j] = joints;
        }
        // 中间结果
        std::vector<double> ik_path;
        // 输出
        generate_all_ik(ik_joints, ik_path, new_ik);
    }

    for (size_t j = 0; j < new_ik.size(); ++j)
    {

        KinematicsSolutionType ik_new;
        for (size_t k = 0; k < NumberOfActuators-1; ++k)
        {
            ik_new.angles[k] = new_ik[j][k];
        }
        MoreSolutions.push_back(ik_new);
    }
}

```


## 工具伸出 10 cm，法兰目标应该往哪边退？ {#worked-case}

假设工具中心沿法兰局部 z 轴伸出 0.10 m，当前目标姿态使这根轴指向基座正 x。要求工具中心到达基座系的 (0.60, 0.20, 0.30) m，法兰原点就应在 (0.50, 0.20, 0.30) m。

若直接从基座 z 坐标减去 0.10 m，得到的法兰点是 (0.60, 0.20, 0.20) m。按目标姿态把工具装回去，工具中心会落到 (0.70, 0.20, 0.20) m。先做这次回代，就能在进入逆解之前发现偏置方向有误。

## 阅读自测与验收

<details class="blog-question">
<summary>1. 两份程序的末端朝向一致，位置却正好相差 1000 倍。应该从 DH 表的哪两列查起？</summary>

先核对连杆长度和关节偏距，即`a`与`d`。表中 455 mm 代入以米为单位的模型时是 0.455，末轴偏距则是 −0.155。统一标准 DH 约定和零位偏置后，对多组角度逐节比较变换矩阵。

[回看独立的 DH 正解检查](#无需-matlab-的-dh-验收)

</details>

<details class="blog-question">
<summary>2. 枚举出八行关节角，就能认定有八个可用姿态吗？</summary>

先剔除未定义、越界和未通过正解回代的候选，再按关节的周期与实际转动范围识别重复解。腕部奇异时若两个角只剩组合可确定，列出多行数字也不能代表八个独立分支。

[回看腕部奇异与限位处理](#c-工程片段)

</details>

**动手验收** 对零位和一组非零姿态逐节比较两份正解，记录首个分歧的变换矩阵。列出逆解候选，逐项保存位置误差、旋转误差和淘汰原因。
