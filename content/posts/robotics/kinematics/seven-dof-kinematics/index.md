---
title: "七自由度 SRS 机械臂的臂角与几何逆解"
date: 2025-01-13
lastmod: 2026-12-27
draft: false
tags: ["Kinematics", "Inverse Kinematics", "C++"]
categories: ["机器人技术"]
authors: ["chase"]
images: ["assets/srs-arm-angle.webp"]
summary: "从七轴局部冗余与双球交圆推导臂角，再用理想 SRS 解析逆解验证可达性、解分支和 FK 残差。"
showToc: true
TocOpen: true
hidemeta: false
comments: false
description: "从七轴局部冗余与双球交圆推导臂角，再用理想 SRS 解析逆解验证可达性、解分支和 FK 残差。"
contentLanguage: "zh-CN"
reading_prerequisites: "DH 变换、三角几何与旋转矩阵"
reading_focus: "用肩腕距离确定肘部可动范围，再用限位和连续性筛选七轴逆解。"
related_posts:
  - "/posts/robotics/kinematics/six-dof-kinematics"
  - "/posts/robotics/kinematics/pinocchio"
math: true
---

手掌贴住墙，保持手掌的位置和朝向不动，试着抬高或放低肘部。七自由度机械臂也可能有这样的余地。怎样用一个角度描述这组姿态？

<!-- reading-guide -->

本文针对肩—肘—腕（SRS）结构，展示用臂角参数选择冗余解的 Python/NumPy 实现。不同七自由度机器人的轴线结构未必满足这里的几何假设；链接到的 [7DofSRSKinematics 项目](https://github.com/chase6305/7DofSRSKinematics)提供配套背景。

## 1. 为什么需要臂角

把手掌贴在墙上，保持手掌的位置和朝向不动，试着抬起或放低手肘。这种“手没动，手肘却能换位置”的余量，就是理解冗余自由度的起点。

在理想的肩—肘—腕结构中，肩、腕位置固定且手臂没有完全伸直或折叠时，肘部可以绕肩腕连线转动。臂角用来描述肘部在这个圆上的位置。实际能选圆上的哪一段，还要检查关节限位。

![固定肩与腕后，肘部沿垂直于肩腕轴的圆周运动，形成不同冗余构型](assets/srs-arm-angle.webp "S、E、W 分别表示肩、肘、腕。图是几何概念示意；具体零位、轴向、工具偏置和臂角参考平面以模型定义为准。")

### 多出来的一轴，究竟多出了什么选择

把末端想成一个既要到达指定位置、又要保持指定朝向的夹爪。三维位置占 3 个任务维度，三维朝向占 3 个维度；在任务 Jacobian 满行秩的普通构型附近，7 个独立关节对应 6 个独立约束，局部还剩 1 个可调方向。更准确的表达是零空间维数 $7-\operatorname{rank}(J)$，而不是任何位置都机械地等于 $7-6$。

这个方向允许肘部移动而末端位姿在一阶上不变。它可以用于远离关节限位或避开障碍，但额外自由度只提供选择空间，**不会自行完成避障**。如果任务只限制末端位置，任务 Jacobian 的行数又不同，不能继续沿用同一个“只剩一个自由度”的结论。

### 从两个球面的交线得到肘部圆

设肩、肘、腕的位置分别为 $S,E,W$，上臂与前臂长度为 $a,b$，肩腕距离为 $d=\|W-S\|$。肘部必须同时满足

$$
\|E-S\|=a,\qquad \|E-W\|=b.
$$

也就是落在以肩、腕为球心的两个球面上。在 $|a-b|<d<a+b$ 时，它们相交成一个圆。令肩腕方向 $\hat u=(W-S)/d$，从肩沿该方向到圆心的距离为

$$
\begin{gathered}
x=\frac{a^2-b^2+d^2}{2d},\\
C=S+x\hat u,\\
\rho=\sqrt{a^2-x^2}.
\end{gathered}
$$

选取垂直于 $\hat u$ 的两个正交单位向量 $v,w$，圆上的肘部可以写成

$$
E(\psi)=C+\rho(v\cos\psi+w\sin\psi).
$$

这里的 $\psi$ 就是一种几何臂角定义。**零度在哪里**取决于 $v,w$ 的参考方向，因此两个实现即便描述同一个肘部位置，臂角数值也可能不同。下面程序的参考构型和旋转系数有自己的定义，不能把任意外部系统的臂角原样传进去。

以 $a=b=0.4$ m、$d=0.6$ m 为例，$x=0.3$ m，$\rho=\sqrt{0.07}\approx0.2646$ m。若肩腕方向取 z 轴、肩位于原点，则臂角 0 与 $\pi/2$ 可分别给出肘部 $(\rho,0,0.3)$ 和 $(0,\rho,0.3)$ m；两点到肩、腕的距离都为 0.4 m。这解释了“夹爪不动，肘部仍能绕动”的几何来源。

当 $d=a+b$ 或 $d=|a-b|$ 时，圆可能收缩到一点，臂角失去区分构型的能力；等长双连杆且肩腕重合时，$d=0$ 还会使上述圆心公式失效，需要单独处理。文中实现主动拒绝这些边界，不能把拒绝结果理解成一般机械臂在这些位置都没有任何构型。

### 从一个几何圆到一组可执行关节角

几何上能找到肘部，只完成了逆解的一部分。程序还要由目标工具位姿扣除工具偏置，得到腕心；选定臂角与离散分支后恢复肩、肘、腕关节角，再通过 FK 检查目标是否重建。实际使用还需筛掉超限和碰撞构型。

对连续轨迹，上一时刻的有效解提供了有用参考：在合法候选中选择与它接近的构型，并明确旋转关节是否允许跨越 $2\pi$ 周期。只按每个关节角的普通数值差选解，可能把 $179°$ 到 $-179°$ 误读为转动 $358°$；但对有限位或线缆约束的关节，也不能无条件按最短圆弧处理。先确定机械约束，再定义“最近”。

## 2. 输入、输出与模型约定

- `pose`：基座中的目标齐次变换，长度单位为米。
- `nsparam`：臂角，单位为弧度。
- `rconf`：肩、肘、腕的离散分支位；改变它可能使关节解跳变。
- 返回关节角及对应肩、腕旋转矩阵的系数，最终要用正解重建目标进行验证。

本例不处理关节限位、碰撞约束或所有奇异分支。连续轨迹需要按上一帧关节角选择临近解，不能逐帧任意切换分支。

## 3. NumPy 实现

[下载 srs_ik.py](srs_ik.py)，在安装 NumPy 的环境中运行 `python srs_ik.py`。先看输出的最后两行，位置误差用米，旋转误差用弧度。两项通过后，再比较第一行的七个关节角与 `ori_joints`。同一末端位姿可以对应不同肘部位置。

```python
import numpy as np
from copy import deepcopy

class SRSKinSolver:
    def __init__(self):
        self.link_lengths = np.array([0.34, 0.4, 0.4, 0.126])
        half_pi = np.pi / 2
        self.dh_params = np.array(
            [
                [self.link_lengths[0], -half_pi, 0, 0],  # Joint 1
                [0,                     half_pi, 0, 0],  # Joint 2
                [self.link_lengths[1],  half_pi, 0, 0],  # Joint 3
                [0,                    -half_pi, 0, 0],  # Joint 4
                [self.link_lengths[2], -half_pi, 0, 0],  # Joint 5
                [0,                     half_pi, 0, 0],  # Joint 6
                [self.link_lengths[3],  0, 0, 0],  # Joint 7
            ]
        )
        self.d_bs = self.link_lengths[0]
        self.d_se = self.link_lengths[1]
        self.d_ew = self.link_lengths[2]
        self.d_wt = self.link_lengths[3]

    @staticmethod
    def skew(vector: np.ndarray) -> np.ndarray:
        """Compute the skew-symmetric matrix of a vector."""
        return np.array(
            [
                [0, -vector[2], vector[1]],
                [vector[2], 0, -vector[0]],
                [-vector[1], vector[0], 0],
            ]
        )

    def dh_calc(self, d: float, alpha: float, a: float, theta: float) -> np.ndarray:
        """Calculate the transformation matrix based on D-H parameters."""
        T = np.array(
            [
                [
                    np.cos(theta),
                    -np.sin(theta) * np.cos(alpha),
                    np.sin(theta) * np.sin(alpha),
                    a * np.cos(theta),
                ],
                [
                    np.sin(theta),
                    np.cos(theta) * np.cos(alpha),
                    -np.cos(theta) * np.sin(alpha),
                    a * np.sin(theta),
                ],
                [0, np.sin(alpha), np.cos(alpha), d],
                [0, 0, 0, 1],
            ]
        )
        return T

    def configuration(self, rconf: int) -> tuple:
        """Determine the configuration of the arm, elbow, and wrist based on rconf."""
        arm_config = -1 if rconf & 1 else 1
        elbow_config = -1 if rconf & 2 else 1
        wrist_config = -1 if rconf & 4 else 1
        return arm_config, elbow_config, wrist_config

    def calculate_joint_angles(
        self, P_s_to_w: np.ndarray, elbow_GC4: int
    ) -> np.ndarray:
        """Calculate joint angles based on the position from shoulder to wrist and elbow configuration."""
        d_bs, d_se, d_ew = (
            self.link_lengths[0],
            self.link_lengths[1],
            self.link_lengths[2],
        )
        joints = np.zeros(7)

        # Check reachability and calculate elbow joint angle
        norm_P26 = np.linalg.norm(P_s_to_w)
        if not d_se + d_ew > norm_P26 > abs(d_se - d_ew):
            raise ValueError("Unreachable or singular shoulder-wrist distance")

        elbow_cos_angle = (norm_P26**2 - d_se**2 - d_ew**2) / (2 * d_se * d_ew)
        if abs(elbow_cos_angle) > 1 + 1e-12:
            raise ValueError("Invalid elbow geometry")
        joints[3] = elbow_GC4 * np.arccos(np.clip(elbow_cos_angle, -1.0, 1.0))

        # Calculate joint 1
        # Any nonzero projection retains its azimuth, even near the vertical axis.
        if np.hypot(P_s_to_w[0], P_s_to_w[1]) > 0:
            joints[0] = np.arctan2(P_s_to_w[1], P_s_to_w[0])
        else:
            joints[0] = 0

        # Calculate joint 2
        euclidean_norm = np.hypot(P_s_to_w[0], P_s_to_w[1])
        angle_phi = np.arccos(
            np.clip((d_se**2 + norm_P26**2 - d_ew**2)
                    / (2 * d_se * norm_P26), -1.0, 1.0)
        )
        joints[1] = (
            np.arctan2(euclidean_norm, P_s_to_w[2]) + elbow_GC4 * angle_phi
        )

        return joints

    def reference_plane(self, pose: np.ndarray, elbow_GC4: int) -> tuple:
        """Calculate the reference plane vector, rotation matrix from base to elbow, and joint values."""
        P_target = pose[:3, 3]
        P02 = np.array([0, 0, self.link_lengths[0]])  # Base to shoulder
        P67 = np.array([0, 0, self.dh_params[-1, 0]])  # Hand to end-effector
        P06 = P_target - pose[:3, :3] @ P67
        P26 = P06 - P02

        # Calculate joint angles
        joint_v = np.zeros(7)
        joint_v = self.calculate_joint_angles(P26, elbow_GC4)

        # Express both reference vectors in the base frame.
        _, transforms = self.compute_total_transform(joint_v)
        elbow = transforms[2][:3, 3]
        v1 = (elbow - P02) / np.linalg.norm(elbow - P02)
        v2 = P26 / np.linalg.norm(P26)
        V_v_to_sew = np.cross(v1, v2)

        R03_v = np.eye(3)
        for i in range(3):
            R03_v = R03_v @ self.dh_calc(
                self.dh_params[i, 0],
                self.dh_params[i, 1],
                self.dh_params[i, 2],
                joint_v[i],
            )[:3,:3]

        return V_v_to_sew, R03_v, joint_v

    def inverse_kinematics(self, pose: np.ndarray, nsparam: float, rconf: int) -> tuple:
        """Perform inverse kinematics to calculate joint angles given a target pose, normalization parameter, and configuration."""
        pose = np.asarray(pose, dtype=float)
        if (pose.shape != (4, 4) or not np.isfinite(pose).all()
                or not np.isfinite(nsparam) or rconf not in range(8)
                or not np.allclose(pose[3], [0, 0, 0, 1])
                or not np.allclose(pose[:3, :3].T @ pose[:3, :3], np.eye(3))
                or not np.isclose(np.linalg.det(pose[:3, :3]), 1.0)):
            raise ValueError("Need a rigid pose, finite arm angle and rconf in 0..7")
        arm_config, elbow_config, wrist_config = self.configuration(rconf)
        P_target = pose[:3, 3]
        P02 = np.array([0, 0, self.link_lengths[0]])  # Base to shoulder
        P67 = np.array([0, 0, self.dh_params[-1, 0]])  # Hand to end-effector
        P06 = P_target - pose[:3, :3] @ P67
        P26 = P06 - P02

        joints = np.zeros(7)
        # Calculate joint angles
        joints = self.calculate_joint_angles(P26, elbow_config)

        # Calculate transformations
        T34 = self.dh_calc(
            self.dh_params[3, 0], self.dh_params[3, 1], self.dh_params[3, 2], joints[3]
        )
        R34 = T34[:3, :3]

        # Calculate reference plane
        V_v_to_sew, R03_o, joint_v = self.reference_plane(pose, elbow_config)

        # Another way to compute R03_o

        # Calculate shoulder joint rotation matrices
        usw = P26 / np.linalg.norm(P26)
        skew_usw = self.skew(usw)

        # angle_psi = np.arctan2(pose[1, 0], pose[0, 0])
        angle_psi = nsparam

        # Calculate rotation matrix R03
        A_s = skew_usw @ R03_o
        B_s = -skew_usw @ skew_usw @ R03_o
        # C_s = (usw @ usw.T) @ R03_o
        C_s = (usw.reshape(-1, 1) @ usw.reshape(1, -1)) @ R03_o

        # C_s = P26 @ P26 @ R03_o
        R03 = A_s * np.sin(angle_psi) + B_s * np.cos(angle_psi) + C_s

        # Calculate shoulder joint angles
        joints[0] = np.arctan2(R03[1, 1] * arm_config, R03[0, 1] * arm_config)
        joints[1] = np.arccos(np.clip(R03[2, 1], -1.0, 1.0)) * arm_config
        joints[2] = np.arctan2(-R03[2, 2] * arm_config, -R03[2, 0] * arm_config)

        # Calculate wrist joint angles
        A_w = R34.T @ A_s.T @ pose[:3, :3]
        B_w = R34.T @ B_s.T @ pose[:3, :3]
        C_w = R34.T @ C_s.T @ pose[:3, :3]

        # Calculate wrist rotation matrix R47
        R47 = A_w * np.sin(angle_psi) + B_w * np.cos(angle_psi) + C_w

        # Calculate wrist joint angles
        joints[4] = np.arctan2(R47[1, 2] * wrist_config, R47[0, 2] * wrist_config)
        joints[5] = np.arccos(np.clip(R47[2, 2], -1.0, 1.0)) * wrist_config
        joints[6] = np.arctan2(R47[2, 1] * wrist_config, -R47[2, 0] * wrist_config)

        s_mat = np.zeros((3, 3, 3))
        w_mat = np.zeros((3, 3, 3))
        s_mat[:, :, 0] = A_s
        s_mat[:, :, 1] = B_s
        s_mat[:, :, 2] = C_s
        w_mat[:, :, 0] = A_w
        w_mat[:, :, 1] = B_w
        w_mat[:, :, 2] = C_w

        return (
            joints,
            s_mat,
            w_mat,
        )  # Shoulder and wrist rotation coefficients accompany the solution.


    def compute_total_transform(self, joint_angles):
        """Compute the overall transformation matrix and the list of transformation matrices for each joint."""
        joint_angles = np.asarray(joint_angles, dtype=float)
        if joint_angles.shape != (7,) or not np.isfinite(joint_angles).all():
            raise ValueError("Expected seven finite joint angles")
        T_total = np.eye(4)
        T_total_list = []
        for i, params in enumerate(self.dh_params):
            d, alpha, a, theta = params
            if i < len(joint_angles):
                theta += joint_angles[i]

            T = self.dh_calc(d, alpha, a, theta)
            T_total = T_total @ T
            T_total_list.append(T_total.copy())

        return T_total, T_total_list

# Test example
if __name__ == "__main__":
    np.set_printoptions(6, suppress=True)

    ori_joints = np.array([0.0, np.pi/2, 1, np.pi / 2, 1, np.pi / 2, 0])
    kin_solver = SRSKinSolver()

    T_total, T_total_list = kin_solver.compute_total_transform(ori_joints)

    pose = np.array(deepcopy(T_total))
    nsparam = np.pi / 4
    rconf = 0b00000001

    joints, s_mat, w_mat = kin_solver.inverse_kinematics(pose, nsparam, rconf)
    T_total_1, T_total_list_1 = kin_solver.compute_total_transform(joints)

    position_error = np.linalg.norm(T_total[:3, 3] - T_total_1[:3, 3])
    cosine = (np.trace(T_total[:3, :3].T @ T_total_1[:3, :3]) - 1.0) / 2.0
    rotation_error = np.arccos(np.clip(cosine, -1.0, 1.0))
    print("Joint solution:", joints)
    print("Position error (m):", position_error)
    print("Rotation error (rad):", rotation_error)
    if not (np.isfinite([position_error, rotation_error]).all()
            and position_error <= 1e-6 and rotation_error <= 1e-6):
        raise RuntimeError("FK validation failed")

```


## 4. 验证边界

先用已知关节角生成目标，再做 FK → IK → FK 闭环验证。关节角不必与原始关节角相同，但末端位姿应在容差内一致。

肩—腕距离需满足由上臂和前臂长度组成的三角不等式；基座到肩的高度不能代替上臂长度。伸直、完全折叠以及肩腕欧拉角提取的奇异情况需要独立分支处理，本例在部分边界会拒绝求解。


## 手腕逐渐远离肩部时，肘部还能绕多大的圆？ {#worked-case}

在理想球肩、单肘、球腕模型中，上臂与前臂都长 0.5 m。肩腕距离为 0.8 m 时，交圆圆心在中点，半径为 0.3 m，因为 0.3² + 0.4² = 0.5²。

距离增至 0.98 m，圆半径只剩约 0.0995 m。臂角同样改变 10°，肘点沿圆移动的弧长就从约 52 mm 降到约 17 mm。完全伸直时圆缩成一点，不能再从肘点位置稳定恢复臂角。

## 阅读自测与验收

<details class="blog-question">
<summary>1. 固定肩、腕和两段臂长后，肘为什么还能移动？</summary>

肘到肩和腕的距离各固定一个球面。两球正常相交时交线是一条圆，臂角在圆上选点。固定同一个末端目标改变臂角，各分支仍要用正解验证位置和姿态。

[回看肘部圆的几何](#从两个球面的交线得到肘部圆)

</details>

<details class="blog-question">
<summary>2. 完全伸直与肩腕重合时，臂角分别失去了什么几何条件？</summary>

完全伸直时两球相切，肘部圆半径变成零。肩腕重合时无法归一化肩腕轴。两处都不能照常读出唯一的圆周角，还要检查实物是否符合本文理想 SRS 轴线假设。

[回看退化情形与适用范围](#4-验证边界)

</details>

**动手验收** 固定一个非退化目标，逐个检查八类构型分支和多个臂角，分别记录正解误差、限位与相邻解跳变。再给出伸直和肩腕重合时的返回结果。
