可微仿真与 APG / PPO 练习包

解压后进入 gradient-lab 文件夹，以下命令都从这里运行。
可用 python 或 py 代替 python3。第一组只用 Python 3 标准库。

一、先选一个问题

碰墙的端点差分能代表概率的变化吗？
  python3 gradient_check.py --check --impact
  对照最后两行。把区间左右端点分别放在墙的阈值上，比较两点斜率和左右斜率。

碰撞发生得晚一点，会让球弹得更高吗？
  python3 gradient_check.py --check --bounce
  看最后两行。固定拍照时刻，速度和飞行时间的贡献相加，得到 −0.08 与 +0.28。
  python3 gradient_check.py --check --sweep
  看最后八行。比较光滑曲线的差分误差与撞墙折角的左右斜率。

同一批动作，为什么两种方法会建议不同的更新？
  python3 apg_check.py --check --ppo
  width 为 0.3 的行只有动作 −1 进入裁剪平台。
  比较候选均值 +0.3 和 −0.3。概率比都越界，只有前者的 PPO 斜率为零。
  python3 compare_updates.py --check --paired
  每个种子采 1,024 个动作。square 是负平方误差的一半，window 是区间成功奖励。
  PPO1 每批更新一次，PPO4 更新四次，PPO4small 另把学习率除以四。
  Ratio4 只从 PPO4 移除裁剪。配对差值使用未舍入的结果，绝对值不超过 1e-12 时记为持平。
  汇总表末列 sd 是 32 个种子间的样本标准差。追加 --seeds 可逐个查看。
  实验只学单个高斯均值，固定标准差和精确基线。

怎样区分积分误差和控制周期太长？
  python3 sample_period.py --check
  请把 velocity.csv 留在脚本旁。脚本核对三条各 30 步的轨迹。
  full 表示完整反传。看 0.4 秒一行，两个倍率的绝对值分处 1 两侧。
  held 只把积分拆开，refreshed 连控制命令也重新计算。

二、可选的 CPU 训练

另用装有 PyTorch 的环境。正文使用 PyTorch 2.13.0 CPU 双精度、单线程。
  python3 apg_check.py --check --torch
  python3 train_velocity.py --check --segments --trace my-velocity.csv
  python3 sample_period.py --check my-velocity.csv
导出只新建文件。重复练习时换一个未使用的文件名。
velocity.csv 记录第一条测试轨迹，训练表统计两条测试轨迹。

三、可选的论文源码复查

probe_apg.py 还需要 Deng 仓库中的固定版本文件。练习包未收录第三方源码。
https://raw.githubusercontent.com/yuecideng/analytic_policy_gradients/d2d04f77764843dc44f66f38238558cd8e85843f/algo/apg.py
保存为 apg.py 并保留原始换行，再运行
  python3 probe_apg.py apg.py
脚本核对固定版本后在两步构造环境中重放训练循环。其余例子都不需要此文件。
上述练习没有复现论文的无人机飞行、机械臂或自动驾驶基准。
