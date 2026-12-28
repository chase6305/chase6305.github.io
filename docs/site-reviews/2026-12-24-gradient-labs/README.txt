可微仿真与 APG / PPO 练习包

解压后进入 gradient-lab 文件夹，以下命令都从这里运行。
可用 python 或 py 代替 python3。第一组只用 Python 3 标准库。

第一次接触可微仿真时，先双击 first-steps.html，浏览器可直接打开。
第 1 页把起步速度从 1 调到 1.1，比较三辆车的终点。第 2 页把比例从 0.5
调到 0.51，看第二秒的路程，再选 0.725，检查误差有没有变小。
打印时会保留当前读数并展开答案。页面内的插图和计算都可以断网使用。

想先动手比较 APG 和 PPO，可以直接用浏览器打开 comparison.html。
先看落点 +2，再选 +1 和 −1。两个数字表示第一次更新前单条记录对均值的梯度贡献。
这个例子可以断网使用。关闭脚本时，可展开下方的两段手算说明。

一、从两秒小车开始

  python3 cart.py
  前两行给出匀速小车的结果。看速度从 1 增至 1.2 时，损失怎样从 0.5 变为 0.18。
  后两行使用反馈控制。找出增益 0.5 对应的损失导数 −2.25。
  用学习率 0.1 更新后，增益变为 0.725，第二秒末位置是 2.773125 米。
  如果装有 PyTorch，可以运行 python3 cart.py --torch 先对照完整与截断梯度，再连续更新五次。
  如果装有 MuJoCo，可以运行 python3 cart.py --mujoco 检查每次状态更新的有限差分。
  这两个可选入口互相独立。不加 --stop 和 --frame 时，小车使用理想速度指令。

  python3 cart.py --rates
  末尾十行比较两种控制方式。每行都从同一个初值学一次，不沿用上一行的结果。
  rate 是学习率，value 是新车速或新增益，first 和 end 是第一秒末和第二秒末的位置。
  先找到 rate=0.25 的两行。匀速车到达 3 米处，反馈车在 2.98828125 米处。
  再找 rate=0.60 的两行。两辆车的损失都比各自的初值高。

  python3 cart.py --frame
  相机等 0.1 秒，分别用旧速度、首尾平均速度和新速度来算路程。
  找到 steps=2 force=1，三行都走了 10 厘米。全程多推 1 牛顿时，三种算法
  分别多走 0.25、0.5、0.75 厘米。浏览器中勾选抵消阻力并选择 2 步即可对照。
  安装 MuJoCo 后运行 python3 cart.py --frame --mujoco。
  引擎结果对应 new。cm_per_N 用推力正负各改 0.0001 牛顿的两次试跑来核对。

  python3 cart.py --stop
  看 arrival 的四行。a 和 b 是两秒各自的力，x 和 v 是两秒末的位置和速度。
  两次力分别为 3 和 −3 牛顿时，到达 3 米处且末速度为零。
  看 brake 的六行。第一秒固定推 2 牛顿，第二秒根据速度决定反向力。
  减速比例 r=0.8 时，总损失最小，车却还差 0.8 米，速度仍为每秒 0.4 米。

  python3 cart.py --stop --mujoco
  需要额外安装 MuJoCo。exact 行用每秒内的平均速度，Euler 行用每个小步的末速度。
  对比 r=0.8 的三行。末速度相同，slope 分别约为 0、0.058 和 0.00598。
  每秒只选一次力。每次对减速比例做差分时，初始状态和两次选力的时刻不变。

二、继续选一个问题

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

三、可选的 CPU 训练

另用装有 PyTorch 的环境。正文使用 PyTorch 2.13.0 CPU 双精度、单线程。
  python3 apg_check.py --check --torch
  python3 train_velocity.py --check --segments --trace my-velocity.csv
  python3 sample_period.py --check my-velocity.csv
导出只新建文件。重复练习时换一个未使用的文件名。
velocity.csv 记录第一条测试轨迹，训练表统计两条测试轨迹。
