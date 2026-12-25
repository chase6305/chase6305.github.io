"""Run with python3 -B in a Matplotlib/Pillow environment with Noto Sans CJK."""
import csv
from math import exp, isclose
import sys
from pathlib import Path

import matplotlib.pyplot as plt

root = Path(__file__).resolve().parents[1] / "content/posts/robotics/dynamics"
sim = root / "differentiable-simulation"
apg = root / "analytic-policy-gradient"
sys.path[:0] = [str(sim), str(apg)]
from gradient_check import iterate, continuous, implicit, wall, hit_probability, check as check_sim
from apg_check import rollout, two_steps, check as check_apg

check_sim()
check_apg()
plt.rcParams.update({'font.size': 14, 'font.family': 'Noto Sans CJK JP', 'axes.unicode_minus': False})
blue, orange, green = '#235bb0', '#af4b0a', '#00765b'


def panels():
    fig, axes = plt.subplots(1, 2, figsize=(11, 5), layout='constrained')
    for ax in axes:
        ax.grid(alpha=.15)
        ax.spines[['top', 'right']].set_visible(False)
    return fig, axes


def save(fig, ax, target):
    handles, labels = ax.get_legend_handles_labels()
    fig.legend(handles, labels, loc='outside lower center', ncols=len(labels))
    fig.savefig(target, dpi=150)
    plt.close(fig)


fig, axes = panels()
for i, ax in enumerate(axes):
    ax.set_title(['一步后的速度  (m/s)', '速度对阻尼的导数  (m/kg)'][i], pad=15)
    ks = range(1, 13)
    ax.plot(ks, [iterate(1, k)[i] for k in ks], 'o-', color=blue, label='有限次迭代')
    ax.axhline(implicit(1)[i], color=green, ls='--', lw=2, label='隐式欧拉方程解')
    ax.axhline(continuous(1)[i], color=orange, ls=':', lw=2.5, label='连续解析解')
    ax.set_xticks([1, 2, 4, 6, 8, 10, 12])
    ax.set_xlabel('迭代次数 K')
axes[1].annotate('K = 2，导数为零', (2, 0), (4, -.07), arrowprops={'arrowstyle': '->'})
save(fig, axes[0], sim / 'assets/damping.webp')

fig, (left, right) = panels()
left.set_title('同一条轨迹的两种梯度', pad=15)
right.set_title('每次更新后重算完整损失', pad=15)
left.axhline(0, color='#697389', lw=1)
left.axvline(-.5, color='#697389', ls=':', lw=1)
left.set_xlabel('策略增益 θ')
right.set_xlabel('更新次数')
for index, length, style, color, label in [(1, None, '-', blue, '完整反传'), (2, 1, '--', orange, '每步截断')]:
    params = [-1+i/500 for i in range(451)]
    left.plot(params, [two_steps(p)[index] for p in params], style, lw=2.5, color=color, label=label)
    left.plot(-.5, two_steps(-.5)[index], 'o', color=color)
    left.annotate(f'{two_steps(-.5)[index]:+.3f}', (-.5, two_steps(-.5)[index]), (-56, 8),
                  textcoords='offset points', color=color)
    theta, losses = -.5, []
    for _ in range(101):
        value, grad = rollout(theta, (0, 1), length)
        losses.append(value)
        theta -= .1*grad
    right.plot(losses, style, lw=2.5, color=color)
save(fig, left, apg / 'assets/credit.webp')

# Reproduce the first held-out trial from train_velocity.py --trace velocity.csv.
with (apg / 'velocity.csv').open(encoding='utf-8') as stream:
    trials = list(csv.DictReader(stream))
fig, (speed, force) = panels()
speed.set_title('速度与参考值（m/s）', pad=15)
force.set_title('各采样周期内的控制力（N）', pad=15)
for ax in (speed, force):
    ax.set_xlabel('时间（s）')
    ax.axvline(1.5, ls=':', color='#697389')
speed.step([0, 1.5, 3], [.8, -.7, -.7], where='post', ls=':', lw=2, color='black', label='目标速度')
for name, label, style, color in [('initial', '初始', '-.', green), ('full', '完整反传', '-', blue),
                                  ('cut', '逐步截断', '--', orange)]:
    rows = [r for r in trials if r['policy'] == name]
    if len(rows) != 30:
        raise ValueError(name)
    v, values, forces = -.3, [-.3], []
    for i, row in enumerate(rows):
        u = float(row['force'])
        if not (int(row['step']) == i and isclose(float(row['time_s']), i/10)
                and float(row['reference']) == (.8 if i < 15 else -.7)
                and isclose(v, float(row['v_start']))):
            raise ValueError(row)
        v = exp(-.1)*v + (1-exp(-.1))*u
        if not isclose(v, float(row['v_end'])):
            raise ValueError(row)
        values.append(v)
        forces.append(u)
    times = [i/10 for i in range(31)]
    speed.plot(times, values, style, color=color, lw=2, label=label)
    force.step(times, forces+[forces[-1]], where='post', ls=style, color=color, lw=2)
save(fig, speed, apg / 'assets/velocity.webp')

# The same starting distance has different implications for distance and success.
fig, (distance, probability) = plt.subplots(2, 1, figsize=(8, 8), layout="constrained")
positions = [i/1000 for i in range(900, 1101)]
for ax in (distance, probability):
    ax.set_xlim(.90, 1.10)
    ax.set_xticks([.9, .95, 1, 1.05, 1.1])
    ax.grid(alpha=.16)
    ax.spines[['top', 'right']].set_visible(False)
    ax.set_xlabel('起始距离（m）')
distance.set_title('一秒后，质点离墙多远？', pad=12)
distance.set_ylabel('末距离（m）')
distance.plot(positions, [wall(x) for x in positions], color=blue, lw=3)
distance.plot([.95, 1.05], [.05, .05], 'o--', color=orange, lw=2.5)
distance.text(1, .0555, '两点等高，割线斜率为 0', ha='center', color=orange)
distance.text(.94, .023, '已反弹\n斜率 −1', ha='center', color=blue)
distance.text(1.06, .023, '还未撞墙\n斜率 +1', ha='center', color=blue)
distance.set_ylim(-.005, .105)
distance.set_yticks([0, .05, .10])
probability.set_title('起点有偏差，一秒内能否碰到墙？', pad=12)
probability.set_ylabel('成功概率（%）')
probability.axvline(1.02, color='#596575', ls=':', lw=1.5)
for radius, style, color, marker in [(.05, '-', green, 'o'), (.01, '--', orange, 's')]:
    probability.plot(positions, [100*hit_probability(x, radius) for x in positions],
                     style, color=color, lw=2.6, label=f'扰动半径 {radius*100:.0f} cm')
    v = 100*hit_probability(1.02, radius)
    probability.plot(1.02, v, marker, color=color, zorder=5)
    probability.annotate(f'{v:.0f}%', (1.02, v), (8, 6), textcoords='offset points', color=color)
probability.set_ylim(-6, 109)
probability.set_yticks([0, 30, 50, 100])
probability.text(1.024, 62, '起点 1.02 m', color='#37445c')
probability.legend(loc='upper right', fontsize=12)
fig.savefig(sim / 'assets/wall.webp', dpi=170)
plt.close(fig)
