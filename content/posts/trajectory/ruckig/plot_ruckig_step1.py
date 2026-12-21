"""重绘文章的曲线图。与 ruckig_step1.py 放在同一目录。
python -B plot_ruckig_step1.py --output-dir figures
需要 NumPy、Matplotlib 及支持中文的字体，无需 Ruckig 或图形桌面。
"""
import argparse
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
from matplotlib import font_manager, pyplot as plt
import numpy as np

from ruckig_step1 import CASES, JERKS, advance, verify

BLUE, ORANGE, GREEN = "#17579e", "#b74915", "#007268"


def curve(name):
    """先精确检查，再逐段取点，保留所有切换点。"""
    case = CASES[name]
    verify(case)
    state = (0., case.start, case.a0)
    t = 0.
    rows = [(t, *state)]
    for j, width in zip(JERKS, case.times, strict=True):
        if width:
            for dt in np.linspace(0., width, 101)[1:]:
                rows.append((t + dt, *advance(state, j, dt)))
            state = advance(state, j, width)
            t += width
    return np.array(rows).T


def seven():
    name = "ACC0_ACC1_VEL"
    t, p, v, a = curve(name)
    edges = np.r_[0, np.cumsum(CASES[name].times)]
    fig, axes = plt.subplots(4, 1, figsize=(8, 7.2), sharex=True, layout="constrained")
    for i, (l, r) in enumerate(zip(edges, edges[1:])):
        axes[0].text((l+r)/2, 2.95, f"t{i}", ha="center")
        for ax in axes:
            if i % 2:
                ax.axvspan(l, r, color="#e6f2f1")
            ax.axvline(l, color="#a6b3bf", lw=.8, ls=":")
    axes[0].stairs(JERKS, edges, baseline=None, color=ORANGE, lw=2.4)
    axes[0].set(ylabel="j  (m/s³)", ylim=(-2.5, 4.3), yticks=[-2, 0, 2])
    axes[1].plot(t, a, color=GREEN)
    axes[1].set_ylabel("a  (m/s²)")
    axes[2].plot(t, v, color=BLUE)
    axes[2].set_ylabel("v  (m/s)")
    axes[2].fill_between(t, v, color=BLUE, alpha=.12)
    for x, label in [(1.72, "2.5 m"), (3.25, "3 m"), (4.78, "2.5 m")]:
        axes[2].text(x, .52, label, ha="center", color=BLUE)
    axes[3].plot(t, p, color=BLUE)
    axes[3].set(xlim=(0, edges[-1]), xlabel="累计时间  (s)", ylabel="p  (m)", yticks=[0, 4, 8])
    axes[3].set_xticks(edges, labels=[f"{x:g}" for x in edges])
    return fig


def newton():
    fig, (a, b) = plt.subplots(2, 1, figsize=(8, 6), layout="constrained")
    t, _, _, y = curve("NONE")
    a.plot(t, y, color=GREEN)
    a.fill_between(t, y, color=GREEN, alpha=.11)
    a.set(xticks=[0, .4, .8, 1.2, 1.6], ylabel="加速度  (m/s²)", xlabel="累计时间  (s)", ylim=(-1, 1))
    for u, val in [(.2, "+J"), (.8, "−J"), (1.4, "+J")]:
        a.text(u, .72 if u > .5 else -.5, val, color=GREEN, ha="center")
    x = np.linspace(.69, .95, 200)
    f = lambda t: .5*t**3 - CASES["NONE"].distance
    guess = .9
    slope = 1.5*guess**2
    step = guess - f(guess)/slope
    b.plot(x, f(x), color=BLUE, label="位移残差")
    b.plot(x, slope*(x-step), ls="--", color=ORANGE, label="切线")
    b.axhline(0, color="#435569", lw=1)
    b.scatter([.8, guess, step], [0, f(guess), 0], color=[BLUE, ORANGE, ORANGE], zorder=5)
    b.text(.793, .023, "0.8", ha="right", color=BLUE)
    b.text(.816, -.045, f"{step:.4f}", color=ORANGE)
    b.legend(frameon=False)
    b.set(xlabel="中间负 jerk 段时长 t  (s)", ylabel="残差 F  (m)")
    return fig


def asymmetric():
    fig, (a, v) = plt.subplots(2, 1, figsize=(8, 5.8), sharex=True, layout="constrained")
    for name, color, style, x in [("ACC0", BLUE, "-", 1.625), ("ACC1", ORANGE, "--", .5)]:
        t, _, vel, acc = curve(name)
        c = CASES[name]
        a.plot(t, acc, color=color, ls=style, label=f"{name}    {c.start} → {c.end} m/s")
        v.plot(t, vel, color=color, ls=style)
        v.plot(x, 1.125, "o", color=color)
        v.text(x, 1.20, "1.125", ha="center", color=color, weight="bold")
    a.text(.8125, 1.12, "0.625 s", ha="center", color=BLUE)
    a.text(1.3125, -1.27, "0.625 s", ha="center", color=ORANGE)
    a.axhline(0, color="#53697e", ls=":", lw=1.1)
    a.set(ylabel="a  (m/s²)", ylim=(-1.43, 1.45), yticks=[-1, 0, 1])
    v.set(ylabel="v  (m/s)", xlabel="累计时间  (s)", ylim=(-.03, 1.42),
          yticks=[0, .5, 1, 1.125], xlim=(0, 2.125))
    ticks = [0, .25, .5, 1, 1.125, 1.625, 1.875, 2.125]
    v.set_xticks(ticks, labels=[f"{x:g}" for x in ticks])
    a.legend(loc="lower center", bbox_to_anchor=(.5, 1), ncols=2, frameon=False)
    return fig


def block():
    fig, (a, b, c) = plt.subplots(3, 1, figsize=(8, 8.3), height_ratios=[1, 1, .62],
                                  layout="constrained")
    u = np.linspace(-1, .57, 300)
    goal = CASES["BACK"].distance
    a.plot(u, u**2 + .5*u - 3, color=BLUE)
    a.axhline(goal, color="#38495c", ls=":", lw=1.8)
    a.set(xlabel="中间速度 W  (m/s)", ylabel="位移 D  (m)", ylim=(-3.15, -2.35))
    a.text(-.25, -2.76, "目标位移 −2.8125 m", ha="center")
    for name, color, style in [("BACK", GREEN, "-"), ("TURN", ORANGE, "--")]:
        t, _, v, _ = curve(name)
        w = v.max()
        a.scatter(w, goal, color=color, s=60, zorder=5)
        a.text(w, -2.64, f"{w:g}", color=color, ha="center", weight="bold")
        b.plot(t, v, color=color, label=f"T = {t[-1]:g} s", ls=style)
        b.scatter(t[-1]/2, w, color=color, zorder=4)
    b.axhline(0, color="#526776", lw=1)
    b.legend(loc="lower center", frameon=False, ncol=2)
    b.set(xlabel="累计时间  (s)", ylabel="速度  (m/s)", ylim=(-2.22, .48))
    lo, hi = 0., 2.
    for _ in range(55):
        x = (lo+hi)/2
        if -1.5*x - x**3/16 > goal:
            lo = x
        else:
            hi = x
    for row, intervals in [(1, [(hi, 2.5), (4.5, 5.25)]), (0, [(4, 5.25)])]:
        for left, right in intervals:
            c.plot([left, right], [row, row], lw=7, color=GREEN, solid_capstyle="butt")
    c.plot([2.5, 4.5], [1, 1], color=ORANGE, ls=":", lw=2)
    c.text(3.32, 1.22, "不可行", color=ORANGE, ha="center")
    for val in [4, 4.5]:
        c.axvline(val, color=BLUE, ls="--", lw=1.4)
    c.scatter([hi, 2.5, 4.5, 4], [1, 1, 1, 0], color=GREEN, s=62, zorder=4)
    c.set(yticks=[0, 1], yticklabels=["轴 2", "轴 1"], xticks=[hi, 2.5, 4, 4.5, 5.25],
          xticklabels=[f"{hi:.3f}", "2.5", "4", "4.5", "5.25"], ylim=(-.52, 1.8),
          xlabel="可选总时长 T  (s)")
    return fig


def viability():
    fig, axes = plt.subplots(1, 2, figsize=(8.5, 4.5), sharey=True, layout="constrained")
    acc = np.linspace(-1., 1., 201)
    for ax, sign, title in zip(axes, (1, -1), ("起点 · 看之后的运动", "终点 · 看之前的运动")):
        bound = 1 - np.maximum(sign*acc, 0)**2/2
        ax.fill_betweenx(acc, .5, bound, color="#e1f4f1")
        ax.fill_betweenx(acc, bound, 1., color="#fbe7d7")
        ax.plot(bound, acc, color=BLUE)
        ax.plot([.99, .99], [-.5, .5], ls=":", color="#405368", lw=1.3)
        for a, color, marker, text in [(sign*.5, ORANGE, "X", "拒绝"), (-sign*.5, GREEN, "o", "通过")]:
            ax.scatter(.99, a, s=85, color=color, marker=marker, zorder=3)
            ax.annotate(text, (.99, a), (.745, a), color=color, va="center",
                        arrowprops=dict(arrowstyle="-", color=color, lw=1.3))
        ax.set(title=title, xlim=(.5, 1.03), ylim=(-1.04, 1.04), xlabel="速度  (rad/s)",
               xticks=[.5, .625, .75, .875, 1.], xticklabels=["0.5", "", "0.75", "0.875", "1"],
               yticks=[-1, -.5, 0, .5, 1])
    axes[0].set_ylabel("加速度  (rad/s²)")
    return fig


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output-dir", type=Path, default=Path("figures"))
    parser.add_argument("--font", help="Matplotlib 中文字体族名称")
    args = parser.parse_args()
    names = {f.name for f in font_manager.fontManager.ttflist}
    font = args.font or next((n for n in ("Noto Sans CJK SC", "Noto Sans CJK JP",
                                          "Microsoft YaHei", "PingFang SC", "SimHei") if n in names), None)
    if font not in names:
        parser.error("请用 --font 指定系统中已安装的中文字体。")
    plt.rcParams.update({"font.family": font, "font.size": 13, "axes.spines.top": False,
                         "axes.spines.right": False, "axes.edgecolor": "#95a9ba",
                         "text.color": "#162f45", "axes.labelcolor": "#162f45",
                         "xtick.color": "#31495b", "ytick.color": "#31495b",
                         "axes.unicode_minus": False, "lines.linewidth": 2.6})
    args.output_dir.mkdir(exist_ok=True, parents=True)
    for draw in (seven, newton, asymmetric, block, viability):
        fig = draw()
        for ax in fig.axes:
            ax.grid(axis="y", alpha=.2)
            ax.set_axisbelow(True)
        dest = args.output_dir / f"step1-{draw.__name__}.png"
        fig.savefig(dest, dpi=180, bbox_inches="tight", pad_inches=.22)
        plt.close(fig)
        print(dest)


if __name__ == "__main__":
    main()
