"""Ruckig 三阶位置 Step 1 算例，单位 m、s。默认仅用 Python 标准库。

python -B ruckig_step1.py --check
python -B ruckig_step1.py --case ACC0
python -B ruckig_step1.py --check --ruckig   # 另需 ruckig==0.19.4

按给出的时长逐段积分，检查边界与段内极值。这里只核对指定算例，
不搜索任意起止状态的全部最优解。无需设备或网络。
"""
import argparse
from fractions import Fraction
from math import isclose
from typing import NamedTuple


class Case(NamedTuple):
    distance: float | Fraction
    start: float
    end: float
    times: tuple
    limit: float = 2
    a0: float = 0.
    af: float = 0.
    lower_acceleration: float = -1.


# ACC1_VEL、ACC0_VEL 与 VEL 采用 6 m 行程。LOW 单独降低限速。
CASES = {
    "ACC0_ACC1_VEL": Case(8, 0, 0, (.5, 1.5, .5, 1.5, .5, 1.5, .5)),
    "ACC1_VEL": Case(6, 1.875, 0, (.25, 0, .25, 1.265625, .5, 1.5, .5)),
    "ACC0_VEL": Case(6, 0, 1.875, (.5, 1.5, .5, 1.265625, .25, 0, .25)),
    "VEL": Case(6, 1.875, 1.875, (.25, 0, .25, 2.03125, .25, 0, .25)),
    "ACC0_ACC1": Case(3, 0, 0, (.5, 1, .5, 0, .5, 1, .5)),
    "NONE": Case(.256, 0, 0, (.4, 0, .8, 0, 0, 0, .4)),
    "ACC0": Case(1.4453125, 0, 1, (.5, .625, .75, 0, 0, 0, .25)),
    "ACC1": Case(1.4453125, 1, 0, (.25, 0, .75, 0, 0, .625, .5)),
    "LOW": Case(.896, 0, 0, (.4, 0, .4, 2, .4, 0, .4), .32),
    "BACK": Case(-2.8125, -1.5, -1.5, (.5, .25, .5, 0, .5, .25, .5)),
    "TURN": Case(-2.8125, -1.5, -1.5, (.5, 1.25, .5, 0, .5, 1.25, .5)),
    "MIXED": Case(Fraction(577, 192), 0, .125, (.25, 1.125, .5, 0, .75, .25, .5),
                  a0=.5, af=-.5, lower_acceleration=-1.5),
}
JERKS = (2, 0, -2, 0, -2, 0, 2)


def exact(x):
    # 按表中十进制数字转换，避免直接取二进制浮点数的分数表示。
    return Fraction(str(x))


def advance(state, j, dt):
    p, v, a = state
    return (p + dt*v + dt**2*a/2 + dt**3*j/6,
            v + dt*a + dt**2*j/2, a + dt*j)


def verify(case, verbose=False):
    """线性加速度只需查端点，二次速度还要查段内导数为零的位置。"""
    state = (exact(0), exact(case.start), exact(case.a0))
    elapsed = exact(0)
    points = {elapsed: state}
    if verbose:
        print("段号   段长    累计时间         p          v          a")
    for i, (width, j) in enumerate(zip(case.times, JERKS, strict=True)):
        dt = exact(width)
        if dt < 0:
            raise ValueError("负的阶段时间")
        if j and 0 < -state[2]/j < dt:
            tau = -state[2]/j
            points[elapsed + tau] = advance(state, j, tau)
        state = advance(state, j, dt)
        elapsed += dt
        points[elapsed] = state
        if verbose:
            p, v, a = map(float, state)
            print(f"t[{i}] {width:9.8g} {float(elapsed):10.8g} {p:13.9f} {v:10.6f} {a:10.6f}")
    if state != (exact(case.distance), exact(case.end), exact(case.af)):
        raise AssertionError((case, state))
    for time, (_, v, a) in points.items():
        if abs(v) > exact(case.limit) or not exact(case.lower_acceleration) <= a <= 1:
            raise AssertionError((case, time, v, a))
    return points


def check_equations():
    """把不同阶段宽度代入正文的位移式，与分段积分做精确比较。"""
    def integrate(v, a, widths):
        state = (exact(0), exact(v), exact(a))
        for j, width in zip(JERKS, widths, strict=True):
            state = advance(state, j, exact(width))
        return state

    half = Fraction(1, 2)
    for i in range(17):
        # 同一条曲线的两种时间方向。ACC0 的未知量为 t2，ACC1 为 t0。
        t0 = Fraction(i, 32)
        t2 = t0 + half
        hold = 1 - 2*t2 + 2*t2**2
        d0 = 2*t2**4 - 2*t2**3 + 5*half*t2**2 + half**2
        d1 = 2*t0**4 + 2*t0**3 + 5*half*t0**2 + 2*t0 + 3*half**2
        forward = integrate(0, 0, (half, hold, t2, 0, 0, 0, t0))
        backward = integrate(1, 0, (t0, 0, t2, 0, 0, hold, half))
        if forward != (d0, 1, 0) or backward != (d1, 0, 0) or d0 != d1:
            raise AssertionError(("ACC0/ACC1", t0, t2))

    for numerator in range(19, 33):
        w = Fraction(numerator, 16)
        left = w - Fraction(7, 16)
        right = (w - Fraction(19, 16))*2/3
        distance = -Fraction(63, 512) + Fraction(5, 6)*(w + Fraction(3, 8))**2
        state = integrate(0, half, (.25, left, .5, 0, .75, right, .5))
        if state != (distance, Fraction(1, 8), -half):
            raise AssertionError(("MIXED", w, state))

    # NONE 直接选择三段宽度，得到不同的非零初末状态，检查带 1/t 的原式。
    jerk, v0 = 2, -Fraction(1, 4)
    for a0 in (-half, 0, half):
        a0 = exact(a0)
        for i in range(1, 9):
            t = Fraction(i + 4, 16)
            p, vf, af = integrate(v0, a0, (.25, 0, t, 0, 0, 0, .125))
            h = vf - v0 + (a0**2-af**2)/(2*jerk)
            c = v0 + vf - (a0**2+af**2)/(2*jerk)
            k = (a0**3-af**3)/(3*jerk**2) + (af*vf-a0*v0)/jerk
            if p != jerk*t**3/4 + c*t + k - h**2/(4*jerk*t):
                raise AssertionError(("NONE", a0, t, p))



def max_distance(duration, limit):
    """静止到静止：给定时间，看加速度面积允许走多远。A=1，J=2。"""
    half = duration / 2
    # 半程内的加速度为三角形或梯形。若超速，缩短到刚好达限速。
    ramp = min(half / 2, .5)
    peak = 2*ramp*(half - ramp)
    if peak <= limit:
        return peak * half
    rise = (2*limit)**.5 if limit <= .5 else limit + .5
    return limit * (duration - rise)


def shortest_time(distance, limit):
    """在时间上二分，与页面中直接解峰值速度的公式相互核对。"""
    if not (0 <= distance <= 10 and .1 <= limit <= 3):
        raise ValueError("超出交互图范围")
    if distance == 0:
        return 0.
    lo, hi = 0., 1.
    while max_distance(hi, limit) < distance:
        hi *= 2
    for _ in range(64):
        mid = (lo + hi) / 2
        if max_distance(mid, limit) < distance:
            lo = mid
        else:
            hi = mid
    return hi


def close(actual, expected):
    if not isclose(actual, expected, abs_tol=1e-9, rel_tol=1e-10):
        raise AssertionError((actual, expected))


def plan(ruckig, cases, minimum=None):
    n = len(cases)
    inp = ruckig.InputParameter(n)
    inp.current_position = [0.] * n
    inp.target_position = [float(c.distance) for c in cases]
    inp.current_velocity = [c.start for c in cases]
    inp.target_velocity = [c.end for c in cases]
    inp.current_acceleration = [c.a0 for c in cases]
    inp.target_acceleration = [c.af for c in cases]
    inp.max_velocity = [c.limit for c in cases]
    inp.max_acceleration = [1.] * n
    inp.min_acceleration = [c.lower_acceleration for c in cases]
    inp.max_jerk = [2.] * n
    inp.synchronization = ruckig.Synchronization.Time
    if minimum is not None:
        inp.minimum_duration = minimum
    trajectory = ruckig.Trajectory(n)
    solver = ruckig.Ruckig(n)
    solver.validate_input(inp, True, True)
    result = solver.calculate(inp, trajectory)
    if result != ruckig.Result.Working:
        raise RuntimeError(result)
    pos, vel, acc = trajectory.at_time(trajectory.duration)
    for i, case in enumerate(cases):
        close(pos[i], case.distance)
        close(vel[i], case.end)
        close(acc[i], case.af)
    return trajectory


def check_boundaries(ruckig):
    solver = ruckig.Ruckig(1)
    for current in (True, False):
        for v in (-.99, .99):
            for a in (-.5, .5):
                inp = ruckig.InputParameter(1)
                inp.target_position = [2.]
                inp.max_velocity = inp.max_acceleration = inp.max_jerk = [1.]
                if current:
                    inp.current_velocity, inp.current_acceleration = [v], [a]
                else:
                    inp.target_velocity, inp.target_acceleration = [v], [a]
                try:
                    allowed = solver.validate_input(inp, True, True)
                except ruckig.RuckigError:
                    allowed = False
                # 这里到同侧速度限值只余 0.01，但消除加速度需要 0.125。
                expected = v*a < 0 if current else v*a > 0
                if allowed != expected:
                    raise AssertionError((current, v, a, allowed))
    for vf, duration in [(-.5, .5), (.5, 1.5)]:
        inp = ruckig.InputParameter(1)
        inp.max_jerk, inp.max_acceleration, inp.max_velocity = [0.], [1.], [2.]
        inp.current_velocity, inp.target_velocity = [-1.], [vf]
        inp.current_acceleration = inp.target_acceleration = [1.]
        inp.target_position = [-.375]
        traj = ruckig.Trajectory(1)
        if solver.calculate(inp, traj) != ruckig.Result.Working:
            raise AssertionError("恒加速度退化分支求解失败")
        close(traj.duration, duration)
        for got, value in zip(traj.at_time(duration), (-.375, vf, 1.), strict=True):
            close(got[0], value)
    print("8 个起止状态校验、2 个零 jerk 终态均符合预期")



def check_ruckig(ruckig):
    check_boundaries(ruckig)
    for name, case in CASES.items():
        # 两个倒车端点都是可行时长，均非独立最短时长。
        minimum = sum(case.times) if name in ("BACK", "TURN") else None
        traj = plan(ruckig, [case], minimum)
        close(traj.duration, sum(case.times))
        if minimum is None:
            for got, expected in zip(traj.profiles[0][0].t, case.times, strict=True):
                close(got, expected)
        for time, expected in verify(case).items():
            for got, value in zip(traj.at_time(float(time)), expected, strict=True):
                close(got[0], float(value))

    reverse = CASES["BACK"]
    for lower, expected in ((2.5, 2.5), (2.500001, 4.5), (4, 4.5), (4.5, 4.5), (4.6, 4.6)):
        actual = plan(ruckig, [reverse], lower).duration
        close(actual, expected)
        print(f"minimum_duration = {lower:.9g} s -> T = {actual:.9g} s")
    pair = plan(ruckig, [reverse, CASES["ACC0_ACC1"]])
    t1, t2 = pair.independent_min_durations
    close(-1.5*t1 - t1**3/16, reverse.distance)
    close(t2, 4.)
    close(pair.duration, 4.5)
    print(f"Ruckig {ruckig.__version__}: {t1:.9f} s, {t2:g} s -> {pair.duration:g} s")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--case", choices=CASES, help="逐段打印指定算例")
    parser.add_argument("--check", action="store_true", help="核对全部算例")
    parser.add_argument("--ruckig", action="store_true", help="另与 Ruckig 0.19.4 核对")
    args = parser.parse_args()
    if args.case:
        verify(CASES[args.case], verbose=True)
    if args.check or not args.case:
        check_equations()
        for name, case in CASES.items():
            points = verify(case)
            if case.start == case.end == case.a0 == case.af == 0 and case.lower_acceleration == -1.:
                close(shortest_time(case.distance, case.limit), sum(case.times))
            peak = max(abs(v) for _, v, _ in points.values())
            print(f"{name:15} T = {sum(case.times):10.9g} s   max |v| = {float(peak):g} m/s")
    if args.ruckig:
        import ruckig
        check_ruckig(ruckig)


if __name__ == "__main__":
    main()
