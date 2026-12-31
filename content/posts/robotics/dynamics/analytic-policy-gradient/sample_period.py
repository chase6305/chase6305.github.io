"""Replay the published velocity CSV and vary the control period. Standard library."""
import argparse
import csv
from math import exp, expm1, isclose, isfinite, log
from pathlib import Path


def close(actual, expected, context):
    if not isclose(actual, expected, rel_tol=1e-9, abs_tol=1e-10):
        raise ValueError(f"{context}: expected {expected}, got {actual}")


def read_gains(path):
    """Recover gains from a constant-reference pair, then check all three traces."""
    traces = {name: [] for name in ("initial", "full", "cut")}
    with path.open(encoding="utf-8", newline="") as stream:
        reader = csv.reader(stream)
        if next(reader, None) != "policy step time_s reference v_start force v_end".split():
            raise ValueError("expected the train_velocity.py trace header")
        for line, row in enumerate(reader, 2):
            if len(row) != 7 or row[0] not in traces:
                raise ValueError(f"unexpected trace row {line}")
            values = tuple(map(float, row[1:]))
            if not all(map(isfinite, values)):
                raise ValueError(f"nonfinite value on line {line}")
            traces[row[0]].append(values)
    gains = {}
    for label, rows in traces.items():
        if len(rows) != 30:
            raise ValueError(f"{label}: expected 30 samples")
        # Equal reference: u[0] - u[1] = kp*(v[1] - v[0]).
        delta = rows[1][3] - rows[0][3]
        if delta == 0 or rows[0][2] == 0 or rows[0][2] != rows[1][2]:
            raise ValueError(f"{label}: the first pair does not identify both gains")
        kp = (rows[0][4] - rows[1][4])/delta
        kf = (rows[0][4] + kp*rows[0][3])/rows[0][2] - kp
        gains[label] = kp, kf
        v = -0.3
        for i, (step, time, ref, start, u, end) in enumerate(rows):
            context = f"{label} step {i}"
            close(step, i, context)
            close(time, i/10, context)
            close(ref, 0.8 if i < 15 else -0.7, context)
            close(start, v, context)
            close(u, kp*(ref-v) + kf*ref, context)
            v = v + (-expm1(-0.1))*(u-v)
            close(end, v, context)
    return gains


def factors(kp, period):
    """One constant-force solve versus a single explicit Euler step, m=b=1."""
    exact = 1 + (1+kp)*expm1(-period)
    euler = 1 - period*(1+kp)
    return exact, euler


def split_euler(kp, period, steps):
    """Split the interval with or without updating the policy on internal steps."""
    dt = period/steps
    held = (1+kp)*(1-dt)**steps-kp
    refreshed = (1-(1+kp)*dt)**steps
    return held, refreshed


def critical_period(kp):
    if kp <= 1:
        raise ValueError("this finite threshold assumes kp > 1")
    return log((kp+1)/(kp-1))


def check(gains):
    for kp, kf in gains.values():
        for h in (0.1, 0.4, 0.5):
            exact, euler = factors(kp, h)
            for n in range(1, 65):
                for refresh, expected in enumerate(split_euler(kp, h, n)):
                    v, u, analytic, command = 1., -kp, 1., -kp
                    for _ in range(n):
                        if refresh:
                            u = -kp*v
                            command = -kp*analytic
                        v += (u-v)*(h/n)
                        analytic = command + (analytic-command)*exp(-h/n)
                    close(v, expected, "internal step versus control update")
                    close(analytic, factors(kp,h/n)[0]**n if refresh else exact,
                          "exact transition on each command interval")
            for use_euler, factor in ((False, exact), (True, euler)):
                # Two rollouts share the reference, with an initial speed gap of 1.
                pair = [-0.3, 0.7]
                for step in range(1, 7):
                    r = 0.8 if step <= 3 else -0.7
                    for i, v in enumerate(pair):
                        u = kp*(r-v) + kf*r
                        pair[i] = v + h*(u-v) if use_euler else u + (v-u)*exp(-h)
                    close(pair[1]-pair[0], factor**step, "trajectory difference")
    for name in ("full", "cut"):
        kp = gains[name][0]
        h = critical_period(kp)
        close(factors(kp, h)[0], -1, name)
        if not factors(kp, h*0.99)[0] > -1 > factors(kp, h*1.01)[0]:
            raise AssertionError("expected a stability boundary")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("csv", type=Path, nargs="?", default=Path(__file__).with_name("velocity.csv"))
    parser.add_argument("--check", action="store_true")
    parser.add_argument("--steps", type=int, help="show both command schedules for 1 to 64 substeps")
    args = parser.parse_args()
    if args.steps is not None and not 1 <= args.steps <= 64:
        parser.error("steps must be between 1 and 64")
    gains = read_gains(args.csv)
    if args.check:
        check(gains)
        print("90 samples and paired rollouts checked")
    for name in ("full", "cut"):
        kp, kf = gains[name]
        print(f"{name} kp={kp:.5f} kf={kf:.5f} critical_period={critical_period(kp):.5f} s")
        print("h (s)    exact     Euler     |exact|^6")
        for h in (0.1, 0.4, 0.5):
            q, qe = factors(kp, h)
            print(f"{h:.1f}     {q:+.5f}  {qe:+.5f}  {abs(q)**6:.5f}")
        held, refreshed = split_euler(kp, 0.4, 2)
        print(f"0.4 s, two Euler steps: held={held:+.5f} refreshed={refreshed:+.5f}")
        if args.steps:
            n = args.steps
            for h in (0.4, 0.5):
                held, refreshed = split_euler(kp, h, n)
                print(f"h={h} steps={n} held={held:+.5f} exact={factors(kp,h)[0]:+.5f} "
                      f"refreshed={refreshed:+.5f} exact={factors(kp,h/n)[0]**n:+.5f}")
