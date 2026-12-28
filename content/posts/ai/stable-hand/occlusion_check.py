"""One-coordinate occlusion example, in mm at integer frame numbers 9 through 17.

The held-out interval is 11..15. No alignment, smoothing or model evaluation.
"""
from argparse import ArgumentParser
from math import isclose, isfinite
from statistics import mean

# Visible sections are frames [9,10] and [16,17]. Keep one frame outside
# each boundary to compare the velocities before and after the gap.
LIFT = (100, 100, 100, 115, 130, 115, 100, 100, 100)
FLAT = (100,) * len(LIFT)
HIDDEN = range(2, 7)


def second(series, index):
    return series[index + 1] - 2 * series[index] + series[index - 1]


def metrics(truth, prediction, fps):
    if not isfinite(fps) or fps <= 0:
        raise ValueError("fps must be finite and positive")
    if len(truth) != 9 or len(prediction) != 9:
        raise ValueError("both sequences must cover frames 9..17")
    if not all(isfinite(y) for values in (truth, prediction) for y in values):
        raise ValueError("heights must be finite")
    error = [p - t for p, t in zip(prediction, truth)]
    position = mean(abs(error[i]) for i in HIDDEN)
    acceleration = mean(abs(second(error, i)) for i in HIDDEN) * fps * fps / 1000
    jump = max(abs(second(prediction, i)) for i in (1, 7)) * fps
    return position, acceleration, jump


def checks():
    assert metrics(LIFT, LIFT, 30) == (0, 0, 0)
    assert metrics(LIFT, FLAT, 30) == (12, 10.8, 0)
    assert metrics(FLAT, LIFT, 30) == (12, 10.8, 0)
    assert metrics(LIFT, FLAT, 60) == (12, 43.2, 0)
    assert metrics(LIFT, tuple(y + 10 for y in LIFT), 30) == (10, 0, 0)
    assert metrics(FLAT, (100, 100, 104, 100, 100, 100, 100, 100, 100), 30)[2] == 120
    assert isclose(abs(second((0, 1, 0), 1)) * 30**2 / 1000, 1.8)
    # Compute the same acceleration discrepancy by differentiating each
    # trajectory's own velocities, then subtracting the accelerations.
    for fps in (20, 25, 29.97, 60):
        def acceleration(series):
            velocities = [(b - a) * fps / 1000 for a, b in zip(series, series[1:])]
            return [(velocities[i] - velocities[i-1]) * fps for i in HIDDEN]
        a, b = map(acceleration, [LIFT, FLAT])
        assert isclose(mean(abs(x-y) for x, y in zip(a, b)), metrics(LIFT, FLAT, fps)[1])
    for rate in (0, -1, float("nan"), float("inf")):
        try:
            metrics(FLAT, LIFT, rate)
        except ValueError:
            continue
        raise AssertionError(rate)


if __name__ == "__main__":
    parser = ArgumentParser(description=__doc__)
    parser.add_argument("--check", action="store_true")
    parser.add_argument("--fps", type=float, nargs="+", default=[30])
    args = parser.parse_args()
    if args.check:
        if not __debug__:
            parser.error("run --check without -O")
        checks()
        print("position, acceleration, velocity jump and frame rate checks passed")
    for fps in args.fps:
        if not 0 < fps <= 10000:
            parser.error("select a frame rate in (0, 10000]")
        for name, pred in [("lift", LIFT), ("flat", FLAT)]:
            p, a, v = metrics(LIFT, pred, fps)
            print(f"{fps:g} fps  {name:4s}  mean_abs_position={p:g} mm  "
                  f"mean_abs_accel_error={a:g} m/s^2  max_boundary_jump={v:g} mm/s")
