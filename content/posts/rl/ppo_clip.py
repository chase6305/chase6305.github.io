"""PPO-Clip for a recorded left and right turn at the same fork.

    python3 ppo_clip.py --right 30 40 50 60 70
    python3 ppo_clip.py --check

The old probability is 1/2 and each action appears once. Advantages are
fixed at -1 and +1. No value or entropy term and no policy training.
"""
import argparse
from fractions import Fraction

LOW, HIGH = Fraction(4, 5), Fraction(6, 5)


def terms(p):
    """Return two (probability ratio, uncapped and final objective) triples."""
    def sample(ratio, advantage):
        limited = max(LOW, min(HIGH, ratio))
        return ratio, ratio * advantage, min(ratio * advantage, limited * advantage)

    return sample((1 - p) * 2, -1), sample(p * 2, 1)


def objective(p):
    return sum(item[-1] for item in terms(p)) / 2


def compare(percent):
    if type(percent) is not int or not 1 <= percent <= 99:
        raise ValueError("choose an integer percentage between 1 and 99")
    p = Fraction(percent, 100)
    left, right = terms(p)
    outside = sum(not LOW <= row[0] <= HIGH for row in (left, right))
    limited = sum(row[2] < row[1] for row in (left, right))
    mean = objective(p)
    # One-sided steps smaller than a slider interval. These slopes are exact
    # because the only corner of this two-record objective is at 60%.
    h = Fraction(1, 1000)
    return (left, right, outside, limited, mean,
            (mean - objective(p - h)) / h, (objective(p + h) - mean) / h)


def check():
    for i in range(1, 100):
        p = Fraction(i, 100)
        left, right, outside, limited, value, lo, hi = compare(i)
        assert left[0] + right[0] == 2
        assert left[2] == min(2 * p - 2, -LOW)
        assert right[2] == min(2 * p, HIGH)
        assert value == min(2 * p - 1, Fraction(1, 5))
        assert outside == (2 if abs(i - 50) > 10 else 0)
        assert limited == (2 if i > 60 else 0)
        assert lo == (2 if i <= 60 else 0)
        assert hi == (2 if i < 60 else 0)
    assert compare(30)[2:] == (2, 0, Fraction("-0.4"), 2, 2)
    assert compare(60)[2:] == (0, 0, Fraction("0.2"), 2, 0)
    assert compare(70)[2:] == (2, 2, Fraction("0.2"), 0, 0)
    for invalid in (0, 100, -1, False, 50.5, "70", None):
        try:
            compare(invalid)
        except ValueError:
            continue
        raise AssertionError(invalid)
    print("99 candidates checked including exact boundaries and one-sided slopes.")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--right", nargs="+", type=int, default=[30, 60, 70])
    parser.add_argument("--check", action="store_true")
    args = parser.parse_args()
    if args.check:
        if not __debug__:
            parser.error("remove -O or -OO to run the checks")
        check()
    for percent in args.right:
        try:
            left, right, outside, limited, value, lo, hi = compare(percent)
        except ValueError as exc:
            parser.error(str(exc))
        print(f"right={percent}%  ratio=({float(left[0]):g}, {float(right[0]):g})"
              f"  outside={outside}/2  reduced={limited}/2  objective={float(value):g}"
              f"  slopes=({lo}, {hi})")
