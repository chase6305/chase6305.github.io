"""How much does a two-decision delivery policy gain?

    python3 route_change.py --check
    python3 route_change.py --shift 0 5 33 34 50 75

Start at the fork. Either road costs 1. The upper road ends immediately.
On the lower road the station offers scan (+10) or ring (-2). No discount.
p is the chance of taking the lower road and q is the conditional chance
of scanning at the station. This is a comparison of two fixed policies,
with known rewards and exact expectations. No optimizer or sampling.
"""
import argparse
from fractions import Fraction as F
from typing import NamedTuple

P0, Q0 = F(1, 4), F(3, 4)


class Result(NamedTuple):
    fork: F
    old_station: F
    new_station: F
    predicted: F
    actual: F
    old_return: F
    new_return: F


def routes(p, q):
    """Probabilities of the three complete paths, in reward order below."""
    return 1 - p, p * q, p * (1 - q)


def total(p, q):
    return sum(mass * score for mass, score in zip(routes(p, q), [-1, 9, -3]))


def evaluate(p, q):
    """Sum old action advantages using the old or new visit frequencies."""
    old_score, new_score = total(P0, Q0), total(p, q)
    station = Q0 * 10 + (1 - Q0) * (-2)
    fork_upper = -1 - old_score
    fork_lower = -1 + station - old_score
    fork = (1 - p) * fork_upper + p * fork_lower
    at_station = q * (10 - station) + (1 - q) * (-2 - station)
    return Result(fork, P0 * at_station, p * at_station,
                  fork + P0 * at_station, new_score - old_score,
                  old_score, new_score)


def compare(shift):
    if type(shift) is not int or not 0 <= shift <= 75:
        raise ValueError("choose an integer shift from 0 to 75 percentage points")
    step = F(shift, 100)
    return evaluate(P0 + step, Q0 - step)


def reweighted_gain(p, q, joint):
    """Reweight each old path using its action ratios.

    The full product gives the new path probability divided by the old
    one. Retaining only the first-order changes gives the surrogate gain.
    """
    ratios = [((1 - p) / (1 - P0), F(1)),
              (p / P0, q / Q0),
              (p / P0, (1 - q) / (1 - Q0))]
    change = F(0)
    for mass, (first, second), score in zip(routes(P0, Q0), ratios, [-1, 9, -3]):
        delta = first * second - 1 if joint else (first - 1) + (second - 1)
        change += mass * delta * score
    return change


def check():
    # Move the two probabilities independently, including deterministic edges.
    for i in range(21):
        for j in range(21):
            p, q = F(i, 20), F(j, 20)
            row = evaluate(p, q)
            assert sum(routes(p, q)) == 1
            assert row.old_return == F(3, 4)
            assert row.new_return == -1 + p * (12*q - 2)
            assert row.fork + row.new_station == row.actual == reweighted_gain(p, q, True)
            assert row.predicted == reweighted_gain(p, q, False)
            assert row.actual - row.predicted == 12 * (p - P0) * (q - Q0)
    for k in range(76):
        h = F(k, 100)
        row = compare(k)
        assert row.predicted == 4 * h
        assert row.actual == 4 * h - 12 * h**2
        assert (row.actual < 0) == (k >= 34)
    for value in (-1, 76, True, 2.5, "3", None):
        try:
            compare(value)
        except ValueError:
            continue
        raise AssertionError(value)
    print("441 policy pairs and all 76 shifts agree with path reweighting.")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--shift", nargs="+", type=int, default=[5, 50])
    parser.add_argument("--check", action="store_true")
    args = parser.parse_args()
    if args.check:
        if not __debug__:
            parser.error("remove -O or -OO to run the checks")
        check()
    for k in args.shift:
        try:
            row = compare(k)
        except ValueError as exc:
            parser.error(str(exc))
        print(f"shift={k}pp lower={25+k}% scan={75-k}% "
              f"predicted={float(row.predicted):+.4f} actual={float(row.actual):+.4f} "
              f"return={float(row.old_return):.4f}->{float(row.new_return):.4f}")


if __name__ == "__main__":
    main()
