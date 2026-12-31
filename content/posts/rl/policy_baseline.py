"""A one-step left/right policy, evaluated exactly without training or sampling.

    python -B policy_baseline.py --right 50 90
    python -B policy_baseline.py --check

The input is the probability of choosing right, in whole percent. Derivatives
are with respect to the logit theta, where p = sigmoid(theta), not p itself.
"""
import argparse
import math
from fractions import Fraction


def compare(percent):
    """Return the per-action score estimates and their population moments."""
    if type(percent) is not int or not 1 <= percent <= 99:
        raise ValueError("choose a whole percentage from 1 to 99")
    p = Fraction(percent, 100)
    value = (1 - p) * 1 + p * 3

    def estimates(baseline):
        # Keep the sampled action and baseline fixed when differentiating.
        left = (1 - baseline) * (-p)
        right = (3 - baseline) * (1 - p)
        mean = (1 - p) * left + p * right
        # For two outcomes with weights 1-p and p, Var = p(1-p)(x-y)^2.
        variance = p * (1 - p) * (right - left) ** 2
        return (left, right, mean, variance)

    # Minimize E[(R-b)^2 score^2] by weighting rewards by squared scores.
    # This independently gives the same b as equating the two contributions.
    weight_l = (1 - p) * p**2
    weight_r = p * (1 - p)**2
    equal_base = (weight_l * 1 + weight_r * 3) / (weight_l + weight_r)
    return value, estimates(0), estimates(value), equal_base, estimates(equal_base)


def check():
    def expected_score(theta):
        return 1 + 2 / (1 + math.exp(-theta))

    for percent in range(1, 100):
        value, plain, centered, equal_base, equal = compare(percent)
        p = Fraction(percent, 100)
        theta = math.log(p / (1 - p))
        step = 1e-5
        slope = (expected_score(theta + step) - expected_score(theta - step)) / (2 * step)
        assert plain[2] == centered[2] == equal[2] == 2 * p * (1 - p)
        assert equal_base == 3 - 2 * p
        assert equal[0] == equal[1] == equal[2] and equal[3] == 0
        assert math.isclose(slope, float(plain[2]), rel_tol=1e-8, abs_tol=1e-10)
        for baseline, (left, right, mean, variance) in (
            (0, plain), (value, centered), (equal_base, equal)
        ):
            second = ((1 - p) * left**2 + p * right**2)
            assert variance == second - mean**2
            assert right - left == 3 - 2 * p - baseline
        # At an exact value baseline the two outcomes can still differ.
        assert (centered[3] > plain[3]) == (p > Fraction(5, 6))
        assert (centered[3] == 0) == (percent == 50)
    half = (Fraction(1, 2), Fraction(1, 2), Fraction(1, 2), 0)
    assert compare(50) == (2, (Fraction(-1, 2), Fraction(3, 2), Fraction(1, 2), 1),
                           half, 2, half)
    _, raw, centered, equal_base, equal = compare(90)
    assert raw[-1] == Fraction("0.1296") and centered[-1] == Fraction("0.2304")
    assert equal_base == Fraction("1.2")
    assert equal == (Fraction("0.18"),) * 3 + (0,)
    for bad in (0, 100, -1, 99.5, True, "50", None):
        try:
            compare(bad)
        except ValueError:
            pass
        else:
            raise AssertionError(bad)
    print("99 policies checked against exact expectations and finite differences.")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--right", type=int, nargs="+", metavar="PERCENT", default=[50, 90])
    parser.add_argument("--check", action="store_true")
    options = parser.parse_args()
    if options.check:
        if not __debug__:
            parser.error("remove -O or -OO to run the checks")
        check()
    for rate in options.right:
        try:
            score, raw, centered, equal_base, equal = compare(rate)
        except ValueError as exc:
            parser.error(str(exc))
        print(f"right={rate}%, expected score={float(score):g}, equal baseline={float(equal_base):g}")
        print("               left       right        mean    variance")
        for name, row in (("plain", raw), ("centered", centered), ("equal", equal)):
            print(f"{name:8}", " ".join(f"{float(x):11.8f}" for x in row))
