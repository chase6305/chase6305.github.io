"""Two rules that agree on their training inputs, plus a separate bound calculation.

Standard library only. The small deterministic interpolation example is not
an IID experiment. Neither model description length nor Epiplexity is measured.
"""
from argparse import ArgumentParser
from math import exp, isclose, log, sqrt


def linear(x):
    return x


def cubic(x):
    return x + x * (x - 1) * (x - 2)


def penalty(bits, n, delta):
    """The weight of this hypothesis is fixed at 2**(-bits) before sampling."""
    if type(bits) is not int or bits < 0:
        raise ValueError("bits must be a nonnegative integer")
    if type(n) is not int or n < 1 or not (0 < delta < 1):
        raise ValueError("n must be positive and delta must lie strictly between 0 and 1")
    return sqrt((bits * log(2) - log(delta)) / (2 * n))


def checks():
    assert [linear(i) for i in range(3)] == [cubic(i) for i in range(3)] == [0, 1, 2]
    assert (linear(3), cubic(3)) == (3, 9)
    assert (linear(-1), cubic(-1)) == (-1, -7)
    for bits in (1, 10):
        for n in (10, 1000, 100000):
            for delta in (0.05, 0.1):
                a = penalty(bits, n, delta)
                # Union-bound allocation recovered from the tail probability.
                assert isclose(exp(-2 * n * a * a), delta * 2**(-bits))
                assert isclose(penalty(bits, 4 * n, delta), a / 2)
                assert penalty(bits + 1, n, delta) > a
    for values in [(-1, 1, .1), (0, 0, .1), (0, 1, 0), (1, 2, 1), (2, 1, float("nan"))]:
        try:
            penalty(*values)
        except ValueError:
            continue
        raise AssertionError(values)


if __name__ == "__main__":
    parser = ArgumentParser(description=__doc__)
    parser.add_argument("--check", action="store_true")
    parser.add_argument("--x", type=int, nargs="+", default=[0, 1, 2, 3])
    parser.add_argument("--samples", type=int, nargs="+", default=[1000, 4000])
    args = parser.parse_args()
    if args.check:
        if not __debug__:
            parser.error("run --check without -O")
        checks()
        print("interpolation and probability-budget checks passed")
    for x in args.x:
        print(f"x={x}  f={linear(x)}  g={cubic(x)}  gap={abs(linear(x)-cubic(x))}")
    print("Independent calculation for bounded IID losses, delta=0.05")
    for n in args.samples:
        if n < 1:
            parser.error("sample counts must be positive")
        a, b = (penalty(bits, n, 0.05) for bits in (1, 10))
        print(f"n={n}  1 bit={a:.6f}  10 bits={b:.6f}  difference={b-a:.6f}")
