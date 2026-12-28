"""Exact toy line-of-sight checks. Integer coordinates and radii are in cm.

Python 3.10+, standard library. Use --check for regression cases.
No grid search, motion constraints or physical robot validation.
"""
from argparse import ArgumentParser
from fractions import Fraction
from math import dist


def origin_distance_sq(start, end):
    """Squared distance from the origin to a closed segment, including both endpoints."""
    delta = tuple(b - a for a, b in zip(start, end, strict=True))
    length_sq = sum(x * x for x in delta)
    if not length_sq:
        return sum(x * x for x in start)
    foot = Fraction(-sum(a * d for a, d in zip(start, delta)), length_sq)
    t = min(1, max(0, foot))
    return sum((a + t * d) ** 2 for a, d in zip(start, delta))


def hit_box(start, end, low, high):
    """Clip [0, 1] by every closed slab. Touching a face, edge or corner counts."""
    enter, leave = 0, 1
    for a, b, lo, hi in zip(start, end, low, high, strict=True):
        if hi < lo:
            raise ValueError("inverted box bounds")
        if a == b:
            if not lo <= a <= hi:
                return False
            continue
        t0, t1 = sorted((Fraction(lo - a, b - a), Fraction(hi - a, b - a)))
        enter = max(enter, t0)
        leave = min(leave, t1)
        if enter > leave:
            return False
    return True


def shortcut(points, clear):
    """From each retained waypoint try the farthest visible later waypoint."""
    if not points:
        return []
    if not clear(points[0], points[0]) or any(
        not clear(a, b) for a, b in zip(points, points[1:])
    ):
        raise ValueError("original path is already blocked")
    result = [points[0]]
    i = 0
    while i + 1 < len(points):
        # The original edge i -> i+1 is a known fallback.
        j = len(points) - 1
        while j > i + 1 and not clear(points[i], points[j]):
            j -= 1
        result.append(points[j])
        i = j
    return result


ROUTE = [(-100, 50), (0, 100), (100, 50)]


def disk_case(radius):
    if isinstance(radius, bool) or not isinstance(radius, int) or radius < 0:
        raise ValueError("radius must be a nonnegative integer in cm")
    limit = 40 + radius
    return shortcut(ROUTE, lambda a, b: origin_distance_sq(a, b) > limit * limit)


def checks():
    assert origin_distance_sq((3, 4), (3, 4)) == 25
    assert origin_distance_sq((4, 1), (2, 1)) == 5  # nearest point is the end
    assert origin_distance_sq((-2, 1), (2, 1)) == 1
    assert origin_distance_sq((0, 1), (1, 0)) == Fraction(1, 2)
    assert disk_case(0) == disk_case(9) == [ROUTE[0], ROUTE[-1]]
    assert disk_case(10) == disk_case(15) == ROUTE
    try:
        disk_case(50)
    except ValueError:
        pass
    else:
        raise AssertionError("must reject the original route when it is blocked")
    assert shortcut([], lambda a, b: False) == []
    assert shortcut([(0, 0)], lambda a, b: True) == [(0, 0)]

    # Closed cube centered at (10,0,0) with side 10. The diagonal
    # touches exactly one corner (5,5,5) at t=1/2.
    box = ((5, -5, -5), (15, 5, 5))
    diagonal = ((0, 0, 0), (10, 10, 10))
    assert hit_box(*diagonal, *box)
    assert hit_box(*reversed(diagonal), *box)
    assert not hit_box((0, 0, 0), (0, 10, 10), *box)
    assert not hit_box((0, 0, 0), (4, 0, 0), *box)
    assert hit_box((5, 0, 0), (5, 0, 0), *box)
    assert hit_box((0, 0, 0), (100, 0, 0), *box)  # midpoint sampling would miss this
    points = [diagonal[0], (0, 10, 10), diagonal[1]]
    assert shortcut(points, lambda a, b: not hit_box(a, b, *box)) == points
    assert shortcut(points, lambda a, b: True) == list(diagonal)


def main():
    parser = ArgumentParser(description=__doc__)
    parser.add_argument("--check", action="store_true")
    parser.add_argument("--radius", type=int, nargs="+", default=[0, 10, 15], metavar="CM")
    args = parser.parse_args()
    if args.check:
        if not __debug__:
            parser.error("run --check without -O to enable assertions")
        checks()
        print("segment, corner, degenerate and blocked-route checks passed")
    for radius in args.radius:
        try:
            route = disk_case(radius)
        except ValueError as exc:
            parser.error(str(exc))
        length = sum(dist(a, b) for a, b in zip(route, route[1:]))
        print(f"radius={radius} cm   shortcut margin={10 - radius:+d} cm   "
              f"waypoints={len(route)}   length={length:.2f} cm")


if __name__ == "__main__":
    main()
