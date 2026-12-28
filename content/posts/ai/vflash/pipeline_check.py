"""Check a continuous image box and two distinct timing examples with Decimal.

The optional fallback is a constructed serial cost. The other numbers are
the two rounded Thor rows transcribed in the article, not new benchmarks.
"""
from argparse import ArgumentParser
from decimal import Decimal as D, InvalidOperation


def frame_box(values, width, height):
    if any(type(d) is not int or d <= 0 for d in (width, height)):
        raise ValueError("expected positive integer dimensions")
    if len(values) != 4 or any(type(v) is not int for v in values):
        raise ValueError("expected four integer coordinates")
    left, top, right, bottom = values
    if not (0 <= left < right <= 1000 and 0 <= top < bottom <= 1000):
        raise ValueError("expected ordered, nonempty bounds in 0..1000")
    # Continuous edges, without rounding to integer indices.
    return tuple(D(q * d) / 1000 for q, d in zip(values, (width, height, width, height)))


def toy(percent):
    """A failed parallel attempt pays for a fresh serial decode."""
    if not percent.is_finite() or not 0 <= percent <= 100:
        raise ValueError("fallback percentage must be within [0, 100]")
    baseline = D(60 + 4 * 10)
    accepted = D(60 + 10 + 5)
    rejected = accepted + 4 * 10
    mean_ms = ((100 - percent) * accepted + percent * rejected) / 100
    return mean_ms, baseline / mean_ms


def thor():
    old_total, old_decode = D("3552.7"), D("3107.6")
    new_total, new_decode = D("703.3"), D("258.2")
    rest = old_total - old_decode
    if rest != new_total - new_decode:
        raise ValueError("non-decoding totals differ")
    return old_decode / new_decode, old_total / new_total, old_total / rest


def checks():
    assert frame_box([250, 250, 750, 750], 640, 480) == (160, 120, 480, 360)
    assert frame_box([0, 0, 1000, 1000], 640, 480) == (0, 0, 640, 480)
    assert frame_box([1, 10, 999, 990], 141, 333)[0] == D("0.141")
    for bounds in ([1, 2], [0, 0, 0, 3], [0, 2, 2, 1], [0, 0, 1001, 2],
                   [0, -1, 1, 3], [False, 0, 2, 3]):
        try:
            frame_box(bounds, 640, 480)
        except ValueError:
            continue
        raise AssertionError(bounds)
    for failures in range(201):
        # Construct a batch explicitly and compare total elapsed time per request.
        mean_ms, speed = toy(D(failures) / 2)
        times = [115] * failures + [75] * (200 - failures)
        assert mean_ms == D(sum(times)) / len(times)
        assert speed == D(200 * 100) / sum(times)
    assert toy(D("62.5")) == (100, 1)
    assert [round(x, 2) for x in thor()] == [D("12.04"), D("5.05"), D("7.98")]


if __name__ == "__main__":
    parser = ArgumentParser(description=__doc__)
    parser.add_argument("--check", action="store_true")
    parser.add_argument("--fallback-percent", nargs="+", default=["0", "25", "50", "62.5", "100"])
    parser.add_argument("--box", type=int, nargs=4, default=[250, 250, 750, 750])
    parser.add_argument("--size", type=int, nargs=2, default=[640, 480], metavar=("WIDTH", "HEIGHT"))
    args = parser.parse_args()
    if args.check:
        if not __debug__:
            parser.error("run --check without -O")
        checks()
        print("box, 201 fallback mixtures and stage totals passed")
    try:
        print("continuous xyxy:", ", ".join(map(str, frame_box(args.box, *args.size))))
        for value in args.fallback_percent:
            pct = D(value)
            mean_ms, speed = toy(pct)
            print(f"toy fallback={pct}%   mean={mean_ms} ms   speedup={speed:.3f}x")
    except (ValueError, InvalidOperation) as exc:
        parser.error(str(exc))
    decode, total, ceiling = thor()
    print(f"Thor rows: decode={decode:.3f}x   measured stages={total:.3f}x   "
          f"if decoding were free={ceiling:.3f}x")
