"""A paper exercise with synthetic, already associated observations.

Times are integer milliseconds on one clock. Does not connect to a robot.
"""
import argparse
from dataclasses import dataclass, replace
from fractions import Fraction
from itertools import permutations


@dataclass(frozen=True)
class Observation:
    attempt: int
    object_id: str
    captured: int
    arrived: int
    state: str


def classify(records, *, attempt=2, target="cup", ended=1000, now=1100):
    if now < ended:
        raise ValueError("This exercise evaluates a completed skill")
    states = set()
    for row in records:
        if row.captured > row.arrived or row.state not in ("held", "on_table", "hidden"):
            raise ValueError(f"Invalid sample: {row}")
        if row.attempt != attempt or row.object_id != target:
            continue
        if ended < row.captured <= row.arrived <= now and row.state != "hidden":
            states.add(row.state)
    if not states:
        return "unknown"
    if len(states) > 1:
        return "conflict"
    return states.pop()


def rates(reached, ready, completed, starts=100):
    if not (0 <= completed <= ready <= reached <= starts and ready > 0):
        raise ValueError("Expected nested counts and non-empty denominators")
    parts = Fraction(reached, starts), Fraction(ready, reached), Fraction(completed, ready)
    total = Fraction(completed, starts)
    if parts[0] * parts[1] * parts[2] != total:
        raise AssertionError("Inconsistent denominators")
    return parts, total


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--check", action="store_true")
    args = parser.parse_args()
    held = Observation(2, "cup", 1040, 1070, "held")
    table = Observation(2, "cup", 1050, 1090, "on_table")
    stale = replace(held, captured=970, arrived=1080)
    previous = replace(held, attempt=1)
    late = replace(held, arrived=1120)
    hidden = replace(held, state="hidden")
    cases = [
        ([stale], "unknown"),
        ([held, stale], "held"),
        ([table, previous, stale], "on_table"),
        ([held, table], "conflict"),
        ([hidden, previous, late], "unknown"),
    ]
    for rows, expected in cases:
        print([(r.attempt, r.captured, r.arrived, r.state) for r in rows], "->", classify(rows))
        if args.check:
            for order in permutations(rows):
                if classify(order) != expected:
                    raise AssertionError((order, expected))
    for counts in [(90, 45, 36), (60, 60, 36)]:
        parts, total = rates(*counts)
        print(counts, "×".join(f"{float(x):.0%}" for x in parts), "=", f"{float(total):.0%}")
    if args.check:
        for record in [replace(held, object_id="bottle"), replace(held, captured=1000), late]:
            if classify([record]) != "unknown":
                raise AssertionError(record)
        if classify([late], now=1120) != "held" or classify([held, held]) != "held":
            raise AssertionError("A record becomes visible on arrival; duplicates add no evidence")
        if rates(90, 45, 36)[1] != rates(60, 60, 36)[1]:
            raise AssertionError("Same completion count but different failure modes")
        try:
            classify([replace(held, arrived=1030)])
        except ValueError:
            return
        raise AssertionError("Impossible time order was accepted")


if __name__ == "__main__":
    main()
