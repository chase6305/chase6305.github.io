"""Residuals for two markers exchanged between two image regions.

The CSV uses one visible target per frame. A/B are local aliases. 'ok' means
that the detector accepts the ID, not necessarily that it matches ground truth.
"""
import argparse
from collections import Counter
import csv
from math import isclose, isfinite, sqrt
from pathlib import Path
from statistics import mean, stdev


FIELDS = "frame,expected_id,region,reference_u,status,decoded_id,u".split(",")
KEYS = [(marker, place) for marker in ("A", "B") for place in ("center", "right")]


def read(path):
    with path.open(newline="", encoding="utf-8-sig") as stream:
        rows = csv.DictReader(stream)
        if rows.fieldnames != FIELDS:
            raise ValueError(f"Expected CSV columns {FIELDS}")
        return list(rows)


def summarize(rows):
    frames = set()
    errors = {key: [] for key in KEYS}
    counts = {key: Counter() for key in KEYS}
    for row in rows:
        if None in row or None in row.values():
            raise ValueError("Missing or extra CSV fields")
        frame, tag, region, reference, status, decoded, measured = (row[k].strip() for k in FIELDS)
        if not frame or frame in frames:
            raise ValueError(f"One row per frame required: {frame!r}")
        frames.add(frame)
        key = tag, region
        if key not in errors or not isfinite(float(reference)):
            raise ValueError(f"Invalid target or reference in frame {frame}")
        counts[key]["visible"] += 1
        if status in ("uncertain", "missing"):
            if decoded or measured:
                raise ValueError(f"Leave rejected ID and center blank in frame {frame}")
            counts[key][status] += 1
            continue
        if status != "ok" or not decoded or not isfinite(float(measured)):
            raise ValueError(f"Invalid detection in frame {frame}")
        if decoded != tag:
            counts[key]["wrong"] += 1
            continue
        counts[key]["correct"] += 1
        errors[key].append(float(measured) - float(reference))
    offsets = {k: mean(e) for k, e in errors.items() if e}
    shifts = {tag: offsets[tag, "right"] - offsets[tag, "center"] for tag in ("A", "B")
              if (tag, "right") in offsets and (tag, "center") in offsets}
    return counts, errors, shifts


def check(rows):
    counts, errors, shifts = summarize(rows)
    combined = sum(counts.values(), Counter())
    if combined != Counter(visible=16, correct=12, wrong=1, missing=2, uncertain=1):
        raise AssertionError(combined)
    for key, expected in zip(KEYS, (.1, .8, -.2, .5)):
        e = errors[key]
        if not isclose(mean(e), expected, abs_tol=1e-10) or not isclose(stdev(e), .1):
            raise AssertionError(key)
    if len(shifts) != 2 or any(not isclose(v, .7) for v in shifts.values()):
        raise AssertionError(shifts)
    if "B" in summarize(rows[:12])[2]:
        raise AssertionError("A missing region must not become a zero residual")
    for bad in [rows + [rows[0]], [dict(rows[0], u="nan")], [dict(rows[0], status="uncertain")]]:
        try:
            summarize(bad)
        except ValueError:
            continue
        raise AssertionError("Expected invalid rows to be rejected")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    group = parser.add_mutually_exclusive_group()
    group.add_argument("--check", action="store_true", help="check the included swap.csv")
    group.add_argument("--csv", type=Path, default=Path(__file__).with_name("swap.csv"))
    args = parser.parse_args()
    rows = read(args.csv)
    if args.check:
        check(rows)
    counts, errors, shifts = summarize(rows)
    print("marker region visible correct wrong missing uncertain    mean  sample-sd    rmse (px)")
    for key in KEYS:
        c, e = counts[key], errors[key]
        numbers = [mean(e) if e else None, stdev(e) if len(e) >= 2 else None,
                   sqrt(mean(x*x for x in e)) if e else None]
        print(f"{key[0]} {key[1]:>11}", *(f"{c[name]:6d}" for name in
              ("visible", "correct", "wrong", "missing", "uncertain")),
              *("      --" if x is None else f"{x:8.3f}" for x in numbers))
    for tag in ("A", "B"):
        value = f"{shifts[tag]:+.3f} px" if tag in shifts else "unavailable"
        print(f"{tag} right minus center: {value}")


if __name__ == "__main__":
    main()
