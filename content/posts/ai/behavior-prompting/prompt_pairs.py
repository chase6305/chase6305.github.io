"""Count ordered prompt/query pairs and make a reproducible toy split.

A demonstration is named by (task, scene), and each scene is distinct.
No recordings are read and no policy is trained. Standard library only.
"""
from argparse import ArgumentParser
from collections import Counter
from itertools import permutations


def split(task_count, scenes, holdout):
    if any(type(v) is not int for v in (task_count, scenes, holdout)):
        raise ValueError("counts must be integers")
    if not 0 < holdout < task_count or scenes < 3:
        raise ValueError("need both task groups and at least three scenes per task")
    train, seen, unseen = set(), set(), set()
    for task in range(task_count):
        for scene in range(scenes):
            item = (task, scene)
            if task < holdout:
                unseen.add(item)
            elif scene == scenes - 1:
                seen.add(item)
            else:
                train.add(item)
    return train, seen, unseen


def pairs(records):
    """Enumerate distinct ordered demonstrations within a task."""
    by_task = {}
    for task, scene in sorted(records):
        by_task.setdefault(task, []).append(scene)
    for task, scenes in by_task.items():
        for a, b in permutations(scenes, 2):
            yield (task, a), (task, b)


def verify(task_count, scenes, holdout):
    train, seen, unseen = split(task_count, scenes, holdout)
    all_records = train | seen | unseen
    assert len(all_records) == task_count * scenes
    assert not (train & seen or train & unseen or seen & unseen)
    assert {t for t, _ in train} == {t for t, _ in seen}
    assert not {t for t, _ in train} & {t for t, _ in unseen}
    for records in (all_records, train):
        counts = Counter(t for t, _ in records)
        expected = sum(n * (n - 1) for n in counts.values())
        found = list(pairs(records))
        assert len(found) == len(set(found)) == expected
        assert all(a in records and b in records and a[0] == b[0] and a != b for a, b in found)
    # In a held-out task, reserve one demonstration as prompt, never as query.
    reserved = {(t, 0) for t in range(holdout)}
    assert reserved <= unseen and len(unseen - reserved) == holdout * (scenes - 1)


def checks():
    for n, k, h in [(30, 20, 6), (100, 6, 20), (2, 3, 1), (7, 4, 2)]:
        verify(n, k, h)
    for bad in [(1, 3, 1), (5, 2, 1), (2, 3, -1), (4, 3, True), (3, 3.5, 1)]:
        try:
            split(*bad)
        except ValueError:
            continue
        raise AssertionError(bad)
    assert list(pairs([(0, 0), (1, 0)])) == []


if __name__ == "__main__":
    parser = ArgumentParser(description=__doc__)
    parser.add_argument("--check", action="store_true")
    parser.add_argument("--example", choices=["A", "B", "both"], default="both")
    args = parser.parse_args()
    if args.check:
        if not __debug__:
            parser.error("run --check without -O")
        checks()
        print("task/scene disjointness and ordered pair counts passed")
    for name, n, k in [("A", 30, 20), ("B", 100, 6)]:
        if args.example not in (name, "both"):
            continue
        train, seen, unseen = split(n, k, n // 5)
        all_count = sum(1 for _ in pairs(train | seen | unseen))
        train_count = sum(1 for _ in pairs(train))
        print(f"{name}  all_pairs={all_count}  training_records={len(train)}  training_pairs={train_count}  "
              f"seen_queries={len(seen)}  unseen_pool={len(unseen)}  unseen_queries={len(unseen)-n//5}")
