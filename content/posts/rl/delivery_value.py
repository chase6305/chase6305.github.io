"""A finite delivery task. Use exact probabilities and scores, with no training.

    python3 delivery_value.py --check --lower 50 80
    python3 delivery_value.py --lower 0 50 100 --discount 0

Both arguments use whole percentages. Only the fork has a choice. The two
routes always terminate, so a discount of 100% is defined as well.
"""
from argparse import ArgumentParser
from fractions import Fraction

# Entries are (action, reward received after the action, next state).
STEPS = {
    "start": (("drive", -1, "fork"),),
    "fork": (("upper", -1, "blocked"), ("lower", -1, "stop")),
    "stop": (("deliver", 10, "delivered"),),
    "blocked": (),
    "delivered": (),
}


def percent(value):
    if type(value) is not int or not 0 <= value <= 100:
        raise ValueError("choose an integer between 0 and 100")
    return Fraction(value, 100)


def evaluate(lower, discount=90):
    """Work backwards once. The terminal nodes have no remaining rewards."""
    p, gamma = percent(lower), percent(discount)
    policy = {"drive": 1, "upper": 1 - p, "lower": p, "deliver": 1}
    values = {"blocked": 0, "delivered": 0}
    best = dict(values)
    q = {}
    for state in ("stop", "fork", "start"):
        edges = STEPS[state]
        for action, reward, successor in edges:
            q[action] = reward + gamma * values[successor]
        values[state] = sum(policy[a] * q[a] for a, _, _ in edges)
        best[state] = max(r + gamma * best[t] for _, r, t in edges)
    return values, q, best


def from_trials(lower, discount=90):
    """Independently enumerate the reward records and discount by timestamp."""
    p, gamma = percent(lower), percent(discount)

    def total(rewards):
        return sum(r * gamma**i for i, r in enumerate(rewards))

    upper = total([-1, -1])
    lower_route = total([-1, -1, 10])
    return upper, lower_route, (1 - p) * upper + p * lower_route


def first_update(estimate_at_fork=5):
    """Two alternative updates of the same initial estimate after one delivery."""
    initial = 2
    rate = Fraction(1, 10)
    mc = from_trials(50)[1]
    td = -1 + Fraction(9, 10) * estimate_at_fork
    return initial + rate * (mc - initial), initial + rate * (td - initial)


def check():
    for d in range(0, 101, 10):
        gamma = percent(d)
        for lower in range(101):
            p = percent(lower)
            values, q, best = evaluate(lower, d)
            upper, lower_route, mean = from_trials(lower, d)
            assert q["upper"] == -1
            assert q["lower"] == -1 + 10 * gamma
            assert values["fork"] == -1 + 10 * gamma * p
            assert q["drive"] == values["start"] == mean
            assert best["start"] == max(upper, lower_route) >= mean
            assert lower_route - upper == 10 * gamma**2
    assert from_trials(50) == tuple(map(Fraction, ("-1.9", "6.2", "2.15")))
    assert evaluate(50)[0]["fork"] == Fraction("3.5")
    assert evaluate(80)[0]["start"] == Fraction("4.58")
    assert first_update() == (Fraction("2.42"), Fraction("2.15"))
    assert first_update(4)[1] == Fraction("2.06")
    for bad in (True, -1, 101, 0.5, "90", None):
        try:
            percent(bad)
        except ValueError:
            continue
        raise AssertionError(bad)
    print("1,111 policies/discounts agree with direct enumeration. MC and TD updates checked.")


def main():
    parser = ArgumentParser(description=__doc__)
    parser.add_argument("--lower", type=int, nargs="+", default=[50])
    parser.add_argument("--discount", type=int, default=90)
    parser.add_argument("--check", action="store_true")
    args = parser.parse_args()
    if args.check:
        if not __debug__:
            parser.error("remove -O or -OO to run checks")
        check()
    try:
        for lower in args.lower:
            values, q, best = evaluate(lower, args.discount)
            upper, lower_route, mean = from_trials(lower, args.discount)
            print(f"lower={lower}% discount={args.discount}%")
            print(f"  G(upper)={float(upper):g}  G(lower)={float(lower_route):g}")
            print(f"  Q(upper)={float(q['upper']):g}  Q(lower)={float(q['lower']):g}")
            print(f"  V(fork)={float(values['fork']):g}  V(start)={float(mean):g}"
                  f"  V*(start)={float(best['start']):g}")
    except ValueError as exc:
        parser.error(str(exc))


if __name__ == "__main__":
    main()
