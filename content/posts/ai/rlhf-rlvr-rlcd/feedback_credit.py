"""Where does a terminal score enter the gradient? Standard library, Python 3.10+.

Four fixed strings each have a separate categorical logit. These are examples,
not model generations, human votes, PPO or a complete GRPO objective.
"""
from argparse import ArgumentParser
from math import exp, fsum, isclose, log, sqrt
import re

REPLIES = ("102", "17 × 6 = 10 × 6 + 7 × 6 = 102", "101", "103")


def last_number(text):
    """Only the last unsigned integer in these fixed strings is graded."""
    fields = re.findall(r"[0-9]+", text)
    return int(bool(fields) and fields[-1] == "102")


def advantages(rewards):
    """Use the population deviation and explicitly zero a constant group."""
    if not rewards:
        raise ValueError("empty group")
    mean = fsum(rewards) / len(rewards)
    centered = [r - mean for r in rewards]
    sigma = sqrt(fsum(v * v for v in centered) / len(rewards))
    return [v / sigma for v in centered] if sigma else [0.0] * len(rewards)


def loss(logits, weights):
    if not logits or len(weights) != len(logits):
        raise ValueError("need equal, nonempty vectors")
    largest = max(logits)
    shifted = [z - largest for z in logits]
    normalizer = log(fsum(exp(z) for z in shifted))
    return -fsum(a * (z - normalizer) for a, z in zip(weights, shifted)) / len(logits)


def finite_difference(logits, weights, step=1e-5):
    gradients = []
    for i in range(len(logits)):
        up, down = list(logits), list(logits)
        up[i] += step
        down[i] -= step
        gradients.append((loss(up, weights) - loss(down, weights)) / (2 * step))
    return gradients


def checks():
    assert [last_number(text) for text in REPLIES] == [1, 1, 0, 0]
    assert last_number("17 × 6 = 18 + 5 = 102") == 1
    assert last_number("") == 0
    for mask in range(16):
        bits = [(mask >> i) & 1 for i in range(4)]
        a = advantages(bits)
        assert abs(fsum(a)) < 1e-12
        assert isclose(fsum(v * v for v in a), 0 if mask in (0, 15) else 4)
        for z in ([0.0]*4, [-2.1, 0.4, 0.3, 1.7], [997, 1001, 1002, 999]):
            gradients = finite_difference(z, a)
            for index, result in enumerate(gradients):
                assert isclose(result, -a[index] / 4, abs_tol=3e-8)


if __name__ == "__main__":
    parser = ArgumentParser(description=__doc__)
    parser.add_argument("--check", action="store_true")
    parser.add_argument("--scores", choices=[f"{n:04b}" for n in range(16)])
    args = parser.parse_args()
    if args.check:
        if not __debug__:
            parser.error("run --check without -O")
        checks()
        print("16 reward groups × 3 logit vectors × 4 derivatives passed")
    scores = list(map(int, args.scores)) if args.scores else list(map(last_number, REPLIES))
    a = advantages(scores)
    gradient = finite_difference([0.0]*4, a)
    for reply, reward, weight, grad in zip(REPLIES, scores, a, gradient):
        print(f"score={reward}  A={weight:+.6f}  dL/dz={grad:+.6f}  {reply}")
