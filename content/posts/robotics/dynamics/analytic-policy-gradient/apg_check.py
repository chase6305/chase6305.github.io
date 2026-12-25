"""Scalar closed-loop policy and inverse-state examples. Python 3, optional PyTorch."""
import argparse
from math import isclose, erf, exp, fsum, pi, sqrt
from random import Random


def rollout(theta, targets, segment=None, x=1.0):
    """Differentiate post-step squared errors. Segment boundaries retain x."""
    if segment is not None and (type(segment) is not int or segment < 1):
        raise ValueError("segment must be a positive integer or None")
    loss = grad = sensitivity = 0.0
    for t, target in enumerate(targets):
        if segment and t % segment == 0:
            sensitivity = 0.0
        sensitivity = (1 + theta)*sensitivity + x
        x = x + theta*x
        loss += (x-target)**2 / 2
        grad += (x-target)*sensitivity
    return loss, grad


def two_steps(theta, target=1.0, rate=0.1):
    refs = (0.0, target)
    loss, full = rollout(theta, refs)
    _, cut = rollout(theta, refs, 1)
    return (loss, full, cut, rollout(theta-rate*full, refs)[0],
            rollout(theta-rate*cut, refs)[0])


def reverse(theta, targets, segment):
    """Independent reverse pass over a stored trajectory."""
    states = [1.0]
    for _ in targets:
        states.append((1+theta)*states[-1])
    adjoint = grad = 0.0
    for i in reversed(range(len(targets))):
        if segment and (i+1) % segment == 0:
            adjoint = 0.0
        adjoint += states[i+1] - targets[i]
        grad += adjoint * states[i]
        adjoint *= 1+theta
    return grad


def close(a, b):
    if not isclose(a, b, abs_tol=2e-8, rel_tol=2e-7):
        raise AssertionError((a, b))


def hard_reward():
    """Probability derivative by CDF difference and log-density gradient."""
    def probability(theta):
        return (1 + erf(theta / sqrt(2)))/2

    step = 1e-5
    difference = (probability(step)-probability(-step))/(2*step)
    # Composite midpoint rule on [0, 10]. Omitted tail equals density(10).
    h = 0.0005
    samples = ((i+0.5)*h for i in range(20000))
    score = h*fsum(u*exp(-u*u/2) for u in samples)/sqrt(2*pi)
    return difference, score, probability(0.01)-probability(0)


def clipped_term(ratio, advantage, score, width=0.2):
    """PPO-Clip value and derivative away from clipping thresholds."""
    raw = ratio*advantage
    bounded = min(1+width, max(1-width, ratio))*advantage
    return min(raw, bounded), 0. if raw > bounded else raw*score


def compare_policy(mu, width=0.2):
    """One action, unit variance, old mean zero, exact old value -1."""
    paths = []
    for noise in (-1., 1.):
        action = mu+noise
        reward = -(action-1)**2/2
        old_action = noise
        advantage = 1-(old_action-1)**2/2
        ratio = exp(mu*old_action - mu**2/2)
        value, derivative = clipped_term(ratio, advantage, old_action-mu, width)
        paths.append((reward, 1-action, value, derivative, ratio))
    return tuple((x+y)/2 for x, y in zip(*paths))[:4], [row[-1] for row in paths]


def check_clipping():
    for mu in (-0.4, 0, 0.1, 0.2, 0.3):
        (reward, path, objective, clipped), ratios = compare_policy(mu)
        close(reward, -((mu-1)**2+1)/2)
        close(path, 1-mu)
        for u, ratio in zip((-1., 1.), ratios):
            close(ratio, exp(-(u-mu)**2/2)/exp(-u*u/2))
        eps = 1e-6
        plus = compare_policy(mu+eps)[0]
        minus = compare_policy(mu-eps)[0]
        for i in (0, 2):
            close((plus[i]-minus[i])/(2*eps), (path, clipped)[i//2])
        if mu == 0:
            close(clipped, 1)
        if mu == 0.3:
            close(clipped, 0)
            close(objective, 0.2)
    result, ratios = compare_policy(0.31, 0.3)
    if not ratios[0] < 0.7 < ratios[1] < 1.3:
        raise AssertionError(ratios)
    close(result[3], ratios[1]*0.69/2)
    # Ratios outside the interval still carry gradients in the adverse direction.
    for ratio, advantage, expected in [(0.7, -1, 0), (1.3, 1, 0),
                                       (0.7, 1, 0.7), (1.3, -1, -1.3)]:
        close(clipped_term(ratio, advantage, 1)[1], expected)


def check():
    check_clipping()
    for actual, expected in zip(two_steps(-0.5), (0.40625, -0.25, 0.125)):
        close(actual, expected)
    difference, score, increment = hard_reward()
    close(difference, 1/sqrt(2*pi))
    close(score, difference)
    close(increment, 0.00398936)
    close(two_steps(0, 0, 1)[3], 10)
    rng = Random(23)
    for n in (1, 2, 5, 8, 13):
        for _ in range(20):
            theta = rng.uniform(-1.5, 0.15)
            targets = [rng.uniform(-2, 2) for _ in range(n)]
            for length in (None, 1, 2, 3, n, n+1):
                loss, grad = rollout(theta, targets, length)
                close(grad, reverse(theta, targets, length))
                # Finite-difference each segment from its fixed nominal start.
                k = length or n
                def replay(p):
                    return sum(rollout(p, targets[i:i+k], x=(1+theta)**i)[0]
                               for i in range(0, n, k))
                close(loss, replay(theta))
                eps = 1e-6
                close(grad, (replay(theta+eps)-replay(theta-eps))/(2*eps))
    for bad in (0, -1, 1.5, True):
        try:
            rollout(0, [0], bad)
        except ValueError:
            continue
        raise AssertionError(bad)
    # Simple invertible world model: y = x + 2*u
    x, u, goal = 3, 0.5, 5
    y = x + 2*u
    close(y-x, 1)
    close(y-2*u, x)
    close((goal-x)/2, 1)
    close(goal-2*u-x, 1)
    close(y, 4)
    close(goal-2*u, 4)
    close(6-2*u, 5)

    # Clipping makes the raw command ambiguous, even with a known start.
    def advance(start, command):
        return start + 2*max(-1, min(1, command))

    for command in (1, 1.5, 2):
        close(advance(x, command), goal)
        close(advance(x, command)-advance(0, command), x)
    eps = 1e-5
    left, right = advance(x, 1-eps), advance(x, 1+eps)
    close((goal-left)/eps, 2)
    close((right-goal)/eps, 0)
    close((right-left)/(2*eps), 1)
    close((advance(x, 1.5+eps)-advance(x, 1.5-eps))/(2*eps), 0)


def check_torch():
    import torch
    torch.set_num_threads(1)
    for mode, expected in (("full", -0.25), ("cut", 0.125), ("mc", 0.125),
                           ("value", -0.25), ("wrong_slope", 0.5)):
        theta = torch.tensor(-0.5, dtype=torch.float64, requires_grad=True)
        x1 = 1 + theta
        start = x1 if mode == "full" else x1.detach()
        x2 = start + theta*start
        tail = (x2-1).square()/2
        loss = x1.square()/2 + tail
        if mode == "mc":
            loss = loss + tail.detach()
        if mode in ("value", "wrong_slope"):
            # Fixed critic parameters. Its input still carries gradients.
            value = ((1+theta.detach())*x1-1).square()/2
            if mode == "wrong_slope":
                value = 2*value.detach() - value
            loss = loss + value
        loss.backward()
        close(theta.grad.item(), expected)
        print(f"{mode:12} objective={loss.item():.6f} gradient={theta.grad.item():+.6f}")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--check", action="store_true")
    parser.add_argument("--torch", action="store_true", help="additional CPU autograd checks")
    parser.add_argument("--ppo", action="store_true", help="compare path and PPO-Clip slopes")
    args = parser.parse_args()
    if args.check:
        check()
        print("checks passed")
    if args.torch:
        check_torch()
    difference, score, increment = hard_reward()
    print(f"hard reward: CDF slope={difference:.6f} score={score:.6f} delta_P={increment:.8f}")
    print("loss, full gradient, cut gradient, loss after full step, loss after cut step")
    print(" ".join(f"{v:.8f}" for v in two_steps(-0.5)))
    for length in (None, 1):
        p = -0.5
        for _ in range(100):
            p -= 0.1*rollout(p, (0, 1), length)[1]
        print(f"segment={length} theta={p:.6f} loss={rollout(p, (0, 1))[0]:.6f}")
    if args.ppo:
        print("mu     width  ratio(-1) ratio(+1) term(-1)  term(+1)  APG slope PPO slope")
        for mu, width in ((0, 0.2), (0.1, 0.2), (0.2, 0.2), (0.31, 0.3), (0.3, 0.2), (-0.3, 0.2)):
            (_, path, _, clipped), (lo, hi) = compare_policy(mu, width)
            left = clipped_term(lo, -1, -1-mu, width)[1]
            right = clipped_term(hi, 1, 1-mu, width)[1]
            print(f"{mu:+.2f}   {width:.1f}   {lo:.6f}  {hi:.6f}  {left:.6f}  "
                  f"{right:.6f}  {path:.6f}  {clipped:.6f}")
