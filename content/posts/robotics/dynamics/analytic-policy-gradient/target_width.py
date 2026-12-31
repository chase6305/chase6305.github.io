"""One throw at the old mean. Compare gradients before any PPO update.

python3 target_width.py --check --width 2 0.5 0.1 --batch 32
python3 target_width.py --torch  # optional CPU check of the actual derivatives

The policy is N(mu,1), the target is 1, and reward at a displacement of one
width is exp(-1/2). The PPO baseline is the exact OLD expected score, not
the sample mean. No advantage normalization, entropy term or value loss.
"""
from argparse import ArgumentParser
from dataclasses import dataclass
from math import exp, fsum, isclose, pi, sqrt

WIDTHS = tuple(k / 10 for k in range(1, 21))
BATCHES = (1, 8, 32, 128, 512)


@dataclass(frozen=True)
class Gradients:
    baseline: float
    mean: float
    apg_variance: float
    ppo_variance: float

    def standard_errors(self, batch):
        if type(batch) is not int or batch not in BATCHES:
            raise ValueError("pick one of the batch sizes shown in the experiment")
        return sqrt(self.apg_variance / batch), sqrt(self.ppo_variance / batch)


def moments(width):
    """At mu=0, find both variances by multiplying Gaussian functions."""
    if type(width) not in (int, float) or width not in WIDTHS:
        raise ValueError("width must be a multiple of 0.1 from 0.1 to 2.0")
    w2 = width * width

    def weighted(power):
        # phi(u) * R(u)^power = weight * normal_pdf(u; center, variance).
        center = power / (w2 + power)
        variance = w2 / (w2 + power)
        weight = sqrt(variance) * exp(-center / 2)
        return weight, center, variance

    baseline, m1, v1 = weighted(1)
    second, m2, v2 = weighted(2)
    mean = baseline * m1
    apg_second = second * ((1 - m2)**2 + v2) / w2**2
    ppo_second = second * (m2**2 + v2) + baseline**2 * (1 - 2 * (m1**2 + v1))
    return Gradients(baseline, mean, apg_second - mean**2, ppo_second - mean**2)


def integrate(width):
    """Independent midpoint quadrature on [-10,10] under the OLD policy.

    Use the raw reward, direct derivatives, and centered residuals here.
    The closed-form products in moments() are not used by this check.
    """
    step = 1 / 128
    draws = [(i + 0.5) * step for i in range(-1280, 1280)]
    weights = [exp(-0.5 * u*u) * step / sqrt(2 * pi) for u in draws]

    def expectation(items):
        return fsum(f * w for f, w in zip(items, weights))

    def reward(u):
        return exp(-0.5 * ((u - 1) / width)**2)

    baseline = expectation(map(reward, draws))
    apg = [(1 - u) * reward(u) / width**2 for u in draws]
    ppo = [(reward(u) - baseline) * u for u in draws]
    h = 1e-5
    slope = expectation((reward(u + h) - reward(u - h)) / (2*h) for u in draws)
    left, right = expectation(apg), expectation(ppo)
    for value in (left, right):
        if not isclose(value, slope, rel_tol=2e-8, abs_tol=1e-10):
            raise AssertionError((width, value, slope))
    return Gradients(baseline, left,
                     expectation((v - left)**2 for v in apg),
                     expectation((v - right)**2 for v in ppo))


def check():
    for width in WIDTHS:
        result, numeric = moments(width), integrate(width)
        for name, value in vars(result).items():
            assert isclose(value, getattr(numeric, name), rel_tol=2e-12, abs_tol=1e-13)
        assert result.mean > 0 and 0 < result.baseline < 1
        for batch in BATCHES:
            path, score = result.standard_errors(batch)
            assert (path < score) == (width >= 1.1)
            assert isclose(path**2 * batch, result.apg_variance, rel_tol=1e-14)
            assert isclose(score**2 * batch, result.ppo_variance, rel_tol=1e-14)
    for fn, bad in [(moments, [True, 0, -1, 0.15, float('nan'), float('inf'), 2.1]),
                    (moments(2).standard_errors, [True, 8., 0, 2, -1, 513])]:
        for value in bad:
            try:
                fn(value)
            except ValueError:
                continue
            raise AssertionError(value)
    print("20 widths and 5 batch sizes: quadrature and finite differences agree.")


def torch_check():
    """Check the two graphs separately, before moving the policy mean."""
    import torch
    torch.set_num_threads(1)
    noise = torch.linspace(-5, 5, 1001, dtype=torch.float64, device="cpu")
    for width in WIDTHS:
        mu = torch.zeros_like(noise, requires_grad=True)
        action = mu + noise
        reward = torch.exp(-0.5 * ((action - 1) / width)**2)
        path, = torch.autograd.grad(reward.sum(), mu)
        old = action.detach()
        advantage = reward.detach() - moments(width).baseline
        ratio = torch.exp((old.square() - (old - mu).square()) / 2)
        objective = torch.minimum(ratio * advantage, ratio.clamp(0.8, 1.2) * advantage)
        score, = torch.autograd.grad(objective.sum(), mu)
        torch.testing.assert_close(path, (1 - old) * reward.detach() / width**2,
                                   rtol=1e-12, atol=1e-12)
        torch.testing.assert_close(score, old * advantage, rtol=1e-12, atol=1e-12)
    print("PyTorch", torch.__version__, "CPU: path and clipped-objective derivatives agree.")


if __name__ == "__main__":
    parser = ArgumentParser(description=__doc__)
    parser.add_argument("--width", type=float, nargs="+", default=[2, 0.5, 0.1])
    parser.add_argument("--batch", type=int, choices=BATCHES, default=32)
    parser.add_argument("--check", action="store_true")
    parser.add_argument("--torch", action="store_true")
    args = parser.parse_args()
    if args.check:
        if not __debug__:
            parser.error("remove -O or -OO to run the checks")
        check()
    if args.torch:
        torch_check()
    for width in args.width:
        try:
            values = moments(width)
        except ValueError as problem:
            parser.error(str(problem))
        path, score = values.standard_errors(args.batch)
        print(f"width={width:g} n={args.batch} baseline={values.baseline:.6f}"
              f" mean={values.mean:+.6f} APG_SE={path:.6f} PPO_SE={score:.6f}")
