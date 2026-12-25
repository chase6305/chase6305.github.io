"""Independent CPU autograd replay of the article's 32 paired seeds."""
import importlib.util
from pathlib import Path
from random import Random
import statistics

import torch
from torch.distributions import Normal

ARTICLE = Path(__file__).resolve().parents[1] / "content/posts/robotics/dynamics/analytic-policy-gradient"
SPEC = importlib.util.spec_from_file_location("compare_updates", ARTICLE / "compare_updates.py")
scalar = importlib.util.module_from_spec(SPEC)
SPEC.loader.exec_module(scalar)


def evaluate(mu, gate):
    if not gate:
        return -0.5*(1+(mu-1).square())
    law = Normal(mu, 1.)
    return law.cdf(mu.new_tensor(1.5))-law.cdf(mu.new_tensor(0.5))


def reward(action, gate):
    if gate:
        # Explicit piecewise-constant branches, away from the jumps.
        if torch.any((action == 0.5) | (action == 1.5)):
            raise AssertionError("path at a gate boundary")
        return torch.where((action-1).abs() < 0.5, 1+0*action, 0*action)
    return -0.5*(action-1).square()


def replay(noise, gate, pathwise, updates, rate, clip):
    mu = torch.zeros((32, 1), dtype=torch.float64, requires_grad=True)
    opt = torch.optim.SGD([mu], lr=rate, maximize=True)
    for batch in noise.unbind(1):
        with torch.no_grad():
            actions = mu+batch
            old_logp = Normal(mu, 1.).log_prob(actions)
            advantages = reward(actions, gate)-evaluate(mu, gate)
        for _ in range(updates):
            opt.zero_grad()
            if pathwise:
                objective = reward(mu+batch, gate)
            else:
                ratio = (Normal(mu, 1.).log_prob(actions)-old_logp).exp()
                objective = ratio*advantages
                if clip:
                    objective = torch.minimum(objective, ratio.clamp(0.8, 1.2)*advantages)
            # Independent optimizer variable per seed, mean over actions only.
            objective.mean(dim=1).sum().backward()
            opt.step()
    return evaluate(mu.detach(), gate).flatten()


def main():
    torch.set_num_threads(1)
    generators = [Random(seed) for seed in range(32)]
    noise = torch.tensor([[g.gauss(0, 1) for _ in range(1024)] for g in generators],
                         dtype=torch.float64).reshape(32, 32, 32)
    rows = {}
    for gate in (False, True):
        reference = scalar.experiment(gate)
        actual = {}
        for name, pathwise, steps, rate, clip in (
            ("APG", True, 1, 0.1, False), ("PPO1", False, 1, 0.1, True),
            ("PPO4", False, 4, 0.1, True), ("PPO4small", False, 4, 0.025, True),
            ("Ratio4", False, 4, 0.1, False),
        ):
            result = replay(noise, gate, pathwise, steps, rate, clip)
            actual[name] = result
            torch.testing.assert_close(result, torch.tensor(reference[name], dtype=torch.float64),
                                       atol=1e-12, rtol=1e-12)
            rows.setdefault(name, []).append(statistics.mean(result.tolist()))
        for first, second in (("APG", "PPO1"), ("PPO4", "PPO1"), ("PPO4", "Ratio4")):
            d = actual[first]-actual[second]
            counts = ((d>1e-12).sum().item(), (d.abs()<=1e-12).sum().item(), (d< -1e-12).sum().item())
            if counts != scalar.paired(reference, first, second)[:3]:
                raise AssertionError((gate, first, second, counts))
    article = (ARTICLE / "index.md").read_text()
    for name, label in (("APG", "APG 一次"), ("PPO1", "PPO 一次"), ("PPO4", "PPO 四次")):
        smooth, gate = rows[name]
        row = f"| {label} | {smooth:.4f} | {gate:.2%} |".replace("-", "−")
        if row not in article:
            raise AssertionError(row)
    if f"{rows['PPO4small'][1]:.2%}" not in article:
        raise AssertionError("missing low-rate comparison")
    print("320 per-seed returns agree with CPU autograd and published means")


if __name__ == "__main__":
    main()
