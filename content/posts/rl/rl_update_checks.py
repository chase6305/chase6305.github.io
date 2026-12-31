"""CPU checks for value estimation, discounted REINFORCE and actor updates.

Run: python -B rl_update_checks.py
Requires PyTorch. This is a numerical check, not an environment trainer.
"""

import itertools
import json
import math

import torch
from torch import nn
from torch.distributions import Bernoulli


def selection_check():
    """Both actions are worth zero. Break ties by choosing the left turn."""
    cases = list(itertools.product((-1, 1), repeat=2))
    chosen, independent, mixed = [], [], []
    for first, second in itertools.product(cases, repeat=2):
        action = int(first[1] > first[0])
        chosen.append(first[action])
        independent.append(second[action])
        # One copy and one independent score represent the two coin outcomes.
        mixed.extend((first[action], second[action]))
    means = [sum(xs) / len(xs) for xs in (chosen, independent, mixed)]
    assert means == [0.5, 0., 0.25]
    return dict(zip(("reuse", "independent", "fair_coin"), means))


def dqn_check():
    """Three alternative records with the same current-state scores."""
    current = torch.tensor([[4., 1.]] * 3, requires_grad=True)
    target_net = torch.tensor([[2., 5.]] * 3, requires_grad=True)
    next_online = torch.tensor([[8., 6.]] * 3, requires_grad=True)
    actions = torch.tensor([[1], [0], [1]])
    terminal = torch.tensor([[False], [False], [True]])
    prediction = current.gather(1, actions)
    with torch.no_grad():
        chosen = next_online.argmax(dim=1, keepdim=True)
        future = target_net.amax(dim=1, keepdim=True)
        evaluated = target_net.gather(1, chosen)
        target = -1 + 0.9 * future.masked_fill(terminal, 0.)
        double_target = -1 + 0.9 * evaluated.masked_fill(terminal, 0.)
    torch.testing.assert_close(target[:, 0], torch.tensor([3.5, 3.5, -1.]))
    torch.testing.assert_close(double_target[:, 0], torch.tensor([0.8, 0.8, -1.]))
    # Sum to keep each row's derivative in per-record units.
    (0.5 * (prediction - target).square().sum()).backward()
    torch.testing.assert_close(current.grad, torch.tensor([[0., -2.5], [0.5, 0.], [0., 2.]]))
    assert target_net.grad is None and next_online.grad is None
    return {"target": target[:, 0].tolist(), "dqn_gradients": current.grad.tolist(),
            "double_target": [round(v, 6) for v in double_target[:, 0].tolist()]}


def policy_gradient_check():
    """Enumerate all four trajectories, avoiding Monte Carlo uncertainty."""
    theta = torch.tensor([0.4, -0.2], dtype=torch.float64, requires_grad=True)
    gamma = 0.9
    probability = theta.sigmoid()
    objective = probability[0] + 2 * gamma * probability[1]
    exact, = torch.autograd.grad(objective, theta)
    estimates = {}
    for name in ("return_to_go", "state_baseline", "missing_outer_discount"):
        surrogate = torch.zeros((), dtype=theta.dtype)
        for a0, a1 in itertools.product((0.0, 1.0), repeat=2):
            action = theta.new_tensor([a0, a1])
            log_probability = Bernoulli(logits=theta).log_prob(action)
            trajectory_probability = log_probability.sum().exp().detach()
            returns = theta.new_tensor([a0 + gamma * 2 * a1, 2 * a1])
            if name == "state_baseline":
                returns = returns - theta.new_tensor([0.3, 0.7])
            time_weight = theta.new_tensor([1.0, gamma])
            if name == "missing_outer_discount":
                time_weight = torch.ones_like(time_weight)
            surrogate = surrogate + trajectory_probability * (
                time_weight * returns * log_probability
            ).sum()
        gradient, = torch.autograd.grad(surrogate, theta)
        estimates[name] = gradient
    torch.testing.assert_close(estimates["return_to_go"], exact)
    torch.testing.assert_close(estimates["state_baseline"], exact)
    wrong = estimates["missing_outer_discount"]
    assert not torch.allclose(wrong, exact)
    torch.testing.assert_close(wrong[1] * gamma, exact[1])
    # Central differences independently check the closed-form objective.
    def value(x):
        p = x.sigmoid()
        return p[0] + 2 * gamma * p[1]
    step = 1e-5
    finite_difference = []
    for axis in torch.eye(2, dtype=theta.dtype):
        finite_difference.append(
            (value(theta.detach() + step * axis)
             - value(theta.detach() - step * axis)) / (2 * step)
        )
    torch.testing.assert_close(torch.stack(finite_difference), exact,
                               atol=1e-10, rtol=1e-8)
    return {"exact_gradient": exact.tolist(),
            "missing_outer_discount": wrong.tolist(),
            "baseline_and_finite_difference": "passed"}


def td3_gradient_check():
    torch.manual_seed(42)
    actor = nn.Sequential(nn.Linear(2, 1), nn.Tanh()).double()
    critics = nn.ModuleList([nn.Linear(3, 1).double() for _ in range(2)])
    target_actor = nn.Sequential(nn.Linear(2, 1), nn.Tanh()).double()
    target_critics = nn.ModuleList([nn.Linear(3, 1).double() for _ in range(2)])
    state = torch.randn(4, 2, dtype=torch.float64)
    next_state = torch.randn_like(state)
    stored_action = torch.tensor([[-0.8], [0.7], [-0.2], [0.4]],
                                 dtype=torch.float64)
    reward = torch.tensor([[1.0], [2.0], [3.0], [4.0]], dtype=torch.float64)
    terminated = torch.tensor([[False], [True], [False], [True]])
    with torch.no_grad():
        noise = (0.2 * torch.randn_like(stored_action)).clamp(-0.5, 0.5)
        next_action = (target_actor(next_state) + noise).clamp(-1.0, 1.0)
        next_input = torch.cat((next_state, next_action), dim=-1)
        target_q = torch.minimum(*(q(next_input) for q in target_critics))
        target = reward + 0.99 * (~terminated) * target_q
    assert not target.requires_grad
    torch.testing.assert_close(target[terminated], reward[terminated])
    recorded_input = torch.cat((state, stored_action), dim=-1)
    critic_loss = sum((q(recorded_input) - target).square().mean()
                      for q in critics)
    critic_loss.backward()
    assert all(p.grad is not None and torch.isfinite(p.grad).all()
               for p in critics.parameters())
    assert all(p.grad is None for p in actor.parameters())
    assert all(p.grad is None for model in (target_actor, target_critics)
               for p in model.parameters())
    critics.zero_grad(set_to_none=True)
    for parameter in critics.parameters():
        parameter.requires_grad_(False)
    actor_loss = -critics[0](torch.cat((state, actor(state)), dim=-1)).mean()
    actor_loss.backward()
    assert all(p.grad is None for p in critics.parameters())
    assert all(p.grad is not None and torch.isfinite(p.grad).all()
               for p in actor.parameters())
    actor_gradient_norm = sum(p.grad.square().sum()
                              for p in actor.parameters()).sqrt().item()
    assert actor_gradient_norm > 0.0
    return {"target_detached": True, "terminal_target_equals_reward": True,
            "critic_update_uses_replay_action": True,
            "actor_gradient_norm_with_frozen_critic": actor_gradient_norm}


def throttle_check():
    """A fixed scalar critic and two separate clipping operations."""
    theta = torch.tensor(0.4, dtype=torch.float64, requires_grad=True)

    def score(action):
        return 2 - (action - 0.7).square()

    action = theta * 0.5
    loss = -score(action)
    grad, = torch.autograd.grad(loss, theta)
    updated = (theta.detach() - 0.1 * grad) * 0.5
    assert math.isclose(grad.item(), -0.5)
    assert math.isclose(updated.item(), 0.225)
    assert math.isclose(score(updated).item(), 1.774375)
    # Target policy smoothing affects the backup, not the executed action.
    proposal = torch.tensor(0.95, dtype=torch.float64)
    noise = torch.tensor(0.3, dtype=torch.float64)
    noisy = proposal + noise.clamp(-0.1, 0.1)
    assert math.isclose(noisy.item(), 1.05) and noisy.clamp(0, 1).item() == 1
    assert math.isclose(1 + 0.9 * min(4, 2), 2.8)
    return {"gradient": grad.item(), "action": updated.item(),
            "predicted_value": score(updated).item(), "smoothed_action": 1}


def sac_check():
    """Two-action entropy bonus and an affine-tanh density, not SAC training."""
    from torch.nn.functional import softplus
    from torch.distributions import Normal

    optimum = {}
    for alpha in (1.0, 2.0):
        q = torch.tensor([1., 3.], dtype=torch.float64)
        probs = torch.softmax(q / alpha, dim=0)
        p = probs[1].detach().requires_grad_()
        assert math.isclose(p.item(), 1 / (1 + math.exp(-2 / alpha)))
        # The entropy-regularized score is strictly concave inside (0, 1).
        value = 1 + 2*p - alpha * (p * p.log() + (1-p) * torch.log1p(-p))
        grad, = torch.autograd.grad(value, p, create_graph=True)
        curvature, = torch.autograd.grad(grad, p)
        assert abs(grad.item()) < 1e-12 and curvature.item() < 0
        torch.testing.assert_close(value, alpha * torch.logsumexp(q / alpha, 0))
        optimum[int(alpha)] = p.item()

    # Keep the raw draws: finite precision tanh may round to +/-1 in the
    # tails, so inverting an already-rounded action would lose information.
    u = torch.tensor([-50., -2., 0., 2., 50.], dtype=torch.float64, requires_grad=True)
    log_j = 2 * (math.log(2) - u - softplus(-2 * u))
    direct = torch.log1p(-u[1:-1].tanh().square())
    torch.testing.assert_close(log_j[1:-1], direct)
    base = Normal(torch.zeros_like(u), torch.ones_like(u))
    log_unit = base.log_prob(u) - log_j
    log_double = base.log_prob(u) - math.log(2) - log_j
    assert torch.isfinite(log_double).all()
    torch.testing.assert_close((log_double - log_unit).exp(), torch.full_like(u, 0.5))
    grad, = torch.autograd.grad(log_double.sum(), u)
    torch.testing.assert_close(grad, 2 * u.tanh() - u)
    return {"right_probability": optimum, "density_ratio": 0.5,
            "finite_raw_log_jacobian": bool(torch.isfinite(log_j).all())}


if __name__ == "__main__":
    torch.set_num_threads(1)
    print(json.dumps({"torch": torch.__version__,
                      "selection": selection_check(),
                      "dqn": dqn_check(),
                      "reinforce": policy_gradient_check(),
                      "throttle": throttle_check(),
                      "td3": td3_gradient_check(),
                      "sac": sac_check()}, indent=2))
