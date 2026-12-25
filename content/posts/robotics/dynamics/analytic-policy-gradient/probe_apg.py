"""Replay Deng's pinned run_apg on a two-step CPU environment, without training a benchmark.

Pass a local copy of algo/apg.py from yuecideng/analytic_policy_gradients
commit d2d04f77764843dc44f66f38238558cd8e85843f. No downloads or checkpoints.
"""
import argparse
import ast
import hashlib
import math
from pathlib import Path
import time
from types import SimpleNamespace

DIGEST = "9b5359ead8c3de58e6f918b27d617ac345d4126a4823b5597073bbe5ffd504ea"


def load_loop(path, torch):
    source = path.read_bytes()
    if hashlib.sha256(source).hexdigest() != DIGEST:
        raise ValueError("Expected the exact pinned algo/apg.py (check version and line endings)")
    tree = ast.parse(source)
    function, = [node for node in tree.body
                 if isinstance(node, ast.FunctionDef) and node.name == "run_apg"]
    scope = dict(torch=torch, nn=torch.nn, F=torch.nn.functional, math=math, time=time)
    exec(compile(ast.Module(body=[function], type_ignores=[]), str(path), "exec"), scope)
    return scope["run_apg"]


class Point:
    num_envs = 1

    def reset(self, seed):
        self.t = 0
        self.x = torch.ones((1, 1), dtype=torch.float64)
        return self.x, {}

    def step(self, action):
        self.x = self.x + action
        reward = -(self.x - self.t).square()/2
        self.t += 1
        # The training window ends after two steps, no environment reset.
        flag = torch.zeros(1, dtype=torch.bool)
        return self.x, reward, flag, flag, {}

    def detach_state(self):
        self.x = self.x.detach()


class Actor:
    def __init__(self, sign):
        self.theta = torch.nn.Parameter(torch.tensor(-0.5, dtype=torch.float64))
        self.sign = sign
        # A zero bias lets us observe whether the policy loss updates the critic.
        self.critic = torch.nn.Linear(1, 1, bias=False, dtype=torch.float64)
        torch.nn.init.zeros_(self.critic.weight)

    def actor_parameters(self):
        return [self.theta]

    def get_apg_action(self, obs):
        return self.theta * obs

    def get_value(self, obs):
        tail = -(0.5*obs-1).square()/2
        return tail.detach() + self.sign*(tail-tail.detach()) + self.critic(torch.ones_like(obs))


class Log(dict):
    def add_scalar(self, name, value, step):
        self[name] = value


def replay(loop, mode, sign=1, gamma=1.0):
    args = SimpleNamespace(eval_grad_interval=10, seed=0, num_envs=1, num_iterations=1,
                           anneal_lr=False, apg_num_grad_steps=1, max_episode_steps=2,
                           apg_segment_length=0 if mode == "full" else 1,
                           apg_bootstrap=mode, apg_ent_coef=0.0, gamma=gamma,
                           apg_critic_coef=0.0, max_grad_norm=100.0)
    agent, env, log = Actor(sign), Point(), Log()
    params = agent.actor_parameters() + list(agent.critic.parameters())
    optimizer = torch.optim.SGD(params, lr=0.1)
    normalizer = SimpleNamespace(normalize=lambda x: x, update=lambda x: None)
    steps, _ = loop(args, agent, env, optimizer, normalizer, None, log, "cpu", 0,
                    time.time(), False, mode == "critic")
    if steps != 2 or env.x.item() != 0.25:
        raise AssertionError("Unexpected forward trajectory")
    gradient = agent.theta.grad.item()
    if not math.isclose(agent.theta.item(), -0.5 - 0.1*gradient, abs_tol=1e-12):
        raise AssertionError("Unexpected optimizer update")
    if mode == "critic" and agent.critic.weight.grad.item() != -gamma:
        raise AssertionError("Expected the policy objective to reach the value parameter")
    return log["apg/total_loss"], gradient


def main(path):
    torch.set_num_threads(1)
    loop = load_loop(path, torch)
    # With gamma=0.5 the second segment restarts the local discount at 1.
    for mode, sign, gamma, value, grad in [
        ("full", 1, 1, 0.40625, -0.25),
        ("mc", 1, 1, 0.6875, 0.125),
        ("critic", 1, 1, 0.6875, -0.25),
        ("critic", -1, 1, 0.6875, 0.5),
        ("full", 1, 0.5, 0.265625, 0.125),
        ("mc", 1, 0.5, 0.546875, 0.125),
        ("critic", 1, 0.5, 0.546875, -0.0625),
    ]:
        result = replay(loop, mode, sign, gamma)
        if result != (value, grad):
            raise AssertionError((mode, sign, gamma, result, value, grad))
        print(f"{mode:6} sign={sign:+d} gamma={gamma} loss={value:.6f} grad={grad:+.6f}")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("source", type=Path)
    args = parser.parse_args()
    import torch
    main(args.source)
