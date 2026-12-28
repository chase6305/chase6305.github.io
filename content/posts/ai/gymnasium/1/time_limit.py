"""One real Gymnasium TimeLimit step. No renderer, Box2D, or learned policy."""
import gymnasium as gym
from gymnasium.wrappers import TimeLimit


class Walk(gym.Env):
    def __init__(self, finish):
        self.finish = finish
        self.observation_space = gym.spaces.Discrete(finish + 1)
        self.action_space = gym.spaces.Discrete(1)

    def reset(self, *, seed=None, options=None):
        super().reset(seed=seed)
        self.position = 0
        return self.position, {}

    def step(self, action):
        if not self.action_space.contains(action) or self.position >= self.finish:
            raise ValueError("Use action 0 and reset after reaching the endpoint")
        self.position += 1
        return self.position, 1.0, self.position == self.finish, False, {}


def probe(finish, limit):
    # Deliberately different estimates for the start and first visited state.
    value = {0: 20.0, 1: 5.0}
    env = TimeLimit(Walk(finish), max_episode_steps=limit)
    try:
        env.reset(seed=42)
        last, reward, terminated, truncated, _ = env.step(0)
        target = reward if terminated else reward + 0.9 * value[last]
        reset = terminated or truncated
        if reset:
            initial, _ = env.reset()
            if not terminated:
                wrong = reward + 0.9 * value[initial]
                print(f"  reset observation used by mistake -> {wrong:g}")
                if wrong != 19 or last == initial:
                    raise AssertionError("The cross-episode counterexample changed")
        return terminated, truncated, reset, target
    finally:
        env.close()


if __name__ == "__main__":
    for settings, expected in [
        ((2, 2), (False, False, False, 5.5)),
        ((2, 1), (False, True, True, 5.5)),
        ((1, 2), (True, False, True, 1.0)),
        ((1, 1), (True, True, True, 1.0)),
    ]:
        finish, limit = settings
        result = probe(finish, limit)
        print(f"{finish=} {limit=} (terminated, truncated, reset, target) = {result}")
        if result != expected:
            raise AssertionError((settings, result, expected))
