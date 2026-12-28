from pathlib import Path
from tempfile import mkdtemp

import gymnasium as gym
from gymnasium.wrappers import RecordVideo

folder = Path(mkdtemp(prefix="rollout-", dir=".")) / "videos"
env = gym.make("LunarLander-v3", render_mode="rgb_array")
try:
    env = RecordVideo(
        env,
        video_folder=str(folder),
        episode_trigger=lambda episode: episode == 0,
    )
    observation, info = env.reset(seed=42)
    env.action_space.seed(42)
    for _ in range(1000):
        observation, reward, terminated, truncated, info = env.step(
            env.action_space.sample()
        )
        if terminated or truncated:
            break
finally:
    env.close()
print(folder.resolve())
