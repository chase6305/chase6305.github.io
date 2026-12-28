import gymnasium as gym

env = gym.make("LunarLander-v3")
try:
    observation, info = env.reset(seed=42)
    env.action_space.seed(42)
    episode_return = 0.0
    steps = 0
    for _ in range(1000):
        action = env.action_space.sample()
        observation, reward, terminated, truncated, info = env.step(action)
        episode_return += reward
        steps += 1
        if terminated or truncated:
            print(f"{steps=}, return={episode_return:.2f}, {terminated=}, {truncated=}")
            observation, info = env.reset()
            episode_return = 0.0
            steps = 0
finally:
    env.close()
