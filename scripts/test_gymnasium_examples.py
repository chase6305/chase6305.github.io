"""Replay the article's LunarLander examples without a display.

Run in a separate environment with gymnasium[box2d]==1.3.0 and moviepy==2.2.1.
Only checks the current installation. No fixed return or episode length is assumed.
"""
import os
from pathlib import Path
import re
import subprocess
import sys
import tempfile

os.environ.update(SDL_VIDEODRIVER="dummy", SDL_AUDIODRIVER="dummy",
                  PYGAME_HIDE_SUPPORT_PROMPT="1")
import gymnasium as gym
import imageio_ffmpeg
import numpy as np


SOURCE = Path(__file__).resolve().parents[1] / "content/posts/ai/gymnasium/1"


def play(render, limit):
    env = gym.make("LunarLander-v3", render_mode="rgb_array" if render else None,
                   max_episode_steps=limit)
    observations, actions, rewards, flags = [], [], [], []
    try:
        first, _ = env.reset(seed=42)
        env.action_space.seed(42)
        observations.append(first.copy())
        if render:
            env.render()
        for _ in range(limit):
            action = env.action_space.sample()
            last, reward, terminal, truncated, _ = env.step(action)
            actions.append(action)
            observations.append(last.copy())
            rewards.append(reward)
            flags.append((terminal, truncated))
            if render:
                env.render()
            if terminal or truncated:
                break
    finally:
        env.close()
    return tuple(map(np.array, (observations, actions, rewards, flags)))


def main():
    observations, actions, rewards, flags = reference = play(False, 1000)
    for plain, rgb in zip(reference, play(True, 1000)):
        np.testing.assert_array_equal(plain, rgb)
    length = len(actions)
    if length < 2 or not flags[-1].any():
        raise AssertionError("The seeded episode needs two steps and an ending")
    short = min(10, length - 1)
    for render in (True, False):
        cut = play(render, short)
        for expected, actual in zip((observations, actions, rewards), cut[:3]):
            np.testing.assert_array_equal(actual, expected[:len(actual)])
        np.testing.assert_array_equal(cut[3][:-1], flags[:short - 1])
        np.testing.assert_array_equal(cut[3][-1], [False, True])
    with tempfile.TemporaryDirectory(prefix="gym-article-") as folder:
        def run(name):
            return subprocess.check_output([sys.executable, "-B", SOURCE / name], cwd=folder,
                                           timeout=60, text=True)
        print(run("time_limit.py"), end="")
        rollout = run("rollout.py")
        summary = re.search(r"steps=\d+,.+", rollout)
        terminated, truncated = map(bool, flags[-1])
        expected = f"steps={length}, return={sum(rewards):.2f}, {terminated=}, {truncated=}"
        if rollout != run("rollout.py") or summary is None or summary[0] != expected:
            raise AssertionError(("Unexpected first episode or divergent replays", expected, rollout))
        previous = None
        for _ in range(2):
            destination = Path(run("record_episode.py").strip().splitlines()[-1])
            if destination.parent.parent != Path(folder).resolve():
                raise AssertionError(destination)
            video, = destination.glob("*.mp4")
            if previous is not None and (video == previous or not previous.exists()):
                raise AssertionError("An earlier recording was overwritten")
            previous = video
            reader = imageio_ffmpeg.read_frames(str(video), input_params=["-threads", "1"])
            try:
                meta = next(reader)
                first = next(reader)
                frames, changed = 1, False
                for frame in reader:
                    frames += 1
                    changed |= first != frame
            finally:
                reader.close()
            if frames != length + 1 or not changed:
                raise AssertionError(("Expected a reset frame and one image per step", frames))
        print(f"{expected}, shortened to {short} steps, two {meta['size']} recordings, {frames} frames each")


if __name__ == "__main__":
    main()
