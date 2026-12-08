"""Exercise the pinned EASG converter and evaluator on three synthetic frames."""
import argparse
import hashlib
import json
from pathlib import Path
import runpy
import subprocess
import sys
from tempfile import TemporaryDirectory

import h5py
import numpy as np

REVISION = "ca10d8f9a08ceea1b8e6d6838391bb2d711544e1"
HASHES = {
    "convert_libero_hdf5.py": "68472ad833df9f70df5d3e025f6481162381a79c49ee4b99e0fcea8028fc26f7",
    "evaluate.py": "d0fc5c69f2d60068029afe322b4ae30162df468c2429787834d9ebb0a4d8a304",
}
CONFIG = {
    "input_min": -1, "input_max": 1,
    "output_min": [-.05] * 3 + [-.5] * 3,
    "output_max": [.05] * 3 + [.5] * 3,
}
ACTIONS = np.array([
    [.2, 0, 0, 0, 0, 0, -1],
    [-.4, 0, 0, 0, 0, .2, 1],
    [.6, 0, 0, 0, 0, 0, -1],
])


def write_fixture(path):
    with h5py.File(path, "x") as file:
        data = file.create_group("data")
        data.attrs["problem_info"] = json.dumps({"language_instruction": "Move the gripper"})
        data.attrs["env_args"] = json.dumps({"env_kwargs": {"controller_configs": CONFIG}})
        demo = data.create_group("demo_0")
        demo["actions"] = ACTIONS
        demo["rewards"] = [0, 0, 0]
        demo["dones"] = [0, 0, 1]
        obs = demo.create_group("obs")
        for camera in ("agentview_rgb", "eye_in_hand_rgb"):
            obs[camera] = np.zeros((3, 4, 4, 3), dtype=np.uint8)
        obs["gripper_states"] = np.zeros((3, 2))
        for field in ("ee_pos", "ee_ori"):
            obs[field] = np.zeros((3, 3))


def check_mode(scripts, evaluator, work, mode, indices, expected_cm):
    output = work / mode
    command = [sys.executable, "-B", str(scripts / "convert_libero_hdf5.py"),
               "--input-file", str(work / "fixture.hdf5"), "--output-dir", str(output),
               "--prompt-template", str(work / "prompt.txt")]
    if mode == "same":
        command.extend(["--alignment", "same"])
    subprocess.run(command, check=True)
    rows = [json.loads(line) for line in (output / "samples.jsonl").read_text().splitlines()]
    np.testing.assert_equal(len(rows), 3)
    for frame, row in enumerate(rows):
        meta = row["metadata"]
        np.testing.assert_equal(
            [meta["observation_frame_index"], meta["supervised_action_index"]],
            [frame, indices[frame]],
        )
        parsed = evaluator["parse_action_text"](row["answer"])
        action, _ = evaluator["parsed_to_libero_action"](parsed, CONFIG)
        expected = ACTIONS[indices[frame]].copy()
        if frame == 2:
            expected[:6] = 0
        np.testing.assert_allclose(action, expected, atol=.001, rtol=0)
        np.testing.assert_equal(parsed.right_translation_cm[0], expected_cm[frame])
        np.testing.assert_equal(parsed.task_state, int(frame == 2))
        print(f"{mode}: obs={frame} action={indices[frame]} x_cm={expected_cm[frame]:+d} "
              f"state={parsed.task_state} opening={parsed.right_gripper:.2f}")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("checkout", type=Path, help=f"EASG checkout containing files from {REVISION}")
    scripts = parser.parse_args().checkout.resolve() / "libero-finetune/scripts"
    for name, expected in HASHES.items():
        if hashlib.sha256((scripts / name).read_bytes()).hexdigest() != expected:
            parser.error(f"{name} differs from {REVISION}")
    evaluator = runpy.run_path(str(scripts / "evaluate.py"))
    with TemporaryDirectory() as directory:
        work = Path(directory)
        write_fixture(work / "fixture.hdf5")
        (work / "prompt.txt").write_text("{instruction} {current_gripper}", encoding="utf-8")
        check_mode(scripts, evaluator, work, "next", [1, 2, 2], [-2, 3, 0])
        check_mode(scripts, evaluator, work, "same", [0, 1, 2], [1, -2, 0])


if __name__ == "__main__":
    main()
