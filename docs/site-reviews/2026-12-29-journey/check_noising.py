"""Check the diffusion article's two-row lookup using published CPU tensor code."""
import ast
from pathlib import Path
import re
from unittest.mock import patch

import torch
import torch.nn.functional as F

ARTICLE = Path(__file__).resolve().parents[3] / "content/posts/ai/diffusion-models/index.md"


def main():
    torch.set_num_threads(1)
    text = ARTICLE.read_text()
    blocks = re.findall(r'^\x60{3}python\n(.*?)^\x60{3}', text, re.S | re.M)
    forward = next(block for block in blocks if "def q_sample(" in block)
    full = next(block for block in blocks if "class NoisePredictor" in block)
    # Reuse definitions and the actual posterior computation. Do not run the
    # plotting, training, device selection or model-building portions.
    parts = []
    for source in (forward, full):
        for stmt in ast.parse(source).body:
            if isinstance(stmt, ast.FunctionDef) and stmt.name in {"q_sample", "extract", "sample"}:
                parts.append(stmt)
            if isinstance(stmt, ast.Assign) and ast.unparse(stmt.targets[0]) in {
                    'alpha', 'alpha_bar', 'alpha_bar_prev', 'posterior_var'} and source == full:
                parts.append(stmt)
    env = dict(torch=torch, T=2, F=F, device="cpu", beta=torch.tensor([0.36, 0.4375], dtype=torch.float64))
    exec(compile(ast.Module(parts, type_ignores=[]), str(ARTICLE), "exec"), env)
    expected_rows = [[0, .64, .8, .6], [1, .36, .6, .8]]
    table = text.split('| 查表下标 |', 1)[1].splitlines()[2:4]
    assert [[float(x) for x in row.strip('|').split('|')] for row in table] == expected_rows
    assert torch.allclose(env["alpha_bar"], torch.tensor([.64, .36], dtype=torch.float64))
    assert torch.allclose(env["posterior_var"], torch.tensor([0., .24609375], dtype=torch.float64))
    for shape in ((2, 1), (2, 3, 2, 5), (2, 3, 32, 32)):
        x = torch.full(shape, -1., dtype=torch.float64)
        noise = torch.full_like(x, 2.)
        out, eps = env["q_sample"](x, torch.tensor([0, 1]), env["alpha_bar"], noise)
        assert torch.equal(noise, eps) and out.shape == x.shape
        torch.testing.assert_close(out[0], torch.full_like(out[0], 0.4))
        torch.testing.assert_close(out[1], torch.full_like(out[1], 1.0))
    # Inspect which array rows are read and which reverse step injects noise.
    steps, draws = [], []

    class Recorder:
        def eval(self):
            pass

        def __call__(self, x, t):
            assert t.unique().numel() == 1
            steps.append(int(t[0]))
            return torch.zeros_like(x)

    def record(x):
        draws.append(steps[-1])
        return torch.zeros_like(x)

    with patch.object(torch, "randn_like", side_effect=record):
        env["sample"](Recorder(), count=3)
    assert steps == [1, 0] and draws == [1], (steps, draws)
    print("Two lookup rows, three shapes, posterior variance, reverse order and final noise omission passed.")


if __name__ == "__main__":
    main()
