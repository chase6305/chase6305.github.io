#!/usr/bin/env python3
"""Optional second-pass runtime tests; each mode uses its own installed packages.

Examples:
  python scripts/test_blog_round2.py casadi
  python scripts/test_blog_round2.py warp
  python scripts/test_blog_round2.py torch
  python scripts/test_blog_round2.py open3d
"""
import argparse
import importlib.util
import json
import math
import tempfile
from pathlib import Path

from validate_blog import ROOT, code_blocks


def python_blocks(post):
    return [code for lang, code, _ in code_blocks(
        (ROOT / "content/posts" / post).read_text()) if lang == "python"]


def execute(source):
    values = {"__name__": "blog_test"}
    exec(compile(source, "<blog-test>", "exec"), values)
    return values


def check_casadi():
    ns = execute(python_blocks("casadi/index.md")[0])
    values = [ns["solve_example"](mode) for mode in (False, True)]
    return {"casadi": ns["ca"].__version__,
            "solutions": [v[0].tolist() for v in values],
            "objectives": [v[1] for v in values]}


def check_torch():
    import torch
    from torch.distributions import Normal, TransformedDistribution
    from torch.distributions.transforms import TanhTransform, AffineTransform

    blocks = python_blocks("rl/index.md")
    # Run the published right turn as-is, then the suggested left-turn edit.
    dqn = next(c for c in blocks if "current.gather(1, chosen)" in c)
    left = dqn.replace("chosen = torch.tensor([[1]])", "chosen = torch.tensor([[0]])")
    left = left.replace("[[0., -2.5]]", "[[0.5, 0.]]")
    for code, action in ((dqn, 1), (left, 0)):
        step = execute(code)
        assert step["chosen"].item() == action
        assert step["target"].item() == 3.5 and not step["target"].requires_grad
        assert step["future"].grad is None
        residual = [4., 1.][action] - 3.5
        assert step["loss"].item() == 0.5 * residual**2
        expected = torch.zeros_like(step["current"])
        expected[0, action] = residual
        torch.testing.assert_close(step["current"].grad, expected)
        online_choice = torch.tensor([[8., 6.]]).argmax(dim=1, keepdim=True)
        double_q = -1 + 0.9 * step["future"].detach().gather(1, online_choice)
        torch.testing.assert_close(double_q, torch.tensor([[0.8]]))

    policy = execute(next(c for c in blocks if "class GaussianPolicy" in c))
    policy["log_prob"].sum().backward()
    assert any(p.grad is not None and p.grad.abs().sum() > 0
               for p in policy["policy"].parameters())
    ppo = execute(next(c for c in blocks if "def ppo_surrogate" in c))
    assert ppo["ppo_surrogate"]([1], [1])[0] == 1
    for rate in range(1, 100):
        right = rate / 100
        ratio = [2 * (1 - right), 2 * right]
        objective = ppo["ppo_surrogate"](ratio, [-1., 1.]).mean()
        assert abs(objective - min(2 * right - 1, .2)) < 1e-14
    ns = execute(next(c for c in blocks if "log_tanh_jacobian =" in c))
    transformed = TransformedDistribution(
        Normal(ns["mean"], ns["log_std"].exp()),
        [TanhTransform(cache_size=1), AffineTransform(ns["center"], ns["scale"])],
    )
    actual = transformed.log_prob(ns["action"]).sum(-1)
    torch.testing.assert_close(ns["log_prob"], actual, atol=1e-10, rtol=1e-10)
    return {"torch": torch.__version__, "ppo": "4 clipping directions and 99 candidate probabilities passed",
            "dqn": "two chosen-action gradients, fixed and Double DQN targets passed",
            "gaussian": "score-function gradient passed",
            "squashed_gaussian": "matches TransformedDistribution"}


def check_warp():
    import numpy as np
    import warp as wp
    blocks = python_blocks("cuda/warp/index.md")
    start = next(i for i, c in enumerate(blocks) if "def add_vectors" in c)
    end = next(i for i, c in enumerate(blocks) if "def loss_function" in c)
    # Warp must inspect source in a real module when compiling @kernel functions.
    with tempfile.TemporaryDirectory(prefix="chase-warp-round2-") as directory:
        path = Path(directory) / "warp_examples.py"
        path.write_text("import warp as wp\nwp.config.kernel_cache_dir = " +
                        repr(str(Path(directory) / "cache")) + "\n" +
                        "\n".join(blocks[start:end+1]) + "\n\n" +
                        next(block for block in blocks if "def shade(" in block) + """

@wp.kernel
def test_points(coords: wp.array(dtype=wp.vec2), out: wp.array(dtype=wp.float32)):
    i = wp.tid()
    out[i] = shade(coords[i])
""")
        spec = importlib.util.spec_from_file_location("blog_warp_examples", path)
        module = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(module)
        assert str(module.x.device) == "cpu"
        x = wp.array([1., -2.], dtype=wp.float32, requires_grad=True)
        y = wp.array([0., 1.], dtype=wp.float32)
        loss = wp.zeros(1, dtype=wp.float32, requires_grad=True)
        with wp.Tape() as tape:
            wp.launch(module.loss_function, dim=2, inputs=[x, y], outputs=[loss], device="cpu")
        tape.backward(loss=loss)
        np.testing.assert_allclose(loss.numpy(), [10.])

        def evaluate(v):
            return np.sum((v - y.numpy()) ** 2)

        h = 1e-4
        gradient = [(evaluate(x.numpy() + h*d) - evaluate(x.numpy() - h*d)) / (2*h)
                    for d in np.eye(2)]
        np.testing.assert_allclose(x.grad.numpy(), gradient, atol=1e-6)
        # Gradient reset and resetting a forward accumulator are independent.
        tape.zero()
        np.testing.assert_array_equal(loss.numpy(), [10.])
        np.testing.assert_array_equal(x.grad.numpy(), [0., 0.])
        tape.backward(loss=loss)
        np.testing.assert_allclose(x.grad.numpy(), [2., -6.])
        wp.launch(module.loss_function, dim=2, inputs=[x, y], outputs=[loss], device="cpu")
        np.testing.assert_array_equal(loss.numpy(), [20.])
        loss.zero_()
        wp.launch(module.loss_function, dim=2, inputs=[x, y], outputs=[loss], device="cpu")
        np.testing.assert_array_equal(loss.numpy(), [10.])

        def reference(c):
            z = 0j
            for step in range(1, 201):
                z = z*z + c
                if abs(z) > 2:
                    return min(1., max(0., (step + 1 - math.log2(math.log2(abs(z))))/200))
            return 1.

        points = [-2, 2, 0, 1, -1, 1j, -1j, -1+1j, .5+.5j, -.5-.5j, .25, .5]
        coords = wp.array([[c.real, c.imag] for c in points], dtype=wp.vec2)
        shades = wp.zeros(len(points), dtype=wp.float32)
        wp.launch(module.test_points, dim=len(points), inputs=[coords], outputs=[shades], device="cpu")
        np.testing.assert_allclose(shades.numpy(), [reference(c) for c in points], atol=1e-6)
        pixels = wp.zeros((32, 32), dtype=wp.float32, device="cpu")
        wp.launch(module.paint, dim=pixels.shape, inputs=[pixels, 0.0], device="cpu")
        assert np.isfinite(pixels.numpy()).all() and 0 <= pixels.numpy().min() < pixels.numpy().max() <= 1
    return {"warp": wp.__version__, "device": "cpu",
            "tests": ["vector addition", "matrix multiplication",
                      "atomic increment", "particle integration", "autodiff",
                      "nonzero target gradient", "Mandelbrot escape and boundary"]}


def check_open3d():
    import numpy as np
    import open3d as o3d
    blocks = python_blocks("open3d/introduction/index.md")
    kd = next(c for c in blocks if "squared_distances" in c)
    # Execute numeric steps only; no window is created.
    kd = kd.split("# 提取最近邻点")[0]
    ns = execute(kd)
    assert ns["k"] == 10
    assert len(ns["pcd"].points) == 5000
    # The radius is a length. All three search methods return squared lengths.
    cloud = o3d.geometry.PointCloud()
    cloud.points = o3d.utility.Vector3dVector([[0, 8, 0], [3, 4, 0]])
    tree = o3d.geometry.KDTreeFlann(cloud)
    origin = np.zeros(3)
    for count, indices, squared in (
        tree.search_knn_vector_3d(origin, 1),
        tree.search_radius_vector_3d(origin, 6),
        tree.search_hybrid_vector_3d(origin, 6, 2),
    ):
        assert count == 1
        np.testing.assert_array_equal(indices, [1])
        np.testing.assert_allclose(squared, [25])
    octree = next(c for c in blocks if "locate_leaf_node" in c)
    octree = octree.split("o3d.visualization.draw_geometries")[0]
    execute(octree)
    return {"open3d": o3d.__version__, "tests": [
        "KDTree vs brute force", "KNN/radius/hybrid squared distances", "octree lookup"]}


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("mode", choices=["casadi", "torch", "warp", "open3d"])
    args = parser.parse_args()
    result = globals()["check_" + args.mode]()
    print(json.dumps(result, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
