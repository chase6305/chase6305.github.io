#!/usr/bin/env python3
"""Run the published loss snippets and check their CPU geometry with SciPy/PyTorch."""
from math import isclose, radians
from pathlib import Path
import unittest

import numpy as np
import torch
from scipy.optimize import minimize_scalar
from scipy.spatial.transform import Rotation
from scipy.special import huber

from validate_blog import code_blocks

POST = Path(__file__).resolve().parents[1] / "content/posts/ai/robust-regression-loss/index.md"


class PoseLossTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.article = POST.read_text()
        for language, source, line in code_blocks(cls.article):
            if language == "python":
                example = {}
                exec(compile("\n" * line + source, str(POST), "exec"), example)
                if "rotation_angles" in example:
                    cls.angles = staticmethod(example["rotation_angles"])
        if not hasattr(cls, "angles"):
            raise AssertionError("The published quaternion example is missing")

    def test_against_independent_rotations(self):
        generator = np.random.default_rng(17)
        p = Rotation.random(64, random_state=generator)
        t = Rotation.random(64, random_state=generator)
        # Convert SciPy's (x,y,z,w) output to the convention in the article.
        pred = torch.tensor(p.as_quat()[:, [3, 0, 1, 2]], requires_grad=True)
        target = torch.tensor(t.as_quat()[:, [3, 0, 1, 2]])
        scale = torch.linspace(-2.1, 2.5, 64, dtype=pred.dtype)[:, None]
        result = self.angles(pred * scale, target)
        expected = torch.tensor((p.inv() * t).magnitude())
        torch.testing.assert_close(result, expected)
        gradient, = torch.autograd.grad(result.sum(), pred)
        # Normalization makes changes along the raw quaternion radius irrelevant.
        torch.testing.assert_close((gradient * pred).sum(1), torch.zeros_like(result))
        self.assertTrue(torch.autograd.gradcheck(self.angles, (pred[:2], target[:2])))

    def test_zero_and_half_turns(self):
        q = torch.eye(4, dtype=torch.float64)
        aligned = q.clone().requires_grad_()
        angles = self.angles(aligned, -q)
        torch.testing.assert_close(angles, torch.zeros_like(angles))
        cost = torch.nn.functional.huber_loss(angles, torch.zeros_like(angles))
        cost.backward()
        torch.testing.assert_close(aligned.grad, torch.zeros_like(q))
        half = self.angles(q[:1], q[1:2])
        self.assertAlmostEqual(half.item(), radians(180))
        # The cost at the cut is well defined. Its two one-sided slopes differ.
        for step in (-0.001, 0.001):
            rot = Rotation.from_euler("x", 180 + step, degrees=True)
            xyzw = rot.as_quat()
            shifted = torch.tensor(xyzw[[3, 0, 1, 2]])[None]
            self.assertLess(self.angles(q[:1], shifted).item(), half.item())

    def test_small_norms_and_padding(self):
        for dtype in (torch.float16, torch.bfloat16, torch.float32, torch.float64):
            with self.subTest(dtype=dtype):
                target = torch.tensor([[1., 0., 0., 0.]], dtype=dtype)
                for invalid in (0., 1e-10, float("nan"), float("inf")):
                    pred = torch.full_like(target, invalid)
                    with self.assertRaises(ValueError):
                        self.angles(pred, target)
                pred = torch.cat([target, torch.full_like(target, float("nan"))])
                mask = torch.tensor([True, False])
                result = self.angles(pred[mask], pred[mask])
                self.assertEqual(result.item(), 0)
                if dtype in (torch.float16, torch.bfloat16):
                    self.assertEqual(result.dtype, torch.float32)
        with self.assertRaises(ValueError):
            self.angles(torch.ones(2, 4), torch.ones(1, 4))
        with self.assertRaises(ValueError):
            self.angles(torch.ones(1, 3), torch.ones(1, 3))
        with self.assertRaises(TypeError):
            self.angles(torch.ones(1, 4, dtype=torch.int64), torch.ones(1, 4))

    def test_tool_and_world_perturbations(self):
        pred = Rotation.from_euler("z", 90, degrees=True)
        target = pred * Rotation.from_euler("x", 30, degrees=True)
        delta = radians(5)
        step = 1e-6

        def cost(rotation):
            return huber(delta, (rotation.inv() * target).magnitude())

        local, world = [], []
        for axis in np.eye(3):
            up = Rotation.from_rotvec(step * axis)
            down = up.inv()
            local.append((cost(pred * up) - cost(pred * down)) / (2 * step))
            world.append((cost(up * pred) - cost(down * pred)) / (2 * step))
        np.testing.assert_allclose(local, [-delta, 0, 0], atol=1e-9)
        np.testing.assert_allclose(world, [0, -delta, 0], atol=1e-9)

    def test_threshold_rows_against_numerical_minima(self):
        train = np.array([0, 0, 0, 2, 18])
        valid = np.array([0, 0, 0, 2, 6])
        for delta in (1, 2, 4):
            fit = minimize_scalar(lambda a: huber(delta, train - a).sum(),
                                  bounds=(-1, 18), method="bounded",
                                  options={"xatol": 1e-12})
            self.assertTrue(fit.success)
            errors = np.abs(valid - fit.x)
            row = f"| {delta} | {fit.x:.3f} | {errors.mean():.3f} | {errors.max():.3f} |"
            self.assertIn(row, self.article)

    def test_angle_table_against_central_differences(self):
        delta = radians(5)
        step = 1e-6
        # Use rotation matrices for the chordal cost, independently of sin(theta).
        def chordal(angle):
            matrix = Rotation.from_rotvec([angle, 0, 0]).as_matrix()
            return np.sum((matrix - np.eye(3)) ** 2) / 4

        for degrees in (2, 30, 179):
            t = radians(degrees)
            slopes = [(f(t + step) - f(t - step)) / (2 * step)
                      for f in (lambda a: a*a/2, lambda a: huber(delta, a), chordal)]
            row = f"| {degrees}° | " + " | ".join(f"{v:.4f}" for v in slopes) + " |"
            self.assertIn(row, self.article)

    def test_one_step_table_against_central_differences(self):
        # Differentiate with respect to the prediction, keeping the reading fixed.
        losses = {
            "半平方": lambda r: r**2 / 2,
            "Huber": lambda r: huber(1, r),
            "Pseudo-Huber": lambda r: np.hypot(1, r) - 1,
            "Log-Cosh": lambda r: np.log(np.cosh(r)),
            "Cauchy": lambda r: np.log1p(r**2) / 2,
            "Welsch": lambda r: -np.expm1(-r**2) / 2,
            "Tukey 双权": lambda r: (1 - max(0, 1 - r**2)**3) / 6,
        }
        table = self.article.split("| 残差为 3 时的导数 |", 1)[1].split("\n\n", 1)[0]
        rows = table.splitlines()[2:]
        self.assertEqual(len(rows), len(losses))
        for row, (name, loss) in zip(rows, losses.items()):
            label, slope, prediction = (cell.strip() for cell in row.strip("|").split("|"))
            self.assertEqual(label, name)
            step = 1e-5
            grad = (loss(23 - (20 + step)) - loss(23 - (20 - step))) / (2 * step)
            for cell, value in [(slope, -grad), (prediction, 20 - 0.1 * grad)]:
                digits = cell.removeprefix("约 ").removesuffix(" mm")
                places = len(digits.partition(".")[2])
                tolerance = 0.5 * 10**(-places) if cell.startswith("约 ") else 1e-8
                self.assertAlmostEqual(float(digits), value, delta=tolerance, msg=row)

    def test_scalar_broadcasting_changes_pairs(self):
        pred = torch.tensor([[0.], [10.]])
        labels = torch.tensor([0., 10.])
        pairwise = pred - labels
        self.assertEqual(pairwise.shape, (2, 2))
        cost = torch.nn.functional.huber_loss(pairwise, torch.zeros_like(pairwise), delta=2)
        self.assertEqual(cost.item(), 9)
        self.assertEqual(torch.nn.functional.huber_loss(pred, labels[:, None], delta=2).item(), 0)

    def test_six_coordinates_and_normal_directions(self):
        original = np.array([[1., 0.], [0., 1.], [0., 0.]])
        predicted = np.array([[2., 1.], [0., 3.], [0., 0.]])
        self.assertEqual(np.mean((predicted - original)**2), 1)
        # Thin QR recovers the positive-diagonal basis for these two columns.
        basis, upper = np.linalg.qr(predicted)
        np.testing.assert_allclose(basis * np.sign(np.diag(upper)), original)
        normal = np.array([0., 0., 1.])
        opposite = -normal
        sine, cosine = np.linalg.norm(np.cross(normal, opposite)), normal @ opposite
        self.assertAlmostEqual(np.arctan2(sine, cosine), radians(180))
        self.assertEqual(np.arctan2(sine, abs(cosine)), 0)

    def test_small_float32_angles(self):
        t = torch.tensor([[1., 0., 0., 0.]], dtype=torch.float32)
        # cos(theta/2) rounds to 1 in float32 while the vector part is still useful.
        eps = 1e-7
        q = torch.tensor([[1., eps/2, 0., 0.]], dtype=t.dtype, requires_grad=True)
        angles = self.angles(q, t)
        torch.testing.assert_close(angles, torch.tensor([eps]), rtol=2e-6, atol=0)
        grad, = torch.autograd.grad(angles.sum(), q)
        self.assertAlmostEqual(grad[0, 1].item(), 2., places=5)

    def test_reweighted_gradient(self):
        residual = torch.tensor(10., dtype=torch.float64, requires_grad=True)
        weight = 2 / residual.abs()
        frozen, = torch.autograd.grad(weight.detach() * residual.square() / 2, residual)
        through_weight, = torch.autograd.grad(weight * residual.square() / 2, residual)
        self.assertEqual(frozen.item(), 2)
        self.assertTrue(isclose(through_weight.item(), 1))
        readings = np.array([0., 0., 0., 2., 18.])
        weights = np.minimum(1, 2 / np.maximum(2, np.abs(readings)))
        self.assertAlmostEqual(float(np.average(readings, weights=weights)), 36 / 37)


if __name__ == "__main__":
    unittest.main()
