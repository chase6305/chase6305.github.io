#!/usr/bin/env python3
"""ACT queue and temporal ensemble examples, including a decimal weight oracle."""
import ast
import contextlib
import decimal
import importlib.util
import io
import math
from pathlib import Path
import random
import subprocess
import sys
import unittest

sys.dont_write_bytecode = True
ROOT = Path(__file__).resolve().parents[1]
BUNDLE = ROOT / "content/posts/ai/lerobot-act"
spec = importlib.util.spec_from_file_location("act_timing", BUNDLE / "act_timing_lab.py")
lab = importlib.util.module_from_spec(spec)
spec.loader.exec_module(lab)

# Execute the published function rather than maintaining a second copy in tests.
from validate_blog import code_blocks
snippet = next(code for language, code, _ in code_blocks((BUNDLE / "index.md").read_text())
               if language == "python" and "def ensemble(" in code)
namespace = {}
with contextlib.redirect_stdout(io.StringIO()):
    exec(compile(ast.parse(snippet), "<published ACT example>", "exec"), namespace)
FUNCTIONS = (lab.weighted_average, namespace["ensemble"])


def published_rows(header):
    text = (BUNDLE / "index.md").read_text(encoding="utf-8")
    lines = text.split(header + "\n", 1)[1].splitlines()
    rows = []
    for line in lines[1:]:  # Skip the Markdown alignment row.
        if not line.startswith("|"):
            break
        rows.append([cell.strip().strip("`") for cell in line.strip("|").split("|")])
    return rows


class ACTTimingTablesTests(unittest.TestCase):
    def test_queue_only_refills_when_empty(self):
        expected, queue = [], []
        for step in range(6):
            new_block = "无"
            if not queue:
                new_block = f"A({step})"
                block = [f"{new_block}[{i}]" for i in range(4)]
                queue.extend(block[:2])
            action = queue.pop(0)
            expected.append([str(step), new_block, action, queue[0] if queue else "空"])
        self.assertEqual(published_rows("| 时刻 | 新预测 | 实际执行 | 执行后剩余 |"), expected)

    def test_candidates_share_execution_time(self):
        expected = []
        for start in range(3):
            for i in range(4):
                if start + i == 2:
                    expected.append([str(start), f"2 − {start} = {i}", f"A({start})[{i}]"])
        self.assertEqual(published_rows("| 生成时刻 | 索引怎么算 | 时刻 2 的候选 |"), expected)


class ACTWeightsTests(unittest.TestCase):
    def test_extreme_finite_coefficients_choose_expected_endpoint(self):
        for function in FUNCTIONS:
            for size in (1, 3, 100):
                values = [i / 10 for i in range(size)]
                self.assertEqual(function(values, 1e308), values[0])
                self.assertEqual(function(values, -1e308), values[-1])
            with self.assertRaises(ValueError):
                function([], 0)

    def test_published_direction_and_uniform_mean(self):
        for function in FUNCTIONS:
            values = [.2, .5, .8]
            self.assertEqual(f"{function(values, 0):.4f}", "0.5000")
            self.assertEqual(f"{function(values, .5):.4f}", "0.4040")
            self.assertEqual(f"{function(values, -.5):.4f}", "0.5960")
            for coefficient in (-1000, -.5, 0, .5, 1000):
                self.assertAlmostEqual(function([3.5] * 20, coefficient), 3.5)

    def test_random_weighted_means_against_decimal(self):
        rng = random.Random(20261029)
        with decimal.localcontext() as context:
            context.prec = 60
            for _ in range(500):
                values = [rng.uniform(-10, 10) for _ in range(rng.randrange(1, 40))]
                coefficient = rng.uniform(-100, 100)
                c = decimal.Decimal.from_float(coefficient)
                weights = [(-c * i).exp() for i in range(len(values))]
                expected = float(sum(w * decimal.Decimal.from_float(v)
                                     for w, v in zip(weights, values)) / sum(weights))
                for function in FUNCTIONS:
                    actual = function(values, coefficient)
                    self.assertTrue(math.isfinite(actual))
                    self.assertTrue(min(values) - 1e-12 <= actual <= max(values) + 1e-12)
                    self.assertTrue(math.isclose(actual, expected, rel_tol=1e-12, abs_tol=1e-12),
                                    (coefficient, values, expected, actual))

    def test_cli_rejects_nonfinite_coefficients(self):
        for coefficient in ("nan", "inf", "-inf"):
            result = subprocess.run([sys.executable, "-B", str(BUNDLE / "act_timing_lab.py"),
                                     "--coeff=" + coefficient], capture_output=True, text=True, timeout=10)
            self.assertNotEqual(result.returncode, 0)
            self.assertIn("coeff must be finite", result.stderr)


if __name__ == "__main__":
    unittest.main(verbosity=2)
