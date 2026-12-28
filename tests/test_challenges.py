"""Constraint-preserving independent probes for columns with wide value ranges."""

import sys
import unittest
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "cli"))
import dsl
from challenges import crossed_bounds
from contract import Schema
from identify import valid_probe


def layout(constraint="", limits="1 <= V <= 1000000"):
    spec = f"""L T
V[L]
1 <= L <= 8
1 <= T <= 16
{limits}
{constraint}
@output int64
"""
    return Schema(dsl.parse(spec, Path("probe.cpp"), 0))


class TestCrossedBounds(unittest.TestCase):
    def test_small_keys_large_parameter(self):
        for constraint in ("", "distinct(V)", "increasing(V)"):
            with self.subTest(constraint=constraint):
                s = layout(constraint)
                points = list(crossed_bounds(s, 100))
                self.assertEqual(len(points), 4)
                self.assertTrue(all(valid_probe(s, x) for x in points))
                self.assertTrue(any(x["T"] > max(x["V"]) for x in points))
                self.assertTrue(any(x["T"] < min(x["V"]) for x in points))
                if constraint:
                    self.assertTrue(any(x["T"] > sum(x["V"]) and len(set(x["V"])) > 1 for x in points))

    def test_relative_bounds(self):
        s = layout(limits="1 <= V[i] <= T")
        for x in crossed_bounds(s, 10):
            self.assertTrue(valid_probe(s, x))
            self.assertLessEqual(max(x["V"]), x["T"])

    def test_narrow_range_and_fixed_parameter(self):
        s = layout("distinct(V)", "-100 <= V <= 100")
        s.small.update({"L": [3, 5], "V[*]": [-2, 4], "T": [3, 7]})
        points = list(crossed_bounds(s, 5))
        self.assertTrue(points)
        self.assertTrue(all(valid_probe(s, x) and min(x["V"]) >= -2 and max(x["V"]) <= 4 for x in points))
        s.small["T"] = [7, 7]
        self.assertFalse(list(crossed_bounds(s, 5)))
