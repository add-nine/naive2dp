"""The smoke checks use the repository toolchain, after its installation."""

import json
import math
import os
import subprocess
import sys
import tempfile
import unittest
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "cli"))
INDEXED = """/* n2dp
L R
W: string[L]
1 <= L <= 200
0 <= R <= 40
W in "pq"
@output mod 101
*/
#include "input.hpp"

Answer naive(const Input& x) {
    vector<int> count(x.R + 1);
    count[0] = 1;
    for (char c : x.W) if (c == 'p') {
        for (int i = x.R; i; --i) count[i] = (count[i] + count[i - 1]) % 101;
    }
    return count[x.R];
}
"""
RECURSIVE = """/* n2dp
L
B[L]
1 <= L <= 100000
0 <= B <= 1
@output int64
*/
#include "input.hpp"
Answer naive(const Input& q) {
    auto go = [&](auto&& again, int p, bool b) -> long long {
        if (p == q.L) return 0;
        if (b) return 5 / q.B[p];
        return q.B[p] + (q.B[p] && again(again, p + 1, false));
    };
    return go(go, 0, false);
}
"""


@unittest.skipUnless(os.getenv("N2DP_LAB_CPP"), "requires configured C++ toolchain")
class TestCLI(unittest.TestCase):
    def derive(self, src, stdin, answer):
        with tempfile.TemporaryDirectory() as tmp:
            folder = Path(tmp)
            path = folder / "case.cpp"
            path.write_text(src)
            command = [ROOT / "n2dp-lab", "derive", "--source", "case.cpp"]
            r = subprocess.run(command, cwd=tmp, check=False, capture_output=True, text=True, timeout=95)
            self.assertEqual(r.returncode, 0, r.stderr)
            report = json.loads((folder / "lab.json").read_text())
            self.assertEqual(report["status"], "Validated")
            self.assertGreater(report["checked"], 0)
            checks = [e for e in report["observations"] if e["phase"] == "verify"]
            self.assertTrue(all(e["origin"] == "Original" for e in checks))
            self.assertEqual(report["checked"], len(checks))
            output = folder / "solver.cpp"
            cpp = output.read_bytes()
            self.assertNotIn(b"oracle_worker", cpp)
            import process

            subprocess.run(
                [*process.compile_flags(process.toolchain()[0]), "solver.cpp", "-o", "check"],
                cwd=tmp,
                check=True,
            )
            pred = subprocess.check_output([folder / "check"], input=stdin, text=True, timeout=6)
            self.assertEqual(pred.strip(), str(answer))
            path.write_text(src.replace("/* n2dp", "/* unused"))
            bad = subprocess.run(command, cwd=tmp, check=False, capture_output=True, timeout=20)
            self.assertNotEqual(bad.returncode, 0)
            self.assertEqual(output.read_bytes(), cpp)
            self.assertNotEqual(json.loads((folder / "lab.json").read_text())["status"], "Validated")

    def test_word(self):
        self.derive((ROOT / "problem.cpp").read_text(), "20\n" + "AB" * 10 + "\n", 55)

    def test_indexed(self):
        self.derive(INDEXED, "100 18\n" + "ppqq" * 25 + "\n", math.comb(50, 18) % 101)

    def test_reachable(self):
        self.derive(RECURSIVE, "100000\n" + "1 " * 99999 + "0\n", 2)
