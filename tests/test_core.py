import argparse
import math
import sys
import tempfile
import unittest
from itertools import product
from pathlib import Path
from unittest.mock import patch

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "cli"))
import project

from core.driver import recursion_points, word_layout
from core.inference import solve
from core.model import Domain, Stop
from core.observation import Ledger, recurrence
from core.planner import distinguish, holdouts, infer, verify


def schema(path):
    # Structural tests only need the declared layout. Compiling user C++ is covered separately.
    with patch.object(project, "infer", return_value={"type": "int64"}):
        return project.load(argparse.Namespace(source=path, spec=None, schema=None))[0]


class TestObservations(unittest.TestCase):
    def test_cache_and_blindness(self):
        data = Ledger(lambda x: 1 <= x <= 4, lambda x: x + 1)
        self.assertEqual(data.observe(1), 2)
        self.assertEqual(data.observe(1), 2)
        self.assertEqual((data.cache_hits, len(data.events)), (1, 1))
        with self.assertRaises(Stop):
            data.observe(0)
        with self.assertRaises(Stop):
            verify(data, [1], lambda _: 2)
        with self.assertRaises(Stop):
            data.enable_memo(lambda x: x + 1, None, future=1)
        self.assertEqual(verify(data, [2], lambda x: x + 1), 1)
        with self.assertRaises(Stop):
            data.observe(2)
        with self.assertRaises(Stop):
            data.observe(3)
        with self.assertRaises(Stop):
            verify(data, [2], lambda _: 3)
        with self.assertRaises(Stop):
            verify(data, [4], lambda _: 0)
        self.assertEqual(data.rejections[-1]["point"], 4)

    def test_deadline_and_limits(self):
        d = Domain("ab", 101, 8)
        for data in [Ledger(d.legal, lambda _: 0, deadline=-1), Ledger(d.legal, lambda _: 0, limit=1)]:
            with self.assertRaises(Stop) as ctx:
                infer(d, data)
            self.assertEqual(ctx.exception.reason, "BudgetExceeded")
        with self.assertRaises(Stop):
            Domain("ab", 100, 8)
        with self.assertRaises(Stop):
            Domain("aa", 101, 8)
        with self.assertRaises(Stop):
            infer(d, Ledger(d.legal, lambda _: 0)).plan(10**9, 10**9).check(4096, 10**7)

    def test_split_and_impossibility(self):
        class Threshold:
            def __init__(self, n):
                self.n = n

            def predict(self, x):
                return int(x >= self.n)

        hs = [Threshold(i) for i in range(1, 17)]
        data = Ledger(lambda n: 1 <= n <= 16, hs[-1].predict)
        self.assertEqual(distinguish(data, hs, range(1, 17), lambda _: 1), hs[-1:])
        self.assertLessEqual(len(data.train), 4)
        # The entire legal query domain is enumerated. No transcript can separate this pair.
        pair = [Threshold(9), Threshold(10)]
        data = Ledger(lambda n: 1 <= n <= 8, pair[0].predict)
        self.assertEqual(distinguish(data, pair, range(1, 12), lambda _: 1), pair)
        self.assertFalse(data.train)
        self.assertNotEqual(pair[0].predict(9), pair[1].predict(9))

    def test_cost(self):
        class Constant:
            def __init__(self, n):
                self.n = n

            def predict(self, x):
                return self.n

        data = Ledger(lambda _: True, lambda _: 1)
        distinguish(data, [Constant(0), Constant(1)], ["slow", "fast"], lambda x: 100 if x == "slow" else 1)
        self.assertEqual(list(data.train), ["fast"])


class TestLinear(unittest.TestCase):
    def test_prioritize_shortest_conflict(self):
        self.assertEqual(solve([([0], [0, 1]), ([0], [1, 0])], 1, 2, 7), (None, 0))

    def test_order_zero_and_delayed(self):
        d = Domain("ab", 101, 9)
        for fn in (
            lambda w: 0,
            lambda w: w.count("ab"),
            lambda w: int(len(w) >= 5),
            lambda w: sum(w[:i].count("a") for i, c in enumerate(w) if c == "b"),
        ):
            ledger = Ledger(d.legal, lambda p, fn=fn: fn(p[0]))
            model = infer(d, ledger)
            for n in range(1, 11):
                for word in product(d.alphabet, repeat=n):
                    w = "".join(word)
                    self.assertEqual(model.predict((w, 0)), fn(w) % 101)
            self.assertTrue(set(holdouts(d, ledger.train, 1, 20)).isdisjoint(ledger.train))

    def test_shift_and_support(self):
        domain = Domain("ab", 101, 8, 4)

        def fn(p):
            return math.comb(p[0].count("a"), p[1]) % 101

        ledger = Ledger(domain.legal, fn)
        model = infer(domain, ledger, extrapolate=True)
        for i in range(16):
            p = ("abaa" * 6, i)
            self.assertEqual(model.predict(p), fn(p))
        with self.assertRaises(Stop) as ctx:
            infer(domain, Ledger(domain.legal, lambda x: int(x[1] == domain.width)), extrapolate=True)
        self.assertEqual(ctx.exception.reason, "OracleRangeInsufficient")
        with self.assertRaises(Stop):
            infer(domain, Ledger(domain.legal, fn), max_shift=0, max_states=1)

    def test_history_and_index(self):
        # Choose an adjacent ab and independently mark k of the a's.
        def answer(x):
            w, k = x
            return w.count("ab") * math.comb(w.count("a"), k) % 101

        d = Domain("ab", 101, 8, 5)
        for restriction in ({"max_states": 1}, {"max_shift": 0}):
            with self.assertRaises(Stop):
                infer(d, Ledger(d.legal, answer), extrapolate=True, **restriction)
        model = infer(d, Ledger(d.legal, answer), extrapolate=True)
        for w in ("aba" * 12, "bbbaaaab" * 4, "ba" * 23, "aaaaaaa"):
            for k in range(14):
                self.assertEqual(model.predict((w, k)), answer((w, k)))

    def test_renamed_layout(self):
        path = ROOT / "problem.cpp"
        with tempfile.TemporaryDirectory() as d:
            new = Path(d) / "task.cpp"
            new.write_text(path.read_text().replace("N", "amount").replace("S", "letters"))
            domain, convert, *_ = word_layout(schema(new))
            self.assertTrue(domain.legal(("BA", 0)))
            self.assertEqual(convert(("BA", 0)), {"amount": 2, "letters": "BA"})

    def test_modulus_changes_rank(self):
        for p in (2, 101):
            d = Domain("ab", p, 8)
            ledger = Ledger(d.legal, lambda x, p=p: 2 * x[0].count("ab") % p)
            model = infer(d, ledger)
            self.assertEqual(len(model.suffixes) == 1, p == 2)
            self.assertEqual(model.predict(("abababa", 0)), 6 % p)


class TestStructural(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        path = ROOT / "examples/rolling/problem.cpp"
        cls.s = schema(path)
        cls.src = project.strip_header(path.read_text())

    def test_purity(self):
        self.assertEqual(recurrence(self.s, self.src).states, 2)
        for change in [
            "long long hidden;\n" + self.src,
            "#define max min\n" + self.src,
            self.src.replace("i + 1", "i + 0"),
            self.src.replace("i + 1", "i + 2"),
            self.src.replace("x.A[i]", "x.A[i - 1]"),
            self.src.replace("return 0;", "return rand();"),
            self.src.replace("return 0;", "return self(self, i + 1, true);"),
            self.src.replace("return skip;", "return ++skip;"),
        ]:
            with self.subTest(src=change):
                self.assertIsNone(recurrence(self.s, change))

    def test_memo_provenance(self):
        proof = recurrence(self.s, self.src)
        ledger = Ledger(lambda x: True, lambda x: x + 2)
        with patch(
            "core.observation.time.monotonic", side_effect=iter([0, 1, 2, 3, 4, 5, 6, 6.001, 7, 7.001])
        ):
            for x in (0, 1, 2):
                ledger.observe(x)
            self.assertTrue(ledger.enable_memo(lambda x: x + 2, proof, future=10))
        self.assertEqual(ledger.observe(3), 5)
        self.assertEqual(ledger.events[-1][1].origin, "Equivalent")
        self.assertEqual(verify(ledger, [4], lambda x: x + 2), 1)
        self.assertEqual(ledger.events[-1][1].origin, "Original")
        wrong = Ledger(lambda x: True, lambda x: x)
        for x in (0, 1, 2):
            wrong.observe(x)
        with self.assertRaises(Stop):
            wrong.enable_memo(lambda x: 0, proof, future=10)
        self.assertEqual(wrong.observe(3), 3)

    def test_declared_limit(self):
        s = schema(ROOT / "examples/rolling/problem.cpp")
        s.oracle["small"]["N"] = [1, 7]
        s.small["N"] = [1, 7]
        pilot, extended, fresh = recursion_points(s, recurrence(s, self.src), 24)
        self.assertFalse(extended)
        for p in [*pilot, *fresh(pilot)]:
            self.assertLessEqual(s.parse(p)["N"], 7)
