"""Recognize cyclic projections of a Gaussian binomial and lower by divisor order."""

from dataclasses import asdict, dataclass
from itertools import product

from identify import consistent
from indexed import Plan
from linear_fit import linear_cpp, solve_mod
from series_product import prime


def features(n, m):
    return 1, n, m, n * m, n * (n - 1) // 2, m * (m - 1) // 2


def rectangle(n, m, period, step, p):
    # Add one row or one column along the boundary of a partition.
    table = [[1] + [0] * (period - 1) for _ in range(m + 1)]
    for i in range(1, n + 1):
        for j in range(1, m + 1):
            table[j] = [(x + table[j - 1][(k - i * step) % period]) % p for k, x in enumerate(table[j])]
    return table[m]


@dataclass(frozen=True)
class CyclicBinomial:
    axes: tuple
    period: str
    step: int
    phase: tuple
    mod: int

    def describe(self):
        return dict(topology="cyclic series", operator="Gaussian binomial", **asdict(self))

    def evaluate(self, x):
        n, m = (x[k] for k in self.axes)
        d = x[self.period]
        values = rectangle(n, m, d, self.step, self.mod)
        shift = sum(a * b for a, b in zip(features(n, m), self.phase)) % d
        return values[-shift:] + values[:-shift]

    def bounded_evaluate(self, x):
        if max(x[k] for k in self.axes) <= 20:
            return self.evaluate(x)

    def plans(self, s):
        size = sum(s.fields[k]["max"] for k in self.axes)
        d = s.fields[self.period]["max"]
        if size >= self.mod or d >= self.mod or d > 1000:
            return
        # Sum of cubes of divisors is at most zeta(3) times the cube.
        # At order q the DP keeps at most floor((q-1)/2) rows.
        cells = 2 * (size + 1) + d * (d // 2 + 10)
        yield Plan(
            "cyclic-binomial",
            "O(N+M+D³)",
            6 * size + d**3 + 16 * d * d,
            cells,
            4 * cells + 64 * d + 65536,
            "modint",
            (
                "the histogram is a cyclic projection of a Gaussian binomial",
                "the step is positive and the phase is a bounded quadratic integer polynomial",
            ),
        )

    def cpp(self, plan):
        from pathlib import Path
        from string import Template

        shift = linear_cpp(self.phase, ("1", "n", "m", "(n*m)", "(n*(n-1)/2)", "(m*(m-1)/2)"))
        return Template(Path(__file__).with_suffix(".cpp.in").read_text()).substitute(
            MOD=self.mod, N=self.axes[0], M=self.axes[1], D=self.period, SHIFT=shift, STEP=self.step
        )


def rotations(y, base):
    return [k for k in range(len(y)) if y == base[-k:] + base[:-k]]


def infer_cyclic(s, oracle, log):
    if (
        s.kind != "vector"
        or len(s.fields) != 3
        or s.domain.cases
        or s.domain.constraints
        or set(s.output) - {"type", "length", "modulus", "line"}
        or "modulus" not in s.output
        or any(
            f["type"] not in ("int", "int64")
            or f["min"] != 1
            or s.small_bounds(k)[0] != 1
            or s.small_bounds(k)[1] > 32
            for k, f in s.fields.items()
        )
    ):
        return []
    d = s.output["length"]
    if d not in s.fields:
        return []
    a, b = [k for k in s.fields if k != d]
    p = s.output["modulus"]
    periods = [q for q in (7, 11, 13, 17, 19, 23, 29, 31) if q <= s.small_bounds(d)[1]]
    if not periods or not prime(p) or p <= 31 or min(s.small_bounds(k)[1] for k in (a, b)) < 4:
        return []
    # Two bins in the unit square identify the step up to reflection.
    # Reversing the step only changes the phase by a multiple of N*M.
    q = periods[-1]
    unit = oracle.ask({a: 1, b: 1, d: q})
    if sum(unit) != 2 or unit.count(1) != 2:
        return []
    u, v = [i for i, y in enumerate(unit) if y]
    step = min(v - u, q + u - v)
    equations = []
    for n, m in product(range(1, 4), repeat=2):
        y = oracle.ask({a: n, b: m, d: q})
        shifts = rotations(y, rectangle(n, m, q, step, p))
        if len(shifts) != 1:
            return []
        equations.append([*features(n, m), shifts[0]])
    coeff = solve_mod(equations, q)
    if not coeff:
        return []
    # Only accept a unique integer in the declared search interval.
    phase = []
    for t in coeff:
        candidates = [v for v in range(-3, 4) if v % q == t]
        if len(candidates) != 1:
            return []
        phase.append(candidates[0])
    model = CyclicBinomial((a, b), d, step, tuple(phase), p)
    # Varying the period distinguishes an aliased step or offset.
    for i, j, l in ((4, 3, 1), (3, 4, 2), (4, 4, 4), (2, 4, 5), (4, 1, 6)):
        x = {a: i, b: j, d: l}
        if model.evaluate(x) != oracle.ask(x):
            return []
    if consistent(s, oracle, [model]):
        log("identify", model=model.describe(), probes=14)
        return [model]
    return []
