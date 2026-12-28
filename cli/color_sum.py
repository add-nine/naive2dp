"""Infer a common symmetric pair factor, then eliminate low-degree vertices."""

from dataclasses import asdict, dataclass
from functools import cache
from random import Random

from identify import identify, valid_probe
from indexed import Plan
from linear_fit import solve_mod
from series_product import prime


@cache
def branch_limit(n, m):
    # Branch only on a simple graph of minimum degree >=3. If m<2n,
    # deleting an edge incident to a minimum-degree vertex exposes a
    # degree-two vertex; eliminating it removes at least one more edge.
    if min(n, m) < 4:
        return 1
    count = max(branch_limit(n - 1, m), branch_limit(n, m - 1))
    if 3 * n <= 2 * m <= n * (n - 1):
        loses = int(m < 2 * n)
        count = max(count, 1 + branch_limit(n - loses, m - 1 - loses) + branch_limit(n - 1, m - 1))
    return count


@dataclass(frozen=True)
class ColorSum:
    size: str
    count: str
    edges: str
    ends: tuple
    parameter: str
    mod: int
    colors: tuple
    equal: int
    different: int

    def describe(self):
        return dict(topology="graph", operator="color sum", **asdict(self))

    def evaluate(self, x):
        # Restricted growth strings enumerate equality patterns exactly once.
        n = x[self.size]
        k = (self.colors[0] * x[self.parameter] + self.colors[1]) % self.mod
        before = [[] for _ in range(n)]
        a, b = self.ends
        for e in x[self.edges]:
            before[e[b] - 1].append(e[a] - 1)
        row = [0] * n

        def visit(v, used):
            if v == n:
                return 1
            total = 0
            for i in range(used + 1):
                weight = k - used if i == used else 1
                for j in before[v]:
                    weight = weight * (self.equal if row[j] == i else self.different) % self.mod
                if weight:
                    row[v] = i
                    total += weight * visit(v + 1, max(used, i + 1))
            return total % self.mod

        return visit(0, 0)

    def bounded_evaluate(self, x):
        if x[self.size] <= 8:
            return self.evaluate(x)

    def plans(self, s):
        n, m = s.fields[self.size]["max"], s.fields[self.count]["max"]
        if n > 31 or m > 36:
            return
        nodes = branch_limit(n, m)
        yield Plan(
            "color-elimination",
            "O(2^M N²)",
            nodes * (4 * n + 32),
            (m + 1) * (n * n + n),
            s.input_bytes() + 16 * (m + 1) * (n * n + n) + 65536,
            "modint",
            (
                "all edges have the same weight on equal and unequal colors",
                "the number of colors is affine in the scalar parameter",
            ),
        )

    def cpp(self, plan):
        from pathlib import Path
        from string import Template

        return Template(Path(__file__).with_suffix(".cpp.in").read_text()).substitute(
            MOD=self.mod,
            N=self.size,
            K=self.parameter,
            A=self.colors[0],
            B=self.colors[1],
            E=self.edges,
            U=self.ends[0],
            V=self.ends[1],
            SAME=self.equal,
            DIFF=self.different,
        )


def infer_color_sum(s, oracle, seed, log):
    if s.kind != "modular" or s.domain.cases or len(s.fields) != 4:
        return []
    r = next(t for t in s.domain.constraints if t["kind"] == "simple")
    key, n = r["array"], r["vertices"]
    m = s.fields[key]["length"]
    rest = s.fields.keys() - {n, m, key}
    mod = s.output["modulus"]
    if len(rest) != 1 or not 3 <= mod < 1 << 31 or not prime(mod) or not 3 <= s.small_bounds(n)[1] <= 8:
        return []
    parameter = rest.pop()
    if s.fields[parameter]["type"] not in ("int", "int64") or len(s.fields[key]["element"]["fields"]) != 2:
        return []

    def point(size, k, pairs):
        return {n: size, parameter: k, m: len(pairs), key: [dict(zip(r["ends"], row)) for row in pairs]}

    lo, hi = s.small_bounds(parameter)
    vertex, edge = [], []
    for k in range(lo, min(lo + 4, hi + 1)):
        x, y = point(1, k, []), point(2, k, [(1, 2)])
        if not valid_probe(s, x) or not valid_probe(s, y):
            return []
        q = oracle.ask(x)
        vertex.append((k, 1, q))
        edge.append((q, q * (q - 1), oracle.ask(y)))
    colors, weights = solve_mod(vertex, mod), solve_mod(edge, mod)
    if not colors or not weights or weights[0] == weights[1]:
        return []
    candidate = ColorSum(n, m, key, tuple(r["ends"]), parameter, mod, tuple(colors), *weights)

    def probes():
        for k in range(lo, min(lo + 4, hi + 1)):
            for pairs in ([], [(1, 2)], [(1, 2), (1, 3)], [(1, 2), (2, 3), (1, 3)]):
                obj = point(3, k, pairs)
                if valid_probe(s, obj):
                    yield obj
        rng = Random(seed)
        for j in range(20):
            yield s.draw(rng, j + 2)

    return identify(s, oracle, [candidate], probes(), log)
