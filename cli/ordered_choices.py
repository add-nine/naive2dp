"""Derive a pair potential from pinned alternatives and eliminate repeated decisions."""

from dataclasses import asdict, dataclass
from itertools import combinations, permutations, product
from pathlib import Path
from random import Random

from choices import columns, make_rows, ref
from identify import identify
from indexed import Plan


def exchange_groups(w):
    """Check adjacent exchanges in the subsequence for each unordered pair.

    Outside the swapped interval both elements have the same total contribution.
    Check the two endpoints and the contribution of each intervening symbol.
    """
    alphabet = range(len(w))
    for a, b in combinations(alphabet, 2):
        for l, r in ((a, b), (b, a)):
            if w[l][r] <= w[r][l] and all(w[l][v] + w[v][r] <= w[r][v] + w[v][l] for v in alphabet):
                yield l, r
                break
        else:
            return


def mixed(w, groups):
    return tuple(tuple(w[a][c] - w[a][d] - w[b][c] + w[b][d] for c, d in groups) for a, b in groups)


def literal(values):
    if isinstance(values, tuple):
        return "{" + ", ".join(map(literal, values)) + "}"
    return str(values)


@dataclass(frozen=True)
class PairPotential:
    length: str
    fields: tuple
    single: tuple
    pair: tuple
    sign: int

    def describe(self):
        return {"topology": "binary choices", "operator": "ordered pair potential", **asdict(self)}

    def evaluate(self, x):
        lo = self.fields[0].minimum
        choices = [{c.value(x, i) - lo for c in self.fields} for i in range(x[self.length])]

        # Check the original objective without assuming exchanges are allowed.
        def visit(i, counts):
            if i == len(choices):
                return 0
            ans = None
            for v in choices[i]:
                fee = self.single[v] + sum(c * self.pair[u][v] for u, c in enumerate(counts))
                counts[v] += 1
                cost = fee + visit(i + 1, counts)
                counts[v] -= 1
                if ans is None or cost < ans:
                    ans = cost
            return ans

        return self.sign * visit(0, [0] * len(self.single))

    def bounded_evaluate(self, x):
        if x[self.length] <= 12:
            return self.evaluate(x)

    def decomposition(self):
        groups = tuple(exchange_groups(self.pair))
        m = len(self.single)
        if len(groups) != m * (m - 1) // 2:
            return
        groups += ((0, 0),) * (3 - len(groups))
        d = mixed(self.pair, groups)
        # For a fixed order of the three cuts each pair contributes a
        # bilinear term plus univariate terms. Accept chains and single edges.
        for a, b, c in permutations(range(3)):
            if d[a][c] and (d[a][b] or d[b][c]):
                return
        return groups, d

    def plans(self, s):
        n = s.fields[self.length]["max"]
        total = s.domain.total.get(self.length, n * (s.domain.cases or {}).get("max", 1))
        peak = max(abs(c) for row in (*self.pair, self.single) for c in row)
        if not self.decomposition() or 128 * n * n * peak >= 1 << 60 or n >= 1 << 26:
            return
        yield Plan(
            "choice-cuts",
            "O(N log N)",
            total * (100 + 36 * n.bit_length()),
            12 * n,
            s.input_bytes() + 112 * n + 65536,
            "int64",
            (
                "the cost is a sum of unary and ordered pair contributions",
                "the minimum or maximum ranges over independent choices at each position",
            ),
        )

    def cpp(self, plan):
        groups, d = self.decomposition()
        a, b = self.fields
        return (
            Path(__file__)
            .with_name("ordered_choices.cpp.in")
            .read_text()
            .replace("@N", self.length)
            .replace("@SIZE", str(len(self.single)))
            .replace("@FIRST", a.cpp())
            .replace("@SECOND", b.cpp())
            .replace("@LOW", str(a.minimum))
            .replace("@SIGN", str(self.sign))
            .replace("@GROUP", literal(groups))
            .replace("@D", literal(d))
            .replace("@SINGLE", literal(self.single))
            .replace("@PAIR", literal(self.pair))
        )


def infer_potential(s, oracle, seed, log):
    if s.kind != "int64" or s.missing is not None or s.output.get("modulus_field"):
        return []
    cols = columns(s)
    if len(cols) != 2 or any(r["kind"] != "sum" for r in s.domain.constraints):
        return []
    (n,) = s.lengths
    lo, hi = cols[0].minimum, cols[0].maximum
    l, h = s.small_bounds(n)
    if (
        set(s.fields) != {n, *(c.array for c in cols)}
        or l != 1
        or not 4 <= h <= 12
        or hi - lo not in (1, 2)
        or max(abs(lo), abs(hi)) >= 1 << 30
        or any(
            s.fields[c.array].keys() - {"type", "length", "element"}
            or (c.minimum, c.maximum) != (lo, hi)
            or s.small_bounds(ref(c)) != (lo, hi)
            for c in cols
        )
    ):
        return []

    def pin(*values):
        return oracle.ask({n: len(values), **make_rows(cols, [(v, v) for v in values])})

    # Pin one slot, then subtract its contribution from two pinned slots.
    symbols = range(lo, hi + 1)
    unary = tuple(pin(i) for i in symbols)
    table = tuple(tuple(pin(i, j) - unary[i - lo] - unary[j - lo] for j in symbols) for i in symbols)
    models = []
    for sign in (1, -1):
        m = PairPotential(
            n,
            cols,
            tuple(sign * v for v in unary),
            tuple(tuple(sign * v for v in row) for row in table),
            sign,
        )
        if any(m.plans(s)):
            models.append(m)
    if not models:
        return []

    def probes():
        rng = Random(seed)
        for a, b in product(symbols, repeat=2):
            if a != b:
                yield {n: 3, **make_rows(cols, [(a, b), (b, a), (a, a)])}
                yield {n: 3, **make_rows(cols, [(b, b), (a, b), (b, a)])}
        for i in range(20):
            yield s.draw(rng, i)

    return identify(s, oracle, models, probes(), log)
