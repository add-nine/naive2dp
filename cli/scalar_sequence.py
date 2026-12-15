"""Scalar recurrences with a nonzero first legal index and an unused validation tail."""

from dataclasses import dataclass
from fractions import Fraction

from indexed import Plan
from recurrence import eliminate


def solve(samples, order, mod):
    equations = [[*samples[i - order : i], samples[i]] for i in range(order, len(samples))]
    if mod:
        pivots = eliminate(equations, order, mod)
        if not pivots or len(pivots) != order:
            return
        result = [0] * order
        for j, row in reversed(pivots.items()):
            result[j] = (row[-1] - sum(a * b for a, b in zip(row, result))) % mod
        return result
    rows = [list(map(Fraction, row)) for row in equations]
    for j in range(order):
        pivot = next((i for i in range(j, len(rows)) if rows[i][j]), None)
        if pivot is None:
            return
        rows[j], rows[pivot] = rows[pivot], rows[j]
        rows[j] = [a / rows[j][j] for a in rows[j]]
        for i, row in enumerate(rows):
            if i != j and row[j]:
                rows[i] = [a - row[j] * b for a, b in zip(row, rows[j])]
    if any(row[-1] for row in rows[order:]):
        return
    coeff = [row[-1] for row in rows[:order]]
    if all(x.denominator == 1 and abs(x) < 2**30 for x in coeff):
        return list(map(int, coeff))


@dataclass(frozen=True)
class Sequence:
    name: str
    start: int
    seeds: tuple
    weights: tuple
    mod: int

    def describe(self):
        return {
            "topology": "scalar recurrence",
            "start": self.start,
            "order": len(self.weights),
            "weights": self.weights,
            "initial": self.seeds,
            "modulus": self.mod,
        }

    def evaluate(self, obj):
        n = obj[self.name] - self.start
        d = list(self.seeds)
        if n < len(d):
            return d[n]
        for _ in range(len(d), n + 1):
            v = sum(a * b for a, b in zip(d, self.weights))
            d = d[1:] + [v % self.mod if self.mod else v]
        return d[-1]

    def plans(self, schema):
        n = schema.fields[self.name]["max"] - self.start
        d = len(self.seeds)
        yield Plan(
            "linear-sequence",
            "O(N × order)",
            (n + 1) * d,
            2 * d,
            16 * d + 256,
            "int128",
            ("all legal outputs fit the declared integer type",),
        )

    def cpp(self, plan):
        d = len(self.weights)

        def values(seq):
            return ", ".join("LLONG_MIN" if x == -(2**63) else f"{x}LL" for x in seq)

        reduce = f"%{self.mod}" if self.mod else ""
        return f"""
        Answer solve(const Input& x){{
            // 最小の有効な添字から始め、直近の {d} 項を循環させる。
            array<long long,{d}> row={{{values(self.seeds)}}};
            constexpr array<long long,{d}> weight={{{values(self.weights)}}};
            long long n=x.{self.name}-{self.start};
            for(long long i={d};i<=n;++i){{
                __int128 sum=0;
                for(int j=0;j<{d};++j)sum+=(__int128)row[(i+j)%{d}]*weight[j];
                row[i%{d}]=sum{reduce};
            }}
            return row[n%{d}];
        }}
        """


def infer_sequence(schema, oracle, log):
    if len(schema.fields) != 1 or schema.kind not in ("modular", "int", "int64"):
        return []
    name, spec = next(iter(schema.fields.items()))
    if spec["type"] not in ("int", "int64") or not 0 <= spec["min"] <= spec["max"] <= 500_000_000:
        return []
    lo, hi = schema.small_bounds(name)
    if lo != spec["min"] or hi - lo < 12:
        return []
    mod = schema.output.get("modulus")
    # Use a bounded prefix only. Even a finite declared range must have
    # observations that were never used to construct the coefficients.
    samples = [oracle.ask({name: i}) for i in range(lo, lo + min(40, (hi - lo) * 2 // 3))]
    if len(set(samples)) <= 1:
        return []
    for d in range(1, min(16, len(samples) // 2) + 1):
        oracle.budget.remaining()
        if not (coeff := solve(samples, d, mod)):
            continue
        model = Sequence(name, lo, tuple(samples[:d]), tuple(coeff), mod)
        if any(model.evaluate({name: lo + i}) != v for i, v in enumerate(samples)):
            continue
        for i in range(lo + len(samples), min(lo + len(samples) + 3, hi)):
            x = {name: i}
            if oracle.ask(x) != model.evaluate(x):
                return []
        for text in oracle.observed:
            x = schema.parse(text)
            if x[name] - lo > 512 or text in oracle.cache and oracle.cache[text] != model.evaluate(x):
                return []
        log("recurrence", order=d, terms=len(samples))
        return [model]
    return []
