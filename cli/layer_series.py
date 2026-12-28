"""Infer local edge polynomials and final size constraints for labelled distance layers."""

from dataclasses import asdict, dataclass
from functools import lru_cache
from itertools import product
from math import comb

from identify import consistent
from indexed import Plan


def multiply(a, b):
    c = [0] * (len(a) + len(b) - 1)
    for i, x in enumerate(a):
        for j, y in enumerate(b):
            c[i + j] += x * y
    return c


@lru_cache(maxsize=256)
def layer_kernel(p, q, inside, single):
    r = comb(q, 2)
    row = [comb(r, j) for j in range(r + 1)] if inside else [1]
    parent = [p] if single else [comb(p, j) for j in range(1, p + 1)]
    for _ in range(q):
        row = multiply(row, parent)
    return row


@lru_cache(maxsize=64)
def spectra(n, inside, single):
    # Columns are complete size profiles; each row is indexed by the
    # number of extra edges beyond a spanning tree.
    table = [[0] * (comb(n - 1, 2) + 1) for _ in range(n)]

    def walk(left, p, even, parity, row):
        if not left:
            for i, v in enumerate(row):
                table[even][i] += v
            return
        for q in range(1, left + 1):
            nxt = multiply(row, layer_kernel(p, q, inside, single))
            walk(left - q, q, even + parity * q, 1 - parity, [v * comb(left, q) for v in nxt])

    walk(n - 1, 1, 1, 0, [1])
    return table


def project(table, mask, mod):
    return [sum(y for i, y in enumerate(column) if mask >> i & 1) % mod for column in zip(*table)]


def features(a, b):
    return (a, b, a - b, abs(a - b))


def separators(top, observed):
    # Fit a single interval boundary from both positive and negative
    # examples. Merge predicates equal on the entire declared domain.
    options = {}
    for f in range(4):
        xs = {features(a, n - a)[f] for n in observed for a in range(1, n)}
        for c in sorted(xs):
            for op in ("==", "<=", ">="):
                if op == "<=" and c == max(xs) or op == ">=" and c == min(xs):
                    continue
                masks = [0, 0]
                for n in range(2, top + 1):
                    mask = 0
                    for a in range(1, n):
                        x = features(a, n - a)[f]
                        if x == c if op == "==" else x <= c if op == "<=" else x >= c:
                            mask |= 1 << a
                    if n in observed and mask not in observed[n]:
                        break
                    masks.append(mask)
                else:
                    options.setdefault(tuple(masks), (f, op, c))
    return options


@dataclass(frozen=True)
class LayerSeries:
    size: str
    mod: int | str
    inside: bool
    single: bool
    condition: tuple

    def describe(self):
        return dict(topology="labelled layers", operator="edge series", **asdict(self))

    def allowed(self, n):
        f, op, c = self.condition
        for i in range(1, n):
            x = features(i, n - i)[f]
            if x == c if op == "==" else x <= c if op == "<=" else x >= c:
                yield i

    def evaluate(self, x):
        n = x[self.size]
        mask = sum(1 << i for i in self.allowed(n))
        mod = self.mod if type(self.mod) is int else x[self.mod]
        return project(spectra(n, self.inside, self.single), mask, mod)

    def bounded_evaluate(self, x):
        if x[self.size] <= 9:
            return self.evaluate(x)

    def plans(self, s):
        top = s.fields[self.size]["max"]
        ops = cells = 0
        for n in range(2, top + 1):
            target = list(self.allowed(n))
            if not target:
                continue
            work = space = 0
            for a in range(1, max(target) + 1):
                for b in range(n - min(target) + 1):
                    if not any(a <= k <= n - b for k in target):
                        continue
                    length = comb(a + b - 1, 2) + 1
                    space += length * (a + b)
                    for p in range(1, max(a, b) + 1):
                        for q in range(1, n - a - b + 1):
                            width = (
                                (comb(q, 2) if self.inside else 0) + (0 if self.single else (p - 1) * q) + 1
                            )
                            if p <= a and any(a <= k <= n - b - q for k in target):
                                work += length * width
                            if p <= b and any(a + q <= k <= n - b for k in target):
                                work += length * width
            ops = max(ops, 2 * work + 8 * space + 4 * n**4)
            cells = max(cells, space + 2 * n**3)
        yield Plan(
            "layer-series",
            "O(N^8)",
            ops,
            cells,
            16 * cells + 128 * (top + 1) ** 3 + 65536,
            "int128",
            (
                "labelled undirected connected simple graphs, one distinguished root",
                "edges occur only within or between consecutive distance layers",
                "the final predicate compares the two parity class sizes",
            ),
        )

    def cpp(self, plan):
        from pathlib import Path
        from string import Template

        f, op, c = self.condition
        return Template(Path(__file__).with_suffix(".cpp.in").read_text()).substitute(
            N=self.size,
            P=str(self.mod) if type(self.mod) is int else "x." + self.mod,
            INSIDE=str(self.inside).lower(),
            SINGLE=str(self.single).lower(),
            CONDITION=("a", "b", "a-b", "abs(a-b)")[f] + op + str(c),
        )


def infer_layer_series(s, oracle, log):
    n = s.output["length"]
    mod = s.output.get("modulus_field") or s.output.get("modulus")
    if (
        s.output.get("pair_shift") != -1
        or s.output.get("offset") != 1
        or s.domain.constraints
        or s.domain.cases
        or s.fields[n]["min"] != 2
        or s.fields[n]["max"] > 32
        or not mod
    ):
        return []
    if type(mod) is int:
        if set(s.fields) != {n} or not 2 <= mod < 2**31:
            return []
    elif set(s.fields) != {n, mod} or mod == n or s.fields[mod]["max"] >= 2**31:
        return []
    lo, hi = s.small_bounds(n)
    if lo != 2 or not 5 <= hi <= 9:
        return []
    param = {} if type(mod) is int else {mod: s.small_bounds(mod)[1]}
    p = mod if type(mod) is int else param[mod]
    options = {key: {} for key in product((True, False), repeat=2)}
    for v in range(2, min(6, hi) + 1):
        y = oracle.ask({n: v, **param})
        for key in list(options):
            table = spectra(v, *key)
            masks = {m for m in range(0, 1 << v, 2) if project(table, m, p) == y}
            if masks:
                options[key][v] = masks
            else:
                del options[key]
        if not options:
            return []
    models = [
        LayerSeries(n, mod, *key, cond)
        for key, hits in options.items()
        for cond in separators(s.fields[n]["max"], hits).values()
    ]
    live = consistent(s, oracle, models)
    if len(live) != 1:
        return []
    log("identify", model=live[0].describe(), probes=min(hi, 6) - 1)
    return live
