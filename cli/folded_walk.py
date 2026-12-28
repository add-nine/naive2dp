"""Infer isolated impulse responses and their periodic sums over subsets of walls."""

from dataclasses import asdict, dataclass
from functools import lru_cache
from itertools import combinations, product
from math import isqrt
from pathlib import Path
from random import Random

from identify import consistent, valid_probe
from indexed import Plan
from linear_fit import ObservedSystem, back_substitute, solve_mod


@lru_cache(maxsize=256)
def support(n, stay):
    row = {0}
    for _ in range(n):
        row = ({v - 1 for v in row} ^ {v + 1 for v in row}) ^ (row if stay else set())
    return frozenset(row)


def responses(n, gaps, stay, terms):
    row = support(n, stay)
    for i, group in terms:
        if not group:
            yield int(gaps[i] in row)
        else:
            period = sum(gaps[j] for j in group)
            yield sum((v - gaps[i]) % period == 0 for v in row) % 2


def projections(size):
    for i in range(size):
        yield i, ()
    for r in range(2, size + 1):
        for group in combinations(range(size), r):
            # Opposite residues coincide for a symmetric walk.
            for i in group[:1] if r == 2 else group:
                yield i, group


@dataclass(frozen=True)
class FoldedWalk:
    length: str
    walls: tuple
    offsets: tuple
    stay: int
    constant: int
    terms: tuple

    def describe(self):
        return dict(topology="lattice paths", operator="cyclic impulse response", **asdict(self))

    def evaluate(self, x):
        gaps = tuple(x[a] + d for a, d in zip(self.walls, self.offsets, strict=True))
        return (self.constant + sum(responses(x[self.length], gaps, self.stay, self.terms))) % 2

    def bounded_evaluate(self, x):
        if x[self.length] <= 256:
            return self.evaluate(x)

    def plans(self, s):
        n = s.fields[self.length]["max"]
        if (
            n >= 1 << 31
            or sum(s.fields[k]["max"] + o for k, o in zip(self.walls, self.offsets, strict=True)) >= 1 << 61
        ):
            return
        limit = isqrt(2 * n) + 2
        work = sum(limit if group else 1 for _, group in self.terms)
        cases = s.domain.cases["max"] if s.domain.cases else 1
        yield Plan(
            "folded-walk",
            "O(T sqrt(N) log(N+1))",
            10 * work * n.bit_length() * cases,
            2 * limit,
            65536 + 4 * limit,
            "int64",
            ("symmetric nearest-neighbor impulse", "periods are sums of wall distances", "modulo two"),
        )

    def cpp(self, plan):
        params = ",".join(f"x.{a}+{o}LL" for a, o in zip(self.walls, self.offsets, strict=True))
        groups = {}
        for i, group in self.terms:
            groups.setdefault(group, []).append(i)
        body = []
        for group, indices in groups.items():
            if not group:
                body.extend(f"if(d[{i}]<=n)ans^=coeff(coeff,n,n+d[{i}]).first;" for i in indices)
                continue
            period = "+".join(f"d[{j}]" for j in group)
            body.append("ans^=fold(" + period + ",{" + ",".join(f"d[{i}]" for i in indices) + "});")
        return (
            Path(__file__)
            .with_name("folded_walk.cpp.in")
            .read_text()
            .replace("@LENGTH", self.length)
            .replace("@GAPS", params)
            .replace("@CONSTANT", str(self.constant))
            .replace("@STAY", str(self.stay))
            .replace("@BODY", "\n".join(body))
        )


def fit_walls(s, oracle, n, axes):
    lo, hi = s.small_bounds(n)
    cap = min(6, hi, *(s.small_bounds(a)[1] - 1 for a in axes))
    if lo > 1 or hi > 64 or cap < 4 or any(s.small_bounds(a)[0] > 1 for a in axes):
        return
    far = [cap + 1] * len(axes)

    def ask(t, values):
        return oracle.ask({n: t, **dict(zip(axes, values, strict=True))})

    constant = ask(1, far)
    if any(ask(t, far) != constant for t in range(2, cap + 1)):
        return
    offsets = []
    kernel = None
    for i, a in enumerate(axes):
        # Locate the moving front first. Its position fixes the origin of
        # each axis independently of all the other observation coordinates.
        first = s.small_bounds(a)[0]

        def isolated(t, v, i=i):
            row = far.copy()
            row[i] = v
            return constant ^ ask(t, row)

        last = next((v for v in range(cap, first - 1, -1) if isolated(cap, v)), None)
        if last is None or cap - last + first < 1:
            return
        offset = cap - last
        offsets.append(offset)
        if kernel is None:
            # The three positions just behind the front give a triangular
            # system. Probe only the entries that can contribute.
            d = first + offset + 1
            if d + 2 > cap:
                return
            equations = []
            for t in (d - 1, d, d + 1):
                values = [isolated(t, j - offset) if t >= j else 0 for j in (d - 1, d, d + 1)]
                equations.append([*values, isolated(t + 1, d - offset)])
            kernel = solve_mod(equations, 2)
            if not kernel or kernel[0] != 1 or kernel[-1] != 1:
                return
        for t in (first + offset, first + offset + 1, cap):
            if t > cap or isolated(t, first) != (first + offset in support(t, kernel[1])):
                return
    terms = tuple(projections(len(axes)))
    system = ObservedSystem(len(terms), 2)
    # Ask only for independent rows. Fitting the period combinations is
    # separate from the stencil already determined on the isolated faces.
    for t in range(1, cap + 1):
        for values in product(*(range(s.small_bounds(a)[0], t + 1) for a in axes)):
            gaps = tuple(v + d for v, d in zip(values, offsets, strict=True))
            features = list(responses(t, gaps, kernel[1], terms))
            if system.predict(features) is not None:
                continue
            system.add(features, ask(t, values) ^ constant, (t, values))
            if len(system.pivots) == len(terms):
                weights = back_substitute(system.pivots, 2)
                active = tuple(c for c, w in zip(terms, weights, strict=True) if w)
                if active:
                    return FoldedWalk(n, axes, tuple(offsets), kernel[1], constant, active)
                return


def infer_folded(s, oracle, seed, log):
    if (
        s.output.get("modulus") != 2
        or s.kind != "modular"
        or not 2 <= len(s.fields) <= 5
        or s.domain.constraints
        or s.missing is not None
        or any(spec["type"] not in ("int", "int64") or spec["min"] < 0 for spec in s.fields.values())
    ):
        return []
    models = []
    for n in s.fields:
        if s.fields[n]["min"] != 1:
            continue
        axes = tuple(a for a in s.fields if a != n)
        if m := fit_walls(s, oracle, n, axes):
            models.append(m)
    if not models:
        return []
    rng = Random(seed)
    for i in range(14):
        item = {k: rng.randint(a, min(hi, 9)) for k in s.fields for a, hi in [s.small_bounds(k)]}
        if valid_probe(s, item):
            oracle.ask(item)
    live = consistent(s, oracle, models)
    if len(live) == 1:
        log("folded-walk", **live[0].describe())
        return live
    return []
