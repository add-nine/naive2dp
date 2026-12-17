"""Derive an additive path problem and a dominance order from weighted pair probes."""

from dataclasses import asdict, dataclass
from itertools import combinations, product
from math import gcd
from pathlib import Path
from random import Random

from choices import columns, make_rows, ref
from history import matches_observations
from indexed import Column, Plan
from linear_fit import linear_cpp
from residual import Unsupported


def dot(w, x):
    return sum(a * b for a, b in zip(w, x, strict=True))


@dataclass(frozen=True)
class Dominance:
    length: str
    value: Column
    coords: tuple[Column, ...]
    axes: tuple
    ordered: bool
    ties: bool

    def describe(self):
        return {
            "operator": "weighted-dominance",
            "topology": "ordered" if self.ordered else "partial order",
            **asdict(self),
        }

    def evaluate(self, obj):
        points = []
        for i in range(obj[self.length]):
            row = tuple(c.value(obj, i) for c in self.coords)
            key = tuple(dot(w, row) for w in self.axes)
            if min(key) >= 0:
                points.append((key, self.value.value(obj, i)))
        if not self.ordered:
            points.sort()
        past = []
        for key, w in points:
            best = max(
                (
                    score
                    for p, score in past
                    if (p != key or self.ties) and all(a <= b for a, b in zip(p, key, strict=True))
                ),
                default=0,
            )
            past.append((key, best + w))
        return max((score for _, score in past), default=0)

    def plans(self, schema):
        n = schema.fields[self.length]["max"]
        if n >= 2**28 or n * self.value.maximum >= 2 ** (31 if schema.kind == "int" else 63):
            return
        if any(
            sum(abs(a) * max(abs(c.minimum), abs(c.maximum)) for a, c in zip(axis, self.coords, strict=True))
            >= 2**62
            for axis in self.axes
        ):
            return
        d = len(self.axes)
        if d + int(self.ordered) > 3:
            return
        lg = n.bit_length()
        outer = lg if d + int(self.ordered) == 3 else 1
        cells = n * outer
        yield Plan(
            "dominance",
            "O(N log² N)" if outer > 1 else "O(N log N)",
            n * (20 + lg * (4 + 6 * outer)),
            cells * 5 + n * 8,
            schema.input_bytes() + 48 * cells + 192 * n + 65536,
        )

    def cpp(self, plan):
        terms = [f"1LL*{c.cpp()}" for c in self.coords]
        expressions = [linear_cpp(axis, terms) for axis in self.axes]
        if not self.ordered:
            expressions = [expressions[0]] + ["0LL"] * (3 - len(expressions)) + expressions[1:]
        else:
            expressions = ["0LL"] * (3 - len(expressions)) + expressions
        source = Path(__file__).with_suffix(".cpp.in").read_text()
        if self.ordered and not self.ties:
            read = "max(query(j-1,z,false),query(j,z,true))"
        else:
            read = "query(j,z,false)"
        return (
            source.replace("@N", self.length)
            .replace("@V", self.value.cpp())
            .replace("@KEY", ", ".join(expressions))
            .replace("@SORT", "" if self.ordered else "sort(events.begin(),events.end());")
            .replace(
                "@MERGE",
                ""
                if self.ordered or self.ties
                else """
                // 同一点どうしでは遷移できないので、得点が最大のものだけ残す。
                if(i+1<ssize(events)&&events[i].key==events[i+1].key)continue;""",
            )
            .replace("@QUERY", read)
        )


def directions(d, radius):
    vectors = (w for w in product(range(-radius, radius + 1), repeat=d) if gcd(*w) == 1)
    return sorted(vectors, key=lambda w: sum(map(abs, w)))


def facets(positive, negative, d):
    # Each halfspace must keep every positive. Select a small cover
    # of negatives with the halfspaces that remain.
    candidates = {}
    for axis in directions(d, 2):
        if all(dot(axis, p) >= 0 for p in positive):
            mask = sum(1 << i for i, p in enumerate(negative) if dot(axis, p) < 0)
            if mask:
                candidates.setdefault(mask, axis)
    all_bad = (1 << len(negative)) - 1
    for k in range(1, 4):
        for group in combinations(candidates, k):
            cover = 0
            for mask in group:
                cover |= mask
            if cover == all_bad:
                yield tuple(candidates[mask] for mask in group)
                return


def recover(schema, oracle, n, reward, coords, rng):
    bounds = [schema.small_bounds(ref(c)) for c in coords]
    lo, hi = schema.small_bounds(ref(reward))
    w = max(lo, 1)
    if hi <= w or min(h - l for l, h in bounds) < 4:
        return
    d = len(coords)
    cols = (*coords, reward)

    def ask(*rows):
        return oracle.ask({n: len(rows), **make_rows(cols, rows)})

    def visible(point):
        v = ask((*point, w))
        if v not in (0, w):
            raise Unsupported("not an isolated reward")
        if v and ask((*point, w + 1)) != w + 1:
            raise Unsupported("wrong reward coordinate")
        return bool(v)

    # Find an interior point so that the starting boundary does not
    # censor the observation of a transition between two points.
    small = tuple(l + 2 for l, h in bounds)
    large = tuple(min(h - 2, l + 14) for l, h in bounds)
    corners = tuple(product((-2, 2), repeat=d))

    def shift(x, v):
        return tuple(a + b for a, b in zip(x, v, strict=True))

    for base in dict.fromkeys([small, *[small[:i] + (large[i],) + small[i + 1 :] for i in range(d)], large]):
        if visible(base) and all(visible(shift(base, delta)) for delta in corners):
            break
    else:
        return
    edges = {}
    for v in product(range(-2, 3), repeat=d):
        val = ask((*base, w), (*shift(base, v), w + 1))
        if val not in (w + 1, 2 * w + 1):
            return
        edges[v] = val == 2 * w + 1
    ties = edges.pop((0,) * d)
    if not any(edges.values()) or all(edges.values()):
        return
    ordered = any(t != edges[tuple(-u for u in v)] for v, t in edges.items())
    origin = {}
    for _ in range(24):
        point = tuple(rng.randint(l, min(l + 6, h)) for l, h in bounds)
        origin[point] = visible(point)
    # A two-point optimum loses direction if the caller can permute
    # the events. Orient comparable pairs and check from the origin too.
    seen = set()
    for sweep in [()] if ordered else directions(d, 1):
        if sweep and any(ok and not dot(sweep, v) for v, ok in edges.items()):
            continue
        yes, no = [], []
        for point, ok in origin.items():
            (yes if ok else no).append(point)
        for v, ok in edges.items():
            (yes if ok and (not sweep or dot(sweep, v) > 0) else no).append(v)
        for axes in facets(yes, no, d):
            if axes not in seen:
                seen.add(axes)
                yield Dominance(n, reward, coords, axes, ordered, ties)


def infer_dominance(schema, oracle, seed, log):
    if schema.kind not in ("int", "int64") or len(schema.lengths) != 1 or schema.domain.constraints:
        return []
    n = next(iter(schema.lengths))
    lo, hi = schema.small_bounds(n)
    cols = columns(schema)
    if lo > 1 or hi < 4 or not 2 <= len(cols) <= 4 or any(c.minimum < 0 for c in cols):
        return []
    arrays = {c.array for c in cols}
    if set(schema.fields) != {n, *arrays} or any(schema.fields[k].get("offset") for k in arrays):
        return []
    rng = Random(seed ^ 0x2F0B)
    for reward in cols:
        coords = tuple(c for c in cols if c != reward)
        try:
            for model in recover(schema, oracle, n, reward, coords, rng):
                if next(model.plans(schema), None) is None:
                    continue
                if not matches_observations(schema, model, oracle):
                    continue
                for j in range(28):
                    rows = [
                        [
                            rng.randint(l, min(l + 7, h))
                            for l, h in (schema.small_bounds(ref(c)) for c in cols)
                        ]
                        for _ in range(rng.randint(3, min(8, hi)))
                    ]
                    if j % 3 == 0:
                        rows[1] = rows[0]
                    x = {n: len(rows), **make_rows(cols, rows)}
                    if oracle.ask(x) != model.evaluate(x):
                        break
                else:
                    log("dominance", axes=model.axes, ordered=model.ordered)
                    return [model]
        except Unsupported:
            continue
    return []
