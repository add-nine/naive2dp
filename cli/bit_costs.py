"""Identify an integer step and independent toggles. Eliminate vertices one bit at a time."""

from dataclasses import asdict, dataclass
from heapq import heappop, heappush
from pathlib import Path
from random import Random
from string import Template

from history import matches_observations
from indexed import Plan


@dataclass(frozen=True)
class BitCosts:
    source: str
    target: str
    price: str
    moves: str
    mask: str
    cost: str
    missing: int
    step: tuple
    toggle: tuple
    bits: int

    def describe(self):
        return {"topology": "integer line with commuting toggles", **asdict(self)}

    def evaluate(self, x):
        # No shortest path can leave the smallest enclosing binary block:
        # the only edge to a later block is a one-way increment.
        lo, hi = x[self.source], x[self.target]
        a, b = self.step
        step = a * x[self.price] + b
        c, d = self.toggle
        moves = [(r[self.mask], c * r[self.cost] + d) for r in x[self.moves]]
        limit = 1 << max(lo, hi, *(k for k, _ in moves)).bit_length()
        costs = {lo: 0}
        queue = [(0, lo)]
        while queue:
            cost, v = heappop(queue)
            if v == hi:
                return cost
            if costs[v] != cost:
                continue
            options = [(v ^ m, t) for m, t in moves]
            if v + 1 < limit:
                options.append((v + 1, step))
            for u, t in options:
                new = cost + t
                if u not in costs or costs[u] > new:
                    costs[u] = new
                    heappush(queue, (new, u))
        return self.missing

    def bounded_evaluate(self, x):
        if max(x[self.source], x[self.target], *(r[self.mask] for r in x[self.moves])) < 1024:
            return self.evaluate(x)

    def plans(self, s):
        count = s.fields[s.fields[self.moves]["length"]]["max"]
        if count > 12:
            return
        a, b = self.step
        c, d = self.toggle
        step = a * s.fields[self.price]["max"] + b
        cost = c * s.fields[self.moves]["element"]["fields"][self.cost]["max"] + d
        # The highest available toggle can take a point back to the
        # lower half. A second toggle after advancing hits any low target.
        if ((1 << self.bits) - 1) * step + 2 * cost >= 1 << 61 or max(a, b, c, d) >= 1 << 61:
            return
        n = 1 << count
        yield Plan(
            "toggle-paths",
            "O(bits × 4^N)",
            self.bits * (12 * n * n + 20 * n),
            13 * n,
            120 * n + 65536,
            "int64",
            (
                "nonnegative affine costs",
                "unit step and independent XOR moves",
                "any reachable pair needs at most two toggles on some feasible path",
            ),
        )

    def cpp(self, plan):
        return Template(Path(__file__).with_name("bit_costs.cpp.in").read_text()).substitute(
            **{k: v for k, v in asdict(self).items() if not isinstance(v, tuple)},
            a=self.step[0],
            b=self.step[1],
            c=self.toggle[0],
            d=self.toggle[1],
        )


def infer_bit_costs(s, oracle, seed, log):
    if len(s.fields) != 5 or s.domain.constraints or s.domain.cases or s.shifted:
        return []
    n = next(iter(s.lengths))
    arrays = [k for k, f in s.fields.items() if f["type"] == "array"]
    if len(arrays) != 1 or s.small_bounds(n)[0] != 1 or s.fields[n]["max"] > 12:
        return []
    key = arrays[0]
    cols = s.fields[key]["element"].get("fields", {})
    fields = {k: f for k, f in s.fields.items() if k not in (key, n)}
    if len(cols) != 2 or any(
        f["type"] not in ("int", "int64") or f["min"] != 0 for f in (*cols.values(), *fields.values())
    ):
        return []
    for mask, f in cols.items():
        limit = f["max"]
        endpoints = [k for k, t in fields.items() if t["max"] == limit]
        if len(endpoints) != 2 or limit < 15 or limit & (limit + 1):
            continue
        cost = next(k for k in cols if k != mask)
        price = next(k for k in fields if k not in endpoints)
        probes = [s.small_bounds(k) for k in (*fields, key + "[$i]." + mask, key + "[$i]." + cost)]
        if any(l != 0 or h < 2 or h > 1023 for l, h in probes):
            continue
        for source, target in (endpoints, endpoints[::-1]):

            def ask(
                start, end, a, m, c, source=source, target=target, key=key, price=price, mask=mask, cost=cost
            ):
                return oracle.ask({n: 1, source: start, target: end, price: a, key: [{mask: m, cost: c}]})

            missing = ask(1, 0, 1, 0, 1)
            if missing >= 0 or ask(0, 0, 1, 0, 1) != 0:
                continue
            b = ask(0, 1, 0, 0, 0)
            a = ask(0, 1, 1, 0, 0) - b
            d = ask(1, 0, 0, 1, 0)
            c = ask(1, 0, 0, 1, 1) - d
            if min(a, b, c, d) < 0 or not (a or c):
                continue
            model = BitCosts(
                source, target, price, key, mask, cost, missing, (a, b), (c, d), limit.bit_length()
            )
            rng = Random(seed ^ 0x3931)
            for i in range(30):
                obj = s.draw(rng, i)
                if model.evaluate(obj) != oracle.ask(obj):
                    break
            else:
                if matches_observations(s, model, oracle):
                    log("toggle-paths", **model.describe())
                    return [model]
    return []
