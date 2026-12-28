"""Minimize adjacent swaps into a word accepted by a one-counter constraint."""

import json
from dataclasses import asdict, dataclass
from functools import cache
from pathlib import Path
from string import Template

from history import matches_observations
from indexed import Plan


@dataclass(frozen=True)
class CounterOrder:
    field: str
    add: str
    remove: str
    guarded: str
    price: int

    def describe(self):
        return dict(topology="stable interleaving", operator="counter with guarded reads", **asdict(self))

    def evaluate(self, x):
        # Independent interpreter: choose an arbitrary remaining position.
        word = x[self.field]

        @cache
        def cost(mask, height):
            if not mask:
                return 0
            best = len(word) ** 2
            rest = mask
            rank = 0
            while rest:
                bit = rest & -rest
                t = word[bit.bit_length() - 1]
                if height or (t != self.remove and t not in self.guarded):
                    best = min(best, rank + cost(mask ^ bit, height + (t == self.add) - (t == self.remove)))
                rest -= bit
                rank += 1
            return best

        return self.price * cost((1 << len(word)) - 1, 0)

    def bounded_evaluate(self, x):
        if len(x[self.field]) <= 14:
            return self.evaluate(x)

    def plans(self, s):
        n = s.fields[s.fields[self.field]["length"]]["max"]
        # m matched pairs, n-2m neutral symbols.
        states = 2 * ((n + 3) ** 2 // 8)
        cap = 1 << (31 if s.kind == "int" else 63)
        if n * n < 1 << 31 and self.price * n * (n - 1) // 2 < cap:
            yield Plan(
                "counter-order",
                "O(N²)",
                18 * states + 20 * n,
                states + 12 * n,
                4 * states + 64 * n + 65536,
                "int64",
                (
                    "unit increments and decrements",
                    "neutral reads require height zero or higher, or strictly positive",
                    "one price per adjacent transposition",
                ),
            )

    def cpp(self, plan):
        return Template(Path(__file__).with_name("counter_order.cpp.in").read_text()).substitute(
            field=self.field,
            add=json.dumps(self.add),
            remove=json.dumps(self.remove),
            guarded=json.dumps(self.guarded),
            price=self.price,
        )


def infer_counter_order(s, oracle, log):
    if (
        s.kind not in ("int", "int64")
        or len(s.fields) != 2
        or s.domain.cases
        or len(s.domain.constraints) != 1
    ):
        return []
    rule = s.domain.constraints[0]
    key = rule["array"]
    n = s.fields[key]["length"]
    low, high = s.small_bounds(n)
    if low != 2 or not 5 <= high <= 14:
        return []

    def ask(word):
        return oracle.ask({n: len(word), key: word})

    a, b = rule["letters"]
    if ask(a + b) != 0:
        a, b = b, a
    price = ask(b + a)
    if ask(a + b) != 0 or price <= 0:
        return []
    guarded = ""
    for t in s.fields[key]["alphabet"]:
        if t in (a, b):
            continue
        cost = ask(t + a + b)
        if cost not in (0, price) or ask(a + t + b) != 0 or ask(a + b + t) != cost:
            return []
        if cost:
            guarded += t
    model = CounterOrder(key, a, b, guarded, price)
    for w in (b + b + a + a, b + a + b + a, a + b + b + a):
        if ask(w) != model.evaluate({key: w}):
            return []
    if not matches_observations(s, model, oracle):
        return []
    log("counter-order", **model.describe())
    return [model]
