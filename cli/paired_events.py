"""Discover parity constraints on ordered pairs of events and minimize polarity switches."""

from dataclasses import asdict, dataclass, replace
from itertools import permutations, product
from pathlib import Path

from identify import consistent, valid_probe
from indexed import Plan


@dataclass(frozen=True)
class PairedEvents:
    array: str
    base: int
    reverse: bool
    descending: bool
    inner: int
    outer: int
    crossing: int
    price: int = 1
    conflict: int = -1

    def describe(self):
        return dict(topology="paired events", operator="noncrossing parity components", **asdict(self))

    def switches(self, word):
        # Build all relations literally. Each open interval represents an
        # item whose first event has occurred but whose second event has not.
        n = len(word)
        p = [v - self.base for v in (reversed(word) if self.reverse else word)]
        order = []
        graph = [[] for _ in range(2 * n)]

        def tie(a, b, parity):
            if parity >= 0:
                graph[a].append((b, parity))
                graph[b].append((a, parity))

        live = []
        j = 0
        for v in range(n - 1, -1, -1) if self.descending else range(n):
            while v not in live:
                live.append(p[j])
                order.append(p[j])
                j += 1
            at = live.index(v)
            order.append(v + n)
            tie(v, v + n, self.inner if at else self.outer)
            for other in live[at + 1 :]:
                tie(v + n, other, self.crossing)
            live.pop(at)
        label = {}
        total = last = 0
        for i in order:
            if i not in label:
                stack = [(i, last)]
                while stack:
                    u, c = stack.pop()
                    if u in label:
                        if label[u] != c:
                            return None
                    else:
                        label[u] = c
                        stack.extend((v, c ^ w) for v, w in graph[u])
            total += label[i] != last
            last = label[i]
        return total

    def evaluate(self, x):
        cost = self.switches(x[self.array])
        return self.conflict if cost is None else self.price * cost

    def bounded_evaluate(self, x):
        if len(x[self.array]) <= 100:
            return self.evaluate(x)

    def plans(self, s):
        n = s.fields[s.fields[self.array]["length"]]["max"]
        if (
            n >= 1 << 27
            or 2 * n * self.price >= 1 << (31 if s.kind == "int" else 62)
            or self.conflict <= -(1 << 62)
        ):
            return
        yield Plan(
            "paired-events",
            "O(N log(N+1))",
            n * (20 + 24 * n.bit_length()),
            18 * n,
            s.input_bytes() + 224 * n + 65536,
            "int64",
            ("earliest second event", "nested or crossing endpoint relation", "constant switch cost"),
        )

    def cpp(self, plan):
        text = Path(__file__).with_name("paired_events.cpp.in").read_text()
        subst = {
            "@ARRAY": self.array,
            "@BASE": str(self.base),
            "@IDX": "n-1-i" if self.reverse else "i",
            "@KEY": "n-1-v" if self.descending else "v",
            "@INNER": str(self.inner),
            "@OUTER": str(self.outer),
            "@CROSS": str(self.crossing),
            "@CONFLICT": str(self.conflict),
            "@PRICE": str(self.price),
        }
        for k, v in subst.items():
            text = text.replace(k, v)
        return text


def infer_events(s, oracle, log):
    if s.kind not in ("int", "int64") or len(s.fields) != 2:
        return []
    rules = [r for r in s.domain.constraints if r["kind"] != "sum"]
    if len(rules) != 1 or rules[0]["kind"] != "permutation":
        return []
    a, base = rules[0]["array"], rules[0]["base"]
    n = s.fields[a]["length"]
    lo, hi = s.small_bounds(n)
    if lo > 2 or not 5 <= hi <= 20:
        return []

    def example(p):
        return {n: len(p), a: list(p)}

    def words(k):
        return permutations(range(base, k + base))

    costs = []
    for k in (2, 3):
        for p in words(k):
            x = example(p)
            if not valid_probe(s, x):
                return []
            costs.append(oracle.ask(x))
    if max(costs) <= 0 or min(costs) != 0:
        return []
    price = min(c for c in costs if c > 0)
    models = [
        PairedEvents(a, base, *rules, price)
        for rules in product((False, True), (False, True), (0, 1), (-1, 0, 1), (0, 1))
    ]
    live = consistent(s, oracle, models)
    if not live:
        return []
    # A contradictory cycle exposes the failure value independently of
    # the switch cost. Do not extrapolate the value of an unseen conflict.
    seen_conflict = None
    for k in (4, 5, 6):
        if k > hi:
            break
        for p in words(k):
            predictions = [m.switches(p) for m in live]
            if len(set(predictions)) == 1 and (predictions[0] is not None or seen_conflict is not None):
                continue
            y = oracle.ask(example(p))
            if y < 0:
                if seen_conflict is not None and seen_conflict != y:
                    return []
                seen_conflict = y
            live = [
                m
                for m, t in zip(live, predictions, strict=True)
                if (t is None and y < 0) or (t is not None and price * t == y)
            ]
            if not live:
                return []
            if len(live) == 1 and seen_conflict is not None:
                model = replace(live[0], conflict=seen_conflict)
                if consistent(s, oracle, [model]):
                    log("paired-events", **model.describe())
                    return [model]
                return []
    return []
