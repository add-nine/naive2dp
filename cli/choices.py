"""Active learning of an additive control on finite, row-dependent actions."""

import random
from dataclasses import asdict, dataclass, field, replace
from itertools import product

from history import matches_observations
from indexed import Algebra, Column, Plan
from residual import Control, Unobservable, Unsupported, discover


def columns(schema, length=None):
    if length is None and len(schema.lengths) != 1:
        return ()
    out = []
    for name, spec in schema.fields.items():
        if spec["type"] != "array" or (length is not None and spec["length"] != length):
            continue
        item = spec["element"]
        for attr, col in item.get("fields", {"": item}).items():
            if col["type"] not in ("int", "int64"):
                return ()
            out.append(Column(name, attr, col["max"], col["min"]))
    return tuple(out)


def ref(col):
    return col.array + "[$i]" + ("." + col.attr if col.attr else "")


def make_rows(cols, rows):
    data = {col.array: [] for col in cols}
    for i, row in enumerate(rows):
        for c, v in zip(cols, row, strict=True):
            values = data[c.array]
            if c.attr:
                if len(values) == i:
                    values.append({})
                values[i][c.attr] = v
            else:
                values.append(v)
    return data


@dataclass(frozen=True)
class ChoiceScan:
    length: str
    actions: tuple[Column | None, ...]
    algebra: Algebra
    machine: Control
    bound: str = ""
    modulus: int = 0
    discovery: dict = field(default_factory=dict, compare=False)

    def describe(self):
        return {
            "topology": "scan",
            "learner": "history",
            "domain": "range" if self.bound else "scalar",
            "finite_states": len(self.machine.edges),
            "arity": len(self.actions),
            **asdict(self),
        }

    def evaluate(self, obj):
        limit = obj[self.bound] if self.bound else 0
        m = self.machine

        def merge(table, key, y):
            if self.algebra == Algebra.REACH:
                table[key] = 1
            elif self.algebra == Algebra.COUNT:
                y += table.get(key, 0)
                table[key] = y % self.modulus if self.modulus else y
            else:
                op = min if self.algebra == Algebra.MIN else max
                table[key] = op(table.get(key, y), y)

        dp = {(0, 0): 1 if self.bound else m.initial}
        for i in range(obj[self.length]):
            nxt = {}
            values = [c.value(obj, i) if c else 0 for c in self.actions]
            for (s, q), v in dp.items():
                for value, edge in zip(values, m.edges[q], strict=True):
                    if edge is None:
                        continue
                    j, cost = edge
                    if self.bound:
                        if s + value <= limit:
                            merge(nxt, (s + value, j), v)
                    else:
                        merge(nxt, (0, j), v + value + cost)
            dp = nxt
        answer = {}
        for (s, q), v in dp.items():
            if s == limit and m.final[q] is not None:
                merge(answer, s, v if self.bound else v + m.final[q])
        return answer.get(limit, 0 if self.bound else -1)

    def plans(self, schema):
        n = schema.fields[self.length]["max"]
        m = self.machine
        q = len(m.edges)
        deltas = [e[1] for row in m.edges for e in row if e]
        bits = 31 if schema.kind == "int" else 63
        width = 1
        if self.bound:
            width += schema.fields[self.bound]["max"]
            if (
                self.algebra == Algebra.COUNT
                and not self.modulus
                and (n >= bits or len(self.actions) ** n >= 1 << bits)
            ):
                return
        else:
            step = max(abs(v) for c in self.actions if c for v in (c.maximum, c.minimum))
            step += max(map(abs, deltas), default=0)
            terminal = max(abs(v) for v in m.final if v is not None)
            if abs(m.initial) + n * step + terminal >= (1 << bits) - 1:
                return
        yield Plan(
            "history-index" if self.bound else "history-score",
            "O(N (K+1) (q+edges))" if self.bound else "O(N (q+edges))",
            n * width * (q + len(deltas)),
            2 * q * width,
            16 * q * width,
            "int64",
            ("one action per row, with additive transition and terminal costs",),
        )

    def cpp(self, plan):
        m = self.machine
        op = "max" if self.algebra == Algebra.MAX else "min"
        zero = "0" if self.bound else ("LLONG_MIN" if op == "max" else "LLONG_MAX")
        limit = "x." + self.bound if self.bound else "0"
        labels = ", ".join(c.cpp() if c else "見送り" for c in self.actions)
        code = f"""Answer solve(const Input& x) {{
            // 各行で選べる操作は順に {labels}。
            constexpr long long missing={zero};
            const long long limit={limit};
            using Row=array<long long,{len(m.edges)}>;
            Row empty;
            empty.fill(missing);
            vector<Row> dp(limit+1,empty),next(dp);
            dp[0][0]={1 if self.bound else m.initial}LL;
            // 同じ状態に到達した履歴をまとめて次の行へ進める。
            for(long long i=0;i<x.{self.length};++i){{
                fill(next.begin(),next.end(),empty);
                for(long long s=0;s<=limit;++s){{
                    const Row& cur=dp[s];
        """

        def update(dest, value):
            if self.algebra == Algebra.REACH:
                return f"{dest}=1;"
            if self.algebra == Algebra.COUNT:
                mod = f"%{self.modulus}LL" if self.modulus else ""
                return f"{dest}=({dest}+{value}){mod};"
            return f"{dest}={op}({dest},{value});"

        for q, row in enumerate(m.edges):
            code += f"if(cur[{q}]!=missing){{\n"
            for c, edge in zip(self.actions, row, strict=True):
                if edge is None:
                    continue
                dest, delta = edge
                v = c.cpp() if c else "0"
                if self.bound:
                    code += f"if({v}<=limit-s)" + update(f"next[s+{v}][{dest}]", f"cur[{q}]")
                else:
                    code += update(f"next[0][{dest}]", f"cur[{q}]+{v}{delta:+d}LL")
            code += "}\n"
        code += " } dp.swap(next); } long long best=missing;\n"
        for q, cost in enumerate(m.final):
            if cost is not None:
                v = f"dp[limit][{q}]"
                code += f"if({v}!=missing)" + update("best", v if self.bound else f"{v}{cost:+d}LL")
        return code + ("return best;}\n" if self.bound else "return best==missing?-1:best;}\n")


def challenges(arity, upper, seed):
    rng = random.Random(seed)
    for n in range(1, min(upper, 14) + 1):
        if arity**n <= 64:
            yield from product(range(arity), repeat=n)
        else:
            for j in range(arity):
                yield (j,) * n
                yield tuple((j + i) % arity for i in range(n))
            for _ in range(6):
                yield tuple(rng.choices(range(arity), k=n))


def score_scales(schema, oracle, samples, n, cols, bounds):
    """Discard impossible additive scores before reconstructing a control."""
    scales = {
        False: min(hi - lo for lo, hi in bounds),
        True: min(min(-lo, hi) for lo, hi in bounds),
    }
    scales = {skip: min(10**6, scale) for skip, scale in scales.items() if scale >= 2}
    anchors = {}

    def check(obj, value):
        # At a fixed length every path keeps its fees and eligibility. Its
        # change lies between the sums of the row minima and maxima. Both
        # extrema over paths satisfy the same bounds. Skipping adds a zero.
        x, old = anchors.setdefault(obj[n], (obj, value))
        if x is obj or old == value == -1:  # A whole length may be unreachable.
            return
        lower = upper = optional_lower = optional_upper = 0
        for i in range(obj[n]):
            delta = [c.value(obj, i) - c.value(x, i) for c in cols]
            lo, hi = min(delta), max(delta)
            lower += lo
            upper += hi
            optional_lower += min(0, lo)
            optional_upper += max(0, hi)
        if not lower <= value - old <= upper:
            scales.pop(False, None)
        if not optional_lower <= value - old <= optional_upper:
            scales.pop(True, None)

    for obj, value in samples:
        if not scales:
            return {}
        check(obj, value)
    # Equal shifts give an exact identity when every row must be used.
    if scales:
        row = [lo for lo, _ in bounds]
        anchors.pop(1, None)
        for delta in (0, 2):
            obj = {n: 1, **make_rows(cols, [[v + delta for v in row]])}
            if schema.within_small(obj) and schema.domain.legal(obj):
                check(obj, oracle.ask(obj))
    return scales


def infer_choices(schema, oracle, samples, seed, log):
    cols = columns(schema)
    if len(cols) < 2 or schema.kind not in ("int", "int64", "modular", "bool"):
        return []
    n = next(iter(schema.lengths))
    extras = set(schema.fields) - {n} - {c.array for c in cols}
    if len(extras) > 1 or schema.graphs:
        return []
    k = next(iter(extras), "")
    if k and (
        schema.fields[k]["type"] not in ("int", "int64")
        or schema.fields[k]["min"] < 0
        or min(c.minimum for c in cols) < 0
    ):
        return []
    low, high = schema.small_bounds(n)
    if low > 1 or high < 2:
        return []
    bounds = [schema.small_bounds(ref(c)) for c in cols]
    if k:
        modes = [Algebra.COUNT] if schema.kind != "bool" else [Algebra.REACH]
        if schema.kind in ("int", "int64"):
            modes.append(Algebra.REACH)
    else:
        if schema.kind not in ("int", "int64"):
            return []
        modes = [Algebra.MAX, Algebra.MIN]
    scales = {False: 0} if k else score_scales(schema, oracle, samples, n, cols, bounds)
    for skip, scale in scales.items():
        actions = cols + ((None,) if skip else ())
        arity = len(actions)
        words = tuple(challenges(arity, high, seed))
        for mode in modes:
            direction = 1 if mode == Algebra.MAX else -1
            modulus = schema.output.get("modulus", 0)

            def probe(word, arity=arity, skip=skip, direction=direction, scale=scale):
                size = len(word)
                if not low <= size <= high:
                    raise Unobservable("unavailable length")
                if k:
                    # Every different word strictly increases the total.
                    a = max(1, max(lo for lo, _ in bounds))
                    kl, kh = schema.small_bounds(k)
                    if size:
                        a = max(a, (kl + size - 1) // size)
                    if not kl <= size * a <= kh or a + 1 > min(hi for _, hi in bounds):
                        raise Unobservable("no uniquely attainable sum")
                    rows = ([a + int(j != chosen) for j in range(arity)] for chosen in word)
                    y = oracle.ask({n: size, k: size * a, **make_rows(cols, rows)})
                    if y not in (0, 1):
                        raise Unsupported("not a single-path observation")
                    return 0 if y else None

                # A different action loses at least one unit of scale. The
                # residual is flat across scales only for the target word.
                def score(b):
                    rows = []
                    base = 0
                    for action in word:
                        if skip:
                            row = [direction * (b if action == j else -b) for j in range(len(cols))]
                        else:
                            row = [
                                (lo if direction == 1 else hi) + direction * b * (j == action)
                                for j, (lo, hi) in enumerate(bounds)
                            ]
                        rows.append(row)
                        if action < len(cols):
                            base += row[action]
                    return oracle.ask({n: size, **make_rows(cols, rows)}) - base

                first = score(scale)
                return first if first == score(scale // 2) else None

            def model(machine, actions=actions, mode=mode, modulus=modulus):
                return ChoiceScan(n, actions, mode, machine, k, modulus)

            def check(machine, ask, arity=arity):
                candidate = model(machine)
                for obj, y in samples:
                    if candidate.evaluate(obj) == y:
                        continue
                    if arity ** min(obj[n], 12) <= 1024:
                        for w in product(range(arity), repeat=obj[n]):
                            if machine.predict(w) != ask(w):
                                return w
                    raise Unsupported("aggregate mismatch")
                return None

            for empty in (0, None):

                def query(word, empty=empty):
                    if not word and (low or (k and schema.small_bounds(k)[0])):
                        return empty
                    return probe(word)

                try:
                    m, evidence = discover(query, words, check, signed=not k, arity=arity)
                except Unsupported as error:
                    log("choice", arity=arity, mode=mode, reason=str(error))
                    continue
                candidate = model(m)
                if matches_observations(schema, candidate, oracle):
                    evidence.update(
                        observation="unique sum" if k else "score separation", missing_empty=empty
                    )
                    log("choice", arity=arity, mode=mode, states=len(m.edges))
                    return [replace(candidate, discovery=evidence)]
    return []
