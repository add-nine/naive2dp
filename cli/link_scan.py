"""Infer the order of a chain and the interval of eligible predecessors jointly."""

from dataclasses import asdict, dataclass
from functools import lru_cache
from itertools import product
from random import Random

from chain_memory import infer_memory
from choices import columns, ref
from history import matches_observations
from identify import identify
from indexed import Plan


@dataclass(frozen=True)
class Bound:
    field: str = ""
    sign: int = 0
    offset: int = 0

    def get(self, x):
        return self.offset + (self.sign * x[self.field] if self.field else 0)

    def cpp(self):
        if not self.field:
            return str(self.offset)
        return (
            ("-" if self.sign < 0 else "")
            + f"(__int128)x.{self.field}"
            + (f"{self.offset:+}" if self.offset else "")
        )


@dataclass(frozen=True)
class KeyRelation:
    order: str
    reverse: bool
    columns: tuple
    matches: tuple

    def permits(self, a, b):
        mask = sum(1 << i for i, k in enumerate(self.columns) if a[k] == b[k])
        return self.matches[mask]

    def projections(self, mod):
        # For a union of joins, max is idempotent. For addition, obtain
        # exact signed multiplicities by inversion on the subset lattice.
        weights = list(self.matches)
        for i in range(len(self.columns)):
            for mask in range(len(weights)):
                if mask >> i & 1:
                    smaller = mask ^ (1 << i)
                    if mod:
                        weights[mask] -= weights[smaller]
                    elif self.matches[smaller]:
                        if not self.matches[mask]:
                            return ()
                        weights[mask] = 0
        return tuple(
            (tuple(k for i, k in enumerate(self.columns) if mask >> i & 1), w)
            for mask, w in enumerate(weights)
            if w
        )

    def cpp(self, mod):
        tables = []
        write = []
        read = []
        for index, (keys, weight) in enumerate(self.projections(mod)):
            key = "tuple{" + ", ".join(f"a[i].{k}" for k in keys) + "}"
            tables.append(f"map<decltype({key.replace('a[i].', 'a[0].')}),Value> table{index};")
            write.append(
                f"auto& row{index}=table{index}[{key.replace('a[i].', 'a[j].')}]; row{index}=join_values(row{index},dp[j]);"
            )
            item = f"table{index}[{key}]"
            read.append(f"v=join_values(v,{weight}*{item});" if weight != 1 else f"v=join_values(v,{item});")
        return (
            "".join(tables),
            f"""
            // 同順位の行を互いに参照させず、確定した行をキーごとに集約する。
            while(first<n && ready(order[first],i)){{
                int j=order[first++];
                {"".join(write)}
            }}
            Value v=0;
            {"".join(read)}
        """,
        )


def infer_keys(s, oracle, seed, log):
    # Two rows reveal an entire truth table of equality predicates. Larger
    # examples are reserved for testing whether these edges really compose.
    if s.kind != "vector" or s.output.get("offset") or s.domain.cases or s.domain.structural or s.shifted:
        return []
    cols = columns(s)
    n = s.output["length"]
    if (
        not 2 <= len(cols) <= 5
        or not all(c.attr and c.array == cols[0].array for c in cols)
        or n not in s.lengths
    ):
        return []
    if s.small_bounds(n)[0] != 1 or not 5 <= s.small_bounds(n)[1] <= 64:
        return []
    row = cols[0].array
    if any(k != row and f["type"] not in ("int", "int64") for k, f in s.fields.items()):
        return []
    base = {k: s.small_bounds(k)[1] for k in s.fields if k != row}
    start = {c.attr: s.small_bounds(ref(c))[0] for c in cols}
    if any(s.small_bounds(ref(c))[1] <= start[c.attr] for c in cols):
        return []

    def ask(rows):
        obj = {**base, n: len(rows), row: rows}
        if s.within_small(obj) and s.domain.legal(obj):
            return tuple(oracle.ask(obj))

    initial = ask([start])
    if initial not in ((0,), (1,)):
        return []
    bias = initial[0] - 1
    mod = s.output.get("modulus", 0)
    inc = (initial[0] + 1) % (mod or 3)
    codes = {(initial[0], inc): 1, (inc, initial[0]): -1, initial * 2: 0}

    def learn(order):
        other = tuple(k for k in start if k != order)
        directions = []
        for mask in range(1 << len(other)):
            changed = {k: start[k] + 1 for j, k in enumerate(other) if not mask >> j & 1}
            y = ask([start, {**start, order: start[order] + 1, **changed}])
            if y not in codes:
                return
            directions.append(codes[y])
        if len(set(directions) - {0}) != 1:
            return
        relation = KeyRelation(order, -1 in directions, other, tuple(map(abs, directions)))
        if relation.projections(mod):
            return Chain(row, True, Bound(offset=1), None, None, bias, mod, relation)

    models = [m for k in start if (m := learn(k))]

    def tests():
        rng = Random(seed)
        for i in range(24):
            size = min(s.small_bounds(n)[1], 3 + i % 5)
            m = models[i % len(models)]
            rows = [
                {
                    c.attr: rng.randint(
                        start[c.attr],
                        min(start[c.attr] + (4 if c.attr == m.keys.order else 1), s.small_bounds(ref(c))[1]),
                    )
                    for c in cols
                }
                for _ in range(size)
            ]
            x = {**base, n: size, row: rows}
            if s.within_small(x) and s.domain.legal(x):
                yield x

    return identify(s, oracle, models, tests(), log) if models else []


@dataclass(frozen=True)
class Chain:
    key: str
    by_value: bool
    gap: Bound
    lower: Bound | None
    upper: Bound | None
    bias: int
    mod: int
    keys: KeyRelation | None = None

    def describe(self):
        return {"topology": "ordered-chain", "operation": "sum" if self.mod else "max", **asdict(self)}

    def evaluate(self, x):
        # Explicit DAG, without relying on the streaming implementation.
        a = x[self.key]
        t, z = (a, range(len(a))) if self.by_value else (range(len(a)), a)
        if self.keys:
            t = [(-1 if self.keys.reverse else 1) * r[self.keys.order] for r in a]
        gap = self.gap.get(x)
        lo = self.lower.get(x) if self.lower else None
        hi = self.upper.get(x) if self.upper else None
        dp = [0] * len(a)
        for i in sorted(range(len(a)), key=t.__getitem__):
            previous = [
                dp[j]
                for j in range(len(a))
                if t[i] - t[j] >= gap
                and (not self.keys or self.keys.permits(a[i], a[j]))
                and (lo is None or z[j] - z[i] >= lo)
                and (hi is None or z[j] - z[i] <= hi)
            ]
            dp[i] = 1 + (sum(previous) % self.mod if self.mod else max(previous, default=0))
        if self.keys:
            return [(v + self.bias) % self.mod if self.mod else v + self.bias for v in dp]
        if self.mod:
            return (sum(dp) + self.bias) % self.mod
        return max(dp, default=0) + self.bias

    def plans(self, schema):
        n = schema.fields[schema.fields[self.key]["length"]]["max"]
        if n >= 1 << 29:
            return
        if self.keys:
            terms = self.keys.projections(self.mod)
            width = sum(1 + len(keys) for keys, _ in terms)
            yield Plan(
                "chain-keys",
                "O(N D log N)",
                n * (2 + width * 4) * max(1, n.bit_length()),
                n * (3 + width),
                schema.input_bytes() + n * (48 + 96 * width) + 65536,
                "modint" if self.mod else "int",
            )
            return
        point = self.lower is not None and self.lower == self.upper
        dense = self.by_value
        storage = "modint" if self.mod else "int"
        scale = 1 if dense and point else n.bit_length()
        if n <= 256:
            yield Plan(
                "chain-pairs",
                "O(N²)",
                5 * n * n + 5 * n,
                n * 2,
                schema.input_bytes() + 16 * n + 65536,
                storage,
            )
        cells = n * (3 + int(not dense) + (1 if point else 4))
        work = n * (6 + 4 * scale + (2 if point else 5) * n.bit_length())
        yield Plan(
            "chain-point" if point else "chain-range",
            "O(N log N)",
            work,
            cells,
            schema.input_bytes() + n * 56 + 65536,
            storage,
            ("one acyclic sweep and a contiguous predecessor interval",),
        )

    def cpp(self, plan):
        mod = self.mod
        typ = f"atcoder::static_modint<{mod}>" if mod else "int"
        header = "#include <atcoder/modint>\n" if mod else ""
        op = "a+b" if mod else "max(a,b)"
        before, after = ("a[j]", "a[i]") if self.by_value else ("j", "i")
        coordinate = "i" if self.by_value else "a[i]"
        sort = ""
        if self.by_value:
            sort = "sort(order.begin(),order.end(),[&](int i,int j){return a[i]<a[j];});"
        if self.keys:
            earlier = "<" if not self.keys.reverse else ">"
            before, after = (f"a[{j}].{self.keys.order}" for j in ("j", "i"))
            sort = f"sort(order.begin(),order.end(),[&](int i,int j){{return {after}{earlier}{before};}});"
        ready = (
            f"(__int128){before}+({self.gap.cpp()})<={after}"
            if not self.keys
            else f"{before}{earlier}{after}"
        )
        setup = f"""
            const auto& a=x.{self.key};
            const int n=a.size();
            vector<int> order(n);
            iota(order.begin(),order.end(),0);
            {sort}
            {"" if self.keys else f"auto pos=[&](int i)->long long{{return {coordinate};}};"}
            auto ready=[&](int j,int i){{return {ready};}};
            vector<Value> dp(n);
            {"Answer ans(n);" if self.keys else "Value ans=0;"}
        """
        lo = f"(__int128)pos(i)+({self.lower.cpp()})" if self.lower else None
        hi = f"(__int128)pos(i)+({self.upper.cpp()})" if self.upper else None
        if self.keys:
            extra, body = self.keys.cpp(self.mod)
            setup += extra + "int first=0;"
        elif plan.schedule == "chain-pairs":
            condition = " && ".join(
                ["ready(j,i)"] + ([f"pos(j)>={lo}"] if lo else []) + ([f"pos(j)<={hi}"] if hi else [])
            )
            body = f"""
                // 条件を満たす前の要素からの遷移を集める。
                Value v=0;
                for(int j:order)if({condition}) v=join_values(v,dp[j]);
            """
        else:
            setup += "int first=0;"
            if self.by_value:
                # After changing sweep axes the keys are already the dense positions.
                setup += "auto rank_of=[&](__int128 v){return int(clamp<__int128>(v,0,n));};"
                start, size, at = "j", "n", "k"
            else:
                setup += """
                vector<long long> keys(a.begin(),a.end());
                sort(keys.begin(),keys.end());
                keys.erase(unique(keys.begin(),keys.end()),keys.end());
                auto rank_of=[&](__int128 v){return int(lower_bound(keys.begin(),keys.end(),v)-keys.begin());};
                """
                start, size, at = "rank_of(pos(j))", "int(keys.size())", "keys[k]"
            if plan.schedule == "chain-point":
                setup += f"vector<Value> table({size});"
                update = "table[k]=join_values(table[k],dp[j]);"
                query = f"""
                __int128 target={lo};
                int k=rank_of(target);
                Value v=k<{size} && {at}==target?table[k]:Value(0);
                """
            else:
                header += "#include <atcoder/segtree>\n"
                setup += f"atcoder::segtree<Value,join_values,zero_value> seg({size});"
                update = "seg.set(k,dp[j]);" if self.by_value else "seg.set(k,join_values(seg.get(k),dp[j]));"
                left = f"rank_of({lo})" if lo else "0"
                right = f"rank_of({hi}+1)" if hi else size
                query = f"""
                int l={left}, r={right};
                Value v=l<r?seg.prod(l,r):Value(0);
                """
            body = f"""
                // 処理順に沿って、距離の条件を満たした状態だけを登録する。
                while(first<n && ready(order[first],i)){{
                    int j=order[first++], k={start};
                    {update}
                }}
                // もう一方の座標で遷移元を絞り込む。
                {query}
            """
        result = "dp[i]" if self.keys else "ans"
        if self.bias:
            result = f"({result}{self.bias:+})"
        if mod:
            result += ".val()"
        return (
            header
            + f"""
            using Value={typ};
            Value join_values(Value a,Value b){{return {op};}}
            Value zero_value(){{return 0;}}
            Answer solve(const Input& x){{
                {setup}
                for(int i:order){{
                    {body}
                    dp[i]=v+1;
                    {f"ans[i]={result};" if self.keys else "ans=join_values(ans,dp[i]);"}
                }}
                return {"ans" if self.keys else result};
            }}
        """
        )


def hypotheses(key, fields, schema, bias, mod):
    # Only positive sweep gaps imply a DAG, including tied coordinates.
    gaps = [Bound(offset=1)]
    bounds = [None] + [Bound(offset=t) for t in (0, 1, -1, 2, -2)]
    for field in fields:
        if schema.fields[field]["min"] >= 1:
            gaps.append(Bound(field, 1))
        if schema.fields[field]["min"] >= 0:
            gaps.append(Bound(field, 1, 1))
        for sign in (1, -1):
            bounds.extend(Bound(field, sign, d) for d in (0, 1, -1))
    for gap, by_value, lower, upper in product(gaps, (False, True), bounds, bounds):
        if not lower and not upper:
            continue
        if (
            lower
            and upper
            and lower.field == upper.field
            and lower.sign == upper.sign
            and lower.offset > upper.offset
        ):
            continue
        yield Chain(key, by_value, gap, lower, upper, bias, mod)


def infer_chains(schema, oracle, seed, log):
    if schema.kind == "modular" and (pool := infer_subcube(schema, oracle, seed, log)):
        return pool
    if schema.kind == "vector":
        return infer_keys(schema, oracle, seed, log)
    layout = schema.integer_sequence(2, constraints=("permutation", "bound", "distinct"))
    if schema.kind not in ("int", "int64", "modular") or not layout:
        return []
    n, key, fields = layout
    low, high = schema.small_bounds(n)
    if low != 1 or high < 5 or schema.fields[n]["min"] != 1:
        return []
    high = min(high, 10)
    mod = schema.output.get("modulus", 0)
    left, right = schema.small_bounds(key + "[$i]")
    center = max(left, min(1, right - 8))
    rng = Random(seed ^ 0x824B1)

    def sample(size, i):
        x = schema.draw(rng, i, size=size)
        if not schema.domain.structural:
            values = list(range(center, min(right + 1, center + size + 2)))
            if i % 6 == 0:
                x[key] = values[:size] if len(values) >= size else rng.choices(values, k=size)
            elif i % 6 == 1:
                x[key] = values[:size][::-1] if len(values) >= size else rng.choices(values, k=size)
            elif i % 6 == 2:
                x[key] = [values[-1]] * size
            else:
                x[key] = rng.choices(values, k=size)
        for f in fields:
            l, r = schema.small_bounds(f)
            if l >= 0 and not schema.domain.constraints:
                x[f] = rng.randint(l, min(r, l + size + 1))
        if schema.within_small(x) and schema.domain.legal(x):
            return x
        return None

    single = [sample(1, i) for i in range(3)]
    if not all(single):
        return []
    y = oracle.ask(single[0])
    if y not in (0, 1, 2) or any(oracle.ask(x) != y for x in single[1:]):
        return []
    if y == 1 and (extended := infer_memory(schema, oracle, key, n, fields, seed, log)):
        return extended
    candidates = list(hypotheses(key, fields, schema, y - 1, mod))
    answers = set()
    # First constrain the graph with two-point answers. Then use longer
    # witnesses selected by disagreement to resolve the two coordinate roles.
    for trial in range(44):
        oracle.budget.remaining()
        size = 2 if trial < 6 else (3 if trial < 10 else rng.randint(4, high))
        best = None
        score = -1
        for attempt in range(1 if trial < 10 or len(candidates) == 1 else 5):
            x = sample(size, trial + attempt * 7)
            if not x:
                continue
            predicted = [m.evaluate(x) for m in candidates]
            spread = len(set(predicted))
            if spread > score:
                best = (x, predicted)
                score = spread
        if best is None:
            continue
        x, predicted = best
        answer = oracle.ask(x)
        answers.add(answer)
        candidates = [m for m, v in zip(candidates, predicted, strict=True) if v == answer]
        if not candidates:
            return []
    if len(answers) < 3:
        return []
    candidates = [m for m in candidates if matches_observations(schema, m, oracle)]
    if len(candidates) > 16:
        return []
    if candidates:
        log("ordered-chain", consistent=len(candidates), sweep=[m.by_value for m in candidates])
    return candidates


# A directed covering of the 12-cube, radius five. A wildcard set F can
# discard any subset M of F. Choose the largest available M, then expand
# only F minus M. Check the radius after every restriction to a smaller cube.
@lru_cache(maxsize=13)
def projection_cover(width):
    masks = (
        0,
        2,
        8,
        30,
        68,
        91,
        144,
        426,
        501,
        545,
        816,
        896,
        1120,
        1199,
        1281,
        1546,
        1669,
        2058,
        2068,
        2212,
        2369,
        3664,
        3777,
        3876,
    )
    if width <= 8:
        masks = (0, 5, 12, 25, 32, 75, 82, 130, 167, 174, 201, 208)
    if width <= 6:
        masks = (0, 6, 11, 13, 17, 24, 32, 54)
    if width <= 3:
        masks = (0, (1 << width) - 1)
    masks = tuple(sorted({m & ((1 << width) - 1) for m in masks}, key=lambda m: (-m.bit_count(), m)))
    radius = max(next((f ^ m).bit_count() for m in masks if (f & m) == m) for f in range(1 << width))
    return masks, radius


@dataclass(frozen=True)
class SubcubeLinks:
    n: str
    rows: str
    lo: str
    hi: str
    value: str
    backward: bool
    singles: bool
    bits: int
    mod: int

    def describe(self):
        return {"topology": "chain", "operator": "bit intervals", **asdict(self)}

    def evaluate(self, x):
        rows = x[self.rows][::-1] if self.backward else x[self.rows]
        d = []
        for i, row in enumerate(rows):
            v = row[self.value]
            d.append(
                (1 + sum(d[j] for j, t in enumerate(rows[:i]) if not ((t[self.lo] & ~v) | (v & ~t[self.hi]))))
                % self.mod
            )
        return (sum(d) - (0 if self.singles else len(d))) % self.mod

    def bounded_evaluate(self, x):
        if x[self.n] <= 128:
            return self.evaluate(x)

    def plans(self, s):
        n = s.fields[self.n]["max"]
        w = self.bits // 2
        low, a = projection_cover(w)
        high, b = projection_cover(self.bits - w)
        cells = 0
        for u, v in product(low, high):
            size = 1 << (self.bits - u.bit_count() - v.bit_count())
            cells += min(4 * size, 4 * n + 12 * ((size + 63) // 64))
        probes = len(low) * len(high)
        changes = 1 << (a + b)
        yield Plan(
            "subcube-projections",
            "O(N (number of projections + 2^radius))",
            n * (probes + changes + 14) + 2 * (len(low) * (1 << w) + len(high) * (1 << (self.bits - w))),
            cells // 4 + 4 * n,
            s.input_bytes() + cells + 48 * n + 4_000_000,
            "modint",
            (
                "all link tests are independent bit restrictions",
                f"projection radius {a}+{b}",
                f"at most {probes} projections",
                "sparse buckets store only addresses used on the smaller side",
            ),
        )

    def cpp(self, plan):
        from pathlib import Path

        b = self.bits // 2
        lo, _ = projection_cover(b)
        hi, _ = projection_cover(self.bits - b)
        keys = {
            "LOW": b,
            "HIGH": self.bits - b,
            "MOD": self.mod,
            "L_MASKS": ", ".join(map(str, lo)),
            "H_MASKS": ", ".join(map(str, hi)),
            "ROWS": self.rows,
            "FROM": self.lo,
            "TO": self.hi,
            "POINT": self.value,
            "INDEX": "n-1-i" if self.backward else "i",
            "EXCLUDE": "0" if self.singles else "n",
        }
        body = Path(__file__).with_name("subcube.cpp.in").read_text()
        for k, v in keys.items():
            body = body.replace("@" + k + "@", str(v))
        return body


def infer_subcube(s, oracle, seed, log):
    from itertools import permutations

    if s.shifted or s.domain.constraints or s.domain.cases or len(s.lengths) != 1 or len(s.fields) != 2:
        return []
    (n,) = s.lengths
    (a,) = s.fields.keys() - {n}
    f = s.fields[a]
    fields = f.get("element", {}).get("fields", {})
    low, hi = s.small_bounds(n)
    if (
        len(fields) != 3
        or f.get("offset")
        or low > 2
        or not 5 <= hi <= 16
        or any(
            t["type"] not in ("int", "int64") or t["min"] < 0 or t["max"] >= 1 << 24 for t in fields.values()
        )
    ):
        return []
    if any(s.small_bounds(a + "[$i]." + k)[0] != 0 or s.small_bounds(a + "[$i]." + k)[1] < 3 for k in fields):
        return []

    def point(seq):
        return {n: len(seq), a: [dict(zip(fields, t, strict=True)) for t in seq]}

    y = oracle.ask(point([(0, 0, 0)] * 2))
    if y not in (1, 3):
        return []
    bits = max(t["max"].bit_length() for t in fields.values())
    models = [
        SubcubeLinks(n, a, l, h, v, b, y == 3, bits, s.output["modulus"])
        for l, h, v in permutations(fields)
        for b in (False, True)
    ]
    rng = Random(seed)
    pool = [point((u, v)) for u, v in product(list(product(range(2), repeat=3)), repeat=2)]
    for _ in range(50):
        pool.append(point([rng.choices(range(4), k=3) for i in range(rng.randint(3, min(hi, 7)))]))
    return identify(s, oracle, models, pool, log)
