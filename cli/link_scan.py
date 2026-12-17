"""Infer the order of a chain and the interval of eligible predecessors jointly."""

from dataclasses import asdict, dataclass
from itertools import product
from random import Random

from chain_memory import infer_memory
from history import matches_observations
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
class Chain:
    key: str
    by_value: bool
    gap: Bound
    lower: Bound | None
    upper: Bound | None
    bias: int
    mod: int

    def describe(self):
        return {"topology": "ordered-chain", "operation": "sum" if self.mod else "max", **asdict(self)}

    def evaluate(self, x):
        # Explicit DAG, without relying on the streaming implementation.
        a = x[self.key]
        t, z = (a, range(len(a))) if self.by_value else (range(len(a)), a)
        gap = self.gap.get(x)
        lo = self.lower.get(x) if self.lower else None
        hi = self.upper.get(x) if self.upper else None
        dp = [0] * len(a)
        for i in sorted(range(len(a)), key=t.__getitem__):
            previous = [
                dp[j]
                for j in range(len(a))
                if t[i] - t[j] >= gap
                and (lo is None or z[j] - z[i] >= lo)
                and (hi is None or z[j] - z[i] <= hi)
            ]
            dp[i] = 1 + (sum(previous) % self.mod if self.mod else max(previous, default=0))
        if self.mod:
            return (sum(dp) + self.bias) % self.mod
        return max(dp, default=0) + self.bias

    def plans(self, schema):
        n = schema.fields[schema.fields[self.key]["length"]]["max"]
        if n >= 1 << 29:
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
        setup = f"""
            const auto& a=x.{self.key};
            const int n=a.size();
            vector<int> order(n);
            iota(order.begin(),order.end(),0);
            {sort}
            auto pos=[&](int i)->long long{{return {coordinate};}};
            auto ready=[&](int j,int i){{return (__int128){before}+({self.gap.cpp()})<={after};}};
            vector<Value> dp(n);
            Value ans=0;
        """
        lo = f"(__int128)pos(i)+({self.lower.cpp()})" if self.lower else None
        hi = f"(__int128)pos(i)+({self.upper.cpp()})" if self.upper else None
        if plan.schedule == "chain-pairs":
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
        result = "ans" if not self.bias else f"(ans{self.bias:+})"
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
                    ans=join_values(ans,dp[i]);
                }}
                return {result};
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
