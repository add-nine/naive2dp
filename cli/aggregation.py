"""Bounded choices and aggregation at the extremal element of a selection."""

from dataclasses import asdict, dataclass
from itertools import product

from choices import columns
from indexed import Algebra, Column, Plan, layouts
from subset import Objective


@dataclass(frozen=True)
class Window:
    length: str
    bound: str
    column: Column
    modulus: int
    repeated: bool
    stride: Column | None = None

    def describe(self):
        return {"topology": "scan", "operator": "closure" if self.repeated else "range-sum", **asdict(self)}

    def plans(self, schema):
        n = schema.fields[self.length]["max"]
        w = schema.fields[self.bound]["max"]
        cells = (w + 1) * (1 if self.repeated else 2)
        if w < 2**31 - 1:
            yield Plan("forward" if self.repeated else "window", "O(N (W+1))", n * (w + 1), cells, 8 * cells)

    def evaluate(self, obj):
        limit = obj[self.bound]
        values = {0: 1}
        for i in range(obj[self.length]):
            x = self.column.value(obj, i)
            step = x if self.repeated else self.stride.value(obj, i) if self.stride else 1
            nxt = {}
            for s, count in values.items():
                end = limit if self.repeated else min(limit, s + x * step)
                for t in range(s, end + 1, step):
                    nxt[t] = (nxt.get(t, 0) + count) % self.modulus if self.modulus else 1
            values = nxt
        return values.get(limit, 0)

    def cpp(self, plan):
        head = f"""Answer solve(const Input& x){{
            const int limit=x.{self.bound};
            {f"constexpr long long mod={self.modulus};" if self.modulus else ""}
            vector<long long> dp(limit+1);
            dp[0]=1;
            for(int i=0;i<x.{self.length};++i){{
                long long a={self.column.cpp()};
        """
        if self.stride:
            reduce = "sum" if self.modulus else "sum!=0"
            update = f"""
                // 同じ剰余の列ごとに、使える個数に対応する区間をずらす。
                long long step=min<long long>(limit+1,{self.stride.cpp()});
                long long span=step*(min<long long>(a,limit)+1);
                vector<long long> next(limit+1);
                for(int r=0;r<step;++r){{
                    long long sum=0;
                    for(long long j=r;j<=limit;j+=step){{
                        sum+=dp[j];
                        if(j>=span)sum-=dp[j-span];
                        {"sum=(sum+mod)%mod;" if self.modulus else ""}
                        next[j]={reduce};
                    }}
                }}
                dp.swap(next);
            """
        elif self.repeated:
            update = """
                // 同じ要素を繰り返し使えるので、小さい和から更新する。
                for(long long j=a;j<=limit;++j)dp[j]=(dp[j]+dp[j-a])%mod;
            """
        else:
            update = """
                // 選べる個数の範囲に合わせて、直前の表の区間和をずらす。
                vector<long long> next(limit+1);
                long long sum=0;
                for(int j=0;j<=limit;++j){
                    sum+=dp[j];
                    if(j>a)sum-=dp[j-a-1];
                    next[j]=sum=(sum+mod)%mod;
                }
                dp.swap(next);
            """
        return head + update + "}\nreturn dp[limit];\n}\n"


@dataclass(frozen=True)
class ExtremeBound:
    """Fold nonempty selections with sum(weight) <= extremum(threshold) + offset."""

    length: str
    threshold: Column
    weight: Column
    maximum: bool
    objective: Objective
    offset: str | None = None
    strict: bool = False

    def describe(self):
        return {"topology": "sorted scan", "operator": "prefix-sum", **asdict(self)}

    def plans(self, schema):
        n = schema.fields[self.length]["max"]
        extra = schema.fields[self.offset]["max"] if self.offset else 0
        w = extra + (0 if self.weight == self.threshold else self.threshold.maximum)
        if w < 2**31 - 1 and n < 2**31 and self.objective.safe(schema, n):
            yield Plan(
                "sort-then-shift",
                "O(N (log N + W))",
                n * (n.bit_length() + 2 * (w + 1)),
                w + 1 + 3 * n,
                8 * (w + 1) + 24 * n,
                assumptions=("nonnegative weights", "readout uses an extremal bound"),
            )

    def evaluate(self, obj):
        # Unsorted reference, using one entry per (sum, extremum).
        combine = max if self.maximum else min
        o = self.objective
        states = {}
        for i in range(obj[self.length]):
            a, b = self.threshold.value(obj, i), self.weight.value(obj, i)
            score = o.weight(obj, i)
            nxt = states.copy()
            nxt[b, a] = o.merge(nxt.get((b, a)), score)
            for (s, t), value in states.items():
                key = s + b, combine(a, t)
                nxt[key] = o.merge(nxt.get(key), value + score if o.optimize else value)
            states = nxt
        result = 0
        offset = obj[self.offset] if self.offset else 0
        for (s, t), value in states.items():
            if s <= t + offset - self.strict:
                result = o.merge(result, value)
        return result

    def cpp(self, plan):
        o = self.objective
        extra = "x." + self.offset if self.offset else "0LL"
        extend = "dp[s]+score" if o.optimize else "dp[s]"
        merge = "dp[s-w]+score" if o.optimize else "dp[s-w]"
        # With no score, a zero residue contributes zero to both sums.
        return f"""
        Answer solve(const Input& x){{
            // 極値を与える要素が最後になる順で処理し、各集合を一度だけ数える。
            vector<array<long long,3>> items;
            items.reserve(x.{self.length});
            const long long offset={extra}-{int(self.strict)};
            long long limit=0;
            for(int i=0;i<x.{self.length};++i){{
                long long bound={self.threshold.cpp()}, w={self.weight.cpp()};
                items.push_back({{bound,w,{o.cpp_weight()}}});
                limit=max(limit,bound-w+offset);
            }}
            sort(items.begin(),items.end());
            {"reverse(items.begin(),items.end());" if not self.maximum else ""}
            vector<long long> dp(limit+1,{o.missing});
            dp[0]={int(not o.optimize)};
            long long answer=0;
            for(auto [bound,w,score]:items){{
                // 今の要素を選ぶと確定する境界で、直前の和を調べる。
                for(long long s=0;s<=bound-w+offset;++s){{
                    if(dp[s]=={o.missing})continue;
                    {o.cpp_merge("answer", extend)}
                }}
                for(long long s=limit;s>=w;--s){{
                    if(dp[s-w]=={o.missing})continue;
                    {o.cpp_merge("dp[s]", merge)}
                }}
            }}
            return answer;
        }}"""


def aggregations(schema):
    if schema.kind not in ("modular", "bool", "int", "int64"):
        return
    mod = schema.output.get("modulus", 0)
    if mod or schema.kind == "bool":
        for n, bound, cols in layouts(schema):
            if schema.small_bounds(bound)[1] <= 500:
                for col in cols:
                    if mod:
                        yield Window(n, bound, col, mod, False)
                        if col.minimum > 0:
                            yield Window(n, bound, col, mod, True)
                    for stride in cols:
                        if stride != col and stride.minimum > 0:
                            yield Window(n, bound, col, mod, False, stride)
    cols = [c for c in columns(schema) if c.minimum >= 0]
    if not cols or len(cols) > 6 or schema.kind == "bool":
        return
    n = next(iter(schema.lengths))
    if schema.small_bounds(n)[1] > 18:
        return
    params = [
        k
        for k, spec in schema.fields.items()
        if k != n and spec["type"] in ("int", "int64") and spec["min"] >= 0
    ]
    if mod:
        for a, b in product(cols, repeat=2):
            if a != b:
                for maximum in (True, False):
                    yield ExtremeBound(n, a, b, maximum, Objective(Algebra.COUNT, modulus=mod))
    if not params or len(cols) > 3 or len(params) > 2:
        return
    scores = [Objective(Algebra.COUNT, modulus=mod)] if mod else [Objective(Algebra.MAX, c) for c in cols]
    for a, b, p, o in product(cols, cols, params, scores):
        for maximum, strict in product((True, False), repeat=2):
            yield ExtremeBound(n, a, b, maximum, o, p, strict)
