"""Reconstruct local propagators over a list of parents or a functional graph."""

from dataclasses import asdict, dataclass
from itertools import chain, product

from identify import identify
from indexed import Plan
from state_summary import samples


@dataclass(frozen=True)
class Potential:
    tree: object
    step: int
    offset: int
    result: str
    records: str = ""
    source: str = ""
    strength: str = ""

    def describe(self):
        return {"topology": "ancestor envelope", **asdict(self)}

    def evaluate(self, x):
        n = x[self.tree.size]
        parent = [-1] * n
        for p, row in enumerate(self.tree.children(x)):
            for v in row:
                parent[v] = p
        starts = [[] for _ in parent]
        if self.records:
            for e in x[self.records]:
                starts[e[self.source] - 1].append(e[self.strength] + self.offset)
        else:
            starts[0].append(self.offset)
        values = []
        for v in range(n):
            optimum = -(1 << 60)
            distance = 0
            while v >= 0:
                for y in starts[v]:
                    optimum = max(optimum, y + self.step * distance)
                v = parent[v]
                distance += 1
            values.append(optimum)
        if self.result == "count":
            return sum(v >= 0 for v in values)
        if self.result == "positive sum":
            return sum(max(0, v) for v in values)
        return {"last": values[-1], "max": max(values), "sum": sum(values)}[self.result]

    def bounded_evaluate(self, x):
        if x[self.tree.size] <= 256 and len(x.get(self.records, [])) <= 1000:
            return self.evaluate(x)

    def plans(self, s):
        n = s.fields[self.tree.size]["max"]
        m = s.fields[s.fields[self.records]["length"]]["max"] if self.records else 0
        yield Plan("parent-envelope", "O(N+M)", 6 * (n + m), n, s.input_bytes() + 8 * n + 65536)

    def cpp(self, plan):
        start = f"dp[0]={self.offset};"
        if self.records:
            start = f"""
            for(const auto& e:x.{self.records}){{
                auto& v=dp[e.{self.source}-1];
                v=max(v,1LL*e.{self.strength}+({self.offset}));
            }}"""
        answer = {
            "last": "dp.back()",
            "max": "*max_element(dp.begin(),dp.end())",
            "count": "count_if(dp.begin(),dp.end(),[](auto v){return v>=0;})",
            "sum": "accumulate(dp.begin(),dp.end(),0LL)",
            "positive sum": "accumulate(dp.begin(),dp.end(),0LL,[](auto a,auto v){return a+max(v,0LL);})",
        }[self.result]
        return f"""
        Answer solve(const Input& x){{
            const int n=x.{self.tree.size};
            vector<long long> dp(n,-(1LL<<60));
            {start}
            // 祖先ごとの寄与は 1 辺進むたびに同じだけ変化するので、最大値だけを引き継ぐ。
            for(int i=1;i<n;++i){{
                int p=min<long long>(i-1,x.{self.tree.field}[i-1]-{self.tree.base});
                dp[i]=max(dp[i],dp[p]+({self.step}));
            }}
            return {answer};
        }}"""


def infer_potential(s, tree, oracle, seed, log):
    if s.kind != "int64" or s.domain.cases or s.fields[tree.size]["max"] >= 2**28:
        return []
    rest = set(s.fields) - {tree.size, tree.field}
    if rest:
        tables = [k for k in rest if s.fields[k]["type"] == "array"]
        if len(tables) != 1 or len(rest) != 2:
            return []
        r = tables[0]
        a = s.fields[r]
        cols = a["element"].get("fields", {})
        if (
            a["length"] not in rest
            or a.get("offset")
            or len(cols) != 2
            or any(v.get("min") != 1 or v["max"] >= 2**31 for v in cols.values())
        ):
            return []
        u, v = cols
        pool = [
            Potential(tree, step, offset, reduce, r, i, j)
            for step, offset, reduce, (i, j) in product(
                (-1, -2), (-1, 0, 1), ("count", "positive sum"), ((u, v), (v, u))
            )
            if {"kind": "bound", "left": r + "[*]." + i, "right": tree.size} in s.domain.constraints
        ]
    else:
        pool = [
            Potential(tree, step, offset, reduce)
            for step, offset, reduce in product((1, 2, -1), (0, 1), ("last", "sum", "max"))
            if reduce != "max" or step > 0
        ]

    if not pool:
        return []

    def probes():
        lo, hi = s.small_bounds(tree.size)
        n = min(8, hi)
        if n >= max(4, lo):
            for parents in (
                list(range(n - 1)),
                [0] * (n - 1),
                list(range(n - 2)) + [0],
                [i // 2 for i in range(n - 1)],
            ):
                for pos, depth in ((1, 2), (3, 1), (n, 3)):
                    x = tree.plant(parents)
                    if rest:
                        x.update({a["length"]: 1, r: [{u: pos, v: depth}]})
                    if s.within_small(x) and s.domain.legal(x):
                        yield x
        yield from samples(s, seed, 48)

    return identify(s, oracle, pool, probes(), log)


@dataclass(frozen=True)
class LabelFlow:
    n: str
    field: str
    colors: str
    mod: int
    bounds: tuple

    def describe(self):
        return {"topology": "monotone labels", **asdict(self)}

    def evaluate(self, x):
        f = x[self.field]
        m = x[self.colors]
        total = 0
        for values in product(range(m), repeat=len(f)):
            for i, p in enumerate(f):
                if i == p - 1:
                    continue
                lo, hi = self.bounds[int(i > p - 1)]
                if not lo <= values[p - 1] - values[i] <= (m if hi is None else hi):
                    break
            else:
                total += 1
        return total % self.mod

    def bounded_evaluate(self, x):
        if x[self.n] <= 10 and x[self.colors] ** x[self.n] <= 100000:
            return self.evaluate(x)

    def plans(self, s):
        n = s.fields[self.n]["max"]
        m = s.fields[self.colors]["max"]
        yield Plan(
            "cycle-labels",
            "O(N M)",
            16 * n * m,
            n * m + 3 * n + 2 * m,
            s.input_bytes() + 8 * n * m + 96 * n + 16 * m + 65536,
        )

    def cpp(self, plan):
        first, second = self.bounds

        def pair(a, b):
            return a if a == b else f"(v<p?{a}:{b})"

        lo = pair(first[0], second[0])
        hi = pair(first[1] if first[1] is not None else "m", second[1] if second[1] is not None else "m")
        return f"""
        Answer solve(const Input& x){{
            const int n=x.{self.n},m=x.{self.colors};
            constexpr long long mod={self.mod};
            vector<int> degree(n),order;
            for(auto p:x.{self.field})++degree[p-1];
            for(int i=0;i<n;++i)if(!degree[i])order.push_back(i);
            vector dp(n,vector<long long>(m,1LL));
            vector<long long> sum(m+1);
            // 葉を除きながら、親との値の差が許される区間を累積和でまとめる。
            for(int i=0;i<ssize(order);++i){{
                int v=order[i],p=x.{self.field}[v]-1;
                for(int j=0;j<m;++j)sum[j+1]=(sum[j]+dp[v][j])%mod;
                for(int j=0;j<m;++j){{
                    auto ways=sum[max(0,j-{lo}+1)]-sum[max(0,j-{hi})];
                    dp[p][j]=dp[p][j]*(ways+mod)%mod;
                }}
                if(--degree[p]==0)order.push_back(p);
            }}
            // 一周すると値が元に戻るため、閉路上の差は全て 0 になる。
            long long ans=1;
            for(int i=0;i<n;++i)if(degree[i]){{
                vector<long long> ways(m,1);
                for(int v=i;degree[v];v=x.{self.field}[v]-1){{
                    int p=x.{self.field}[v]-1;
                    if(v!=p && {lo}>0)return 0;
                    degree[v]=0;
                    for(int j=0;j<m;++j)ways[j]=ways[j]*dp[v][j]%mod;
                }}
                ans=ans*(accumulate(ways.begin(),ways.end(),0LL)%mod)%mod;
            }}
            return ans;
        }}"""


def infer_labels(s, n, key, oracle, seed, log):
    if s.kind != "modular" or len(s.fields) != 3 or s.domain.cases or s.fields[key]["element"]["min"] != 1:
        return []
    m = next(iter(set(s.fields) - {n, key}))
    p = s.output["modulus"]
    if (
        s.fields[m]["type"] != "int"
        or not 128 < p < 2**31
        or s.small_bounds(m)[0] != 1
        or not 4 <= s.small_bounds(m)[1] <= 10
        or not 1 <= s.small_bounds(n)[0] <= 2
        or s.small_bounds(n)[1] > 12
        or s.small_bounds(m)[1] ** s.small_bounds(n)[1] > 50000
        or s.small_bounds(n)[1] < 4
        or s.small_bounds(key + "[$i]")[0] != 1
        or s.small_bounds(key + "[$i]")[1] < 2
        or len(s.domain.constraints) != 1
    ):
        return []
    spans = []
    for f in ([2, 2], [1, 1]):
        # For two vertices, a nonnegative gap d has (M-d)+ realizations.
        # A second difference in M recovers its membership exactly.
        seq = [0] + [oracle.ask({n: 2, m: i, key: f}) for i in range(1, s.small_bounds(m)[1] + 1)]
        weights = [seq[1]] + [a - 2 * b + c for a, b, c in zip(seq, seq[1:], seq[2:])]
        support = [j for j, v in enumerate(weights) if v]
        if (
            not support
            or not set(weights) <= {0, 1}
            or support[-1] - support[0] + 1 != len(support)
            or support[0] >= len(weights) - 1
        ):
            return []
        spans.append((support[0], None if weights[-1] else support[-1]))
    pool = [LabelFlow(n, key, m, p, tuple(spans))]

    def probes():
        for a in ([2, 1], [2, 3, 1], [1, 1, 1], [1, 1, 2], [1, 2, 3]):
            x = {n: len(a), key: a, m: 4}
            if s.within_small(x) and s.domain.legal(x):
                yield x

    return identify(s, oracle, pool, chain(probes(), samples(s, seed)), log)
