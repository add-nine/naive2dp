"""Separate the normalization of edge samples from component weights."""

from dataclasses import asdict, dataclass
from math import comb, factorial, prod
from random import Random

from choices import columns, make_rows, ref
from identify import identify, valid_probe
from indexed import Plan
from series_product import prime


def factor(kind, m, k, p):
    if kind == "subset":
        return 1
    if kind == "ordered":
        return factorial(k) % p
    if kind == "without":
        return pow(comb(m, k), -1, p)
    return factorial(k) * pow(m, -k, p) % p


@dataclass(frozen=True)
class ForestRows:
    n: str
    m: str
    ends: tuple
    mod: int
    sample: str
    degree: int
    edge: int

    def describe(self):
        return dict(topology="graph", operator="forest by component count", **asdict(self))

    def evaluate(self, x):
        n, m = x[self.n], x[self.m]
        ans = [0] * (n - 1)
        edges = [tuple(c.value(x, i) - 1 for c in self.ends) for i in range(m)]

        # Enumerate subsets for validation. Reject a second edge within
        # the same component, including a loop or a repeated edge.
        def visit(start, components, used):
            if used:
                ans[used - 1] += prod(components.count(k) for k in set(components)) ** self.degree
            for i in range(start, m):
                u, v = edges[i]
                a, b = components[u], components[v]
                if a != b:
                    visit(i + 1, [a if z == b else z for z in components], used + 1)

        visit(0, list(range(n)), 0)
        return [
            y * pow(self.edge, k, self.mod) * factor(self.sample, m, k, self.mod) % self.mod
            for k, y in enumerate(ans, 1)
        ]

    def bounded_evaluate(self, x):
        if x[self.m] <= 14:
            return self.evaluate(x)

    def plans(self, s):
        n, m = s.fields[self.n]["max"], s.fields[self.m]["max"]
        if n > 20:
            return
        cells = (2 * n + 3) * (1 << n)
        yield Plan(
            "forest-rows",
            "O(N 3^N + M)",
            (n + 5) * 3**n + 4 * cells + 3 * m,
            cells,
            s.input_bytes() + 4 * cells + 65536,
            "modint",
            (
                "each connected component contributes a tree weighted by a power of its size",
                "each row is normalized by the number and order of sampled edges",
            ),
        )

    def cpp(self, plan):
        scale = {
            "subset": "",
            "ordered": "weight*=k;",
            "without": "weight*=k;weight/=m-k+1;",
            "with": "weight*=k;weight/=m;",
        }[self.sample]
        return f"""#include <atcoder/modint>
        Answer solve(const Input& x){{
            using Mint=atcoder::static_modint<{self.mod}>;
            int n=x.{self.n},m=x.{self.m},limit=1<<n;
            vector edges(n,vector<Mint>(n));
            for(int i=0;i<m;++i){{
                int a={self.ends[0].cpp()}-1,b={self.ends[1].cpp()}-1;
                ++edges[a][b];
                ++edges[b][a];
            }}
            // 頂点から集合へ伸びる辺を、多重辺を区別して数える。
            vector links(n,vector<Mint>(limit));
            for(int v=0;v<n;++v)for(int s=1;s<limit;++s)
                links[v][s]=links[v][s&(s-1)]+edges[v][countr_zero((unsigned)s)];
            vector<Mint> tree(limit),component(limit);
            vector dp(limit,vector<Mint>(n+1));
            dp[0][0]=1;
            for(int s=1;s<limit;++s){{
                int root=countr_zero((unsigned)s),rest=s&(s-1);
                // 根を除いた最小番号の頂点が属する枝を一つ取り出す。
                if(!rest)tree[s]=1;
                for(int a=rest;a;a=(a-1)&rest)if(a&(rest&-rest))
                    tree[s]+=tree[a]*tree[s^a]*links[root][a];
                component[s]=tree[s]*Mint(popcount((unsigned)s)).pow({self.degree});
                // 根の連結成分を決め、残りの森を成分数ごとに足す。
                for(int t=rest;;t=(t-1)&rest){{
                    for(int k=0;k<=popcount((unsigned)t);++k)
                        dp[s][k+1]+=component[s^t]*dp[t][k];
                    if(!t)break;
                }}
            }}
            Answer ans;
            Mint weight=1;
            for(int k=1;k<n;++k){{
                weight*={self.edge};
                {scale}
                ans.push_back((weight*dp.back()[n-k]).val());
            }}
            return ans;
        }}"""


def infer_forests(s, oracle, seed, log):
    if (
        s.kind != "vector"
        or s.domain.cases
        or len(s.fields) != 3
        or s.output.get("offset") != -1
        or "modulus" not in s.output
        or len(s.lengths) != 1
    ):
        return []
    n = s.output["length"]
    (m,) = s.lengths
    p = s.output["modulus"]
    cols = columns(s)
    if (
        len(cols) != 2
        or not all(c.attr and c.minimum == 1 for c in cols)
        or s.fields[cols[0].array].get("offset")
        or n == m
        or n not in s.fields
        or s.fields[n]["min"] < 2
        or s.fields[n]["max"] > 20
        or s.fields[m]["max"] >= min(p, 1 << 29)
        or not 4 <= s.small_bounds(n)[1] <= 10
        or not 4 <= s.small_bounds(m)[1] <= 14
        or not prime(p)
    ):
        return []
    link = {"kind": "bound", "left": n, "right": m, "coeff": [0, 1, 1, 1]}
    rules = [link] + [{"kind": "bound", "left": ref(c).replace("$i", "*"), "right": n} for c in cols]
    if not all(r in s.domain.constraints for r in rules) or len(s.domain.constraints) != 3:
        return []

    def point(size, edges):
        return {n: size, m: len(edges), **make_rows(cols, edges)}

    unit = point(2, [(1, 2)])
    if not valid_probe(s, unit):
        return []
    base = oracle.ask(unit)[0]
    if not base:
        return []
    models = [
        ForestRows(n, m, cols, p, kind, d, base * pow(2, -d, p) % p)
        for d in range(3)
        for kind in ("subset", "ordered", "with", "without")
    ]

    def probes():
        # A parallel edge changes only the sampling measure. A path
        # and disjoint pair with equal edge counts separate size weights.
        yield point(2, [(1, 2)] * 2)
        yield point(3, [(1, 2), (2, 3)])
        for edges in ([(1, 2), (2, 3), (3, 4)], [(1, 2), (3, 4), (1, 2)], [(1, 2), (2, 3), (3, 1)]):
            yield point(4, edges)
        rng = Random(seed)
        for _ in range(35):
            v = rng.randint(2, 4)
            yield point(v, [tuple(rng.sample(range(1, v + 1), 2)) for _ in range(rng.randint(v - 1, 4))])

    return identify(s, oracle, models, (x for x in probes() if valid_probe(s, x)), log)
