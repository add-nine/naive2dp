"""Discover a local summation limit and propagate truncated moments up a tree."""

from dataclasses import asdict, dataclass
from itertools import pairwise, permutations, product
from math import comb
from random import Random

from identify import identify, valid_probe
from indexed import Plan
from series_product import prime
from tree_series import Rooted


@dataclass(frozen=True)
class TransferSeries:
    tree: Rooted
    amounts: str
    param: str
    mod: int
    choices: tuple
    rate: tuple

    def describe(self):
        return dict(topology="rooted tree", operator="affine bounded sum", **asdict(self))

    def evaluate(self, x):
        # Binomial moments of the number passed to the parent. Use
        # Newton interpolation, independent of the exponential basis in C++.
        p = self.mod
        r = x[self.param]
        scale = self.rate[0] + self.rate[1] * r
        a, b, c = self.choices
        children = self.tree.children(x)

        def visit(i, depth):
            f = [1] + [0] * depth
            for v in children[i]:
                g = visit(v, depth + 1)
                f = [sum(f[k - l] * g[l] for l in range(k + 1)) % p for k in range(depth + 1)]
            if depth == 0:
                return f
            base = a + b * x[self.amounts][i] + c * r
            ans = []
            for k in range(1, depth + 1):
                row = [comb(base + scale * j, k) % p for j in range(k + 1)]
                total = 0
                for z in range(k + 1):
                    total += row[0] * f[z]
                    row = [(v - u) % p for u, v in pairwise(row)]
                ans.append(total % p)
            return ans

        return visit(0, 0)[0]

    def bounded_evaluate(self, x):
        if x[self.tree.size] <= 16:
            return self.evaluate(x)

    def plans(self, s):
        n = s.fields[self.tree.size]["max"]
        if n + 1 >= self.mod or n > 1024:
            return
        cells = n * n + 6 * n + 2
        yield Plan(
            "affine-sum-tree",
            "O(N³)",
            4 * n**3 + 24 * n * n,
            cells,
            s.input_bytes() + 4 * cells + 160 * n + 65536,
            "modint",
            (
                "the choices form an initial integer interval at each non-root vertex",
                "the interval length is affine in the sum of child values",
            ),
        )

    def cpp(self, plan):
        from linear_fit import linear_cpp

        limit = linear_cpp(self.choices, ("1", f"Mint(x.{self.amounts}[v])", "r"))
        rate = linear_cpp(self.rate, ("1", "r"))
        return f"""#include <atcoder/modint>
        Answer solve(const Input& x){{
            using Mint=atcoder::static_modint<{self.mod}>;
            {self.tree.traversal()}
            Mint r=x.{self.param},scale={rate};
            vector<int> depth(n);
            vector<Mint> inv(n+2,1),power(n+1,1);
            for(int v:order)if(v)depth[v]=depth[parent[v]]+1;
            for(int i=1;i<=n+1;++i)inv[i]=inv[i-1]/i;
            for(int i=1;i<=n;++i)power[i]=power[i-1]*scale;

            // 親に渡す値 t ごとに exp(t z) を足す。必要な次数は根までの距離で決まる。
            vector<vector<Mint>> dp(n);
            reverse(order.begin(),order.end());
            for(int v:order){{
                int d=depth[v];
                vector<Mint> f(d+1);
                f[0]=1;
                for(int u:g[v]){{
                    vector<Mint> next(d+1);
                    for(int i=0;i<=d;++i)
                        for(int j=0;i+j<=d;++j)next[i+j]+=f[i]*dp[u][j];
                    f.swap(next);
                }}
                if(v==0)return f[0].val();
                // t の範囲を等比数列の和として処理する。分子の定数項は相殺される。
                Mint limit={limit};
                vector<Mint> e(d+1,1);
                for(int i=1;i<=d;++i)e[i]=e[i-1]*limit;
                for(int i=0;i<=d;++i)e[i]*=inv[i];
                for(int i=0;i<=d;++i)f[i]*=power[i];
                dp[v].resize(d);
                // z で一つ次数を下げ、定数項が 1 の (exp(z)-1)/z で割る。
                for(int k=0;k<d;++k){{
                    for(int i=0;i<=k+1;++i)dp[v][k]+=f[i]*e[k+1-i];
                    for(int i=0;i<k;++i)dp[v][k]-=dp[v][i]*inv[k+1-i];
                }}
            }}
            return 0;
        }}"""


def fit_bounds(s, oracle, seed, log, tree, arr, key):
    p = s.output["modulus"]
    lo, hi = s.small_bounds(arr + "[$i]")
    start, end = s.small_bounds(key)
    if lo != 0 or not 1 <= hi <= 20 or start != 0 or not 1 <= end <= 20:
        return []

    def chain(values, r):
        return {**tree.plant(range(len(values) - 1)), arr: values, key: r}

    a = oracle.ask(chain([0, 0], 0))
    b = (oracle.ask(chain([0, 1], 0)) - a) % p
    c = (oracle.ask(chain([0, 0], 1)) - a) % p
    if not b or max(a, b, c) > 64:
        return []
    rates = []
    for r in (0, 1):
        # Compare a chain against two independent leaves. The sum of
        # 0,...,count-1 is the sensitivity to the incoming child.
        count = a + b * hi + c * r
        delta = comb(count, 2) % p
        if not delta:
            return []
        change = oracle.ask(chain([0, 0, hi], r)) - (a + c * r) * count
        rates.append(change * pow(delta, -1, p) % p)
    u, v = rates[0], (rates[1] - rates[0]) % p
    if not v or max(u, v) > 64:
        return []
    model = TransferSeries(tree, arr, key, p, (a, b, c), (u, v))

    def probes():
        for val, r in product(range(2), repeat=2):
            yield chain([val, 1, 1], r)
            yield {**tree.plant([0, 0]), arr: [val, 1, 1], key: r}
        rng = Random(seed)
        for _ in range(24):
            n = rng.randint(3, min(5, s.small_bounds(tree.size)[1]))
            yield {
                **tree.plant([rng.randrange(i) for i in range(1, n)]),
                arr: [rng.randint(0, hi) for _ in range(n)],
                key: rng.randint(0, end),
            }

    return identify(s, oracle, [model], (x for x in probes() if valid_probe(s, x)), log)


def infer_transfers(s, oracle, seed, log):
    if (
        s.kind != "modular"
        or s.missing is not None
        or len(s.fields) != 4
        or s.domain.cases
        or len(s.domain.constraints) != 1
        or not prime(s.output["modulus"])
    ):
        return []
    rule = s.domain.constraints[0]
    if rule["kind"] != "parents":
        return []
    k = rule["array"]
    n = s.fields[k]["length"]
    lo, hi = s.small_bounds(n)
    if lo > 2 or not 4 <= hi <= 16:
        return []
    for arr, key in permutations(sorted(set(s.fields) - {k, n})):
        a = s.fields[arr]
        if (
            a.get("length") != n
            or a.get("offset")
            or a.get("scale")
            or a.get("power_of_two")
            or a.get("element", {}).get("type") not in ("int", "int64")
            or a["element"]["min"] != 0
            or s.fields[key]["type"] not in ("int", "int64")
            or s.fields[key]["min"] != 0
        ):
            continue
        return fit_bounds(s, oracle, seed, log, Rooted(n, k, rule["base"], True), arr, key)
    return []
