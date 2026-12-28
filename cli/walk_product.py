"""Separate the factors of an ordered product by cutting all off-diagonal edges."""

from dataclasses import asdict, dataclass
from random import Random

from identify import identify
from indexed import Plan
from linear_fit import forward, term
from series_product import prime


@dataclass(frozen=True)
class WalkProduct:
    size: str
    length: str
    matrix: str
    mod: int
    reverse: bool
    mark: str
    head: tuple
    tail: tuple
    max_length: int

    def describe(self):
        return {"topology": "ordered elimination", "operator": "marked return walks", **asdict(self)}

    def weights(self, m):
        return [
            [start] + [term(a, i) % self.mod for i in range(m)]
            for start, a in enumerate((self.head, self.tail))
        ]

    def evaluate(self, x):
        n, m, a = x[self.size], x[self.length], x[self.matrix]
        p = self.mod
        head, tail = self.weights(m)
        if self.mark == "next":
            a = list(zip(*a))
        order = list(range(n))
        if not self.reverse:
            order.reverse()
        ans = [0] * n
        series = [1] + [0] * m
        for j, i in enumerate(order):
            active = order[: j + 1]
            # Paths from i using only vertices that have been introduced.
            row = [int(v == i) for v in active]
            factor = [1]
            for k in range(1, m + 1):
                for u, z in zip(active, row):
                    v = i if self.mark == "pivot" else u
                    ans[v] = (ans[v] + z * a[u][i] * head[k] * series[m - k]) % p
                row = [sum(z * a[u][v] for u, z in zip(active, row)) % p for v in active]
                factor.append(tail[k] * row[-1] % p)
            series = [sum(series[t - k] * factor[k] for k in range(t + 1)) % p for t in range(m + 1)]
        return ans

    def bounded_evaluate(self, x):
        if x[self.size] ** 3 * x[self.length] <= 150000:
            return self.evaluate(x)

    def plans(self, s):
        n, m = s.fields[self.size]["max"], s.fields[self.length]["max"]
        if max(n, m) > 512:
            return
        cells = n * n + 4 * n + 4 * (m + 1)
        work = n * m * (2 * (n + 1) ** 2 + 4 * (m + n + 2))
        yield Plan(
            "walk-product",
            "O(N³M + NM²)",
            work,
            cells,
            s.input_bytes() + cells * 16 + 65536,
            "modint",
            (
                "the factors are closed walks on nested principal submatrices",
                "length weights extrapolate from diagonal probes",
            ),
        )

    def cpp(self, plan):
        def table(a):
            return "{" + ", ".join(map(str, a)) + "}"

        # The requested degree is small. Emit the extrapolated values once.
        m = self.max_length
        return f"""
        #include <atcoder/modint>
        using Mint=atcoder::static_modint<{self.mod}>;
        Answer solve(const Input& x){{
            int n=x.{self.size},m=x.{self.length};
            const auto& a=x.{self.matrix};
            constexpr int head[]={table(self.weights(m)[0])};
            constexpr int tail[]={table(self.weights(m)[1])};
            vector<Mint> ans(n),series(m+1);
            series[0]=1;
            vector<int> active;
            for(int step=0;step<n;++step){{
                int i={"step" if self.reverse else "n-1-step"};
                active.push_back(i);
                vector<Mint> row(n),next(n),factor(m+1);
                row[i]=1;
                factor[0]=1;
                // 今までに追加した頂点だけを使い、i に戻る歩道を長さごとに数える。
                for(int k=1;k<=m;++k){{
                    fill(next.begin(),next.end(),0);
                    Mint scale=series[m-k]*head[k];
                    for(int u:active){{
                        ans[{"i" if self.mark == "pivot" else "u"}]+=row[u]*a{"[i][u]" if self.mark == "next" else "[u][i]"}*scale;
                        for(int v:active)next[v]+=row[u]*a{"[v][u]" if self.mark == "next" else "[u][v]"};
                    }}
                    row.swap(next);
                    factor[k]=row[i]*tail[k];
                }}
                // これまでの積に新しい頂点の因子を掛ける。
                for(int t=m;t>0;--t)
                    for(int k=1;k<=t;++k)series[t]+=series[t-k]*factor[k];
            }}
            Answer out;
            for(auto v:ans)out.push_back(v.val());
            return out;
        }}"""


def infer_walk_product(s, oracle, seed, log):
    if s.domain.constraints or s.domain.cases or len(s.fields) != 3 or s.kind != "vector":
        return []
    p = s.output.get("modulus", 0)
    n = s.output["length"]
    if not 3 <= p < 1 << 31 or not prime(p) or s.output.keys() - {"length", "modulus", "type", "line"}:
        return []
    for a, f in s.fields.items():
        if (
            f["type"] == "array"
            and f["length"] == n
            and f["element"]["type"] == "row"
            and f["element"].get("length") == n
        ):
            break
    else:
        return []
    if f.get("offset") or f.get("power_of_two") or f["element"].get("offset"):
        return []
    (m,) = s.fields.keys() - {a, n}
    if s.fields[m]["type"] not in ("int", "int64"):
        return []
    lo, hi = s.small_bounds(n)
    l, r = s.small_bounds(m)
    x, y = s.small_bounds(a + "[$i]")
    if lo != 1 or l != 1 or not 3 <= hi <= 10 or not 4 <= r <= 24 or x > 0 or y < 1:
        return []

    def ask(mat, k):
        return oracle.ask({n: len(mat), m: k, a: mat})

    one = [ask([[1]], k)[0] for k in range(1, r + 1)]
    head = forward(one, p)
    if not one[0] or head is None:
        return []
    # On a diagonal matrix, each pivot has just one closed walk per length.
    # Deconvolving the first coordinate on two loops exposes the other factor.
    diag = [ask([[1, 0], [0, 1]], k) for k in range(1, r + 1)]
    models = []
    for rev in (False, True):
        if [row[not rev] for row in diag] != one:
            continue
        b = [1]
        for k in range(1, r):
            rem = diag[k][rev] - sum(one[k - j] * b[j] for j in range(k))
            b.append(rem * pow(one[0], -1, p) % p)
        tail = forward(b[1:], p)
        if tail is not None:
            for mark in ("pivot", "next", "previous"):
                models.append(WalkProduct(n, m, a, p, rev, mark, head, tail, s.fields[m]["max"]))

    def probes():
        # A two-cycle distinguishes the marked endpoint from the pivot.
        # Direction first becomes observable on a cycle of length three.
        rng = Random(seed)
        for d in (2, 3):
            mat = [[int((j - i) % d == 1) for j in range(d)] for i in range(d)]
            yield {n: d, m: d, a: mat}
        for j in range(30):
            yield s.draw(rng, j)

    return identify(s, oracle, models, probes(), log)
