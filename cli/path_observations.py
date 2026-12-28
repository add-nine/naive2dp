"""Recover word statistics inside a walk by undoing the mixing on path graphs."""

from dataclasses import asdict, dataclass
from random import Random

from choices import columns, make_rows, ref
from identify import identify
from indexed import Column, Plan
from series_product import prime


def mobius(values, sign, p):
    a = list(values)
    for j in range((len(a) - 1).bit_length()):
        for i in range(len(a)):
            if i >> j & 1:
                a[i] = (a[i] + sign * a[i ^ (1 << j)]) % p
    return a


def undo_walk(samples, normalized, p):
    """Invert f -> E[f(labels at visited sites)] for a binary labelled path.

    In the multilinear basis, pulling back a monomial replaces every step
    index i by a site index <= i, merges duplicates and drops terms using
    the zero-labelled origin. Only the straight prefix preserves the mask.
    """
    d = (len(samples) - 1).bit_length()
    paths = [(0, ())]
    for _ in range(d):
        paths = [(v, h + (v,)) for u, h in paths for v in ((u + 1, u - 1) if u else (1,))]
    weights = [pow(2, -sum(v > 0 for v in h[:-1]), p) if normalized else 1 for _, h in paths]
    mixed = mobius(samples, -1, p)
    original = [0] * len(mixed)
    for i in reversed(range(len(mixed))):
        if not mixed[i]:
            continue
        column = {}
        for (_, h), weight in zip(paths, weights, strict=True):
            j = 0
            for t, v in enumerate(h):
                if i >> t & 1:
                    if not v:
                        break
                    j |= 1 << (v - 1)
            else:
                column[j] = (column.get(j, 0) + weight) % p
        if not column.get(i):
            return None
        c = original[i] = mixed[i] * pow(column[i], -1, p) % p
        for j, v in column.items():
            mixed[j] = (mixed[j] - c * v) % p
    return mobius(original, 1, p)


def scattered(layers, p):
    # Invert the sum over all scattered subwords. The empty response is
    # unavailable, so use the first identically vanishing order to fix it.
    coeff = {}
    for d, ys in enumerate(layers, 1):
        for i, y in enumerate(ys):
            w = tuple(i >> j & 1 for j in range(d))
            coeff[w] = (
                y
                - sum(
                    coeff[tuple(b for j, b in enumerate(w) if mask >> j & 1)]
                    for mask in range(1, (1 << d) - 1)
                )
            ) % p
    depth = len(layers)
    offsets = {(-1) ** (depth + 1) * v % p for w, v in coeff.items() if len(w) == depth}
    if len(offsets) != 1:
        return None
    (c,) = offsets
    coeff[()] = c
    return tuple((w, v) for w, z in coeff.items() if (v := (z + (-1) ** len(w) * c * bool(w)) % p))


@dataclass(frozen=True)
class WalkStatistics:
    n: str
    m: str
    steps: str
    edge: tuple[Column, Column]
    letter: Column
    mod: int
    normalized: bool
    terms: tuple

    def describe(self):
        return {"topology": "walk", "operator": "scattered-series", **asdict(self)}

    def states(self):
        return sorted(
            {()} | {w[:i] for w, c in self.terms for i in range(1, len(w) + 1)}, key=lambda w: (len(w), w)
        )

    def evaluate(self, x):
        n, p = x[self.n], self.mod
        g = [[] for _ in range(n)]
        for i in range(x[self.m]):
            u, v = (c.value(x, i) - 1 for c in self.edge)
            g[u].append(v)
            g[v].append(u)
        states = self.states()
        dp = [dict.fromkeys(states, 0) for _ in range(n)]
        dp[0][()] = 1
        for _ in range(x[self.steps]):
            new = [dict.fromkeys(states, 0) for _ in range(n)]
            for u, row in enumerate(g):
                if not row:
                    continue
                scale = pow(len(row), -1, p) if self.normalized else 1
                for v in row:
                    b = self.letter.value(x, v) - self.letter.minimum
                    for w in states:
                        val = dp[u][w] + (dp[u][w[:-1]] if w and w[-1] == b else 0)
                        new[v][w] = (new[v][w] + scale * val) % p
            dp = new
        return sum(row[w] * c for row in dp for w, c in self.terms) % p

    def plans(self, s):
        n, m, k = (s.fields[t]["max"] for t in (self.n, self.m, self.steps))
        d = len(self.states())
        cells = 2 * n * d + 2 * n + 2 * m
        yield Plan(
            "walk-subwords",
            "O(K (M+N) D)",
            k * (2 * m + 2 * n) * d + 50 * n,
            cells,
            s.input_bytes() + cells * 4 + 65536,
            "modint",
            ("binary site labels", "bounded scattered degree"),
        )

    def cpp(self, plan):
        a, b = self.edge
        ids = {w: i for i, w in enumerate(self.states())}
        updates = "".join(
            f"if({self.letter.cpp()}=={self.letter.minimum + w[-1]})next[i][{i}]+=next[i][{ids[w[:-1]]}];"
            for w, i in reversed(ids.items())
            if w
        )
        dot = "+".join(f"row[{ids[w]}]*{c}" for w, c in self.terms)
        return f"""
        #include <atcoder/modint>
        Answer solve(const Input& x){{
            using mint=atcoder::static_modint<{self.mod}>;
            using Row=array<mint,{len(ids)}>;
            int n=x.{self.n},m=x.{self.m};
            vector<pair<int,int>> edges(m);
            vector<int> degree(n);
            for(int i=0;i<m;++i){{
                int u={a.cpp()}-1,v={b.cpp()}-1;
                edges[i]={{u,v}};
                ++degree[u];++degree[v];
            }}
            vector<mint> scale(n,1);
            {"for(int i=0;i<n;++i)if(degree[i])scale[i]=mint(degree[i]).inv();" if self.normalized else ""}
            vector<Row> dp(n);
            dp[0][0]=1;
            for(int t=0;t<x.{self.steps};++t){{
                // 辺をたどる前に出発点ごとの重みを掛ける。
                for(int i=0;i<n;++i)for(auto& v:dp[i])v*=scale[i];
                vector<Row> next(n);
                for(auto [u,v]:edges)for(int j=0;j<{len(ids)};++j){{
                    next[v][j]+=dp[u][j];
                    next[u][j]+=dp[v][j];
                }}
                // 到着点の記号を末尾に使う部分列を長い順に加える。
                for(int i=0;i<n;++i){{{updates}}}
                dp.swap(next);
            }}
            mint ans=0;
            for(auto& row:dp)ans+={dot};
            return ans.val();
        }}"""


def infer_walk_statistics(s, oracle, seed, log):
    if (
        s.kind != "modular"
        or s.missing is not None
        or s.shifted
        or s.domain.cases
        or len(s.fields) != 5
        or len(s.lengths) != 2
        or len(s.domain.constraints) != 2
    ):
        return []
    n, m = sorted(s.lengths, key=lambda name: len(columns(s, name)))
    labels, edges = columns(s, n), columns(s, m)
    if len(labels) != 1 or len(edges) != 2:
        return []
    (letter,) = labels
    if (
        letter.maximum - letter.minimum != 1
        or s.small_bounds(ref(letter)) != (letter.minimum, letter.maximum)
        or any(
            c.minimum != 1
            or s.small_bounds(ref(c))[0] != 1
            or {"kind": "bound", "left": ref(c).replace("$i", "*"), "right": n} not in s.domain.constraints
            for c in edges
        )
    ):
        return []
    (k,) = s.fields.keys() - {n, m, letter.array, edges[0].array}
    if any(s.fields[t]["type"] != "int" for t in (n, m, k)):
        return []
    p = s.output["modulus"]
    depth = min(
        5,
        s.small_bounds(n)[1] - 1,
        s.small_bounds(m)[1],
        s.small_bounds(k)[1],
        *(s.small_bounds(ref(c))[1] - 1 for c in edges),
    )
    if (
        depth < 3
        or not 1 <= s.fields[n]["min"] <= s.small_bounds(n)[0] <= 2
        or s.small_bounds(m)[0] != 1
        or not 0 <= s.fields[k]["min"] <= s.small_bounds(k)[0] <= 1
        or not max(1000, 2 * s.fields[m]["max"]) < p < 2**31
        or not prime(p)
    ):
        return []

    def point(bits, arcs, t):
        return {
            n: len(bits),
            m: len(arcs),
            k: t,
            letter.array: [v + letter.minimum for v in bits],
            **make_rows(edges, arcs),
        }

    data = []
    models = []
    for d in range(1, depth + 1):
        path = [(j, j + 1) for j in range(1, d + 1)]
        data.append(
            [oracle.ask(point([0] + [mask >> j & 1 for j in range(d)], path, d)) for mask in range(1 << d)]
        )
        if d < min(4, depth):
            continue
        for normalized in (True, False):
            layers = [undo_walk(y, normalized, p) for y in data]
            if None in layers:
                continue
            if terms := scattered(layers, p):
                models.append(WalkStatistics(n, m, k, edges, letter, p, normalized, terms))
        if models:
            break

    rng = Random(seed)

    def probes():
        for i in range(24):
            count = 3 + i % (depth - 1)
            bits = [rng.randrange(2) for _ in range(count)]
            arcs = [(rng.randrange(1, j), j) for j in range(2, count + 1)]
            yield point(bits, arcs, rng.randint(2, depth))

    return identify(s, oracle, models, probes(), log)
