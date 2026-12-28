"""Recover a symmetric bivariate product from square prefix sums."""

from dataclasses import asdict, dataclass
from math import comb, gcd, isqrt

from choices import columns, make_rows, ref
from identify import identify
from indexed import Column, Plan
from linear_fit import solve_mod
from series_product import prime


def mass(factors, limit, mod):
    dp = {(0, 0): 1}
    for f in factors:
        dest = {}
        for (i, j), x in dp.items():
            for (a, b), y in f.items():
                if i + a <= limit and j + b <= limit and y:
                    key = (i + a, j + b)
                    dest[key] = (dest.get(key, 0) + x * y) % mod
        dp = dest
    return sum(dp.values()) % mod


def reconstruct(ask, depth, labels, mod):
    """Recover K_g on [0,depth]^2, using copies of K_1 as probes.

    Remove the constant term by binomial inversion. Assume symmetry
    and a small positive edge multiplicity.
    When a factor hits the boundary (d,j), all remaining k factors
    must have first coordinate zero. Each then spends at least one
    unit on the other axis. In descending k the only new coefficient
    has j=d-k. Its multiplier is known, even for the anchor itself.
    """
    constant = ask(0, (1,))

    def measure(d, k, head=()):
        if not constant:
            return ask(d, head + (1,) * k)
        total = 0
        for j in range(k + 1):
            row = head + (1,) * j
            total += comb(k, j) * (-constant) ** (k - j) * (ask(d, row) if row else 1)
        return total % mod

    square = measure(1, 2)
    r = isqrt(square // 2)
    if not r or 2 * r * r != square or gcd(2 * r, mod) != 1:
        return
    anchor = {(0, 1): r, (1, 0): r}
    for d in range(1, depth + 1):
        for k in reversed(range(d + 1)):
            if d == k == 1:
                continue
            q = k + 1
            delta = measure(d, q) - mass([anchor] * q, d, mod)
            scale = q * (2 if k else 1) * r**k
            anchor[d, d - k] = anchor[d - k, d] = delta * pow(scale, -1, mod) % mod
    result = {1: anchor}
    for g in labels:
        if g == 1:
            continue
        f = {}
        for d in range(depth + 1):
            for k in reversed(range(d + 1)):
                delta = measure(d, k, (g,)) - mass([f] + [anchor] * k, d, mod)
                scale = (2 if k else 1) * r**k
                f[d, d - k] = f[d - k, d] = delta * pow(scale, -1, mod) % mod
        result[g] = f
    anchor[0, 0] = constant
    return result


def pieces(g, u, v):
    # Interval along the opposite diagonal, its endpoints, two parallel
    # half lines, and a point mass for skipping the item.
    a, b = min(u, v), max(u, v)
    return (
        int(u + v == g),
        int(a == 0 and b == g) * (1 + (g == 0)),
        int(a > 0 and b - a == g) * (1 + (g == 0)),
        int(b == 0),
        int(g == b == 0),
    )


@dataclass(frozen=True)
class BoxProduct:
    length: str
    limit: str
    cols: tuple[Column, ...]
    weights: tuple
    mod: int

    def describe(self):
        return {"topology": "symmetric product", "operator": "square observations", **asdict(self)}

    def evaluate(self, x):
        d = x[self.limit]

        def step(g):
            out = {}
            for u in range(d + 1):
                for v in range(d + 1):
                    w = sum(a * b for a, b in zip(self.weights, pieces(g, u, v), strict=True)) % self.mod
                    if w:
                        out[u, v] = w
            return out

        a, b = self.cols
        return mass((step(abs(a.value(x, i) - b.value(x, i))) for i in range(x[self.length])), d, self.mod)

    def bounded_evaluate(self, x):
        if x[self.limit] <= 10 and x[self.length] <= 16:
            return self.evaluate(x)

    def plans(self, s):
        n, w = s.fields[self.length]["max"], s.fields[self.limit]["max"] + 1
        line, edge, ray, skip, origin = self.weights
        if n * w * w >= 2**31:
            return
        # Only one triangle needs to be evaluated. Both prefix tables
        # are filled on the square for direct indexing.
        prefix = int(bool(line)) + int(bool(ray))
        terms = 2 * prefix + 2 * bool(edge) + bool(skip or origin)
        work = n * (prefix * w * w + terms * w * (w + 1) // 2)
        cells = (2 + prefix) * w * w
        yield Plan(
            "box-product",
            "O(N D²)",
            work,
            cells,
            s.input_bytes() + 65536 + 4 * cells + 128 * w,
            "modint",
            (
                "symmetric per-item kernel",
                "square cumulative readout",
            ),
        )

    def cpp(self, plan):
        from recurrence import weighted_sum

        a, b = self.cols
        line, edge, ray, skip, origin = self.weights
        buffers = []
        update = []
        code = []
        terms = []
        if line:
            buffers.append("Grid anti=dp;")
            update.append("anti[u][v]=dp[u][v]+(u&&v<d?anti[u-1][v+1]:Mint(0));")
            code.append("""
            Mint segment=0;
            if(u+v>=g){
                int lo=max(0LL,g-v);
                segment=anti[u-lo][v-g+lo];
                if(u>g&&v<d)segment-=anti[u-g-1][v+1];
            }""")
            terms.append((line, "segment"))
        if ray:
            buffers.append("Grid diag=dp;")
            update.append("diag[u][v]=dp[u][v]+(u&&v?diag[u-1][v-1]:Mint(0));")
            code.append("""
            Mint sides=0;
            if(u>g&&v)sides+=diag[u-g-1][v-1];
            if(v>g&&u)sides+=diag[u-1][v-g-1];""")
            terms.append((ray, "sides"))
        if edge:
            code.append("Mint ends=0;if(u>=g)ends+=dp[u-g][v];if(v>=g)ends+=dp[u][v-g];")
            terms.append((edge, "ends"))
        if skip:
            terms.append((skip, "dp[u][v]"))
        if origin:
            terms.append((origin, "(g==0?dp[u][v]:Mint(0))"))
        pre = "".join(update)
        return f"""#include <atcoder/modint>
        Answer solve(const Input& x){{
            using Mint=atcoder::static_modint<{self.mod}>;
            using Grid=vector<vector<Mint>>;
            int d=x.{self.limit};
            // dp[u][v] は 2 つの消費量がそれぞれ u, v 以下になる場合の数。
            Grid dp(d+1,vector<Mint>(d+1,1)),next=dp;
            {"".join(buffers)}
            for(int i=0;i<x.{self.length};++i){{
                long long g=abs((long long){a.cpp()}-{b.cpp()});
                {f"for(int u=0;u<=d;++u)for(int v=0;v<=d;++v){{{pre}}}" if pre else ""}
                // 対称な 2 点には同じ値を記録する。
                for(int u=0;u<=d;++u)for(int v=0;v<=u;++v){{
                    {"".join(code)}
                    next[u][v]=next[v][u]={weighted_sum(terms, self.mod)};
                }}
                dp.swap(next);
            }}
            return dp[d][d].val();
        }}"""


def infer_box(s, oracle, log):
    if (
        s.domain.cases
        or s.domain.constraints
        or len(s.lengths) != 1
        or s.shifted
        or not s.output.get("modulus")
    ):
        return []
    n = next(iter(s.lengths))
    cols = columns(s)
    if len(cols) != 2 or any(
        s.fields[c.array].get("offset") or max(abs(c.minimum), abs(c.maximum)) >= 2**60 for c in cols
    ):
        return []
    params = s.fields.keys() - {n, *(c.array for c in cols)}
    if len(params) != 1:
        return []
    d = next(iter(params))
    if s.fields[d]["type"] not in ("int", "int64") or s.fields[d]["min"] != 0:
        return []
    p = s.output["modulus"]
    nl, nh = s.small_bounds(n)
    dl, dh = s.small_bounds(d)
    lo = max(s.small_bounds(ref(c))[0] for c in cols)
    hi = min(s.small_bounds(ref(c))[1] for c in cols)
    if not (nl == 1 and 4 <= nh <= 16 and dl == 0 and 3 <= dh <= 16 and hi - lo >= 4 and p > 17 and prime(p)):
        return []
    origin = max(lo, min(0, hi - 4))

    def point(limit, distances):
        return {n: len(distances), d: limit, **make_rows(cols, [(origin, origin + g) for g in distances])}

    def ask(limit, distances):
        return oracle.ask(point(limit, distances))

    depth = 3
    observed = reconstruct(ask, depth, range(5), p)
    if not observed:
        return []
    eqs = [
        (*pieces(g, u, v), f.get((u, v), 0))
        for g, f in observed.items()
        for u in range(depth + 1)
        for v in range(u + 1)
    ]
    weights = solve_mod(eqs, p)
    if weights is None:
        return []
    log("box", depth=depth, coefficients=len(eqs), directions=weights)
    model = BoxProduct(n, d, cols, tuple(weights), p)
    probes = (
        point(r, g)
        for r in range(2, min(5, dh) + 1)
        for g in ((2, 3), (1, 3, 0), (0, 4), (2, 0, 2), (3, 3), (4, 1, 1))
    )
    return identify(s, oracle, [model], probes, log)


@dataclass(frozen=True)
class GeometricFactors:
    length: str
    column: str
    count: str
    weight: str
    scale: int
    bias: int
    cap: int

    def describe(self):
        return {
            "topology": "series product",
            "operator": "two degrees",
            "extraction": "partial fractions",
            **asdict(self),
        }

    def evaluate(self, x):
        count, target = x[self.count], x[self.weight]
        dp = {(0, 0): 1}
        for w in x[self.column]:
            nxt = {}
            step = self.scale * w + self.bias
            for (i, j), v in dp.items():
                for c in range(min(count - i, (target - j) // step) + 1):
                    key = i + c, j + step * c
                    nxt[key] = (nxt.get(key, 0) + v) % 998244353
            dp = nxt
        return dp.get((count, target), 0)

    def bounded_evaluate(self, x):
        if x[self.count] <= 15 and x[self.weight] <= 300 and x[self.length] <= 20:
            return self.evaluate(x)

    def plans(self, s):
        n = s.fields[self.length]["max"]
        high = s.fields[self.weight]["max"]
        # Total denominator degree over all distinct poles is bounded by
        # the sum of all ordered pair distances between transformed weights.
        degree = 2 * (n - 1) * self.scale * self.cap
        if degree > 1 << 21 or high >= 2**63:
            return
        terms = degree + n
        work = terms * (6 * n * n + 4 * high.bit_length() * (degree.bit_length() + 2))
        yield Plan(
            "double-coefficient",
            "O((N^2 + log(T+1) log(D+1)) D)",
            work,
            terms * (2 * n + 24),
            8 * terms * (n + 16) + 65536,
            "modint",
        )

    def cpp(self, plan):
        from series_product import rational_halving

        return f"""
        #include <atcoder/convolution>
        #include <atcoder/modint>
        using Mint=atcoder::modint998244353;
        using Poly=vector<Mint>;

        Mint coefficient(Poly p,Poly q,long long k){{
            {rational_halving("Mint(0)")}
            return p[0]/q[0];
        }}

        // 多項式に 1-z^d を掛ける。
        void difference(Poly& row,int d){{
            int len=row.size();
            row.resize(len+d);
            for(int j=len-1;j>=0;--j)row[j+d]-=row[j];
        }}

        Answer solve(const Input& x){{
            const long long s=x.{self.count},target=x.{self.weight};
            map<int,int> counts;
            for(int v:x.{self.column})++counts[{self.scale}*v+{self.bias}];
            Mint result=0;
            for(auto [a,r]:counts){{
                // 個数を表す変数について部分分数分解し、重複度 r の極の周りで r 項まで展開する。
                __int128 remain=target-__int128(a)*s;
                if(remain<0)break;
                vector<Poly> row(r,Poly(1));
                row[0][0]=1;
                Poly q{{1}};
                Mint sign=1;
                for(int v:x.{self.column}){{
                    int b={self.scale}*v+{self.bias};
                    if(a==b)continue;
                    int d=abs(a-b),shift=b>a?d:0;
                    // 負の指数は分子と分母を同時にずらして解消する。
                    if(b<a)remain-=d,sign=-sign;
                    for(int i=0;i<r;++i)difference(q,d);
                    for(int i=1;i<r;++i){{
                        for(int t=0;t<i;++t)difference(row[i],d);
                        for(int j=0;j<int(row[i-1].size());++j)
                            row[i][j+shift]+=b>a?-row[i-1][j]:row[i-1][j];
                    }}
                    for(int i=0;i<r-1;++i)for(int t=i+1;t<r;++t)difference(row[i],d);
                }}
                if(remain<0)continue;
                // 同じ極に属する係数を二項係数でまとめ、残った重みの次数を取り出す。
                Poly p(q.size());
                Mint ways=sign;
                for(int j=0;j<r;++j){{
                    for(int i=0;i<int(row[r-1-j].size());++i)p[i]+=ways*row[r-1-j][i];
                    ways*=Mint(s)+j+1;
                    ways/=j+1;
                }}
                result+=coefficient(p,q,(long long)remain);
            }}
            return result.val();
        }}"""


def infer_geometric(s, oracle, seed, log):
    from itertools import permutations
    from random import Random

    from indexed import weight_cap

    if (
        s.kind != "modular"
        or s.output["modulus"] != 998244353
        or s.exponential
        or not (layout := s.integer_sequence(2, constraints=("column_cap",)))
    ):
        return []
    n, p, axes = layout
    if (
        len(axes) != 2
        or s.fields[n]["max"] > 40
        or s.small_bounds(n)[0] != 1
        or not 4 <= s.small_bounds(n)[1] <= 12
    ):
        return []
    a, b = s.small_bounds(p + "[$i]")
    if a != 1 or b < 4 or s.fields[p]["element"]["min"] < 1:
        return []
    cap = weight_cap(s, n, columns(s)[0])
    if not 12 <= cap <= 10000 or any(
        s.fields[k]["min"] < 0 or s.small_bounds(k)[0] > 1 or not 6 <= s.small_bounds(k)[1] <= 80
        for k in axes
    ):
        return []
    rng = Random(seed)
    for count, weight in permutations(axes):
        # A single item type isolates the first occupied degree, including
        # its slope and any offset per copy. Two copies must double it.
        steps = []
        for value in (1, 2, 3):
            seen = [v for v in range(1, 7) if oracle.ask({n: 1, p: [value], count: 1, weight: v}) == 1]
            if len(seen) != 1:
                break
            steps.append(seen[0])
        if len(steps) < 3:
            continue
        scale = steps[1] - steps[0]
        bias = steps[0] - scale
        if (
            scale < 1
            or 3 * scale + bias != steps[2]
            or steps[0] * 2 > 6
            or oracle.ask({n: 1, p: [1], count: 2, weight: 2 * steps[0]}) != 1
        ):
            continue
        model = GeometricFactors(n, p, count, weight, scale, bias, cap)
        if not any(model.plans(s)):
            continue
        probes = []
        for _ in range(54):
            t = rng.randint(2, 4)
            data = rng.choices((1, 2, 3), k=t)
            copies = rng.randint(1, 4)
            target = sum(scale * w + bias for w in rng.choices(data, k=copies))
            if target > s.small_bounds(weight)[1]:
                target = rng.randint(1, 6)
            probes.append({n: t, p: data, count: copies, weight: target})
        if live := identify(s, oracle, [model], probes, log):
            return live
    return []
