"""Infer additive edge costs on closed walks without observing intermediate states."""

import itertools
from dataclasses import asdict, dataclass
from random import Random

from contract import cpp_char
from identify import identify, valid_probe
from indexed import Plan
from linear_fit import forward, term


@dataclass(frozen=True)
class ClosedSteps:
    length: str
    word: str
    up: str
    down: str
    mod: int
    base: tuple
    above: tuple
    below: tuple

    def describe(self):
        return dict(topology="closed walk", operator="edge crossings", **asdict(self))

    def evaluate(self, x):
        n = x[self.length]
        cells = {0: (1, term(self.base, n - 1) % self.mod)}
        for j, c in enumerate(x[self.word]):
            next_row = {}
            for h, (count, total) in cells.items():
                for direction in (1, -1):
                    if c == (self.down if direction == 1 else self.up) or abs(h + direction) > 2 * n - j - 1:
                        continue
                    weight = 0
                    if direction == 1:
                        weight = term(self.above, h) if h >= 0 else term(self.below, -h - 1)
                    a, b = next_row.get(h + direction, (0, 0))
                    next_row[h + direction] = (
                        (a + count) % self.mod,
                        (b + total + weight * count) % self.mod,
                    )
            cells = next_row
        return cells.get(0, (0, 0))[1]

    def bounded_evaluate(self, x):
        if x[self.length] <= 100:
            return self.evaluate(x)

    def plans(self, s):
        n = s.fields[self.length]["max"]
        size = s.domain.total.get(self.length, n * (s.domain.cases or {}).get("max", 1))
        yield Plan(
            "closed-walk",
            "O(N²)",
            size * (n * 12 + 30),
            4 * n + 2,
            s.input_bytes() + 20 * n + 65536,
            "modint",
            (
                "wildcards sum over all completions returning to zero",
                "edge contributions are additive and polynomial on each side of zero",
            ),
        )

    def cpp(self, plan):
        def values(row):
            return "{" + ", ".join(map(str, row)) + "}"

        return f"""
        #include <atcoder/modint>
        using Mint=atcoder::static_modint<{self.mod}>;
        Answer solve(const Input& x){{
            int n=x.{self.length};
            const auto& s=x.{self.word};
            // 階差から長さごとの基準値と、高さごとの追加点を復元する。
            auto take=[](vector<Mint>& a){{
                Mint v=a[0];
                for(int j=1;j<int(a.size());++j)a[j-1]+=a[j];
                return v;
            }};
            vector<Mint> base={values(self.base)},pos={values(self.above)},neg={values(self.below)};
            vector<Mint> weight(2*n);
            Mint initial=0;
            for(int i=0;i<n;++i){{
                initial=take(base);
                weight[n+i]=take(pos);
                weight[n-i-1]=take(neg);
            }}
            // 上向きに i 回、下向きに j 回進んだ経路の個数と得点の総和。
            vector<Mint> count(n+1),sum(n+1);
            count[0]=1;
            sum[0]=initial;
            for(int i=0;i<=n;++i){{
                for(int j=0;j<=n;++j){{
                    if(i+j==0)continue;
                    char c=s[i+j-1];
                    // 同じ辺の往復の寄与を、上向きに通るときにまとめて加える。
                    if(i && c!={cpp_char(self.down)})sum[j]+=weight[n+i-1-j]*count[j];
                    else count[j]=sum[j]=0;
                    if(j && c!={cpp_char(self.up)}){{
                        count[j]+=count[j-1];
                        sum[j]+=sum[j-1];
                    }}
                }}
            }}
            return sum[n].val();
        }}"""


def infer_steps(s, oracle, seed, log):
    if len(s.fields) != 2 or not 2 <= s.output.get("modulus", 0) < 1 << 31:
        return []
    for word, spec in s.fields.items():
        if spec["type"] == "string" and spec.get("scale") == 2:
            return infer_corners(s, oracle, seed, log, word, spec) or infer_closed_steps(
                s, oracle, seed, log, word, spec
            )
    return []


def infer_closed_steps(s, oracle, seed, log, word, spec):
    n = spec["length"]
    chars = spec["alphabet"]
    lo, hi = s.small_bounds(n)
    if len(chars) not in (2, 3) or lo != 1 or hi < 5:
        return []
    mod = s.output["modulus"]
    limit = min(hi, 8)

    def point(w):
        return {n: len(w) // 2, word: w}

    models = []
    for blank in chars if len(chars) == 3 else [""]:
        up, down = [c for c in chars if c != blank]
        data = []
        for i in range(1, limit + 1):
            words = [(up + down) * i, up * i + down * i, down * i + up * i]
            if not all(valid_probe(s, point(w)) for w in words):
                break
            data.append([oracle.ask(point(w)) for w in words])
        if len(data) < 5:
            continue
        # Each up-crossing of an edge has a matching down-crossing. Fix
        # the weight on [0,1] at zero and put its contribution in base.
        base = forward([r[0] for r in data], mod)

        def kernel(j, data=data):
            sums = [0] + [(r[j] - r[0]) % mod for r in data]
            return forward([(b - a) % mod for a, b in itertools.pairwise(sums)], mod)

        above, below = kernel(1), kernel(2)
        if base and above and below and any(base + above + below):
            models.append(ClosedSteps(n, word, up, down, mod, base, above, below))
    if not models:
        return []

    def probes():
        rng = Random(seed)
        for i in range(40):
            m = models[i % len(models)]
            k = limit - i % 3
            path = list((m.up + m.down) * k)
            rng.shuffle(path)
            wild = next((c for c in chars if c not in (m.up, m.down)), None)
            if wild and i % 3:
                for j in rng.sample(range(2 * k), i % (2 * k) + 1):
                    path[j] = wild
            x = point("".join(path))
            if valid_probe(s, x):
                yield x

    return identify(s, oracle, models, probes(), log)


@dataclass(frozen=True)
class CornerSeries:
    length: str
    word: str
    horizontal: str
    mod: int
    ratio: tuple
    weight: tuple

    def describe(self):
        return dict(topology="monotone coordinates", operator="triangular convolution", **asdict(self))

    def evaluate(self, x):
        n = x[self.length]
        a, b = self.ratio
        k = [1]
        for i in range(n):
            k.append(k[-1] * (a + b * i) % self.mod)
        terms = []
        row = col = 0
        last = self.horizontal
        for c in x[self.word]:
            if c == self.horizontal:
                if last != c and row >= col:
                    value = k[row] + sum(t * k[row - h] for h, t in terms)
                    gap = row - col
                    terms.append((col, value * term(self.weight, gap) * pow(k[gap], -1, self.mod) % self.mod))
                col += 1
            else:
                row += 1
            last = c
        return (k[n] + sum(t * k[n - h] for h, t in terms)) % self.mod

    def bounded_evaluate(self, x):
        if x[self.length] <= 200:
            return self.evaluate(x)

    def plans(self, s):
        n = s.fields[self.length]["max"]
        if n >= 1 << 24:
            return
        size = s.domain.total.get(self.length, n * (s.domain.cases or {}).get("max", 1))
        assumptions = (
            "the baseline has an affine successive ratio",
            "corners interact through the same translated kernel",
        )
        yield Plan(
            "corner-series",
            "O(N²)",
            size * (2 * n + 30),
            8 * n,
            s.input_bytes() + 64 * n + 65536,
            "modint",
            assumptions,
        )
        # Both coordinates increase. At a given recursion depth the
        # convolution spans sum to O(n), even on an irregular path.
        width = 1 << (3 * n).bit_length()
        if (self.mod - 1) % width == 0:
            yield Plan(
                "monotone-convolution",
                "O(N log² N)",
                size * (6 * n.bit_length() ** 2 + 50),
                8 * n + 6 * width,
                s.input_bytes() + 64 * n + 24 * width + 65536,
                "modint",
                assumptions,
            )

    def cpp(self, plan):
        fast = plan.schedule == "monotone-convolution"
        include = "convolution" if fast else "modint"
        if fast:
            compute = """
            // 左半分の確定した値を、座標の差を添字とする畳み込みで右半分へ加える。
            auto solve_range=[&](auto&& self,int l,int r)->void{
                if(r-l<=80){
                    direct(l,r);
                    return;
                }
                int m=(l+r)/2;
                self(self,l,m);
                int start=row[m]-col[m-1];
                vector<Mint> values(col[m-1]-col[l]+1);
                for(int j=l;j<m;++j)values[col[j]-col[l]]=dp[j];
                vector<Mint> part(kernel.begin()+start,kernel.begin()+row[r-1]-col[l]+1);
                auto prod=atcoder::convolution(move(values),move(part));
                for(int j=m;j<r;++j)dp[j]+=prod[row[j]-col[l]-start];
                self(self,m,r);
            };
            solve_range(solve_range,0,int(dp.size()));"""
        else:
            compute = "direct(0,int(dp.size()));"
        weights = ", ".join(map(str, self.weight))
        return f"""#include <atcoder/{include}>
        Answer solve(const Input& x){{
            using Mint=atcoder::static_modint<{self.mod}>;
            int n=x.{self.length};
            // 同じ記号をまとめたときの値と、曲がり角ごとの補正係数を用意する。
            vector<Mint> kernel(n+1,1),scale(n+1),delta={{{weights}}};
            for(int i=0;i<n;++i)kernel[i+1]=kernel[i]*(Mint({self.ratio[0]})+Mint({self.ratio[1]})*i);
            Mint inverse=kernel[n].inv();
            for(int i=n;i>=0;--i){{
                scale[i]=inverse;
                if(i)inverse*=Mint({self.ratio[0]})+Mint({self.ratio[1]})*(i-1);
            }}
            for(auto& v:scale){{
                v*=delta[0];
                for(int j=1;j<int(delta.size());++j)delta[j-1]+=delta[j];
            }}
            // 曲がり角までに読んだ二つの記号の個数を記録する。
            int u=0,v=0;
            bool vertical=false;
            vector<int> row,col;
            for(char c:x.{self.word}){{
                if(c=={cpp_char(self.horizontal)}){{
                    if(vertical && v>=u)row.push_back(v),col.push_back(u);
                    ++u;
                    vertical=false;
                }}else{{
                    ++v;
                    vertical=true;
                }}
            }}
            vector<Mint> dp;
            for(int i:row)dp.push_back(kernel[i]);
            auto direct=[&](int l,int r){{
                for(int i=l;i<r;++i){{
                    for(int j=l;j<i;++j)dp[i]+=dp[j]*kernel[row[i]-col[j]];
                    dp[i]*=scale[row[i]-col[i]];
                }}
            }};
            {compute}
            Mint ans=kernel[n];
            for(int i=0;i<int(dp.size());++i)ans+=dp[i]*kernel[n-col[i]];
            return ans.val();
        }}"""


def infer_corners(s, oracle, seed, log, word, f):
    from series_product import prime

    n = f["length"]
    chars = f["alphabet"]
    if (
        len(chars) != 2
        or word not in s.domain.relative_counts
        or s.domain.counts[word] != {c: (1, 1) for c in chars}
    ):
        return []
    mod = s.output["modulus"]
    lo, hi = s.small_bounds(n)
    if lo != 1 or not 5 <= hi <= 30 or not prime(mod):
        return []

    def point(w):
        return {n: len(w) // 2, word: w}

    def ask(w):
        return oracle.ask(point(w))

    models = []
    d = min(hi, 6)
    for a, b in (chars, chars[::-1]):
        # No corners: recover K(r+1)/K(r) directly, then exclude all
        # zeros of the denominator in the production range.
        if not ask(a + b):
            continue
        k = [1] + [ask(a * i + b * i) for i in range(1, d + 1)]
        if not all(k):
            continue
        u = k[1]
        v = (k[2] * pow(u, -1, mod) - u) % mod
        if not all(k[i + 1] == k[i] * (u + i * v) % mod for i in range(d)):
            continue
        if v and (-u * pow(v, -1, mod)) % mod < s.fields[n]["max"]:
            continue
        # One isolated corner with gap zero and, separately, every
        # positive gap. The ratio to the baseline removes the two tails.
        values = [(ask((a + b) * 2) - k[2]) * pow(u * u, -1, mod) % mod]
        values.extend((ask(b * i + a * i) * pow(k[i], -1, mod) - 1) % mod for i in range(1, d + 1))
        weight = forward(values, mod)
        if weight and any(weight):
            models.append(CornerSeries(n, word, a, mod, (u, v), weight))

    def probes():
        rng = Random(seed)
        for m in models:
            a = m.horizontal
            b = next(c for c in chars if c != a)
            # Isolate interactions between two corners; vary their
            # separation independently of the initial height.
            for i in range(3):
                for gap in range(2):
                    yield point(a * i + b * (i + gap) + a + b + a * (d - i - 1) + b * (d - i - gap - 1))
        for i in range(32):
            size = min(hi, 9) - i % 3
            yield point("".join(rng.sample(chars * size, 2 * size)))

    return identify(s, oracle, models, probes(), log)
