"""Represent symmetric observations on integer partitions, independent of the element names."""

from collections import Counter
from dataclasses import asdict, dataclass
from functools import cache
from math import factorial, gcd, lcm, prod
from random import Random

from history import matches_observations
from identify import identify
from indexed import Plan
from linear_fit import unique_mixture
from series_product import prime


def parts(n, first=1):
    if n == 0:
        yield ()
    for i in range(first, n + 1):
        for tail in parts(n - i, i):
            yield (i, *tail)


def coefficients(lengths, width):
    # Assign one nonnegative integer to each indistinguishable cycle position.
    row = [1] + [0] * (width - 1)
    for d in lengths:
        for i in range(d, width):
            row[i] += row[i - d]
    return row


def generating_law(name, start, weights, mod):
    from scalar_sequence import Sequence

    # A common multiple of the denominators gives a single recurrence.
    powers = Counter()
    for part, _, _ in weights:
        powers |= Counter(part)
    q = [1]
    for step in sorted(powers.elements()):
        q.extend([0] * step)
        for j in range(len(q) - 1, step - 1, -1):
            q[j] -= q[j - step]
    initial = [0] * (len(q) - 1)
    for part, a, b in weights:
        k = a * pow(b, -1, mod) % mod
        for i, v in enumerate(coefficients(part, len(initial))):
            initial[i] = (initial[i] + k * v) % mod
    return Sequence(name, start, tuple(initial), tuple(-w % mod for w in q[:0:-1]), mod)


@dataclass(frozen=True)
class Mixture:
    sequence: object
    support: tuple
    observations: int

    def describe(self):
        return {
            **self.sequence.describe(),
            "operator": "cycle index",
            "support": self.support,
            "identification": {
                "assumption": "convex combination of fixed-point series",
                "unique_over": "nonnegative rational weights summing to one",
                "observations": self.observations,
            },
        }

    def evaluate(self, x):
        return self.sequence.evaluate(x)

    def plans(self, s):
        yield from self.sequence.plans(s)

    def cpp(self, plan):
        return self.sequence.cpp(plan)


def infer_mixture(s, oracle, log, name, lo, hi, mod):
    if not (2 <= lo <= 7 and lo + 5 <= hi <= 128 and 2 < mod < 2**31 and prime(mod)):
        return []
    if oracle.ask({name: lo}) != 1:
        return []
    types = list(parts(lo))
    width = min(hi - lo, 12)
    table = list(zip(*(coefficients(p, width) for p in types), strict=True))
    rows = []
    for i, row in enumerate(table):
        # The output has a unique nonnegative lift under the convexity
        # assumption precisely because all possible values are below mod.
        if max(row) >= mod:
            return []
        y = oracle.ask({name: lo + i})
        if not min(row) <= y <= max(row):
            return []
        rows.append([*row, y])
        if len(rows) < min(6, width):
            continue
        if law := unique_mixture(rows, oracle.budget):
            support = tuple((types[j], w.numerator, w.denominator) for j, w in law)
            if any(b % mod == 0 for _, _, b in support):
                return []
            model = Mixture(generating_law(name, lo, support, mod), support, len(rows))
            if not matches_observations(s, model, oracle):
                return []
            log("cycle-series", terms=len(support), types=len(types), observations=len(rows))
            return [model]
    return []


def partition_counts(n):
    counts = [1] + [0] * n
    for j in range(1, n + 1):
        for k in range(j, n + 1):
            counts[k] += counts[k - j]
    return counts


@cache
def cycle_weights(n):
    # Used only in the short interpreter.
    return tuple(
        (p, factorial(n) // prod(j**m * factorial(m) for j, m in Counter(p).items())) for p in parts(n)
    )


@dataclass(frozen=True)
class Moments:
    size: str
    exponent: str
    combine: str
    mod: int

    def describe(self):
        return {"topology": "cycle index", "operator": "permutation moments", **asdict(self)}

    def evaluate(self, x):
        op = {
            "lcm": lambda p: lcm(*p),
            "gcd": lambda p: gcd(*p),
            "product": prod,
            "max": max,
            "count": len,
            "fixed": lambda p: p.count(1),
        }[self.combine]
        return (
            sum(c * pow(op(p), x[self.exponent], self.mod) for p, c in cycle_weights(x[self.size])) % self.mod
        )

    def plans(self, s):
        n = s.fields[self.size]["max"]
        k = s.fields[self.exponent]["max"]
        counts = partition_counts(n)
        yield Plan(
            "cycle-moments",
            "O(sum p(i) + p(N) log K)",
            48 * sum(counts) + 4 * k.bit_length() * counts[n],
            7 * n,
            512 * n + 65536,
            "modint",
        )

    def cpp(self, plan):
        init = int(self.combine in ("lcm", "product"))
        merge = {
            "lcm": "lcm(v,j)",
            "gcd": "gcd(v,j)",
            "product": "v*j",
            "max": "j",
            "count": "v+1",
            "fixed": "v+(j==1)",
        }[self.combine]
        return f"""#include <atcoder/modint>
        Answer solve(const Input& x){{
            using Mint=atcoder::static_modint<{self.mod}>;
            const int n=x.{self.size};
            vector<Mint> inv(n+1);
            Mint fact=1,ans=0;
            for(int j=1;j<=n;++j){{inv[j]=Mint(j).inv();fact*=j;}}
            // 巡回の長さを小さい順に並べ、同じ型の置換をまとめて数える。
            auto visit=[&](auto&& self,int rest,int last,int count,long long v,Mint ways)->void{{
                if(!rest){{ans+=ways*Mint(v).pow(x.{self.exponent});return;}}
                for(int j=last;j<=rest;++j){{
                    // 一つの巡回内の回転と、同じ長さの巡回同士の並べ替えを除く。
                    int copies=j==last?count+1:1;
                    self(self,rest-j,j,copies,{merge},ways*inv[j]*inv[copies]);
                }}
            }};
            visit(visit,n,1,0,{init},fact);
            return ans.val();
        }}"""


def infer_moments(s, oracle, log):
    if (
        s.kind != "modular"
        or s.domain.constraints
        or s.domain.cases
        or any(v["type"] not in ("int", "int64") or v["min"] < 1 for v in s.fields.values())
    ):
        return []
    mod = s.output["modulus"]
    if mod >= 2**31 or not prime(mod):
        return []
    for n in s.fields:
        (k,) = s.fields.keys() - {n}
        lo, hi = s.small_bounds(n)
        a, b = s.small_bounds(k)
        if not (lo <= 3 and 5 <= hi <= 12 and a == 1 and b >= 3 and s.fields[n]["max"] <= min(60, mod - 1)):
            continue
        choices = [Moments(n, k, op, mod) for op in ("lcm", "gcd", "product", "max", "count", "fixed")]

        def probes(n=n, k=k, lo=lo, hi=hi, b=b):
            for i in range(lo, hi + 1):
                for j in range(1, min(4, b) + 1):
                    yield {n: i, k: j}
            rng = Random(2157)
            for _ in range(14):
                yield {n: rng.randint(lo, hi), k: rng.randint(1, b)}

        if result := identify(s, oracle, choices, probes(), log):
            return result
    return []


@dataclass(frozen=True)
class FactorWords:
    size: str
    values: str
    bound: str
    mod: int
    unique: bool
    cyclic: bool
    primitive: bool

    def describe(self):
        return {"topology": "dirichlet", "operator": "word-orbits", **asdict(self)}

    def evaluate(self, x):
        u = x[self.bound]
        freq = Counter(set(x[self.values]) if self.unique else x[self.values])
        row = {1: 1}
        answer = [0] * (u + 1)
        for d in range(1, u.bit_length()):
            nxt = Counter()
            for j, v in row.items():
                for a, c in freq.items():
                    if j * a <= u:
                        nxt[j * a] += v * c
            row = nxt
            for a, c in row.items():
                r, t = 1, a
                while t <= u:
                    coeff = self.coefficient(r)
                    answer[t] += c * coeff * (pow(d, -1, self.mod) if self.cyclic else 1)
                    r += 1
                    t *= a
        return [v % self.mod for v in answer[2:]]

    def coefficient(self, r):
        if self.primitive:
            t = r
            mu = 1
            for i in range(2, r + 1):
                if t % i == 0:
                    t //= i
                    if t % i == 0:
                        return 0
                    mu = -mu
            weight = mu
        elif self.cyclic:
            weight = sum(gcd(j, r) == 1 for j in range(1, r + 1))
        else:
            return int(r == 1)
        return weight * pow(r, -1, self.mod) % self.mod if self.cyclic else weight

    def plans(self, s):
        n, u = (s.fields[t]["max"] for t in (self.size, self.bound))
        cells = 5 * (u + 1)
        yield Plan(
            "dirichlet-orbits",
            "O(N + U log U)",
            n + 4 * u * u.bit_length(),
            cells,
            s.input_bytes() + 8 * cells + 65536,
            "modint",
            ("additivity of prime factor count", "invertible lengths"),
        )

    def cpp(self, plan):
        derivative = (
            """
            // 素因数の個数は積を取ると加算されるので、対数の微分に使える。
            vector<int> degree(u+1);
            for(int p=2;p<=u;++p)if(!degree[p])
                for(long long t=p;t<=u;t*=p)for(int j=t;j<=u;j+=t)++degree[j];
        """
            if self.cyclic
            else "vector<int> degree(u+1,1);"
        )
        return f"""
        #include <atcoder/modint>
        Answer solve(const Input& x){{
            using mint=atcoder::static_modint<{self.mod}>;
            int u=x.{self.bound};
            vector<mint> freq(u+1),dp(u+1);
            for(int a:x.{self.values})freq[a]{"=" if self.unique else "+="}1;
            {derivative}
            // 積が小さい順に確定させ、末尾に要素を一つ足す。
            for(int i=2;i<=u;++i){{
                dp[i]+=freq[i]*degree[i];
                if(dp[i].val())for(int j=2;j<=u/i;++j)dp[i*j]+=dp[i]*freq[j];
            }}
            // 同じ列を r 回繰り返すと積は r 乗になる。
            Answer ans(u-1);
            for(int i=2;i<=u;++i)if(dp[i].val()){{
                mint v=dp[i]/degree[i];
                long long t=i;
                for(int r=1;t<=u;++r,t*=i){{
                    int c=0;
                    {
            "for(int j=1;j<=r;++j)c+=gcd(j,r)==1;"
            if self.cyclic and not self.primitive
            else "c=1;int rem=r;for(int j=2;j<=rem;++j)if(rem%j==0){rem/=j;c=rem%j==0?0:-c;}"
            if self.primitive
            else "c=r==1;"
        }
                    ans[t-2]=(mint(ans[t-2])+v*c{"/r" if self.cyclic else ""}).val();
                }}
            }}
            return ans;
        }}"""


def infer_factor_words(s, oracle, seed, log):
    if (
        s.kind != "vector"
        or s.output.get("offset") != -1
        or len(s.fields) != 3
        or len(s.lengths) != 1
        or s.domain.cases
        or not (mod := s.output.get("modulus"))
        or not 1000 < mod < 2**31
        or not prime(mod)
    ):
        return []
    (n,) = s.lengths
    u = s.output["length"]
    if n == u or u not in s.fields:
        return []
    (a,) = s.fields.keys() - {n, u}
    lo, hi = s.small_bounds(u)
    if (
        s.fields[u]["type"] != "int"
        or s.fields[u]["min"] < 2
        or s.fields[a].get("offset")
        or s.fields[a].get("element", {}).get("type") not in ("int", "int64")
        or s.domain.constraints != [{"kind": "bound", "left": a + "[*]", "right": u}]
        or lo != 2
        or not 12 <= hi <= 1000
        or s.small_bounds(n)[0] != 1
        or not 3 <= s.small_bounds(n)[1] <= 30
        or s.small_bounds(a + "[$i]")[0] != 2
        or s.small_bounds(a + "[$i]")[1] < 6
    ):
        return []

    def point(v, t=hi):
        return {n: len(v), a: v, u: t}

    if oracle.ask(point([2], 2)) != [1]:
        return []
    probes = [
        point(v)
        for v in [
            [2],
            [2, 2],
            [2, 3],
            [2, 2, 2],
            [2, 3, 4],
            [2, 6],
            [3, 3],
            [4, 2],
            [2, 4, 4],
            [3, 5],
            [2, 5, 6],
            [3, 2, 3],
        ]
    ]
    models = [
        FactorWords(n, a, u, mod, d, c, f)
        for d in (False, True)
        for c in (False, True)
        for f in (False, True)
    ]
    return identify(s, oracle, models, probes, log)
