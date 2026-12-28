"""Finite representations of multiplicative sequence statistics."""

from dataclasses import asdict, dataclass
from functools import cache
from itertools import permutations
from math import factorial, isqrt, prod

from identify import identify
from indexed import Plan
from linear_fit import solve_mod
from series_product import prime


def primes(top):
    return [p for p in range(2, top + 1) if prime(p)]


def max_divisors(limit):
    # Sorting exponents in nonincreasing order and assigning them to
    # consecutive primes never increases the represented number.
    ps = primes(53)

    def visit(i, n, cap):
        best = 1
        for j in range(1, cap + 1):
            n //= ps[i]
            if not n:
                break
            best = max(best, (j + 1) * visit(i + 1, n, j))
        return best

    return visit(0, limit, limit.bit_length())


@cache
def decompositions(n, low):
    if n == 1:
        return ((), (1,)) if low == 1 else ((),)
    return tuple(
        (d, *tail) for d in range(low, n + 1) if n % d == 0 for tail in decompositions(n // d, d + 1)
    )


@dataclass(frozen=True)
class FactorSelection:
    key: str
    unit: bool
    ordered: bool
    weights: tuple
    mod: int

    def describe(self):
        return {"topology": "multiplicative series", "operator": "distinct selection", **asdict(self)}

    def features(self, n):
        out = [0] * 4
        for p in decompositions(n, 1 if self.unit else 2):
            if not p:
                continue
            c = factorial(len(p)) if self.ordered else 1
            for j, v in enumerate((1, len(p), sum(p), sum(x * x for x in p))):
                out[j] += c * v
        return out

    def evaluate(self, x):
        return sum(a * b for a, b in zip(self.features(x[self.key]), self.weights, strict=True)) % self.mod

    def bounded_evaluate(self, x):
        if x[self.key] <= 512:
            return self.evaluate(x)

    def plans(self, s):
        n = s.fields[self.key]["max"]
        d = max_divisors(n)
        k = 1
        while factorial(k + 1) <= n:
            k += 1
        cells = 2 * d * (k + 1)
        yield Plan(
            "divisor-selection",
            "O(√N + D² (K + log D))",
            3 * isqrt(n) + d * d * (k * 3 + d.bit_length() + 2),
            cells,
            4 * cells + 32 * d + 65536,
            "modint",
            (f"at most {d} divisors and {k} distinct selected factors",),
        )

    def cpp(self, plan):
        from recurrence import weighted_sum

        c, a, b, d = self.weights
        add = weighted_sum(
            [(v, t) for v, t in [(a, "Mint(1)"), (b, "Mint(v)"), (d, "Mint(v)*Mint(v)")] if v], self.mod
        )
        return f"""#include <atcoder/modint>
        Answer solve(const Input& x){{
            using Mint=atcoder::static_modint<{self.mod}>;
            long long n=x.{self.key};
            vector<long long> divs;
            for(long long i=1;i<=n/i;++i)if(n%i==0){{
                divs.push_back(i);
                if(i!=n/i)divs.push_back(n/i);
            }}
            sort(divs.begin(),divs.end());
            int d=divs.size(),limit=0;
            for(long long f=1;f<=n/(limit+1);)f*=++limit;
            struct Entry{{Mint count,sum;}};
            vector dp(d,vector<Entry>(limit+1));
            dp[0][0].count=1;
            // 積が目標の約数になるものだけを残し、同じ因子を二度使わない順に更新する。
            for(int j={int(not self.unit)};j<d;++j){{
                long long v=divs[j];
                Mint gain={add};
                for(int i=d-1;i>=0;--i)if(divs[i]%v==0){{
                    int src=lower_bound(divs.begin(),divs.end(),divs[i]/v)-divs.begin();
                    for(int t=limit;t>0;--t){{
                        auto from=dp[src][t-1];
                        dp[i][t].count+=from.count;
                        dp[i][t].sum+=from.sum+gain*from.count;
                    }}
                }}
            }}
            Mint ans=0,mult=1;
            for(int t=1;t<=limit;++t){{
                {"mult*=t;" if self.ordered else ""}
                auto e=dp.back()[t];
                ans+=mult*(e.sum+{c}*e.count);
            }}
            return ans.val();
        }}"""


def infer_factors(s, oracle, log, key, values, mod):
    from dataclasses import replace

    if not (
        s.fields[key]["min"] == 1
        and 12 <= len(values)
        and s.fields[key]["max"] <= 10**11
        and s.small_bounds(key)[1] <= 512
        and prime(mod)
    ):
        return []
    candidates = []
    for u in (False, True):
        for ordered in (False, True):
            model = FactorSelection(key, u, ordered, (), mod)
            w = solve_mod(([*model.features(i), v] for i, v in enumerate(values, 1)), mod)
            if w and any(w):
                candidates.append(replace(model, weights=w))
    probes = ({key: i} for i in range(1, s.small_bounds(key)[1] + 1))
    return identify(s, oracle, candidates, probes, log)


@dataclass(frozen=True)
class FactorPower:
    size: str
    bound: str
    weight: int
    prefix: bool
    mod: int

    def describe(self):
        return {"topology": "multiplicative series", "operator": "exponent moments", **asdict(self)}

    def evaluate(self, x):
        # Direct convolution in the square-free polynomial algebra.
        m = x[self.bound]
        ps = primes(m)
        w = 1 << len(ps)
        step = [0] * w
        for v in range(1, m + 1):
            e = []
            for p in ps:
                k = 0
                while v % p == 0:
                    k += 1
                    v //= p
                e.append(k * self.weight)
            for a in range(w):
                step[a] += prod(k for j, k in enumerate(e) if a >> j & 1)
        u = [1] + [0] * (w - 1)
        y = 0
        for _ in range(x[self.size]):
            v = [0] * w
            for i, a in enumerate(u):
                for j, b in enumerate(step):
                    if not i & j:
                        v[i | j] += a * b
            u = [a % self.mod for a in v]
            y = (y if self.prefix else 0) + sum(u)
        return y % self.mod

    def plans(self, s):
        d = len(primes(s.fields[self.bound]["max"]))
        v = s.fields[self.size]["max"].bit_length()
        cells = (1 << d) * 10
        yield Plan(
            "exponent-power",
            "O(3^D log N + M D 2^D)",
            (16 if self.prefix else 8) * v * 3**d + 10 * s.fields[self.bound]["max"] * (1 << d) * (d + 1),
            cells,
            4 * cells + 65536,
            "modint",
        )

    def cpp(self, plan):
        acc = "total" if self.prefix else "power"
        return f"""#include <atcoder/modint>
        Answer solve(const Input& x){{
            using Mint=atcoder::static_modint<{self.mod}>;
            using Poly=vector<Mint>;
            int m=x.{self.bound};
            vector<int> primes;
            for(int i=2;i<=m;++i)if(none_of(primes.begin(),primes.end(),[&](int p){{return i%p==0;}}))
                primes.push_back(i);
            int w=1<<primes.size();
            Poly step(w);
            // 各素数の指数を一次まで記録し、異なる素数の積も同時に持つ。
            for(int i=1;i<=m;++i){{
                Poly f(w); f[0]=1;
                int v=i,k=1;
                for(int p:primes){{
                    int e=0;
                    while(v%p==0){{++e;v/=p;}}
                    for(int j=0;j<k;++j)f[k+j]=f[j]*e*{self.weight};
                    k*=2;
                }}
                for(int j=0;j<w;++j)step[j]+=f[j];
            }}
            // 同じ素数を二度含む項は不要なので、交わらない部分集合だけを掛ける。
            auto mul=[&](const Poly& a,const Poly& b){{
                Poly c(w);
                for(int s=0;s<w;++s)for(int t=s;;t=(t-1)&s){{
                    c[s]+=a[t]*b[s^t];
                    if(!t)break;
                }}
                return c;
            }};
            Poly power(w);power[0]=1;
            {"Poly total(w),block=step;" if self.prefix else ""}
            for(long long n=x.{self.size};n;n>>=1){{
                if(n&1){{
                    {"auto part=mul(power,block);for(int s=0;s<w;++s)total[s]+=part[s];" if self.prefix else ""}
                    power=mul(power,step);
                }}
                {"auto next=mul(step,block);for(int s=0;s<w;++s)block[s]+=next[s];" if self.prefix else ""}
                step=mul(step,step);
            }}
            return accumulate({acc}.begin(),{acc}.end(),Mint(0)).val();
        }}"""


def infer_products(s, oracle, log):
    if (
        s.kind != "modular"
        or s.domain.constraints
        or s.domain.cases
        or any(f["type"] not in ("int", "int64") or f["min"] != 1 for f in s.fields.values())
    ):
        return []
    mod = s.output["modulus"]
    for n, m in permutations(s.fields):
        a, b = s.small_bounds(n)
        c, d = s.small_bounds(m)
        if not (a == c == 1 and 3 <= b <= 40 and 4 <= d <= 16 and s.fields[m]["max"] <= 32):
            continue
        # A one-letter alphabet prefix sum exposes the score of a
        # single integer by subtraction. The first nonunit is prime.
        if oracle.ask({n: 1, m: 1}) != 1:
            continue
        scale = (oracle.ask({n: 1, m: 2}) - 2) % mod
        if not scale:
            continue
        models = [FactorPower(n, m, scale, prefix, mod) for prefix in (False, True)]
        probes = ({n: i, m: j} for i in range(1, min(5, b) + 1) for j in range(1, d + 1))
        if found := identify(s, oracle, models, probes, log):
            return found
    return []


@dataclass(frozen=True)
class CoprimeSelection:
    left: str
    right: str
    span: int
    first: int
    weight: int
    exclude_empty: int
    reversed_value: int
    mod: int

    def describe(self):
        return {"topology": "interval", "operator": "exclusive factors", **asdict(self)}

    def evaluate(self, x):
        a, b = x[self.left], x[self.right]
        if b < a:
            return self.reversed_value
        # Sparse interpreter keeps products of occupied primes, independent
        # of the bit ordering used by the dense schedule.
        from math import gcd

        ps = [p for p in primes(b - a) if p >= self.first]
        counts = {1: 1}
        for i in range(a, b + 1):
            key = prod(p for p in ps if i % p == 0)
            for k, c in list(counts.items()):
                if gcd(k, key) == 1:
                    counts[k * key] = counts.get(k * key, 0) + c * self.weight
        v = sum(counts.values()) - self.exclude_empty
        return v % self.mod if self.mod else v

    def bounded_evaluate(self, x):
        if x[self.right] - x[self.left] <= 32:
            return self.evaluate(x)

    def plans(self, s):
        n = self.span + 1
        d = 1 << sum(p >= self.first for p in primes(self.span))
        # At most one multiple of the first forbidden prime can be present.
        k = n // self.first
        bound = (1 + self.weight * k) * (1 + self.weight) ** (n - k)
        if not self.mod and bound >= 2**63:
            return
        yield Plan(
            "factor-mask",
            "O(N 2^P)",
            (2 * n + 1) * d,
            d,
            8 * d + 65536,
            "modint" if self.mod else "int64",
            ("no common prime exceeds the interval width",),
        )

    def cpp(self, plan):
        ps = ", ".join(str(p) for p in primes(self.span) if p >= self.first)
        typ = f"atcoder::static_modint<{self.mod}>" if self.mod else "long long"
        return f"""{"#include <atcoder/modint>" if self.mod else ""}
        Answer solve(const Input& x){{
            using T={typ};
            if(x.{self.left}>x.{self.right})return {self.reversed_value}LL;
            int n=x.{self.right}-x.{self.left}+1;
            // 2 数をともに割る素数は差も割る。区間幅以下の素数だけを記録する。
            vector<int> primes;
            for(int p:{{{ps}}})if(p<n)primes.push_back(p);
            int full=(1<<primes.size())-1;
            vector<T> dp(full+1);
            dp[0]=1;
            for(int i=0;i<n;++i){{
                int used=0;
                for(int j=0;j<(int)primes.size();++j)
                    if((x.{self.left}+i)%primes[j]==0)used|=1<<j;
                // 選んだ数と共通の素因数を持たない状態からだけ追加できる。
                int free=full^used;
                for(int s=free;;s=(s-1)&free){{
                    dp[s|used]+=dp[s]{f"*{self.weight}" if self.weight != 1 else ""};
                    if(!s)break;
                }}
            }}
            T ans=accumulate(dp.begin(),dp.end(),T(0))-{self.exclude_empty};
            return ans{".val()" if self.mod else ""};
        }}"""


def infer_exclusion(s, oracle, log):
    if (
        s.domain.cases
        or s.kind not in ("int64", "modular")
        or len(s.domain.constraints) != 1
        or any(f["type"] not in ("int", "int64") or f["min"] != 1 for f in s.fields.values())
    ):
        return []
    rule = s.domain.constraints[0]
    if rule["kind"] != "bound":
        return []
    a, b = rule["right"], rule["left"]
    coeff = rule.get("coeff", [])
    if (
        a not in s.fields
        or b not in s.fields
        or len(coeff) != 4
        or coeff[:2] != [0, 1]
        or coeff[3] != 1
        or not 7 <= coeff[2] <= 78
    ):
        return []
    span = coeff[2]
    al, ah = s.small_bounds(a)
    bl, bh = s.small_bounds(b)
    if al != 1 or bl != 1 or ah < 8 or bh < 14 or bh > 32:
        return []
    mod = s.output.get("modulus", 0)

    def ask(i, j):
        return oracle.ask({a: i, b: j})

    # Singleton and consecutive pair determine the per-item weight
    # and whether the empty subset was counted.
    one, two = ask(1, 1), ask(1, 2)
    for missing in (0, 1):
        w = one - 1 + missing
        if 1 <= w <= 32 and (1 + w) ** 2 - missing == two:
            break
    else:
        return []
    if mod and mod <= (1 + w) ** 8:
        return []
    # A mixed difference counts just the subsets containing both
    # endpoints. Probe p and 2p to isolate a single shared resource.
    ps = primes(7)
    forbidden = []
    for p in ps:
        d = ask(p, 2 * p) - ask(p + 1, 2 * p) - ask(p, 2 * p - 1) + ask(p + 1, 2 * p - 1)
        if d == 0:
            forbidden.append(p)
    if not forbidden or forbidden != ps[-len(forbidden) :]:
        return []
    model = CoprimeSelection(a, b, span, forbidden[0], w, missing, ask(2, 1), mod)
    probes = (
        {a: i, b: j}
        for j in range(4, min(bh, 16) + 1)
        for i in (min(j - 2, ah), min(j // 2, ah), max(1, j - span))
        if j - i <= span and i <= ah
    )
    return identify(s, oracle, [model], probes, log)
