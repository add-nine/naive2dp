"""Fit partition scores on small multisets and separate the split from its readout."""

from dataclasses import asdict, dataclass
from functools import cache
from random import Random

from choices import columns, ref
from identify import identify
from indexed import Plan
from linear_fit import fit_integer, linear_cpp
from state_summary import samples


def minimum_squares(items, groups):
    # Small interpreter: partitions differing only by relabelling the
    # groups have identical completion costs.
    @cache
    def best(i, sums):
        if i == len(items):
            return sum(v * v for v in sums)
        nxt = set()
        for j in range(min(groups, len(sums) + 1)):
            row = list(sums)
            if j == len(row):
                row.append(0)
            row[j] += items[i]
            nxt.add(tuple(sorted(row)))
        return min(best(i + 1, s) for s in nxt)

    return best(0, ())


def features(items, d):
    terms = minimum_squares(items, d), sum(v * v for v in items), sum(items) ** 2
    return (*terms, *(d * v for v in terms))


@dataclass(frozen=True)
class Partition:
    length: str
    field: str
    groups: str
    coefficients: tuple
    power: int

    def describe(self):
        return {
            "topology": "set partition",
            "summary": "block sum",
            "features": ["min sum of squared block sums", "sum of squares", "square of sum"],
            "multipliers": ["1", "groups"],
            **asdict(self),
        }

    def evaluate(self, x):
        d = x[self.groups]
        value = sum(c * v for c, v in zip(self.coefficients, features(x[self.field], d), strict=True))
        return value / d**self.power if self.power else value

    def plans(self, schema):
        n = schema.fields[self.length]["max"]
        d = schema.fields[self.groups]["max"]
        bound = (n * schema.fields[self.field]["element"]["max"]) ** 2
        if n > 20 or d > 2**30 or bound >= 2**63 - 1 or max(map(abs, self.coefficients)) > 10**6:
            return
        signed_bits = {"int": 31, "int64": 63, "real": 126}[schema.kind]
        if bound * sum(map(abs, self.coefficients)) * d >= 2**signed_bits:
            return
        yield Plan(
            "anchored-split",
            "O(min(D,N) 3^N)",
            (1 << n) + min(d, n) * (3**n // 2 + 1),
            3 << n,
            24 << n,
            "int64 + int128",
            ("nonnegative item weights", "groups are exchangeable"),
        )

    def cpp(self, plan):
        terms = ("best", "sq", "total", "groups*best", "groups*sq", "groups*total")
        result = linear_cpp(self.coefficients, terms)
        divide = "/static_cast<long double>(groups)" * self.power
        return f"""Answer solve(const Input& x){{
            int n=x.{self.length},d=x.{self.groups},size=1<<n;
            vector<long long> sum(size),dp(size,LLONG_MAX),next(size);
            __int128 sq=0;
            for(int i=0;i<n;++i)sq+=(__int128)x.{self.field}[i]*x.{self.field}[i];
            for(int s=1;s<size;++s)sum[s]=sum[s&(s-1)]+x.{self.field}[countr_zero(unsigned(s))];
            dp[0]=0;
            for(int k=1;k<=min(d,n);++k){{
                fill(next.begin(),next.end(),LLONG_MAX);
                for(int s=1;s<size;++s){{
                    if(popcount(unsigned(s))<k)continue;
                    // 最小の添字を含む組を先に決め、組の並べ替えによる重複を除く。
                    int rest=s&(s-1);
                    for(int t=rest;;t=(t-1)&rest){{
                        long long v=sum[s^t];
                        if(dp[t]!=LLONG_MAX)next[s]=min(next[s],dp[t]+v*v);
                        if(!t)break;
                    }}
                }}
                dp.swap(next);
            }}
            __int128 best=dp.back(),total=(__int128)sum.back()*sum.back(),groups=d;
            return ({result}){divide};
        }}"""


def infer_partitions(schema, oracle, seed, log):
    if schema.kind not in ("real", "int64", "int") or schema.domain.constraints or len(schema.fields) != 3:
        return []
    cols = columns(schema)
    if len(cols) != 1 or cols[0].minimum < 0 or cols[0].attr:
        return []
    (c,) = cols
    (n,) = schema.lengths
    (d,) = set(schema.fields) - {n, c.array}
    if (
        schema.fields[d]["type"] not in ("int", "int64")
        or schema.fields[d]["min"] < 1
        or schema.fields[n]["max"] > 20
    ):
        return []
    low, hi = schema.small_bounds(n)
    a, b = schema.small_bounds(ref(c))
    first, last = schema.small_bounds(d)
    if not 0 <= a <= 10 or b - a < 5 or not low <= 3 < hi <= 8 or first > 2 or last < 4:
        return []
    rng = Random(seed ^ 0x9381)
    data = []
    for i in range(18):
        size = 3 + i % min(hi - 2, 4)
        groups = 2 + i // 6
        items = [rng.randint(a, min(b, a + 7)) for _ in range(size)]
        obj = {n: size, d: groups, c.array: items}
        y = oracle.ask(obj)
        if i % 4 == 0 and not schema.same(y, oracle.ask({**obj, c.array: items[::-1]})):
            return []
        data.append((features(items, groups), groups, y))
    for power in range(3 if schema.kind == "real" else 1):
        if any(not schema.same(y, round(y * g**power) / g**power) for _, g, y in data):
            continue
        coeff = fit_integer([(row, round(y * g**power)) for row, g, y in data])
        if coeff and (coeff[0] or coeff[3]):
            model = Partition(n, c.array, d, coeff, power)
            return identify(schema, oracle, [model], samples(schema, seed), log)
    return []
