"""Fit partition scores on small multisets and separate the split from its readout."""

from dataclasses import asdict, dataclass
from functools import cache
from random import Random

from choices import columns, ref
from identify import identify
from indexed import Plan
from linear_fit import fit_integer, linear_cpp
from state_summary import samples


def anchored(update, *, layers="", prepare=""):
    """Each partition has a unique first block containing the least set bit."""
    loop = f"""
        for(unsigned s=1;s<unsigned(size);++s){{
            {"if(popcount(s)<k)continue;" if layers else ""}
            unsigned rest=s&(s-1);
            {prepare}
            // 先頭の要素を含む組 s^t を先に選び、分割順の重複を除く。
            for(unsigned t=rest;;t=(t-1)&rest){{
                {update}
                if(!t)break;
            }}
        }}"""
    if not layers:
        return loop
    return f"""
        for(int k=1;k<=min(d,n);++k){{
            fill(next.begin(),next.end(),{layers});
            {loop}
            dp.swap(next);
        }}"""


@dataclass(frozen=True)
class GroupRelation:
    length: str
    field: str
    keys: tuple
    groups: str
    connected: bool
    reject_loop: bool
    mod: int

    def describe(self):
        return {"topology": "set partition", "summary": "pair compatibility", **asdict(self)}

    def evaluate(self, x):
        n = x[self.length]
        need = x.get(self.groups, 0)
        ok = [[not self.connected] * n for _ in range(n)]
        for row in x[self.field]:
            i, j = (row[k] - 1 for k in self.keys)
            if i == j and self.reject_loop:
                return 0 if self.groups else -1
            ok[i][j] = ok[j][i] = self.connected

        @cache
        def visit(t, k):
            if not t:
                return int(k == 0) if self.groups else 0
            if self.groups and (not k or len(t) < k):
                return 0
            best = 0 if self.groups else n

            # Grow the first block one compatible vertex at a time.
            def grow(i, group, rest):
                nonlocal best
                if i == len(t):
                    v = visit(rest, k - 1 if self.groups else 0)
                    best = best + v if self.groups else min(best, 1 + v)
                    return
                grow(i + 1, group, (*rest, t[i]))
                if all(ok[j][t[i]] for j in group):
                    grow(i + 1, (*group, t[i]), rest)

            grow(1, (t[0],), ())
            return best % self.mod if self.mod else best

        return visit(tuple(range(n)), need)

    def plans(self, s):
        n = s.fields[self.length]["max"]
        d = min(n, s.fields[self.groups]["max"]) if self.groups else 1
        if n > 20 or (self.groups and not self.mod and s.kind == "int" and n > 15):
            return
        size = 1 << n
        m = s.fields[s.fields[self.field]["length"]]["max"]
        yield Plan(
            "group-compatibility",
            "O(M + D 3^N)",
            3 * m + 5 * size + d * 3**n,
            3 * size,
            s.input_bytes() + size * 20 + 65536,
        )

    def cpp(self, plan):
        a, b = self.keys
        if self.groups:
            update = "if(valid[s^t])next[s]+=dp[t];"
            if self.mod:
                update += f"next[s]%={self.mod};"
            combine = f"""
                int d=x.{self.groups};
                if(d>n)return 0;
                vector<long long> dp(size),next(size);
                dp[0]=1;
                {anchored(update, layers="0")}
            """
        else:
            combine = f"""
                vector<int> dp(size,n);
                dp[0]=0;
                {anchored("if(valid[s^t])dp[s]=min(dp[s],dp[t]+1);", prepare="if(valid[s]){dp[s]=1;continue;}")}
            """
        return f"""Answer solve(const Input& x){{
            int n=x.{self.length},size=1<<n;
            vector<unsigned> edges(n);
            for(auto e:x.{self.field}){{
                int i=e.{a}-1,j=e.{b}-1;
                {"if(i==j)return " + ("0;" if self.groups else "-1;") if self.reject_loop else ""}
                edges[i]|=1u<<j;
                edges[j]|=1u<<i;
            }}
            // 各集合が一組になれるかを、先頭の要素と残りの要素との関係から求める。
            vector<char> valid(size);
            valid[0]=1;
            for(unsigned s=1;s<unsigned(size);++s){{
                unsigned rest=s&(s-1);
                valid[s]=valid[rest] && (edges[countr_zero(s)]&rest)=={"rest" if self.connected else "0"};
            }}
            {combine}
            return dp.back();
        }}"""


def pair_rules(s, oracle, seed, log):
    if (
        s.kind not in ("int", "int64", "modular")
        or s.shifted
        or s.domain.cases
        or len(s.fields) not in (3, 4)
    ):
        return []
    cols = columns(s)
    if len(cols) != 2 or not all(c.attr and c.minimum == 1 for c in cols) or cols[0].array != cols[1].array:
        return []
    key = cols[0].array
    spec = s.fields[key]
    m = spec["length"]
    if (
        spec.get("offset")
        or spec.get("power_of_two")
        or any(v["kind"] != "bound" for v in s.domain.constraints)
    ):
        return []
    bounds = {v["left"]: v["right"] for v in s.domain.constraints if not v.get("coeff")}
    n = bounds.get(f"{key}[*].{cols[0].attr}")
    if not n or n in (m, key) or bounds.get(f"{key}[*].{cols[1].attr}") != n or n not in s.fields:
        return []
    g = next(iter(s.fields.keys() - {n, m, key}), "")
    if (
        s.fields[n]["type"] != "int"
        or s.fields[n]["min"] < 1
        or s.fields[n]["max"] > 20
        or not 3 <= s.small_bounds(n)[1] <= 10
        or (g and (s.fields[g]["type"] != "int" or s.fields[g]["min"] < 1))
        or (not g and s.kind == "modular")
    ):
        return []
    names = tuple(c.attr for c in cols)

    # Two vertices determine whether an edge enables or forbids merging.
    def data(edges):
        return {
            n: 2,
            m: len(edges),
            key: [dict(zip(names, e, strict=True)) for e in edges],
            **({g: 1} if g else {}),
        }

    tests = [data(edges) for edges in ([], [(1, 2)], [(1, 1)])]
    if not all(s.within_small(x) and s.domain.legal(x) for x in tests):
        return []
    empty, joined, loop = (oracle.ask(x) for x in tests)
    if {empty, joined} != ({0, 1} if g else {1, 2}):
        return []
    connected = joined == 1
    reject = loop != empty
    if g and connected:
        # For a clique a loop and an absent edge are both insufficient at k=1.
        x = {**tests[-1], g: 2}
        if not s.within_small(x) or not s.domain.legal(x):
            return []
        reject = oracle.ask(x) == 0
    model = GroupRelation(n, key, names, g, connected, reject, s.output.get("modulus", 0))
    return identify(s, oracle, [model], samples(s, seed), log)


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
            {anchored("long long v=sum[s^t]; if(dp[t]!=LLONG_MAX)next[s]=min(next[s],dp[t]+v*v);", layers="LLONG_MAX")}
            __int128 best=dp.back(),total=(__int128)sum.back()*sum.back(),groups=d;
            return ({result}){divide};
        }}"""


def infer_partitions(schema, oracle, seed, log):
    if schema.domain.constraints:
        return pair_rules(schema, oracle, seed, log)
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
    if pool := infer_congruence(schema, oracle, n, c, d, seed, log):
        return pool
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


@dataclass(frozen=True)
class CongruenceBlocks:
    length: str
    column: str
    parameter: str
    period: str
    coefficients: tuple

    def describe(self):
        return {
            "topology": "maximum disjoint zero-sum blocks",
            "summary": "sum modulo period",
            **asdict(self),
        }

    def features(self, x):
        from math import gcd

        a = x[self.column]
        d = x[self.parameter]
        total = sum(a)
        period = {"parameter": d, "ratio": total // gcd(total, d), "gcd": gcd(total, d)}[self.period]
        # Independent interpreter: remove a whole block containing the
        # first remaining item or discard that item.
        sums = [0] * (1 << len(a))
        for m in range(1, len(sums)):
            sums[m] = sums[m & (m - 1)] + a[(m & -m).bit_length() - 1]

        @cache
        def visit(m):
            if m == 0:
                return 0
            rest = m & (m - 1)
            ans = visit(rest)
            t = rest
            while True:
                if (sums[m] - sums[t]) % period == 0:
                    ans = max(ans, 1 + visit(t))
                if not t:
                    break
                t = (t - 1) & rest
            return ans

        return 1, len(a), d, total, visit(len(sums) - 1)

    def evaluate(self, x):
        return sum(c * v for c, v in zip(self.coefficients, self.features(x), strict=True))

    def plans(self, s):
        n = s.fields[self.length]["max"]
        high = s.fields[self.parameter]["max"]
        total = n * s.fields[self.column]["element"]["max"]
        bound = sum(abs(a) * b for a, b in zip(self.coefficients, (1, n, high, total, n), strict=True))
        if total >= 1 << 61 or bound >= 1 << (30 if s.kind == "int" else 61):
            return
        yield Plan(
            "prefix-blocks",
            "O(N 2^N)",
            (4 * n + 8) * (1 << n),
            2 << n,
            65536 + s.input_bytes() + (12 << n),
            "int64",
            ("eligible blocks are closed under concatenation and cancellation",),
        )

    def cpp(self, plan):
        expr = linear_cpp(self.coefficients, ("1", "n", "parameter", "total", "best.back()"))
        unit = {
            "parameter": "parameter",
            "ratio": "total/gcd(total,parameter)",
            "gcd": "gcd(total,parameter)",
        }[self.period]
        return f"""Answer solve(const Input& x){{
            int n=x.{self.length};
            long long total=accumulate(x.{self.column}.begin(),x.{self.column}.end(),0LL);
            long long parameter=x.{self.parameter},unit={unit};
            // 各組の和が単位の倍数なら、順に並べて累積和の区切りにできる。
            vector<long long> sum(1<<n);
            vector<int> best(1<<n);
            for(unsigned mask=1;mask<sum.size();++mask){{
                sum[mask]=sum[mask&(mask-1)]+x.{self.column}[countr_zero(mask)];
                // 最後に加えた要素を一つずつ試し、区切りの最大個数を求める。
                for(unsigned t=mask;t;t&=t-1)
                    best[mask]=max(best[mask],best[mask^(t&-t)]);
                if(sum[mask]%unit==0)++best[mask];
            }}
            return {expr};
        }}"""

    def holdouts(self, s, seed):
        rng = Random(seed)
        a, b = s.small_bounds(self.column + "[$i]")
        for _ in range(10):
            size = rng.randint(2, min(s.small_bounds(self.length)[1], 8))
            d = rng.randint(1, min(s.small_bounds(self.parameter)[1], 12))
            row = [rng.randint(a, min(37, b)) for i in range(size)]
            # Correct the final weight so that a uniform share exists.
            row[-1] += (-sum(row)) % d
            if row[-1] <= b:
                yield {self.length: size, self.parameter: d, self.column: row}


def infer_congruence(s, oracle, n, c, d, seed, log):
    from dataclasses import replace

    if (
        s.kind not in ("int", "int64")
        or s.shifted
        or s.fields[n]["min"] != 1
        or c.minimum <= 0
        or s.small_bounds(ref(c))[0] != 1
        or s.small_bounds(ref(c))[1] < 12
        or s.small_bounds(n)[0] != 1
        or not 4 <= s.small_bounds(n)[1] <= 10
        or s.small_bounds(d)[0] != 1
        or s.small_bounds(d)[1] < 5
    ):
        return []
    rows = []
    # Moving the cut inside a fixed sum eliminates the affine readout.
    # Equal responses to every cut give no evidence for a subgroup.
    for param, total in ((3, 12), (4, 12), (5, 10)):
        values = set()
        for i in range(1, total // 2 + 1):
            x = {n: 2, c.array: [i, total - i], d: param}
            y = oracle.ask(x)
            values.add(y)
            rows.append((x, y))
        if len(values) > 2:
            return []
    if len({y for _, y in rows[:6]}) < 2:
        return []
    for items, param in (([1], 1), ([1], 3), ([5], 4), ([2, 5, 3], 3), ([2, 1, 4, 6], 5), ([3, 6, 3], 4)):
        x = {n: len(items), c.array: items, d: param}
        rows.append((x, oracle.ask(x)))
    models = []
    for period in ("parameter", "ratio", "gcd"):
        possible = CongruenceBlocks(n, c.array, d, period, ())
        coeffs = fit_integer(((possible.features(x), y) for x, y in rows), unique=True)
        if coeffs and coeffs[-1]:
            models.append(replace(possible, coefficients=coeffs))
    return identify(s, oracle, models, samples(s, seed), log) if models else []
