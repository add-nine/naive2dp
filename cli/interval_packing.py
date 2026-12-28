"""Invert an interval readout, then schedule a monotone family of admissible blocks."""

from dataclasses import asdict, dataclass
from itertools import product
from random import Random

from identify import identify
from indexed import Plan
from state_summary import samples


def dual(left, budget):
    """Minimum excess length for each pack size is convex by alternating recoloring.

    In two packs of inclusion-minimal intervals there is no containment,
    and no point belongs to three intervals. Alternating in endpoint order
    gives two disjoint packs of balanced cardinalities at the same total
    cost. This is the midpoint inequality for the cardinality frontier.
    """
    n = len(left)
    lo, hi = 1, n + 1
    answer = 0
    while lo <= hi:
        gain = (lo + hi) // 2
        dp = [(0, 0)]
        for r, l in enumerate(left):
            v = dp[-1]
            if l >= 0:
                score, count = dp[l]
                v = max(v, (score + gain - (r - l), count + 1))
            dp.append(v)
        score, count = dp[-1]
        if count * gain - score <= budget:
            answer = max(answer, count)
            lo = gain + 1
        else:
            answer = (budget + score) // gain
            hi = gain - 1
    return answer


@dataclass(frozen=True)
class Partition:
    n: str
    field: str
    limit: str
    mode: str
    parts: str = ""
    offset: int = 0
    multiplier: int = 1

    def describe(self):
        return {"topology": "monotone interval packing", **asdict(self)}

    def evaluate(self, x):
        # Deliberately retain the cardinality axis and all possible cuts.
        a = x[self.field]
        n = len(a)
        if self.mode == "outliers":
            a = sorted(a)
            d = [0] + [n + 1] * n
            past = [d]
            for i, v in enumerate(a):
                row = d.copy()
                row[0] = i + 1
                for t in range(1, i + 2):
                    row[t] = min(
                        d[t] + 1,
                        min(
                            (
                                past[l][t - 1]
                                for l in range(i + 1)
                                if v <= self.multiplier * a[l] + self.offset
                            ),
                            default=n + 1,
                        ),
                    )
                d = row
                past.append(d)
            return next([i, y] for i, y in enumerate(d) if y <= x[self.parts])
        limit = x[self.limit] + self.offset
        if self.mode == "quota":
            dp = [0] + [-n] * n
            for _ in range(x[self.parts]):
                dp = [-n] + [max(dp[j] + (sum(a[j:i]) >= limit) for j in range(i)) for i in range(1, n + 1)]
            return dp[n]
        total = 0
        for i in range(n if self.mode == "all" else 1):
            d = [0]
            for j in range(i + 1, n + 1):
                d.append(1 + min(d[t - i] for t in range(i, j) if sum(a[t:j]) <= limit))
            total += sum(d) if self.mode == "all" else d[-1]
        return total

    def bounded_evaluate(self, x):
        if x[self.n] <= 28:
            return self.evaluate(x)

    def plans(self, s):
        n = s.fields[self.n]["max"]
        m = s.fields[self.field]["element"]["max"]
        if n >= 2**28 or n * m >= 2**62 or self.multiplier * m >= 2**62:
            return
        if self.limit and s.fields[self.limit]["max"] >= 2**62:
            return
        storage = s.input_bytes() + 65536 + 40 * (n + 1)
        if self.mode == "outliers":
            depth = m.bit_length() + 1
            yield Plan(
                "interval-outliers",
                "O(N log N + N log V)",
                (4 * n.bit_length() + 6 * depth) * n,
                4 * n,
                storage,
            )
        elif self.mode == "quota":
            yield Plan(
                "interval-dual",
                "O(N log N)",
                (12 * n.bit_length() + 9) * n,
                3 * n,
                storage,
                "int64",
                ("positive entries", "disjoint minimal feasible intervals have a convex cost frontier"),
            )
        elif n * (n + 1) * (n + 2) // 6 < 2**63:
            yield Plan("interval-jumps", "O(N)", 12 * n, 2 * n, storage)

    def cpp(self, plan):
        head = f"""
        Answer solve(const Input& x){{
            const int n=x.{self.n};
        """
        if self.mode == "outliers":
            return (
                head
                + f"""
                auto a=x.{self.field};
                sort(a.begin(),a.end());
                vector<int> left(n+1);
                int l=0;
                for(int r=1;r<=n;++r){{
                    while({self.multiplier}LL*a[l]+({self.offset})<a[r-1])++l;
                    left[r]=l;
                }}
                // 使える区間数を増やし、取り除く必要がある要素数を最小化する。
                vector<int> dp(n+1),next(n+1);
                iota(dp.begin(),dp.end(),0);
                int groups=0;
                while(dp[n]>x.{self.parts}){{
                    for(int r=1;r<=n;++r)next[r]=min(next[r-1]+1,dp[left[r]]);
                    dp.swap(next);
                    ++groups;
                }}
                return {{groups,dp[n]}};
            }}"""
            )
        head += f"""
            const auto& a=x.{self.field};
            const long long limit=x.{self.limit}+({self.offset}LL);
            long long sum=0;
            int l=0;
        """
        if self.mode == "quota":
            return (
                head
                + f"""
                vector<int> left(n,-1);
                // 各右端について条件を満たす最短の区間を残す。
                for(int r=0;r<n;++r){{
                    sum+=a[r];
                    while(sum>=limit)sum-=a[l++];
                    left[r]=l-1;
                }}
                // 長さ d の区間を 1 つにまとめると、分割できる個数が d-1 減る。
                // 区間 1 個の報酬を二分探索し、予算の境界での最適個数を求める。
                const int k=x.{self.parts},budget=n-k;
                int low=1,high=n+1,answer=0;
                {interval_price("left[r]", "r-j")}
                while(low<=high){{
                    int gain=(low+high)/2;
                    auto [value,count]=price(gain);
                    if(1LL*count*gain-value<=budget){{
                        answer=max(answer,count);
                        low=gain+1;
                    }}else{{
                        answer=(budget+value)/gain;
                        high=gain-1;
                    }}
                }}
                return min(answer,k);
            }}"""
            )
        return (
            head
            + f"""
            vector<long long> dp(n+1);
            // 末尾の区間をできるだけ長く取り、その左側の答えを再利用する。
            for(int r=1;r<=n;++r){{
                sum+=a[r-1];
                while(sum>limit)sum-=a[l++];
                dp[r]=dp[l]+{"r" if self.mode == "all" else "1"};
            }}
            return {"accumulate(dp.begin(),dp.end(),0LL)" if self.mode == "all" else "dp[n]"};
        }}"""
        )


def infer_intervals(s, oracle, seed, log):
    if s.domain.cases or s.kind not in ("int64", "vector") or not s.domain.constraints:
        return []
    keys = [k for k, a in s.fields.items() if a["type"] == "array"]
    if len(keys) != 1:
        return []
    key = keys[0]
    t = s.fields[key]
    n = t["length"]
    if (
        t.get("offset")
        or t.get("power_of_two")
        or t["element"]["type"] not in ("int", "int64")
        or t["element"]["min"] != 1
        or s.small_bounds(n)[0] != 1
        or not 5 <= s.small_bounds(n)[1] <= 18
        or len(s.domain.constraints) != 1
    ):
        return []
    a, b = s.small_bounds(key + "[$i]")
    if a != 1 or b < 6:
        return []
    params = s.fields.keys() - {n, key}
    if any(s.fields[p]["type"] not in ("int", "int64") for p in params):
        return []
    rule = s.domain.constraints[0]
    parts, limit = "", ""
    if s.kind == "vector":
        if s.output["length"] != 2 or s.output.get("modulus") or len(params) != 1:
            return []
        parts = next(iter(params))
        if rule != {"kind": "bound", "left": parts, "right": n} or s.small_bounds(parts)[0] != 0:
            return []
        # A two-element set reveals where a second interval becomes necessary.
        pool = [
            Partition(n, key, "", "outliers", parts, off, r) for r, off in product(range(2, 6), (-1, 0, 1))
        ]
    elif len(params) == 1:
        limit = next(iter(params))
        if rule != {"kind": "bound", "left": key + "[*]", "right": limit}:
            return []
        pool = [
            Partition(n, key, limit, mode, offset=off) for mode, off in product(("all", "single"), (0, 1))
        ]
    elif len(params) == 2:
        parts = rule.get("left")
        if (
            parts not in params
            or rule != {"kind": "bound", "left": parts, "right": n}
            or s.small_bounds(parts)[0] != 1
        ):
            return []
        limit = next(iter(params - {parts}))
        if s.fields[limit]["min"] != 1:
            return []
        pool = [Partition(n, key, limit, "quota", parts, off) for off in (0, 1)]
    else:
        return []

    def probes():
        rng = Random(seed ^ 0xAD1)
        for i in range(48):
            # Force threshold crossings: uniform random large limits
            # mostly yield one block, providing no information.
            size = 2 if i < 6 else rng.randint(3, min(9, s.small_bounds(n)[1]))
            row = [1, i + 1] if i < 6 else rng.choices(range(1, min(b, 10) + 1), k=size)
            x = {n: size, key: row}
            if limit:
                x[limit] = max(max(row), sum(row[: rng.randint(1, size)]) - (i % 2))
            if parts:
                x[parts] = s.small_bounds(parts)[0] if i < 6 else rng.randint(s.small_bounds(parts)[0], size)
            if s.within_small(x) and s.domain.legal(x):
                yield x
        yield from samples(s, seed, 24)

    return identify(s, oracle, pool, probes(), log)


@dataclass(frozen=True)
class Frontier:
    n: str
    field: str
    param: str
    edges: bool
    coeff: tuple
    sign: int = 1

    def describe(self):
        return dict(topology="path", operator="concave cardinality", **asdict(self))

    def evaluate(self, x):
        a = x[self.field]
        k = x[self.param]
        if self.edges:
            from itertools import combinations

            same, cross = self.coeff

            def value(seq):
                return sum(
                    (cross[0] + cross[1] * w if (i in seq) != (i + 1 in seq) else same[0] + same[1] * w)
                    for i, w in enumerate(a)
                )

            return self.sign * max(value(set(t)) for t in combinations(range(len(a) + 1), k))
        offset, span, scale = self.coeff
        z = [0] * (len(a) + 1)
        ans = []
        for t in range(1, len(a) // k + 1):
            row = [None] * (t * k)
            for j in range(t * k, len(a) + 1):
                score = z[j - k] + offset + span * k + scale * sum(a[j - k : j])
                row.append(score if j == t * k else max(score, row[-1]))
            ans.append(self.sign * row[-1])
            z = row
        return ans

    def bounded_evaluate(self, x):
        if len(x[self.field]) <= (14 if self.edges else 96):
            return self.evaluate(x)

    def plans(self, s):
        n = s.fields[self.n]["max"]
        d = 2 if self.edges else s.fields[self.param]["max"]
        elem = s.fields[self.field]["element"]
        h = max(abs(elem["min"]), abs(elem["max"]))
        if self.edges:
            bound = max(abs(c) + h * abs(v) for c, v in self.coeff)
            proof = "alternating recoloring of disagreement runs with submodular edge weights"
        else:
            c, r, v = self.coeff
            bound = abs(c) + d * (abs(r) + h * abs(v))
            proof = "alternating recoloring of two disjoint equal-width interval packs"
        if d > 16 or n >= 2**28 or n * bound >= 2**60:
            return
        yield Plan(
            "concave-product",
            "O(N D² (D + log N))",
            n * d * d * (4 * n.bit_length() + 3 * d),
            12 * n * d,
            65536 + s.input_bytes() + 96 * n * d + 64 * d * d * n.bit_length(),
            "int64",
            (proof,),
        )

    def cpp(self, plan):
        from linear_fit import linear_cpp
        from series_product import cardinality_fold

        if self.edges:
            same, cross = (linear_cpp(p, ("1", "v")) for p in self.coeff)
            init = f"int width=2,cap=x.{self.param};"
            leaf = f"""
                long long v=i?x.{self.field}[i-1]:0;
                for(int u=0;u<2;++u)for(int t=0;t<2;++t)
                    c[2*u+t].put(t,i?(u==t?{same}:{cross}):0);
            """
            read = f"""
                long long ans=absent;
                for(int t=0;t<2;++t)if(cap<ssize(result[t].val))ans=max(ans,result[t].val[cap]);
                return ans*{self.sign};
            """
        else:
            gain = linear_cpp(self.coeff, ("1", "(long long)width", "sum"))
            init = f"int width=x.{self.param},cap=n/width;"
            leaf = f"""
                // 状態は前の区間で使った、残りの位置数。
                for(int j=1;j<width;++j)c[j*width+j-1].put(0,0);
                c[0].put(0,0);
                if(i+width<=n){{
                    long long sum=accumulate(x.{self.field}.begin()+i,x.{self.field}.begin()+i+width,0LL);
                    c[width-1].put(1,{gain});
                }}
            """
            read = f"""
                Answer ans;
                for(int k=1;k<=cap;++k)ans.push_back(result[0].val[k]*{self.sign});
                return ans;
            """
        return f"""Answer solve(const Input& x){{
            int n=x.{self.n};
            {init}
            {cardinality_fold(leaf, read)}
        }}"""


def infer_frontier(s, oracle, log):
    if (
        s.domain.cases
        or len(s.lengths) != 1
        or len(s.fields) != 3
        or len(s.domain.constraints) != 1
        or s.kind not in ("vector", "int64")
    ):
        return []
    n = next(iter(s.lengths))
    f = next((t for t, a in s.fields.items() if a["type"] == "array"), None)
    if f is None:
        return []
    (k,) = s.fields.keys() - {n, f}
    arr = s.fields[f]
    elem = arr["element"]
    edge = s.kind == "int64"
    if edge:
        rule = {"kind": "bound", "left": k, "right": n, "coeff": [0, 1, -1, 1]}
    else:
        if s.output.get("divisor") != k or s.output["length"] != n or s.output.get("modulus"):
            return []
        rule = {"kind": "bound", "left": k, "right": n}
    if (
        s.domain.constraints != [rule]
        or arr.get("offset", 0) != -int(edge)
        or s.fields[k]["type"] != "int"
        or elem["type"] not in ("int", "int64")
        or s.fields[k]["min"] != 1
        or s.small_bounds(k)[0] != 1
        or s.small_bounds(k)[1] < 2
        or s.small_bounds(n)[0] != 1 + int(edge)
        or not 6 <= s.small_bounds(n)[1] <= 14
    ):
        return []
    lo, hi = s.small_bounds(f + "[$i]")
    if hi - lo < 4:
        return []
    a = max(lo, min(1, hi - 4))

    def obj(seq, r):
        return {n: len(seq) + int(edge), f: list(seq), k: r}

    def query(t, w):
        y = oracle.ask(obj([t] * w, 1 if edge else w))
        return y if edge else y[0]

    models = []
    p, q = query(a, 1), query(a + 1, 1)
    if edge:
        # With one selected vertex, two adjacent edges can cross and
        # one remaining edge reveals the equal-colour potential.
        y, z = query(a, 3) - 2 * p, query(a + 1, 3) - 2 * q
        for sign in (-1, 1):
            same, cross = [(sign * (u - a * (v - u)), sign * (v - u)) for u, v in ((y, z), (p, q))]
            delta = [cross[0] - same[0] + (cross[1] - same[1]) * x for x in (elem["min"], elem["max"])]
            if min(delta) >= 0 and max(delta) > 0:
                models.append(Frontier(n, f, k, True, (same, cross), sign))
    else:
        extra = query(a, 2) - p
        for sign in (-1, 1):
            models.append(
                Frontier(
                    n, f, k, False, (sign * (p - extra), sign * (extra - a * (q - p)), sign * (q - p)), sign
                )
            )

    def probes():
        for seq in (
            (4, 0, 3, 0, 1),
            (1, 2, 1, 4, 2),
            (0, 0, 1, 0, 4),
            (4, 1, 0, 1, 4),
            (0, 2, 2, 2, 3),
            (0, 1, 2, 3, 4),
        ):
            for r in range(1, min(3, s.small_bounds(k)[1]) + 1):
                yield obj([v + a for v in seq], r)

    return identify(s, oracle, models, probes(), log) if models else []


def interval_price(start, cost):
    """Maximize reward times cardinality minus cost, preferring larger sets."""
    return f"""
        // 区間 1 個に報酬を付け、同点なら個数の多い方を選ぶ。
        vector<pair<long long,int>> dp(n+1);
        auto price=[&](int gain){{
            for(int r=0;r<n;++r){{
                dp[r+1]=dp[r];
                int j={start};
                if(j<0)continue;
                auto [v,count]=dp[j];
                dp[r+1]=max(dp[r+1],pair{{v+gain-({cost}),count+1}});
            }}
            return dp[n];
        }};
        """


@dataclass(frozen=True)
class Occurrences:
    word: str
    count: str
    target: str
    missing: int

    def describe(self):
        return dict(topology="interval packing", operator="literal edits", **asdict(self))

    def evaluate(self, x):
        a = x[self.word]
        n, d = len(a), len(self.target)
        k = x[self.count] + a.count(self.target)
        if k > n // d:
            return self.missing
        dp = [0] * (n + 1)
        for _ in range(k):
            row = [n + 1] * (n + 1)
            for r in range(d, n + 1):
                cost = sum(u != v for u, v in zip(a[r - d : r], self.target, strict=True))
                row[r] = min(row[r - 1], dp[r - d] + cost)
            dp = row
        return dp[n]

    def bounded_evaluate(self, x):
        if len(x[self.word]) <= 256:
            return self.evaluate(x)

    def plans(self, s):
        n = s.fields[s.fields[self.word]["length"]]["max"]
        d = len(self.target)
        if n >= 2**28:
            return
        yield Plan(
            "edit-packing",
            "O(N (D + log N))",
            n * (d + 5 * n.bit_length()),
            3 * n,
            65536 + 32 * n + s.input_bytes(),
            "int64",
            ("unbordered target", "concavity by alternating interval colors"),
        )

    def cpp(self, plan):
        import json

        return f"""Answer solve(const Input& x){{
            const auto& s=x.{self.word};
            const string pattern={json.dumps(self.target)};
            const int n=s.size(),width=pattern.size();
            long long need=x.{self.count};
            // 同じパターンの出現区間は重ならない。右端ごとに置換数を数える。
            vector<int> cost(n);
            for(int r=width-1;r<n;++r){{
                for(int i=0;i<width;++i)cost[r]+=s[r-width+1+i]!=pattern[i];
                if(!cost[r])++need;
            }}
            if(need>n/width)return {self.missing}LL;
            {interval_price("r+1-width", "cost[r]")}
            // 必要個数に届く最小の報酬で、元の最小費用を復元する。
            int lo=-1,hi=n+1;
            while(hi-lo>1){{
                int mid=(lo+hi)/2;
                if(price(mid).second>=need)hi=mid;
                else lo=mid;
            }}
            return need*hi-price(hi).first;
        }}"""


def infer_occurrences(s, oracle, seed, log):
    if s.kind != "int64" or s.shifted or s.exponential or len(s.fields) != 3 or len(s.lengths) != 1:
        return []
    (n,) = s.lengths
    f = next((t for t, v in s.fields.items() if v["type"] == "string"), "")
    if not f:
        return []
    (k,) = s.fields.keys() - {n, f}
    if (
        s.fields[k]["type"] != "int"
        or s.fields[k]["min"] != 1
        or s.small_bounds(k)[0] != 1
        or s.small_bounds(k)[1] < 2
        or any(c["kind"] != "sum" or c["field"] != n for c in s.domain.constraints)
    ):
        return []
    alphabet = s.fields[f]["alphabet"]
    if not alphabet.isascii() or not 2 <= len(alphabet) <= 64:
        return []
    lo, hi = s.small_bounds(n)
    if not 1 <= lo <= 6 or not 2 * lo <= hi <= 32:
        return []

    def case(w, z=1):
        return {n: len(w), f: w, k: z}

    for d in range(max(2, lo), min(6, hi // 2) + 1):
        # On a shortest input with one possible occurrence the price
        # equals the Hamming distance, except at the pattern itself.
        # A substitution that increases this distance identifies an
        # already correct letter. No extra alphabet symbol is required.
        blank = alphabet[0]
        baseline = oracle.ask(case(blank * d))
        if not 1 <= baseline <= d:
            continue
        missing = oracle.ask(case(blank * d, 2))
        if missing >= 0 or oracle.ask(case(blank * (2 * d), 2)) != 2 * baseline:
            continue
        literal = []
        for i in range(d):
            for c in alphabet[1:]:
                val = oracle.ask(case(blank * i + c + blank * (d - i - 1)))
                if val == baseline + 1:
                    literal.append(blank)
                    break
                if val == baseline - 1 or (baseline == 1 and val == missing):
                    literal.append(c)
                    break
            else:
                break
        if len(literal) != d:
            continue
        target = "".join(literal)
        # Exactly-k and at-least-k have the same minimum when the target
        # is unbordered and the requested count is above the initial count:
        # editing one character creates at most one new occurrence.
        if any(target[:i] == target[-i:] for i in range(1, d)):
            continue
        if oracle.ask(case(target)) != missing:
            continue
        model = Occurrences(f, k, target, missing)
        rng = Random(seed ^ 0xD478)

        def probes(target=target, d=d, blank=blank, rng=rng):
            for p in range(d):
                a = target[p:] + blank + target[:p]
                for t in (a + target, target + a):
                    if len(t) <= hi:
                        yield case(t)
            for _ in range(28):
                v = rng.randint(max(d, lo), hi)
                yield case(
                    "".join(rng.choices(target + blank, k=v)),
                    rng.randint(1, min(s.small_bounds(k)[1], v // d + 1)),
                )

        if models := identify(s, oracle, [model], probes(), log):
            return models
    return []


@dataclass(frozen=True)
class SpanPrices:
    field: str
    records: str
    capacity: str
    price: str
    strict: bool
    arrangement: str
    impossible: int

    def describe(self):
        return {"topology": "ordered spans", "operator": "threshold envelope", **asdict(self)}

    def evaluate(self, x):
        from itertools import permutations

        a = x[self.field]
        rows = x[self.records]

        def price(t):
            return max((r[self.price] for r in rows if t + int(self.strict) > r[self.capacity]), default=0)

        if price(max(a)):
            return self.impossible

        def value(p):
            d = [0] * len(p)
            for i in range(1, len(p)):
                d[i] = max(d[j] + price(sum(p[j : i + 1])) for j in range(i))
            return d[-1]

        if self.arrangement == "given":
            return value(a)
        return (max if self.arrangement == "max" else min)(map(value, permutations(a)))

    def bounded_evaluate(self, x):
        if len(x[self.field]) <= 6 and len(x[self.records]) <= 20:
            return self.evaluate(x)

    def plans(self, s):
        from math import factorial

        data = s.fields[self.field]
        record = s.fields[self.records]
        n = s.fields[data["length"]]["max"]
        m = s.fields[record["length"]]["max"]
        if not 2 <= n <= 12 or m >= 1 << 28:
            return
        if (
            n * max(data["element"]["max"], *(v["max"] for v in record["element"]["fields"].values()))
            >= 1 << 60
        ):
            return
        b = m.bit_length()
        orders = 1 if self.arrangement == "given" else factorial(n)
        yield Plan(
            "span-prices",
            "O(M log M + 2^N log M + orders × N²)",
            6 * m * (b + 1) + (1 << n) * (b + 8) + orders * n * n * 6,
            m + 2 * (1 << n),
            s.input_bytes() + 32 * m + 24 * (1 << n) + 65536,
            "int64",
            (
                "nonnegative prices",
                "interval price depends only on its sum",
                "singleton violations infeasible",
            ),
        )

    def cpp(self, plan):
        op = "max" if self.arrangement == "max" else "min"
        return f"""
        Answer solve(const Input& x){{
            auto& a=x.{self.field};
            int n=a.size();
            vector<pair<long long,long long>> costs;
            for(auto r:x.{self.records})costs.emplace_back(r.{self.capacity},r.{self.price});
            sort(costs.begin(),costs.end());
            for(int i=1;i<(int)costs.size();++i)costs[i].second=max(costs[i].second,costs[i-1].second);
            // 同じ部分集合からなる区間の費用を一度だけ求め、全ての並びで共有する。
            vector<long long> sum(1<<n),price(1<<n);
            for(int mask=1;mask<(1<<n);++mask){{
                sum[mask]=sum[mask&(mask-1)]+a[countr_zero(unsigned(mask))];
                auto it=lower_bound(costs.begin(),costs.end(),pair{{sum[mask]+{int(self.strict)},0LL}});
                if(it!=costs.begin())price[mask]=prev(it)->second;
                if(has_single_bit(unsigned(mask))&&price[mask])return {self.impossible}LL;
            }}
            vector<int> p(n);
            iota(p.begin(),p.end(),0);
            long long ans={"0" if op == "max" else "LLONG_MAX"};
            do{{
                // 左端までの距離に、この区間に必要な距離を足す。
                vector<long long> d(n);
                for(int i=1;i<n;++i){{
                    int mask=1<<p[i];
                    for(int j=i-1;j>=0;--j){{
                        mask|=1<<p[j];
                        d[i]=max(d[i],d[j]+price[mask]);
                    }}
                }}
                ans={op}(ans,d.back());
            }}while({"false" if self.arrangement == "given" else "next_permutation(p.begin(),p.end())"});
            return ans;
        }}"""


def infer_span_prices(s, oracle, seed, log):
    if s.shifted or s.domain.cases or len(s.lengths) != 2 or s.missing is not None:
        return []
    arrays = {k: v for k, v in s.fields.items() if v["type"] == "array"}
    if len(arrays) != 2 or any(t.get("offset") for t in arrays.values()):
        return []
    a, key = sorted(arrays, key=lambda t: arrays[t]["element"]["type"] == "record")
    n, m = arrays[a]["length"], arrays[key]["length"]
    spec = arrays[key]["element"].get("fields", {})
    if (
        n == m
        or len(spec) != 2
        or s.fields[n]["min"] < 1
        or s.fields[n]["max"] > 12
        or any(
            t["type"] not in ("int", "int64") or t["min"] != 1 for t in (arrays[a]["element"], *spec.values())
        )
        or not (
            s.small_bounds(n)[0] <= 2
            and 5 <= s.small_bounds(n)[1] <= 6
            and s.small_bounds(m)[0] <= 1
            and 3 <= s.small_bounds(m)[1] <= 20
        )
        or any(
            s.small_bounds(t)[0] != 1 or s.small_bounds(t)[1] < 6
            for t in (a + "[$i]", *(key + "[$i]." + k for k in spec))
        )
    ):
        return []
    rng = Random(seed)
    for cost, cap in (tuple(spec), tuple(reversed(spec))):

        def point(seq, prices, cost=cost, cap=cap):
            return {n: len(seq), a: list(seq), m: len(prices), key: [{cost: c, cap: b} for c, b in prices]}

        if oracle.ask(point([2, 2], [(5, 3)])) != 5 or oracle.ask(point([2, 2], [(5, 5)])) != 0:
            continue
        failure = oracle.ask(point([2, 3], [(5, 1)]))
        if not -(1 << 60) < failure < 0:
            continue
        strict = oracle.ask(point([2, 2], [(5, 4)])) == 5
        models = [SpanPrices(a, key, cap, cost, strict, order, failure) for order in ("min", "max", "given")]
        tests = [point(seq, [(3, 3 + int(strict))]) for seq in ([2, 2, 2, 1], [2, 1, 2, 2], [1, 2, 1, 2, 2])]
        for _ in range(45):
            seq = rng.choices([1, 2, 3], k=rng.randint(2, 5))
            tests.append(
                point(seq, [(rng.randint(1, 6), rng.randint(3, 6)) for _ in range(rng.randint(1, 3))])
            )
        if result := identify(s, oracle, models, tests, log):
            return result
    return []


@dataclass(frozen=True)
class RectangleSums:
    """A query set represented by the additive closure of resource/score triples."""

    size: str
    queries: str
    minimum: int
    square: bool
    repeated: bool
    complement: bool
    max_area: int

    def describe(self):
        return dict(topology="two capacities", operator="sumset", **asdict(self))

    def evaluate(self, x):
        n = x[self.size]
        blocks = [
            (a, b, a * b)
            for a in range(self.minimum, n + 1)
            for b in ([a] if self.square else range(self.minimum, n + 1))
        ]
        reached = {(0, 0, 0)}
        pending = list(reached)
        while pending:
            i, j, k = pending.pop()
            for a, b, v in blocks:
                triple = (i + a, j + b, k + v)
                if i + a <= n and j + b <= n and triple not in reached:
                    reached.add(triple)
                    if self.repeated:
                        pending.append(triple)
        values = {k for _, _, k in reached}
        return [int((n * n - q if self.complement else q) in values) for q in x[self.queries]]

    def bounded_evaluate(self, x):
        if x[self.size] <= 10:
            return self.evaluate(x)

    def plans(self, s):
        n = s.fields[self.size]["max"]
        q = s.fields[s.fields[self.queries]["length"]]["max"]
        words = (n * n + 64) // 64
        blocks = n if self.square else n * n
        cells = (n + 1) ** 2 if self.repeated else 1
        yield Plan(
            "resource-sums",
            "O(N⁶/64 + Q)" if self.repeated else "O(N² + Q)",
            ((4 * words * cells if self.repeated else 1) * blocks + q) * (s.domain.cases or {}).get("max", 1),
            words * cells,
            s.input_bytes() + 8 * words * (cells + 1) + 16 * q + 65536,
            "bitset",
            (
                "each block contributes its area and consumes its two side lengths independently",
                "unused capacity is permitted",
            ),
        )

    def cpp(self, plan):
        loops = f"""for(int a={self.minimum};a<=i;++a)
            for(int b={"a" if self.square else self.minimum};b<={"min(a,j)" if self.square else "j"};++b)"""
        if self.repeated:
            fill = f"""
            // 残りの二つの容量で作れる面積を、今回の面積だけずらして加える。
            vector dp(n+1,vector<Set>(n+1));
            for(int i=0;i<=n;++i) for(int j=0;j<=n;++j){{
                dp[i][j].set(0);
                {loops}
                    dp[i][j]|=dp[i-a][j-b]<<(a*b);
            }}
            const auto& possible=dp[n][n];
            """
        else:
            fill = f"""
            // 一つの長方形で得られる面積と、何も置かない場合を列挙する。
            Set possible;
            possible.set(0);
            int i=n,j=n;
            {loops} possible.set(a*b);
            """
        return f"""
        Answer solve(const Input& x){{
            int n=x.{self.size};
            using Set=bitset<{self.max_area + 1}>;
            {fill}
            Answer ans;
            for(auto v:x.{self.queries}) ans.push_back(possible[{"n*n-v" if self.complement else "v"}]);
            return ans;
        }}
        """


def infer_sumsets(s, oracle, seed, log):
    from identify import valid_probe

    if not s.labels or s.kind != "vector" or len(s.fields) != 3 or s.filtered:
        return []
    q = s.output.get("length")
    keys = [
        k
        for k, v in s.fields.items()
        if v["type"] == "array" and v["length"] == q and v["element"]["type"] == "int"
    ]
    if len(keys) != 1:
        return []
    key = keys[0]
    n = next(iter(set(s.fields) - {key, q}))
    upper = s.domain.bounds.parents.get(key + "[*]", [])
    if (
        s.fields[key]["element"]["min"] != 0
        or s.fields[n].get("min", -1) < 1
        or s.fields[n]["max"] > 200
        or not any((r.right, r.a, r.b, r.c, r.d) == (n, 1, 0, 0, 1) for r in upper)
    ):
        return []
    lo, hi = s.small_bounds(n)
    hi = min(hi, 9)
    if hi < 3 or lo > hi:
        return []

    def probes():
        rng = Random(seed)
        for i in range(36):
            side = hi - i % (hi - lo + 1)
            xs = list(range(side * side + 1))
            rng.shuffle(xs)
            amount = min(s.small_bounds(q)[1], len(xs), s.domain.bounds.upper(q, {n: side}, len(xs)))
            if not i % 2:
                amount = rng.randint(min(amount, s.small_bounds(q)[0]), amount)
            x = {n: side, q: amount, key: xs[:amount]}
            if valid_probe(s, x):
                yield x

    models = [
        RectangleSums(n, key, a, b, c, d, s.fields[n]["max"] ** 2)
        for a, b, c, d in product(range(1, min(hi, 4) + 1), (False, True), (False, True), (False, True))
    ]
    return identify(s, oracle, models, probes(), log)
