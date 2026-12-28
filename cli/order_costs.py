"""Recover order-dependent costs from transpositions, duplicates and runs."""

from dataclasses import asdict, dataclass
from itertools import pairwise, permutations, product
from random import Random

from identify import identify, valid_probe
from indexed import Plan


@dataclass(frozen=True)
class Representatives:
    size: str
    classes: str
    array: str
    reverse: bool
    pair: int
    gap: str
    price: int

    def describe(self):
        return dict(topology="order", operator="one per class", **asdict(self))

    def evaluate(self, x):
        k = x[self.classes]
        w = x[self.array]
        # A skipped item contributes once with the number of selections
        # on each side. Use positions instead of a subset DP for checking.
        positions = [[i for i, v in enumerate(w) if v == j + 1] for j in range(k)]
        if self.reverse:
            positions.reverse()

        def score(p):
            inv = sum(a > b for i, b in enumerate(p) for a in p[:i])
            s = sorted(p)
            total = 0
            for i in range(1, k):
                weight = {"min": min(i, k - i), "pairs": i * (k - i), "span": 1, "left": i, "right": k - i}[
                    self.gap
                ]
                total += (s[i] - s[i - 1] - 1) * weight
            return self.pair * inv + self.price * total

        return min(map(score, product(*positions)))

    def bounded_evaluate(self, x):
        if x[self.size] <= 18:
            return self.evaluate(x)

    def plans(self, s):
        n, k = s.fields[self.size]["max"], s.fields[self.classes]["max"]
        if k > 22 or n * k * k * (self.price + self.pair) >= 1 << 30:
            return
        yield Plan(
            "representatives",
            "O(N 2^K)",
            (9 * n + 4) << k,
            2 << k,
            s.input_bytes() + (8 << k) + 65536,
            "integer",
            (
                "one occurrence is selected per class",
                "skips have a cost determined by the cut size",
            ),
        )

    def cpp(self, plan):
        weight = {"min": "min(i,k-i)", "pairs": "i*(k-i)", "span": "1", "left": "i", "right": "k-i"}[self.gap]
        return f"""
        Answer solve(const Input& x){{
            int k=x.{self.classes},m=1<<k;
            constexpr int inf=1<<30;
            vector<int> dp(m,inf),skip(m);
            dp[0]=0;
            // 選択した要素の間に挟まる、一つの未選択要素が負担する費用。
            for(int mask=1;mask<m-1;++mask){{
                int i=popcount(unsigned(mask));
                skip[mask]={self.price}*({weight});
            }}
            for(int value:x.{self.array}){{
                int j={"k-value" if self.reverse else "value-1"};
                int bit=1<<j;
                // 同じ要素を重ねて使わないように、集合を大きい順に処理する。
                for(int mask=m-1;mask>=0;--mask)if(dp[mask]<inf){{
                    if(!(mask&bit)){{
                        int inc=popcount(unsigned(mask)>>(j+1));
                        dp[mask|bit]=min(dp[mask|bit],dp[mask]+{self.pair}*inc);
                    }}
                    dp[mask]+=skip[mask];
                }}
            }}
            return dp.back();
        }}
        """


def infer_representatives(s, oracle, seed, log):
    if s.kind not in ("int", "int64") or len(s.fields) != 3 or s.domain.cases:
        return []
    spec = next(r for r in s.domain.constraints if r["kind"] == "surjective")
    a, k = spec["array"], spec["size"]
    n = s.fields[a]["length"]
    if n == k or not 5 <= s.small_bounds(n)[1] <= 15 or s.small_bounds(k)[1] < 4:
        return []

    def sample(seq):
        return {n: len(seq), k: max(seq), a: seq}

    # With no repetitions only the ordering cost is visible.
    short = [sample([1, 2]), sample([2, 1])]
    if not all(valid_probe(s, x) for x in short):
        return []
    p, q = map(oracle.ask, short)
    if min(p, q) != 0 or p == q:
        return []
    reverse = p > q

    def probes():
        for size in reversed(range(3, min(6, s.small_bounds(k)[1], s.small_bounds(n)[1] - 1) + 1)):
            row = list(range(1, size + 1))
            if reverse:
                row.reverse()
            for i in range(1, size):
                for value in (row[0], row[-1]):
                    x = sample(row[:i] + [value] + row[i:])
                    if valid_probe(s, x):
                        yield x
        rng = Random(seed)
        for i in range(50):
            yield s.draw(rng, i + 2)

    models = [Representatives(n, k, a, reverse, max(p, q), "min", 0)]
    models.extend(
        Representatives(n, k, a, reverse, max(p, q), op, c)
        for op, c in product(("min", "pairs", "span", "left", "right"), (1, 2, 3))
    )
    return identify(s, oracle, models, probes(), log)


@dataclass(frozen=True)
class PricedCuts:
    size: str
    count: str
    perm: str
    prices: str
    base: int
    inverse: bool
    suffix: bool
    forward: bool
    rate: int
    fixed: int

    def describe(self):
        return dict(topology="order", operator="priced cuts", **asdict(self))

    def evaluate(self, x):
        n = x[self.size]
        seq = x[self.perm]
        if self.inverse:
            seq = sorted(range(n), key=seq.__getitem__)
        # Assign nondecreasing bit strings to elements. A descent requires
        # a strictly larger code; each 1 (or 0) pays its column's price.
        c = x[self.prices]
        if self.forward:
            c = c[::-1]
        weights = [self.rate * v + self.fixed for v in c]
        costs = [
            sum(v for j, v in enumerate(reversed(weights)) if (t >> j & 1) == self.suffix)
            for t in range(1 << len(c))
        ]
        dp = costs
        for i in range(1, n):
            low = None
            new = []
            for z, v in enumerate(costs):
                j = z - int(seq[i - 1] > seq[i])
                if j >= 0 and dp[j] is not None:
                    low = dp[j] if low is None else min(low, dp[j])
                new.append(low + v if low is not None else None)
            dp = new
        return min((d for d in dp if d is not None), default=-1)

    def bounded_evaluate(self, x):
        if x[self.count] <= 12 and x[self.size] <= 40:
            return self.evaluate(x)

    def plans(self, s):
        n, k = (s.fields[v]["max"] for v in (self.size, self.count))
        if n * k * (self.rate * s.fields[self.prices]["element"]["max"] + self.fixed) >= 1 << 58:
            return
        yield Plan(
            "priced-cuts",
            "O(K N³)",
            k * (n + 1) ** 3,
            2 * (n + 1) ** 2,
            s.input_bytes() + 18 * (n + 1) ** 2 + 65536,
            "integer",
            (
                "increasing runs can share the same code",
                "a cut pays linearly for the size of one part",
            ),
        )

    def cpp(self, plan):
        read = f"p[x.{self.perm}[i]-{self.base}]=i" if self.inverse else f"p[i]=x.{self.perm}[i]"
        return f"""
        Answer solve(const Input& x){{
            int n=x.{self.size},k=x.{self.count};
            vector<int> p(n);
            for(int i=0;i<n;++i){read};
            constexpr long long inf=1LL<<60;
            // これ以上分割しない区間は、元の順序が増加している場合だけ使える。
            vector dp(n+1,vector<long long>(n+1,inf));
            for(int l=0;l<n;++l){{
                dp[l][l+1]=0;
                for(int r=l+1;r<n&&p[r-1]<p[r];++r)dp[l][r+1]=0;
            }}
            for(int i=0;i<k;++i){{
                long long c={self.rate}LL*x.{self.prices}[{"i" if self.forward else "k-1-i"}]+{self.fixed}LL;
                auto next=dp;
                // 各桁で左右に分け、片側の個数に応じて費用を加える。
                for(int l=0;l<n;++l)for(int r=l+2;r<=n;++r)for(int m=l+1;m<r;++m)
                    next[l][r]=min(next[l][r],dp[l][m]+dp[m][r]+c*({"r-m" if self.suffix else "m-l"}));
                dp.swap(next);
            }}
            return dp[0][n]==inf?-1:dp[0][n];
        }}
        """


def infer_priced_cuts(s, oracle, seed, log):
    if s.kind != "int64" or len(s.fields) != 4 or len(s.domain.constraints) != 1 or s.domain.cases:
        return []
    r = s.domain.constraints[0]
    if r["kind"] != "permutation":
        return []
    p, base = r["array"], r["base"]
    n = s.fields[p]["length"]
    keys = [k for k, f in s.fields.items() if f.get("element", {}).get("type") in ("int", "int64") and k != p]
    if len(keys) != 1:
        return []
    c = keys[0]
    k = s.fields[c]["length"]
    if (
        not k
        or k == n
        or s.fields[c].keys() & {"scale", "offset", "power_of_two"}
        or s.fields[c]["element"]["min"] < 0
    ):
        return []
    if s.small_bounds(k)[1] > 10 or not 3 <= s.small_bounds(n)[1] <= 20:
        return []
    lo, hi = s.small_bounds(c + "[$i]")
    if hi <= lo:
        return []

    def point(row, prices):
        return {p: [v + base for v in row], n: len(row), c: prices, k: len(prices)}

    queries = [point([1, 0], [v]) for v in (lo, lo + 1)]
    if not all(valid_probe(s, x) for x in queries):
        return []
    a, b = map(oracle.ask, queries)
    rate = b - a
    bias = a - rate * lo
    if rate <= 0 or bias < 0:
        return []

    def probes():
        # Two descents distinguish the order of the levels. Non-involutions
        # separate a permutation from the corresponding position table.
        for fees in ([lo + 1], [lo, lo + 1], [lo + 1, lo]):
            for row in permutations(range(4)):
                obj = point(row, fees)
                if valid_probe(s, obj):
                    yield obj
        rng = Random(seed)
        for i in range(30):
            yield s.draw(rng, i + 2)

    models = [
        PricedCuts(n, k, p, c, base, y, z, w, rate, bias) for y, z, w in product((False, True), repeat=3)
    ]
    return identify(s, oracle, models, probes(), log)


@dataclass(frozen=True)
class StableKeys:
    size: str
    before: str
    after: str
    width: str
    length: str
    base: int
    descending: bool
    repeat: tuple
    modulus: int

    def describe(self):
        return dict(topology="order", operator="last occurrences", **asdict(self))

    def evaluate(self, x):
        k, m = x[self.width], x[self.length]
        weights = [1] + [0] * k
        a, b = self.repeat
        for _ in range(m):
            weights = [0] + [
                (weights[j - 1] + weights[j] * (a * (j - 1) + b)) % self.modulus for j in range(1, k + 1)
            ]
        # Evaluate distinct priority lists directly, including ties.
        total = 0
        for t in range(1, min(k, m) + 1):
            for p in permutations(range(k), t):

                def key(z, p=p):
                    return tuple((z // self.base**i) % self.base for i in p)

                if sorted(x[self.before], key=key, reverse=self.descending) == x[self.after]:
                    total += weights[t]
        return total % self.modulus

    def bounded_evaluate(self, x):
        if x[self.width] <= 6 and x[self.length] <= 20 and x[self.size] <= 20:
            return self.evaluate(x)

    def plans(self, s):
        n, k, m = (s.fields[t]["max"] for t in (self.size, self.width, self.length))
        if k > 22 or n >= 1 << 30 or self.modulus >= 1 << 31:
            return
        cells = 2 << k
        yield Plan(
            "stable-keys",
            "O(N log N + NK + K 2^K + K³ log M)",
            n * (6 * n.bit_length() + 12 * k) + (8 * k << k) + 3 * (k + 1) ** 3 * m.bit_length(),
            cells,
            s.input_bytes() + 40 * n + 4 * cells + 65536,
            "modint",
            (
                "the priority of a repeated key is determined by its last occurrence",
                "the multiplicity of a priority list depends only on its length",
            ),
        )

    def cpp(self, plan):
        from walks import repeat_cpp

        a, b = self.repeat
        return f"""
        #include <atcoder/modint>
        using V=atcoder::static_modint<{self.modulus}>;
        Answer solve(const Input& x){{
            int size=x.{self.size},k=x.{self.width};
            const auto& src=x.{self.before};
            const auto& dst=x.{self.after};
            // 同じ値の出現を順に対応させ、全ての桁が同じときに使う元の順序を得る。
            vector<int> p(size),q(size),pos(size);
            iota(p.begin(),p.end(),0);
            iota(q.begin(),q.end(),0);
            stable_sort(p.begin(),p.end(),[&](int i,int j){{return src[i]<src[j];}});
            stable_sort(q.begin(),q.end(),[&](int i,int j){{return dst[i]<dst[j];}});
            for(int i=0;i<size;++i)pos[q[i]]=p[i];
            // 隣接する二項を区別する桁と、順序が逆になる桁を記録する。
            int full=(1<<k)-1;
            vector<int> bad(full+1);
            for(int i=1;i<size;++i){{
                long long a=dst[i-1],b=dst[i];
                int diff=0,wrong=(pos[i-1]>pos[i])<<k;
                for(int j=0;j<k;++j){{
                    int u=a%{self.base},v=b%{self.base};
                    if(u!=v)diff|=1<<j;
                    if(u{"<" if self.descending else ">"}v)wrong|=1<<j;
                    a/={self.base};
                    b/={self.base};
                }}
                bad[diff]|=wrong;
            }}
            // まだ順序が決まらない組について、次に使えない桁の和集合を取る。
            for(int i=0;i<k;++i)for(int s=0;s<=full;++s)
                if(s>>i&1)bad[s]|=bad[s^(1<<i)];
            vector<V> ways(full+1),cnt(k+1);
            ways[0]=1;
            for(int s=0;s<=full;++s){{
                int rest=full^s;
                if(!(bad[rest]>>k))cnt[popcount(unsigned(s))]+=ways[s];
                for(int t=rest&~bad[rest];t;t&=t-1)ways[s|(t&-t)]+=ways[s];
            }}
            // 最後に使われた順が同じ操作列の個数を、異なる桁数ごとに求める。
            int n=k+1;
            long long steps=x.{self.length};
            vector<V> dp(n);
            dp[0]=1;
            V zero=0;
            auto combine=[](V a,V b){{return a+b;}};
            auto extend=[](V a,V b){{return a*b;}};
            auto edges=[&](auto add){{
                for(int j=1;j<=k;++j){{
                    add(j-1,j,1);
                    add(j,j,{a}LL*(j-1)+{b}LL);
                }}
            }};
            {repeat_cpp(True)}
            V ans=0;
            for(int i=1;i<=k;++i)ans+=dp[i]*cnt[i];
            return ans.val();
        }}
        """


def infer_stable_keys(s, oracle, seed, log):
    from math import factorial

    if s.kind != "modular" or len(s.fields) != 5 or s.domain.cases:
        return []
    r = next(t for t in s.domain.constraints if t["kind"] == "same_multiset")
    a, b = r["left"], r["right"]
    es = s.domain.bounds.parents.get(a + "[*]", [])
    if len(es) != 1 or not es[0].base or es[0].c != -1 or s.fields[a]["element"]["min"] != 0:
        return []
    k, base = es[0].right, es[0].base
    n = s.fields[a]["length"]
    other = set(s.fields) - {a, b, n, k}
    if len(other) != 1 or set(s.fields[a]) - {"type", "length", "element"}:
        return []
    m = other.pop()
    if (
        s.fields[m]["type"] not in ("int", "int64")
        or s.fields[m]["min"] < 1
        or s.fields[k]["min"] < 1
        or not 3 <= s.small_bounds(k)[1] <= 6
        or not 4 <= s.small_bounds(m)[1] <= 20
        or s.small_bounds(n)[1] > 30
    ):
        return []

    def sample(left, right, d, t):
        return {n: len(left), a: list(left), b: list(right), k: d, m: t}

    # Target orientation and stability can be queried on a single digit.
    cases = [sample(u, v, 1, 1) for u, v in (([0, 1], [0, 1]), ([0, 1], [1, 0]))]
    if not all(valid_probe(s, x) for x in cases):
        return []
    down, swap = map(oracle.ask, cases)
    if down not in (0, 1) or swap not in (0, 1):
        return []
    descending = not down
    reverse = bool(swap) != descending

    def isolate(d, t):
        # Each adjacent pair differs at one distinct digit. To reverse
        # their order all d digits must be used, in any priority order.
        row = [(base**i - 1) // (base - 1) for i in range(d + 1)]
        if descending:
            row.reverse()
        return sample(row, row[::-1], d, t) if reverse else sample(row[::-1], row, d, t)

    totals = [0]
    for d in range(1, 4):
        x, y = isolate(d, d), isolate(d, d + 1)
        if not valid_probe(s, x) or not valid_probe(s, y) or oracle.ask(x) != factorial(d):
            return []
        count, rem = divmod(oracle.ask(y), factorial(d))
        if rem:
            return []
        totals.append(count)
    v = [y - x for x, y in pairwise(totals)]
    diff = v[1] - v[0]
    if v[0] < 0 or diff < 0 or v[2] - v[1] != diff or v[2] > 100:
        return []
    if reverse:
        a, b = b, a
    model = StableKeys(n, a, b, k, m, base, descending, (diff, v[0]), s.output["modulus"])

    def probes():
        rng = Random(seed)
        for t in (1, 2, 3):
            for q in permutations([0, base, 1]):
                x = sample([1, base, 0], q, 2, t)
                if valid_probe(s, x):
                    yield x
        for i in range(40):
            yield s.draw(rng, i + 2)

    return identify(s, oracle, [model], probes(), log)


def relative_features(a, b):
    rank = {v: i for i, v in enumerate(a)}
    p = [rank[v] for v in b]
    n = len(p)
    cycles = 0
    seen = set()
    for i in range(n):
        if i not in seen:
            cycles += 1
            while i not in seen:
                seen.add(i)
                i = p[i]
    lis = []
    for i, x in enumerate(p):
        lis.append(1 + max((lis[j] for j in range(i) if p[j] < x), default=0))
    return (
        sum(y > x for j, x in enumerate(p) for y in p[:j]),
        n - cycles,
        n - max(lis),
        sum(x != j for j, x in enumerate(p)),
    )


@dataclass(frozen=True)
class TimedOrders:
    n: str
    width: str
    records: str
    row: str
    value: str
    prices: tuple
    scale: int
    inverse: bool

    def describe(self):
        return dict(topology="timed rewards", operator="permutation metric", **asdict(self))

    def evaluate(self, x):
        w = x[self.width]
        nodes = [(0, list(range(1, w + 1)), 0)]
        for t, e in enumerate(x[self.records], 1):
            p = e[self.row]
            if self.inverse:
                p = sorted(range(1, w + 1), key=lambda i: p[i - 1])
            best = -1
            for j, q, score in nodes:
                if t - j >= sum(a * b for a, b in zip(relative_features(q, p), self.prices, strict=True)):
                    best = max(best, score)
            if best >= 0:
                nodes.append((t, p, best + self.scale * e[self.value]))
        return max(y for _, _, y in nodes)

    def bounded_evaluate(self, x):
        if x[self.n] <= 40 and x[self.width] <= 16:
            return self.evaluate(x)

    def diameter(self, w):
        a, b, c, d = self.prices
        return a * w * (w - 1) // 2 + (b + c) * (w - 1) + d * w

    def plans(self, s):
        n, w = s.fields[self.n]["max"], s.fields[self.width]["max"]
        high = s.fields[self.records]["element"]["fields"][self.value]["max"]
        if self.scale * high * n >= 1 << 61 or self.diameter(w) >= 1 << 30 or max(n, w) >= 1 << 26:
            return
        cells = (n + 1) * (w + 2)
        yield Plan(
            "timed-orders",
            "O(N D L²)",
            n * (1 + min(self.diameter(w), n)) * (3 * w * w + 15),
            cells,
            s.input_bytes() + 16 * cells + 65536,
            "int64",
            ("nonnegative additive rewards", "travel time is a permutation metric"),
        )

    def cpp(self, plan):
        a, b, c, d = self.prices
        distance = ""
        if a:
            distance += f"""
            for(int i=0;i<w;++i)for(int j=0;j<i;++j)if(p[j]>p[i])cost+={a};"""
        if b:
            distance += f"""
            fill(seen.begin(),seen.end(),0);
            for(int i=0;i<w;++i)if(!seen[i]){{
                cost-={b};
                for(int j=i;!seen[j];j=p[j]){{seen[j]=1;cost+={b};}}
            }}"""
        if c:
            distance += f"""
            tail.clear();
            for(int v:p){{
                auto it=lower_bound(tail.begin(),tail.end(),v);
                if(it==tail.end())tail.push_back(v);
                else *it=v;
            }}
            cost+={c}*(w-int(tail.size()));"""
        if d:
            distance += f"""
            for(int j=0;j<w;++j)if(p[j]!=j)cost+={d};"""
        return f"""
        Answer solve(const Input& x){{
            int n=x.{self.n},w=x.{self.width};
            int bound={a}LL*w*(w-1)/2+{b + c}LL*(w-1)+{d}LL*w;
            vector rank(n+1,vector<int>(w));
            vector<int> p(w),order(w);
            {"vector<int> seen(w);" if b else ""}
            {"vector<int> tail;" if c else ""}
            iota(rank[0].begin(),rank[0].end(),0);
            // 直前に報酬を得た順列を基準として、次の順列までに必要な手数を測る。
            auto time_needed=[&](int from){{
                for(int i=0;i<w;++i)p[i]=rank[from][order[i]];
                int cost=0;
                {distance}
                return cost;
            }};
            vector<long long> dp(n+1,-1);
            long long old=-1;
            dp[0]=0;
            for(int t=1;t<=n;++t){{
                const auto& e=x.{self.records}[t-1];
                for(int j=0;j<w;++j){{
                    int v=e.{self.row}[j]-1;
                    {"order[v]=j;rank[t][j]=v;" if self.inverse else "order[j]=v;rank[t][v]=j;"}
                }}
                // どの順列からも間に合う時刻以前は最大値だけを残す。
                int first=max(0,t-max(1,bound)+1);
                if(first)old=max(old,dp[first-1]);
                long long best=old;
                for(int j=first;j<t;++j)
                    if(dp[j]>best && time_needed(j)<=t-j)best=dp[j];
                if(best>=0)dp[t]=best+{self.scale}LL*e.{self.value};
            }}
            return *max_element(dp.begin(),dp.end());
        }}"""


def infer_timed_orders(s, oracle, seed, log, rule):
    from linear_fit import extend_basis, fit_integer

    e = rule["array"]
    row = rule["member"]
    f = s.fields[e]
    attrs = f["element"]["fields"]
    n = f["length"]
    w = attrs[row]["length"]
    if (
        s.kind not in ("int", "int64")
        or s.domain.cases
        or s.missing is not None
        or len(s.domain.constraints) != 1
        or len(attrs) != 2
        or n == w
        or len(s.fields) != 3
        or s.small_bounds(n)[0] != 1
        or not 6 <= s.small_bounds(n)[1] <= 24
        or s.small_bounds(w)[0] > 4
        or not 4 <= s.small_bounds(w)[1] <= 10
    ):
        return []
    price = next(k for k in attrs if k != row)
    if (
        attrs[price]["type"] not in ("int", "int64")
        or attrs[price]["min"] != 0
        or attrs[price].get("when")
        or s.small_bounds(f"{e}[$i].{price}")[0] != 0
        or s.small_bounds(f"{e}[$i].{price}")[1] < 2
    ):
        return []
    origin = [1, 2, 3, 4]

    def probe(events):
        return {n: len(events), w: 4, e: [{price: y, row: list(p)} for p, y in events]}

    scale = oracle.ask(probe([(origin, 1)]))
    if scale <= 0 or oracle.ask(probe([(origin, 0)])) or oracle.ask(probe([(origin, 2)])) != scale * 2:
        return []
    # Each forced target gives the first affordable time. Only measure
    # a distance whose feature vector increases the rank.
    basis = {}
    eq = []
    for p in permutations(origin):
        features = relative_features(origin, p)
        if not extend_basis(basis, features):
            continue
        lo, hi = 0, s.small_bounds(n)[1] + 1
        while hi - lo > 1:
            mid = (lo + hi) // 2
            y = oracle.ask(probe([(origin, 0)] * (mid - 1) + [(p, 1)]))
            if y == scale:
                hi = mid
            elif not y:
                lo = mid
            else:
                return []
        if hi > s.small_bounds(n)[1]:
            return []
        eq.append((features, hi))
    coeff = fit_integer(eq, unique=True)
    if not coeff or min(coeff) < 0 or not any(coeff):
        return []
    if s.kind == "int" and attrs[price]["max"] * scale * s.fields[n]["max"] >= 1 << 31:
        return []
    models = [
        TimedOrders(n, w, e, row, price, coeff, scale, inv)
        for inv in ([False, True] if coeff[0] or coeff[2] else [False])
    ]
    rng = Random(seed)

    def probes():
        for i in range(20):
            p = rng.sample(origin, 4)
            j = i % 3
            a = origin.copy()
            a[j], a[j + 1] = a[j + 1], a[j]
            yield probe([(a, 1)] + [(origin, 0)] * (i % 5) + [(p, 2)])
        for i in range(20):
            yield s.draw(rng, i)

    return identify(s, oracle, models, probes(), log)


@dataclass(frozen=True)
class PeriodicEmbedding:
    items: str
    budget: str
    backwards: bool
    descending: bool
    stride: int

    def describe(self):
        return dict(topology="periodic subsequences", operator="maximum first completion", **asdict(self))

    def evaluate(self, x):
        from bisect import bisect_right

        k = x[self.budget]
        word = x[self.items]
        n = len(word)
        pos = [[] for _ in range(k + 1)]
        for i, v in enumerate(reversed(word) if self.backwards else word, 1):
            w = 1 + self.stride * (k - v if self.descending else v - 1)
            if w <= k:
                pos[w].append(i)
        # Independent dense recurrence. Only the submitted solver skips events.
        dp = [0]
        for s in range(1, k + 1):
            end = 0
            for w in range(1, s + 1, self.stride):
                q, r = divmod(dp[s - w], n)
                j = bisect_right(pos[w], r)
                end = max(end, q * n + (pos[w][j] if j < len(pos[w]) else n + pos[w][0]))
            dp.append(end)
        return dp[-1]

    def bounded_evaluate(self, x):
        if x[self.budget] <= 300 and len(x[self.items]) <= 50000:
            return self.evaluate(x)

    def plans(self, s):
        arr = s.fields[self.items]
        n = s.fields[arr["length"]]["max"]
        k = s.fields[self.budget]["max"]
        if max(n, k * self.stride) >= 1 << 30 or (s.kind == "int" and n * k >= 1 << 31):
            return
        # Each dyadic weight range contributes at most k occurrences.
        events = 2 * k * k.bit_length()
        yield Plan(
            "periodic-embedding",
            "O(N + K log(K+1) log(N+1))",
            5 * n + events * (n.bit_length() + k.bit_length() + 9),
            3 * n + 6 * k,
            s.input_bytes() + 16 * n + 96 * k + 65536,
            "int64",
            ("a positive unit weight", "all letters occur", "translation by one period"),
        )

    def cpp(self, plan):
        cost = "k-v" if self.descending else "v-1"
        index = "n-i" if self.backwards else "i-1"
        return f"""
        Answer solve(const Input& x){{
            const int n=x.{self.items}.size(), k=x.{self.budget};
            vector<vector<int>> pos(k+1);
            for(int i=1;i<=n;++i){{
                int v=x.{self.items}[{index}];
                int w=1+{self.stride}*({cost});
                if(w<=k)pos[w].push_back(i);
            }}
            // dp[s] は合計 s の全ての列を部分列として含む最短の長さ。
            vector<long long> dp(k+1);
            vector<int> head(k+1), link(k+1);
            auto reserve_at=[&](int s,int w){{
                if(s<=k){{
                    link[w]=head[s];
                    head[s]=w;
                }}
            }};
            for(int w=1;w<=k;++w)if(!pos[w].empty())reserve_at(w,w);
            for(int s=1;s<=k;++s){{
                long long end=dp[s-1], base=end/n*n;
                dp[s]=end;
                for(int w=head[s];w;){{
                    int next=link[w];
                    const auto& a=pos[w];
                    auto it=upper_bound(a.begin(),a.end(),int(end-base));
                    long long last=base+(it==a.begin()?a.back()-n:*(it-1));
                    if(last<=dp[s-w]){{
                        // 今の範囲にこの文字がない。次の出現位置まで延ばす。
                        long long p=base+(it==a.end()?n+a.front():*it);
                        dp[s]=max(dp[s],p);
                        reserve_at(s+w,w);
                    }} else {{
                        // 最後の出現を使える間は長さを更新する必要がない。
                        auto j=lower_bound(dp.begin()+s-w+1,dp.begin()+s,last);
                        reserve_at(int(j-dp.begin())+w,w);
                    }}
                    w=next;
                }}
            }}
            return dp[k];
        }}"""


def infer_embedding(s, oracle, seed, log):
    if s.kind not in ("int", "int64") or len(s.fields) != 3 or s.missing is not None:
        return []
    rule = next(r for r in s.domain.constraints if r["kind"] == "surjective")
    a, k = rule["array"], rule["size"]
    n = s.fields[a]["length"]
    if n == k or s.small_bounds(k)[1] < 3 or s.small_bounds(k)[1] > 128:
        return []

    def probes():
        def sample(word):
            x = {a: word, n: len(word), k: max(word)}
            if valid_probe(s, x):
                yield x

        for count in range(2, min(7, s.small_bounds(k)[1]) + 1):
            alphabet = list(range(1, count + 1))
            for perm in (alphabet, alphabet[::-1]):
                yield from sample(perm)
                for v in (1, count):
                    yield from sample(perm + [v] * count)
                    yield from sample([v] * count + perm)
        rng = Random(seed)
        for i in range(24):
            yield s.draw(rng, i + 2)

    models = [
        PeriodicEmbedding(a, k, rev, desc, d)
        for rev, desc, d in product((False, True), (False, True), (1, 2, 3))
    ]
    return identify(s, oracle, models, probes(), log, audit=12)


@dataclass(frozen=True)
class CutOrder:
    array: str
    budget: str
    base: int
    backwards: bool
    descending: bool
    opponent: bool
    complement: bool

    def describe(self):
        return dict(topology="cut and permute", operator="nested lexicographic extrema", **asdict(self))

    def evaluate(self, x):
        from itertools import combinations

        row = x[self.array]
        if self.backwards:
            row = row[::-1]
        n = len(row)
        k = n + 1 - x[self.budget] if self.complement else x[self.budget]

        def candidate(cuts):
            blocks = [row[i:j] for i, j in pairwise((0, *cuts, n))]
            blocks.sort(reverse=self.descending != self.opponent)
            return [v for part in blocks for v in part]

        score = max if self.descending else min
        return score(map(candidate, combinations(range(1, n), k - 1)))

    def bounded_evaluate(self, x):
        if len(x[self.array]) <= 14:
            return self.evaluate(x)

    def plans(self, s):
        n = s.fields[s.fields[self.array]["length"]]["max"]
        if n >= 1 << 27:
            return
        yield Plan(
            "block-extrema",
            "O(N log(N+1))",
            n * (26 + 18 * n.bit_length()),
            16 * n,
            s.input_bytes() + 176 * n + 65536,
            "int",
            ("distinct ranks", "nonempty blocks", "independent order of all blocks"),
        )

    def cpp(self, plan):
        from pathlib import Path

        body = Path(__file__).with_name("cut_order.cpp.in").read_text()
        parts = body.split("@CHOICE")
        body = parts[0] + parts[1 if self.opponent else 2] + parts[3]
        return (
            body.replace("@INCLUDE", "#include <atcoder/segtree>" if self.opponent else "")
            .replace("@ARRAY", self.array)
            .replace("@BUDGET", ("n+1-" if self.complement else "") + "x." + self.budget)
            .replace("@BASE", str(self.base))
            .replace("@INDEX", "n-1-i" if self.backwards else "i")
            .replace("@RANK", "n-1-v" if self.descending else "v")
        )


def infer_cut_order(s, oracle, seed, log):
    if (
        len(s.fields) != 3
        or s.domain.cases
        or s.shifted
        or s.labels
        or set(s.output) - {"type", "length", "line"}
        or len(s.domain.constraints) != 2
    ):
        return []
    perm = next((t for t in s.domain.constraints if t["kind"] == "permutation"), None)
    if not perm:
        return []
    p = perm["array"]
    n = s.fields[p]["length"]
    (k,) = set(s.fields) - {p, n}
    if (
        n != s.output["length"]
        or {"kind": "bound", "left": k, "right": n} not in s.domain.constraints
        or s.fields[k]["min"] < 1
        or not 4 <= s.small_bounds(n)[1] <= 14
    ):
        return []
    base = perm["base"]

    def probes():
        rng = Random(seed)
        for i in range(3, min(7, s.small_bounds(n)[1]) + 1):
            for _ in range(6):
                row = rng.sample(range(base, i + base), i)
                for j in (1, i, 2, i - 1):
                    x = {n: i, k: j, p: row}
                    if valid_probe(s, x):
                        yield x

    models = [CutOrder(p, k, base, *signs) for signs in product((False, True), repeat=4)]
    return identify(s, oracle, models, probes(), log)
