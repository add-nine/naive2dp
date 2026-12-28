"""Ordered extensions of a prefix: ranks without replacement and bounded radix words."""

from dataclasses import asdict, dataclass
from itertools import pairwise, product
from math import isqrt
from random import Random

from history import matches_observations
from indexed import Plan


@dataclass(frozen=True)
class RankExtension:
    field: str
    n: str
    weights: tuple[tuple[str, int, int], ...]
    modulus: int
    compare: bool = False

    def describe(self):
        return {"topology": "scan", "operator": "rank-insertion", **asdict(self)}

    def plans(self, schema):
        count = schema.fields[self.n]["max"]
        if count < 2**31 - 1:
            yield Plan("rank-prefix", "O(N²)", 2 * count * count, 2 * count, 16 * count)

    def evaluate(self, x):
        weights = {c: (up, down) for c, up, down in self.weights}
        # Retain the used ranks explicitly in the small interpreter.
        n = x[self.n]
        table = {(1 << r, r): 1 for r in range(n)}
        symbols = x[self.field]
        if self.compare:
            symbols = ("<" if u < v else ">" if u > v else "=" for u, v in pairwise(symbols))
        for c in symbols:
            nxt = {}
            for (bits, prev), count in table.items():
                for j in range(n):
                    w = weights[c][prev > j]
                    if bits >> j & 1 or not w:
                        continue
                    key = bits | 1 << j, j
                    nxt[key] = (nxt.get(key, 0) + count * w) % self.modulus
            table = nxt
        return sum(table.values()) % self.modulus

    def cpp(self, plan):
        if self.compare:
            start = f"""const auto& a=x.{self.field};
                for(int i=1;i<x.{self.n};++i){{
                    char c=a[i-1]<a[i]?'<':a[i-1]>a[i]?'>':'=';"""
        else:
            start = f"for(char c:x.{self.field}){{"
        weights = "".join(
            f"if(c=={repr(c) if self.compare else ord(c)}){{up={u};down={v};}}" for c, u, v in self.weights
        )
        return f"""Answer solve(const Input& x){{
            // 追加する要素の相対順位を決める。既使用の値は順位だけで区別する。
            constexpr int mod={self.modulus};
            vector<long long> row{{1}};
            {start}
                int up=0,down=0;
                {weights}
                // 新しい順位より低い側と高い側を累積和で集計する。
                long long sum=accumulate(row.begin(),row.end(),0LL)%mod,left=0;
                vector<long long> next(row.size()+1);
                for(size_t j=0;j<next.size();++j){{
                    next[j]=(left*up+(sum-left+mod)*down)%mod;
                    if(j<row.size())left=(left+row[j])%mod;
                }}
                row.swap(next);
            }}
            return accumulate(row.begin(),row.end(),0LL)%mod;
        }}"""


def infer_ranks(schema, oracle, seed, log):
    if schema.kind == "bool":
        return infer_rank_intervals(schema, oracle, seed, log)
    if schema.kind == "modular" and (models := infer_decisions(schema, oracle, seed, log)):
        return models
    shape = schema.integer_sequence()
    if schema.kind != "modular" or not shape:
        return []
    n, key, _ = shape
    low, high = schema.small_bounds(n)
    lo, hi = schema.small_bounds(key + "[$i]")
    if low != 1 or not 5 <= high <= 10 or hi - lo < 2 or schema.fields[n]["min"] != 1:
        return []

    def ask(a):
        return oracle.ask({n: len(a), key: a})

    if ask([lo]) != 1:
        return []
    # A pair measures S = up+down. Over the six permutations of a triple,
    # 3*S_i*S_j - 2*answer(i,j) = (up_i-down_i)*(up_j-down_j).
    # This determines all differences up to reversing the hidden ranks.
    mod = schema.output["modulus"]
    steps = (-1, 0, 1)
    sums = [ask([lo + 1, lo + 1 + i]) for i in steps]
    if not any(sums) or max(sums) > 64 or 6 * max(sums) ** 2 >= mod:
        return []
    matrix = [
        [3 * s * t - 2 * ask([lo + 1 - i, lo + 1, lo + 1 + j]) for j, t in zip(steps, sums, strict=True)]
        for i, s in zip(steps, sums, strict=True)
    ]
    pivot = max(range(3), key=lambda j: matrix[j][j])
    root = isqrt(max(0, matrix[pivot][pivot]))
    diff = [z // root if root else 0 for z in matrix[pivot]]
    if any(diff[i] * diff[j] != matrix[i][j] for i, j in product(range(3), repeat=2)):
        return []
    if any(abs(d) > s or (s - d) % 2 for d, s in zip(diff, sums, strict=True)):
        return []
    weights = tuple((c, (s + d) // 2, (s - d) // 2) for c, s, d in zip(">=<", sums, diff, strict=True))
    model = RankExtension(key, n, weights, mod, True)
    if not matches_observations(schema, model, oracle):
        return []
    rng = Random(seed ^ 0x62AB)
    for i in range(18):
        a = rng.choices([lo, lo + 1, hi, rng.randint(lo, hi)], k=rng.randint(4, min(7, high)))
        if ask(a) != model.evaluate({n: len(a), key: a}):
            return []
    log("rank-factorization", sums=sums, differences=diff, weights=weights)
    return [model]


@dataclass(frozen=True)
class RadixRange:
    field: str
    bound: str
    radix: int
    weight: str
    exclude_zero: bool
    mod: int

    def describe(self):
        return {"topology": "scan", "operator": "bounded-prefix", "domain": "tight × residue", **asdict(self)}

    def plans(self, schema):
        n = schema.fields[schema.fields[self.field]["length"]]["max"]
        k = schema.fields[self.bound]["max"]
        if n < 2**31 and k < 2**30:
            yield Plan("tight-residue", "O(N B K)", 2 * n * self.radix * k, 4 * k, 32 * k)

    def evaluate(self, x):
        k = x[self.bound]
        upper = int(x[self.field], self.radix)
        ans = 0
        for value in range(int(self.exclude_zero), upper + 1):
            total = 0
            while value:
                value, d = divmod(value, self.radix)
                total += d if self.weight == "linear" else (d * d if self.weight == "square" else int(d > 0))
            ans += total % k == 0
        return ans % self.mod

    def cpp(self, plan):
        expr = {"linear": "d", "square": "d*d", "presence": "(d!=0)"}[self.weight]
        return f"""Answer solve(const Input& x){{
            // 上限と接頭辞が一致しているか、これまでの重みの和の余りはいくつかを保持する。
            constexpr int mod={self.mod};
            const int k=x.{self.bound};
            vector<array<long long,2>> dp(k),next(k);
            dp[0][1]=1;
            for(char c:x.{self.field}){{
                fill(next.begin(),next.end(),array<long long,2>{{}});
                for(int s=0;s<k;++s)for(int tight=0;tight<2;++tight){{
                    int hi=tight?c-'0':{self.radix - 1};
                    for(int d=0;d<=hi;++d){{
                        auto& v=next[(s+{expr})%k][tight && d==hi];
                        v=(v+dp[s][tight])%mod;
                    }}
                }}
                dp.swap(next);
            }}
            return (dp[0][0]+dp[0][1]+mod-{int(self.exclude_zero)})%mod;
        }}"""


@dataclass(frozen=True)
class TreeProduct:
    name: str
    n: str
    base: int
    mod: str
    bias: int
    optional: int

    def describe(self):
        return {"topology": "tree", "operator": "product-messages", **asdict(self)}

    def plans(self, schema):
        n = schema.fields[self.n]["max"]
        if n < 2**31:
            yield Plan("reroot", "O(N)", 16 * n, 9 * n, 128 * n)

    def evaluate(self, x):
        n = x[self.n]
        g = [[] for _ in range(n)]
        for u, v in x[self.name]:
            g[u - self.base].append(v - self.base)
            g[v - self.base].append(u - self.base)

        def visit(v, p):
            result = 1
            for w in g[v]:
                if w != p:
                    result = result * (self.optional + visit(w, v)) % x[self.mod]
            return (result + self.bias) % x[self.mod]

        return [visit(i, -1) for i in range(n)]

    def cpp(self, plan):
        return f"""Answer solve(const Input& x){{
            const int n=x.{self.n},mod=x.{self.mod};
            constexpr int bias={self.bias},extra={self.optional};
            vector<vector<int>> g(n);
            for(auto [u,v]:x.{self.name}){{
                u-={self.base};v-={self.base};g[u].push_back(v);g[v].push_back(u);
            }}
            vector<int> order{{0}},parent(n,-1);
            for(int i=0;i<n;++i){{
                int u=order[i];
                for(int v:g[u])if(v!=parent[u]){{order.push_back(v);parent[v]=u;}}
            }}
            // 子から親への値を求め、親から各子への値は左右の積で計算する。
            vector<long long> down(n,1),up(n),ans(n);
            for(int i=n-1;i>=0;--i){{
                int v=order[i];
                for(int u:g[v])if(u!=parent[v])down[v]=down[v]*(extra+down[u])%mod;
                down[v]=(down[v]+bias)%mod;
            }}
            for(int v:order){{
                long long left=v==0?1:(extra+up[v])%mod;
                for(int u:g[v])if(u!=parent[v]){{up[u]=left;left=left*(extra+down[u])%mod;}}
                ans[v]=(left+bias)%mod;
                long long right=1;
                for(auto it=g[v].rbegin();it!=g[v].rend();++it)if(*it!=parent[v]){{
                    int u=*it;
                    up[u]=(up[u]*right+bias)%mod;
                    right=right*(extra+down[u])%mod;
                }}
            }}
            return ans;
        }}"""


def extensions(schema):
    f = schema.fields
    for key, spec in f.items():
        if (
            spec["type"] == "tree"
            and schema.kind == "vector"
            and schema.output["length"] == spec["vertices"]
            and schema.small_bounds(spec["vertices"])[1] <= 40
        ):
            for k, p in f.items():
                if k == spec["vertices"] or p["type"] != "int" or p["min"] < 2:
                    continue
                for bias, optional in product(range(2), repeat=2):
                    yield TreeProduct(key, spec["vertices"], spec.get("base", 1), k, bias, optional)
        if spec["type"] != "string" or schema.kind != "modular":
            continue
        n = spec["length"]
        chars = spec["alphabet"]
        mod = schema.output["modulus"]
        if spec.get("offset") == -1 and len(chars) <= 3 and schema.small_bounds(n)[1] <= 10:
            for guards in product((1, 2, 3), repeat=len(chars)):
                weights = tuple((c, g >> 1, g & 1) for c, g in zip(chars, guards, strict=True))
                yield RankExtension(key, n, weights, mod)
        radix = len(chars)
        if (
            not 2 <= radix <= 10
            or chars != "0123456789"[:radix]
            or not 1 <= f[n]["min"] <= schema.small_bounds(n)[1] <= 4
            or spec.get("offset")
        ):
            continue
        for k, p in f.items():
            if k == n or p["type"] != "int" or p["min"] < 1:
                continue
            for weight in ("linear", "square", "presence"):
                for exclude in (False, True):
                    yield RadixRange(key, k, radix, weight, exclude, mod)


@dataclass(frozen=True)
class OrderedIndices:
    n: str
    key: str
    base: int
    mod: int
    inverse: bool
    triangle: int
    extreme: int
    hold: int

    def describe(self):
        return {"topology": "ordered map", "operator": "filtered prefix sums", **asdict(self)}

    def evaluate(self, x):
        p = x[self.key]
        if self.inverse:
            p = sorted(range(len(p)), key=p.__getitem__)
        row = [1] + [0] * (len(p) - 1)
        for i in range(len(p)):
            old = row
            row = [0] * len(old)
            rank = sum(v < p[i - 1] for v in p[: i - 1]) if i else 0
            total = 0
            for j, v in enumerate(p):
                if self.triangle * (j - i) <= 0 and (
                    not self.extreme or all((v - u) * self.extreme >= 0 for u in p[min(i, j) : max(i, j) + 1])
                ):
                    row[j] = (
                        total + (old[j] if not i or not self.hold or self.hold * (j - rank) <= 0 else 0)
                    ) % self.mod
                total += old[j]
        return sum(row) % self.mod

    def bounded_evaluate(self, x):
        if x[self.n] <= 30:
            return self.evaluate(x)

    def plans(self, s):
        n = s.fields[self.n]["max"]
        yield Plan("order-filters", "O(N²)", 8 * n * n, 6 * n, 40 * n + s.input_bytes() + 65536, "modint")

    def cpp(self, plan):
        data = (
            f"""vector<int> p(n);
            for(int i=0;i<n;++i)p[x.{self.key}[i]-{self.base}]=i;"""
            if self.inverse
            else f"const auto& p=x.{self.key};"
        )
        prep = ""
        filters = []
        if self.triangle:
            filters.append("j<=i" if self.triangle > 0 else "i<=j")
        if self.extreme:
            cmp = "<" if self.extreme > 0 else ">"
            prep = f"""
            // 位置 j の値が区間の極値になる範囲を左右に伸ばす。
            vector<int> low(n),high(n);
            for(int j=0;j<n;++j){{
                int l=j,r=j;
                while(l&&p[l-1]{cmp}p[j])--l;
                while(r+1<n&&p[r+1]{cmp}p[j])++r;
                low[j]=l;
                high[j]=r;
            }}"""
            filters.append("low[j]<=i&&i<=high[j]")
        rank = ""
        keep = "row[j]"
        if self.hold:
            rank = """int rank=0;
                for(int t=0;t+1<i;++t)rank+=p[t]<p[i-1];"""
            keep = "(j<=rank?row[j]:Mint(0))" if self.hold > 0 else "(j>=rank?row[j]:Mint(0))"
        return f"""
        #include <atcoder/modint>
        Answer solve(const Input& x){{
            using Mint=atcoder::static_modint<{self.mod}>;
            int n=x.{self.n};
            {data}
            {prep}
            vector<Mint> row(n);
            row[0]=1;
            for(int i=0;i<n;++i){{
                {rank}
                // 小さい位置から移る場合を累積和で数え、同じ位置にとどまる場合を加える。
                Mint prefix=0;
                for(int j=0;j<n;++j){{
                    Mint old=row[j];
                    row[j]=({"&&".join(filters) or "true"})?prefix+{keep}:Mint(0);
                    prefix+=old;
                }}
            }}
            return accumulate(row.begin(),row.end(),Mint(0)).val();
        }}"""


def infer_order_maps(s, oracle, seed, log):
    from itertools import permutations

    from identify import identify

    if (
        s.kind != "modular"
        or s.domain.cases
        or s.shifted
        or len(s.domain.constraints) != 1
        or len(s.fields) != 2
        or len(s.lengths) != 1
    ):
        return []
    (c,) = s.domain.constraints
    if c["kind"] != "permutation":
        return []
    (n,) = s.lengths
    p, base = c["array"], c["base"]
    lo, hi = s.small_bounds(n)
    mod = s.output["modulus"]
    if s.fields[n]["min"] < 1 or lo > 2 or hi < 5 or s.fields[n]["max"] > 7500 or not 1 < mod < 2**31:
        return []
    rng = Random(seed)

    def probes():
        for m in (2, 3, 4, 5):
            a = list(permutations(range(base, base + m)))
            rng.shuffle(a)
            for v in a[:20]:
                yield {n: m, p: list(v)}

    candidates = [
        OrderedIndices(n, p, base, mod, *t)
        for t in product((False, True), (0, 1, -1), (0, 1, -1), (0, 1, -1))
        # With hold limited to the previous rank (at most i-1), a path above
        # the diagonal must keep increasing and leaves the grid before it ends.
        if not (t[1] == 0 and t[3] == 1)
    ]
    models = identify(s, oracle, candidates, probes(), log)
    if models or lo > 1:
        return models
    return infer_rank_split(s, oracle, n, p, base, mod, seed, log)


@dataclass(frozen=True)
class RankSplit:
    n: str
    field: str
    base: int
    mod: int
    increasing: bool
    average: bool
    weights: tuple

    def describe(self):
        return {"topology": "intervals", "operator": "rank split", **asdict(self)}

    def evaluate(self, x):
        from functools import cache

        a, b, c = self.weights

        @cache
        def fold(p):
            if not p:
                return 0
            total = 0
            for i, v in enumerate(p):
                l = tuple(u for u in p[:i] if (u < v) == self.increasing)
                r = tuple(u for u in p[i + 1 :] if (u > v) == self.increasing)
                total += a + b * fold(l) + c * fold(r)
            return total * (pow(len(p), -1, self.mod) if self.average else 1) % self.mod

        return fold(tuple(x[self.field]))

    def bounded_evaluate(self, x):
        if x[self.n] <= 25:
            return self.evaluate(x)

    def plans(self, s):
        n = s.fields[self.n]["max"]
        if self.average and n >= self.mod:
            return
        yield Plan(
            "rank-split",
            "O(N² log(N+1))",
            n * n * 7 * n.bit_length(),
            (n + 3) ** 2,
            s.input_bytes() + 4 * (n + 3) ** 2 + 192 * n + 65536,
            "modint",
        )

    def cpp(self, plan):
        from recurrence import residue_cpp

        a, b, c = [residue_cpp(z, self.mod) for z in self.weights]
        return f"""
        #include <atcoder/modint>
        #include <atcoder/fenwicktree>
        Answer solve(const Input& x){{
            using Mint=atcoder::static_modint<{self.mod}>;
            int n=x.{self.n};
            vector<int> p(n+2);
            p[n+1]=n+1;
            for(int i=1;i<=n;++i){{
                int rank=x.{self.field}[i-1]-{self.base};
                p[i]={"rank+1" if self.increasing else "n-rank"};
            }}
            {"vector<Mint> inv(n+1);for(int i=1;i<=n;++i)inv[i]=Mint(i).inv();" if self.average else ""}
            // 両端の位置と値の間にある点を選ぶと、残りは左右の長方形に分かれる。
            using Tree=atcoder::fenwick_tree<Mint>;
            vector<Tree> right(n+2,Tree(n+2));
            Mint ans=0;
            for(int l=n;l>=0;--l){{
                Tree left(n+2);
                atcoder::fenwick_tree<int> count(n+2);
                for(int r=l+1;r<=n+1;++r)if(p[l]<p[r]){{
                    int lo=p[l]+1,hi=p[r];
                    int size=count.sum(lo,hi);
                    // 分割点の値を添字にして、左側と右側の答えをそれぞれ区間で集計する。
                    Mint v=Mint({a})*size+Mint({b})*left.sum(lo,hi)+Mint({c})*right[r].sum(lo,hi);
                    {"v*=inv[size];" if self.average else ""}
                    left.add(p[r],v);
                    right[r].add(p[l],v);
                    count.add(p[r],1);
                    if(!l&&r==n+1)ans=v;
                }}
            }}
            return ans.val();
        }}"""


def infer_rank_split(s, oracle, n, p, base, mod, seed, log):
    from functools import cache
    from itertools import permutations

    from identify import identify
    from linear_fit import solve_mod
    from series_product import prime

    if s.fields[n]["max"] >= mod or not prime(mod):
        return []

    @cache
    def ask(order):
        if not order:
            return 0
        return oracle.ask({n: len(order), p: [base + v for v in order]})

    def value(xs):
        a = sorted(xs)
        return ask(tuple(a.index(v) for v in xs))

    rows = []
    for size in range(1, 5):
        for v in permutations(range(size)):
            y = ask(v)
            for sign in (False, True):
                l = sum(value([u for u in v[:i] if (u < t) == sign]) for i, t in enumerate(v))
                r = sum(value([u for u in v[i + 1 :] if (u > t) == sign]) for i, t in enumerate(v))
                rows.append((sign, size, l, r, y))
    models = []
    for sign, average in product((False, True), repeat=2):
        eqs = [[m, l, r, y * (m if average else 1)] for inc, m, l, r, y in rows if inc == sign]
        weights = solve_mod(eqs, mod)
        if weights and any(weights[1:]):
            models.append(RankSplit(n, p, base, mod, sign, average, tuple(weights)))
    rng = Random(seed)
    probes = ({n: 5, p: rng.sample(range(base, base + 5), 5)} for _ in range(24))
    return identify(s, oracle, models, probes, log)


@dataclass(frozen=True)
class RankDecisions:
    n: str
    cap: str
    key: str
    mask: int
    reverse: bool
    exact: bool
    mod: int

    def describe(self):
        return {"topology": "binary operations", "operator": "lexicographic thresholds", **asdict(self)}

    def evaluate(self, x):
        from collections import Counter

        a = x[self.key][::-1] if self.reverse else x[self.key]
        k = x[self.cap]
        totals = Counter()
        for word in range(1 << len(a)):
            if word.bit_count() > k or self.exact and word.bit_count() < k:
                continue
            value = 0
            for i, t in enumerate(a):
                v = t ^ self.mask
                value = (value | v) if word >> i & 1 else (value & v)
            totals[value] += 1
        return totals[max(totals)] % self.mod

    def bounded_evaluate(self, x):
        if x[self.n] <= 13:
            return self.evaluate(x)

    def plans(self, s):
        from series_product import prime

        n = s.fields[self.n]["max"]
        total = s.domain.total.get(self.n, n * (s.domain.cases["max"] if s.domain.cases else 1))
        if n < self.mod and self.mod > 2 and prime(self.mod):
            yield Plan(
                "rank-decisions",
                "O(N + log mod)",
                total * 42 + 100 * s.domain.cases["max"] if s.domain.cases else total * 42 + 100,
                3 * n,
                s.input_bytes() + 16 * n + 65536,
                "modint",
                ("each bit is a strict comparison on the reversed decision word", "initial bits zero"),
            )

    def cpp(self, plan):
        init = "choose(n,k)" if self.exact else "0"
        return f"""
        #include <atcoder/modint>
        Answer solve(const Input& x){{
            using Mint=atcoder::static_modint<{self.mod}>;
            auto a=x.{self.key};
            {"reverse(a.begin(),a.end());" if self.reverse else ""}
            {"for(auto& v:a)v^=" + str(self.mask) + "LL;" if self.mask else ""}
            int n=x.{self.n},k=x.{self.cap};
            vector<Mint> fact(n+1,1),inv(n+1);
            for(int i=1;i<=n;++i)fact[i]=fact[i-1]*i;
            inv[n]=fact[n].inv();
            for(int i=n;i>=1;--i)inv[i-1]=inv[i]*i;
            auto choose=[&](int t,int r){{return r<0||r>t?Mint(0):fact[t]*inv[r]*inv[t-r];}};
            Mint total={init};
            {" " if self.exact else "for(int j=0;j<=k;++j)total+=choose(n,j);"}
            // 操作列を末尾から読むと、各ビットは入力の反転列との大小で決まる。
            // 最後の k 回を全て 1 とした列で立つビットだけを残す。
            long long active=0;
            for(int i=n-k;i<n;++i)active|=a[i];
            if(!active)return total.val();
            Mint ans=0;
            for(int i=n-1;i>=0;--i){{
                // 最も大きい境界を追跡し、ここで初めて境界を超える列を数える。
                Mint zero={"choose(i,k)" if self.exact else f"(total+choose(i,k))*Mint({(self.mod + 1) // 2})"};
                Mint one=total-zero;
                if(active&~a[i]){{
                    active&=~a[i];
                    total=one;
                    if(--k<0)break;
                }}else{{
                    ans+=one;
                    total=zero;
                }}
            }}
            return ans.val();
        }}"""


def infer_decisions(s, oracle, seed, log):
    from identify import identify

    if s.shifted or len(s.fields) != 3 or len(s.lengths) != 1:
        return []
    (n,) = s.lengths
    cols = [k for k, f in s.fields.items() if f["type"] == "array"]
    if len(cols) != 1:
        return []
    (key,) = cols
    (k,) = s.fields.keys() - {key, n}
    a = s.fields[key]
    v = a["element"]
    if (
        v["type"] not in ("int", "int64")
        or a.get("offset")
        or v["min"] < 0
        or v["max"] >= 1 << 62
        or s.fields[n]["min"] < 1
        or s.fields[k]["type"] not in ("int", "int64")
        or s.fields[k]["min"] < 0
        or [r for r in s.domain.constraints if r["kind"] != "sum"]
        != [{"kind": "bound", "left": k, "right": n}]
    ):
        return []
    low, hi = s.small_bounds(n)
    left, right = s.small_bounds(k)
    u, w = s.small_bounds(key + "[$i]")
    if low > 2 or not 5 <= hi <= 13 or left > 1 or right < 3 or w - u < 3:
        return []
    mask = (1 << v["max"].bit_length()) - 1
    models = [
        RankDecisions(n, k, key, m, rev, exact, s.output["modulus"])
        for m, rev, exact in product((0, mask), (False, True), (False, True))
    ]
    rng = Random(seed)
    pool = []
    for size in range(2, min(8, hi) + 1):
        pool.append({n: size, k: 1, key: [u] * size})
        for _ in range(8):
            pool.append(
                {n: size, k: rng.randint(1, min(size, right)), key: [rng.randint(u, w) for i in range(size)]}
            )
    return identify(s, oracle, models, pool, log)


# A monotone interval predicate has a set of inclusion-minimal positive
# intervals. Powers of two label their endpoint summands without assuming
# any particular game, selection order, or rule for breaking ties.
@dataclass(frozen=True)
class RankIntervals:
    n: str
    field: str
    lower: str
    upper: str
    rules: tuple

    def describe(self):
        return {"operator": "rank interval frontier", **asdict(self)}

    def endpoint_pairs(self, values):
        from itertools import permutations

        a = sorted(values)
        block, extra = self.rules[len(a) % 2]
        if len(a) < len(extra):
            return
        for locations in permutations(range(len(a)), len(extra)):
            pinned = dict(zip(locations, extra))
            it = iter(block * len(a))
            left = right = 0
            for i, v in enumerate(a):
                c = pinned[i] if i in pinned else next(it)
                if c & 1:
                    left += v
                if c & 2:
                    right += v
            yield left, right

    def evaluate(self, x):
        return any(x[self.lower] <= a and b <= x[self.upper] for a, b in self.endpoint_pairs(x[self.field]))

    def bounded_evaluate(self, x):
        if x[self.n] <= 20:
            return self.evaluate(x)

    def plans(self, schema):
        n = schema.fields[self.n]["max"]
        m = max(len(extra) for _, extra in self.rules)
        if n >= 2**29 or schema.fields[self.field]["element"]["max"] * n >= 2**62:
            return
        yield Plan(
            "rank-intervals",
            ("O(N log N)" if m < 2 else "O(N²)"),
            48 * n + 14 * n**m,
            5 * n + 4,
            40 * n + schema.input_bytes() + 1024,
            assumptions=("inclusion-monotone intervals", "periodic rank masks after at most two deletions"),
        )

    def cpp(self, plan):
        from reroot import initializer

        # Mask offsets alternate after the first deletion. A second
        # deletion returns to the original phase.
        rules = [(len(e), *b, *(e + (0,) * (2 - len(e)))) for b, e in self.rules]
        return f"""Answer solve(const Input& x){{
            int n=x.{self.n};
            auto a=x.{self.field};
            ranges::sort(a);
            // 下端に足す値を 1、上端に足す値を 2、両方に足す値を 3 で表す。
            constexpr int rule[2][5]={initializer(rules)};
            auto [count,first,second,u,v]=rule[n%2];
            using Pair=array<long long,2>;
            auto add=[](Pair s,int t,long long w){{
                if(t&1)s[0]+=w;
                if(t&2)s[1]+=w;
                return s;
            }};
            auto inside=[&](Pair s){{return x.{self.lower}<=s[0]&&s[1]<=x.{self.upper};}};
            // 例外を一つ通過するたびに交互に足す順番が入れ替わる。
            vector<Pair> pref(n+1),rev(n+1);
            for(int i=0;i<n;i++){{
                pref[i+1]=add(pref[i],i%2?second:first,a[i]);
                rev[i+1]=add(rev[i],i%2?first:second,a[i]);
            }}
            if(!count)return inside(pref[n]);
            for(int i=0;i<n;i++){{
                Pair p=pref[i];
                for(int k=0;k<2;k++)p[k]-=rev[i+1][k];
                if(count==1){{
                    for(int k=0;k<2;k++)p[k]+=rev[n][k];
                    if(inside(add(p,u,a[i])))return true;
                    continue;
                }}
                // 例外の間だけ逆順の累積和を使う。
                for(int j=i+1;j<n;j++){{
                    Pair q=p;
                    for(int k=0;k<2;k++)q[k]+=rev[j][k]+pref[n][k]-pref[j+1][k];
                    if(inside(add(add(q,u,a[i]),v,a[j])))return true;
                    if(u!=v&&inside(add(add(q,v,a[i]),u,a[j])))return true;
                }}
            }}
            return false;
        }}"""


def rank_blocks(word):
    from itertools import combinations

    for k in range(min(2, len(word) - 2) + 1):
        for positions in combinations(range(len(word)), k):
            rest = tuple(c for j, c in enumerate(word) if j not in positions)
            if all(c == rest[i % 2] for i, c in enumerate(rest)):
                yield rest[:2], tuple(sorted(word[j] for j in positions))


def infer_rank_intervals(s, oracle, seed, log):
    from identify import consistent, discriminate

    shape = s.integer_sequence(2, constraints=("bound",))
    if s.kind != "bool" or not shape or len(s.domain.constraints) != 1 or len(shape[2]) != 2:
        return []
    n, field, args = shape
    rule = s.domain.constraints[0]
    l, r = rule["left"], rule["right"]
    if {l, r} != set(args) or rule != {"kind": "bound", "left": l, "right": r}:
        return []
    low, high = s.small_bounds(n)
    x, y = s.small_bounds(field + "[$i]")
    cap = min(s.small_bounds(k)[1] for k in args)
    if not (
        1 <= low <= 3
        and high >= 6
        and cap >= 15
        and x <= 1
        and 8 <= y
        and all(s.small_bounds(k)[0] <= 0 for k in args)
        and s.fields[field]["element"]["min"] >= 0
    ):
        return []

    def obj(a, left, right):
        return {n: len(a), field: a, l: left, r: right}

    def first(length):
        a = [1 << i for i in range(length)]
        # Find one exposed endpoint pair by minimizing the upper bound
        # and then maximizing the lower bound at this upper bound.
        top = sum(a)
        if not oracle.ask(obj(a, 0, top)):
            return []
        i, j = -1, top
        while j - i > 1:
            m = (i + j) // 2
            if oracle.ask(obj(a, 0, m)):
                j = m
            else:
                i = m
        i, end = 0, j + 1
        while end - i > 1:
            m = (i + end) // 2
            if oracle.ask(obj(a, m, j)):
                i = m
            else:
                end = m
        word = [int(bool(i & v)) + 2 * int(bool(j & v)) for v in a]
        return sorted(set(rank_blocks(word)))

    blocks = [first(m) for m in (4, 3)]
    family = [RankIntervals(n, field, l, r, p) for p in product(*blocks)]
    models = consistent(s, oracle, family)
    if not models:
        return []
    rng = Random(seed ^ 0x125)

    def probes():
        for i in range(44):
            m = rng.randint(max(2, low), min(8, high))
            a = rng.choices(range(1, min(6, y) + 1), k=m)
            # Probe boundaries, where a one-unit change may flip the answer.
            model = rng.choice(models)
            b, c = rng.choice(list(model.endpoint_pairs(a)))
            b = max(0, min(cap, b + (i % 3 == 0)))
            c = max(b, min(cap, c - (i % 3 == 1)))
            yield obj(a, b, c)

    models, checked = discriminate(s, oracle, models, probes(), audit=24)
    if len(models) == 1 and checked >= 24:
        log("identify", model=models[0].describe(), probes=checked)
        return models
    return []
