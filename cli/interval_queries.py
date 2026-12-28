"""Lift an order-independent indexed scan to a batch of interval restrictions."""

from copy import copy
from dataclasses import asdict, dataclass
from itertools import permutations
from random import Random

from choices import columns, make_rows, ref
from identify import identify
from indexed import Algebra, Column, Move, Plan, Scan, grammar


@dataclass(frozen=True)
class Restrictions:
    count: str
    left: Column
    right: Column
    capacity: Column
    scan: Scan

    def describe(self):
        return {"topology": "intervals", "operator": "restricted-scan", **asdict(self)}

    def evaluate(self, x):
        s = self.scan
        result = []
        for i in range(x[self.count]):
            l = self.left.value(x, i) - 1
            r = min(self.right.value(x, i), x[s.length])
            sub = {k: x[k][l:r] for k in {s.weight.array, s.reward.array if s.reward else s.weight.array}}
            sub.update({s.length: max(0, r - l), s.bound: self.capacity.value(x, i)})
            result.append(s.evaluate(sub))
        return result

    def plans(self, schema):
        s = self.scan
        n = schema.fields[s.length]["max"]
        q = schema.fields[self.count]["max"]
        w = self.capacity.maximum + 1
        if max(n, q, w) >= 1 << 29:
            return
        if s.algebra == Algebra.COUNT and not s.modulus and n >= 63:
            return
        if s.reward and n * s.reward.maximum >= 1 << 62:
            return
        layers = (n - 1).bit_length() + 1
        cells = (n + 1) * w + 5 * q
        yield Plan(
            "restricted-scan",
            "O(W (N log N + Q))",
            w * (2 * n * layers + q),
            cells,
            schema.input_bytes() + cells * 8 + 65536,
            "modint" if s.modulus else "int64",
            (
                "commutative independent shifts",
                "one product per disjoint split",
            ),
        )

    def cpp(self, plan):
        s = self.scan
        opt = s.algebra in (Algebra.MIN, Algebra.MAX)
        combine = {
            Algebra.MIN: "a < 0 ? b : b < 0 ? a : min(a,b)",
            Algebra.MAX: "max(a,b)",
            Algebra.COUNT: "a+b",
            Algebra.REACH: "a||b",
        }[s.algebra]
        join = "a<0||b<0 ? -1 : a+b" if opt else "a*b"
        identity = 0 if opt else 1
        zero = -1 if opt else 0
        gain = s.reward.cpp() if s.reward else str(s.costs[1] if opt else 1)
        value = f"atcoder::static_modint<{s.modulus}>" if s.modulus else "long long"
        prefix = s.readout == "prefix"
        return f"""
        {"#include <atcoder/modint>" if s.modulus else ""}
        Answer solve(const Input& x){{
            using Value={value};
            auto add=[](Value a,Value b)->Value{{return {combine};}};
            auto join=[](Value a,Value b)->Value{{return {join};}};
            int n=x.{s.length},q=x.{self.count};
            constexpr int width={self.capacity.maximum + 1};
            vector<Value> dp(size_t(n+1)*width);
            auto row=[&](int i){{return dp.data()+size_t(i)*width;}};
            fill_n(row(n),width,Value({zero}));
            row(n)[0]={identity};
            // 端点が別々の半区間に入る最初の幅で問い合わせをまとめる。
            vector<vector<int>> group(bit_width(unsigned(n-1))+1);
            Answer ans(q);
            vector<int> l(q),r(q);
            for(int i=0;i<q;++i){{
                l[i]=min<long long>(n,{self.left.cpp()}-1);
                r[i]=min<long long>(n,{self.right.cpp()})-1;
                if(l[i]<=r[i])group[bit_width(unsigned(l[i]^r[i]))].push_back(i);
                else ans[i]={identity if prefix else zero if self.capacity.minimum > 0 else f"{self.capacity.cpp()}==0?{identity}:{zero}"};
            }}
            auto extend=[&](int i,int prev){{
                auto a=row(prev),b=row(i);
                copy_n(a,width,b);
                long long w={s.weight.cpp()};
                for(long long t=w;t<width;++t)b[t]=add(b[t],join(a[t-w],{gain}));
            }};
            for(int h=0;h<int(group.size());++h){{
                if(group[h].empty())continue;
                // 各区間の中央から左右に伸ばし、端点までの DP を共有する。
                int block=1<<h;
                for(int start=0;start<n;start+=block){{
                    int mid=min(n,start+block/2);
                    for(int i=mid-1;i>=start;--i)extend(i,i+1==mid?n:i+1);
                    for(int i=mid;i<min(n,start+block);++i)extend(i,i==mid?n:i-1);
                }}
                for(int i:group[h]){{
                    auto a=row(l[i]),b=row(h?r[i]:n);
                    int cap={self.capacity.cpp()};
                    Value result={zero};
                    {"Value right=" + str(zero) + ";" if prefix else ""}
                    for(int t=0;t<=cap;++t){{
                        {"right=add(right,b[t]);" if prefix else ""}
                        result=add(result,join(a[cap-t],{"right" if prefix else "b[t]"}));
                    }}
                    ans[i]=result{".val()" if s.modulus else ""};
                }}
            }}
            return ans;
        }}"""


def infer_intervals(s, oracle, seed, log):
    if s.domain.constraints and (models := infer_windows(s, oracle, seed, log)):
        return models
    if (
        s.kind != "vector"
        or len(s.lengths) != 2
        or s.shifted
        or s.domain.cases
        or any(t["kind"] != "bound" for t in s.domain.constraints)
        or s.output.get("modulus_field")
        or s.output.get("modulus", 0) >= 1 << 31
    ):
        return []
    q = s.output["length"]
    if q not in s.lengths:
        return []
    n = next(k for k in s.lengths if k != q)
    data = columns(s, n)
    queries = columns(s, q)
    if (
        not 1 <= len(data) <= 3
        or len(queries) != 3
        or any(c.minimum < 0 for c in (*data, *queries))
        or set(s.fields) != {n, q, *(c.array for c in (*data, *queries))}
        or s.small_bounds(n)[1] < 3
        or s.small_bounds(q)[1] < 1
    ):
        return []
    # Project one query into an ordinary scalar problem. Keep only scans
    # whose two halves can be composed by convolution in the same algebra.
    view = copy(s)
    view.lengths = {n}
    view.fields = {k: s.fields[k] for k in s.fields if k in {n, *(c.array for c in data)}}
    view.kind = "modular" if s.output.get("modulus") else "int64"
    limits = list(windows(s, q, n))
    if s.domain.constraints and not limits:
        return []
    proposals = []
    for left, right, cap in permutations(queries):
        if limits and Window(q, left, right) not in limits:
            continue
        if min(left.minimum, right.minimum) < 1 or cap.maximum > 4096:
            continue
        view.fields["$capacity"] = {"type": "int", "min": cap.minimum, "max": cap.maximum}
        for scan in grammar(view):
            if (
                scan.move != Move.SHIFT
                or scan.states != 1
                or s.labels
                and scan.algebra != Algebra.REACH
                or scan.costs[0]
                or scan.algebra == Algebra.REACH
                and scan.readout == "prefix"
            ):
                continue
            m = Restrictions(q, left, right, cap, scan)
            if any(m.plans(s)):
                proposals.append(m)
    if not proposals:
        return []

    def probes():
        rng = Random(seed)
        for i in range(32):
            size = min(s.small_bounds(n)[1], max(s.small_bounds(n)[0], 3 + i % 5))
            batch = min(s.small_bounds(q)[1], max(s.small_bounds(q)[0], 5))

            def sample(c, j, size=size):
                a, b = s.small_bounds(ref(c))
                return min(b, rng.randint(a, min(b, a + size * 2))) if j % 5 else min(b, a + j // 5)

            obj = {
                n: size,
                q: batch,
                **make_rows(data, [[sample(c, i + j) for c in data] for j in range(size)]),
                **make_rows(queries, [[sample(c, i + j) for c in queries] for j in range(batch)]),
            }

            if limits:
                for j in range(batch):
                    u, v = sorted(rng.randint(1, size) for _ in range(2))
                    for col, value in ((limits[0].left, u), (limits[0].right, v)):
                        if col.attr:
                            obj[col.array][j][col.attr] = value
                        else:
                            obj[col.array][j] = value
            if s.within_small(obj) and s.domain.legal(obj):
                yield obj

    return identify(s, oracle, proposals, probes(), log)


@dataclass(frozen=True)
class Window:
    size: str
    left: Column
    right: Column

    def read(self, x):
        for i in range(x[self.size]):
            yield self.left.value(x, i), self.right.value(x, i)


@dataclass(frozen=True)
class Span:
    axis: str
    value: Column
    window: Window
    target: Column

    def describe(self):
        return {"topology": "intervals", "operator": "binary-span", **asdict(self)}

    def evaluate(self, x):
        result = []
        for j, (a, b) in enumerate(self.window.read(x)):
            v = self.target.value(x, j)
            basis = []
            for i in range(a - 1, b):
                w = self.value.value(x, i)
                for u in basis:
                    w = min(w, w ^ u)
                if w:
                    basis.append(w)
                    v = min(v, v ^ w)
            result.append(int(v == 0))
        return result

    def plans(self, s):
        n = s.fields[self.axis]["max"]
        q = s.fields[self.window.size]["max"]
        d = max(self.value.maximum, self.target.maximum).bit_length()
        if max(n, q) < 1 << 30:
            yield Plan(
                "range-span",
                "O((N+Q) bits)",
                (n + q) * d * 6,
                n + 2 * q + 2 * d,
                s.input_bytes() + 48 * (n + q) + 65536,
            )

    def cpp(self, plan):
        w = self.window
        d = max(self.value.maximum, self.target.maximum).bit_length()
        return f"""
        Answer solve(const Input& x){{
            constexpr int bits={d};
            int n=x.{self.axis};
            vector<vector<int>> ending(n);
            for(int i=0;i<x.{w.size};++i)ending[{w.right.cpp()}-1].push_back(i);
            array<long long,bits> basis{{}};
            array<int,bits> pos{{}};
            Answer ans(x.{w.size});
            for(int i=0;i<n;++i){{
                // 各ビットには、より右から作れる基底を優先して残す。
                long long v={self.value.cpp()};
                int l=i+1;
                for(int j=bits-1;j>=0 && v;--j)if(v>>j&1){{
                    if(pos[j]<l){{swap(pos[j],l);swap(basis[j],v);}}
                    v^=basis[j];
                }}
                // 区間の左端以降にある基底だけを使い、目標値を消去する。
                auto& indices=ending[i];for(int i:indices){{
                    long long t={self.target.cpp()};
                    for(int j=bits-1;j>=0;--j)
                        if((t>>j&1)&&pos[j]>={w.left.cpp()})t^=basis[j];
                    ans[i]=t==0;
                }}
            }}
            return ans;
        }}"""


@dataclass(frozen=True)
class Separated:
    axis: str
    items: Window
    window: Window
    gap: int

    def describe(self):
        return {"topology": "intervals", "operator": "separated", **asdict(self)}

    def evaluate(self, x):
        rows = sorted(self.items.read(x))
        results = []
        for l, r in self.window.read(x):
            f = []
            for i, (a, b) in enumerate(rows):
                f.append(
                    0
                    if not l <= a <= b <= r
                    else 1 + max((f[j] for j in range(i) if rows[j][1] + self.gap <= a), default=0)
                )
            results.append(max(f, default=0))
        return results

    def plans(self, s):
        m, n, q = (s.fields[k]["max"] for k in (self.items.size, self.axis, self.window.size))
        if max(n, q, m) >= 1 << 29:
            return
        levels = n.bit_length()
        cells = (n + 2) * levels
        yield Plan(
            "range-jumps",
            "O(M + (N+Q) log N)",
            m + 2 * cells + 3 * q * levels,
            cells,
            s.input_bytes() + 4 * cells + 16 * q + 65536,
        )

    def cpp(self, plan):
        a, w = self.items, self.window
        return f"""
        Answer solve(const Input& x){{
            int n=x.{self.axis},h=bit_width(unsigned(n));
            vector<vector<int>> jump(h,vector<int>(n+2,n+1));
            // 開始できる中で、終了位置が最も早い区間を選ぶ。
            for(int i=0;i<x.{a.size};++i){{
                int l={a.left.cpp()},r={a.right.cpp()};
                jump[0][l]=min(jump[0][l],r);
            }}
            for(int l=n;l>=1;--l)jump[0][l]=min(jump[0][l],jump[0][l+1]);
            // 2 のべき乗個を選んだときの最終位置を合成する。
            for(int k=1;k<h;++k)for(int l=1;l<=n;++l){{
                int next=jump[k-1][l]+{self.gap};
                if(next<=n)jump[k][l]=jump[k-1][next];
            }}
            Answer ans(x.{w.size});
            for(int i=0;i<x.{w.size};++i){{
                int l={w.left.cpp()},r={w.right.cpp()};
                for(int k=h-1;k>=0 && l<=r;--k)if(jump[k][l]<=r){{
                    ans[i]+=1<<k;
                    l=jump[k][l]+{self.gap};
                }}
            }}
            return ans;
        }}"""


def windows(s, key, axis):
    cols = columns(s, key)
    pairs = {
        (t["left"], t["right"]) for t in s.domain.constraints if t["kind"] == "bound" and "coeff" not in t
    }
    for left, right in permutations(cols, 2):
        if (
            left.minimum == 1
            and (ref(left).replace("$i", "*"), ref(right).replace("$i", "*")) in pairs
            and (ref(right).replace("$i", "*"), axis) in pairs
        ):
            yield Window(key, left, right)


def infer_windows(s, oracle, seed, log):
    if (
        s.kind != "vector"
        or s.shifted
        or s.domain.cases
        or s.output.get("modulus_field")
        or s.output.get("modulus")
        or len(s.lengths) != 2
        or not s.domain.constraints
        or any(s.small_bounds(k)[1] > 256 for k in s.lengths)
        or any(t["kind"] != "bound" for t in s.domain.constraints)
    ):
        return []
    q = s.output["length"]
    if q not in s.lengths:
        return []
    m = next(k for k in s.lengths if k != q)
    data, queries = columns(s, m), columns(s, q)
    other = set(s.fields) - {m, q, *(c.array for c in (*data, *queries))}
    rng = Random(seed)
    if len(data) == 1 and len(queries) == 3 and not other and data[0].minimum >= 0:
        for window in windows(s, q, m):
            target = next(c for c in queries if c not in (window.left, window.right))
            if target.minimum <= 0:
                continue
            span = Span(m, data[0], window, target)

            def probes(span=span, window=window, target=target):
                for i in range(24):
                    x = s.draw(rng, i + 2, size=i % 5 + 3)
                    a, b = s.small_bounds(ref(span.value))
                    l, h = s.small_bounds(ref(target))
                    values = [rng.randint(a, min(a + 15, b)) for _ in range(x[m])]
                    x.update(make_rows(data, [(v,) for v in values]))
                    rows = []
                    for j in range(x[q]):
                        u, v = sorted(rng.randint(1, x[m]) for _ in range(2))
                        t = 0
                        for value in values[u - 1 : v]:
                            if rng.getrandbits(1):
                                t ^= value
                        if j % 2 or not l <= t <= h:
                            t = rng.randint(l, min(l + 15, h))
                        rows.append((u, v, t))
                    x.update(make_rows((window.left, window.right, target), rows))
                    if s.within_small(x) and s.domain.legal(x):
                        yield x

            return identify(s, oracle, [span], probes(), log)
    if len(data) == len(queries) == 2 and len(other) == 1 and not s.labels:
        n = next(iter(other))
        if s.fields[n]["type"] not in ("int", "int64") or s.fields[n]["min"] < 1:
            return []
        models = [
            Separated(n, a, w, gap) for a in windows(s, m, n) for w in windows(s, q, n) for gap in range(1, 5)
        ]
        if not models or s.small_bounds(m)[1] > 64:
            return []

        def challenges():
            for gap in (1, 2, 3, 4):
                x = {
                    m: 2,
                    q: 1,
                    n: gap + 1,
                    **make_rows(data, [(1, 1), (gap + 1, gap + 1)]),
                    **make_rows(queries, [(1, gap + 1)]),
                }
                if s.within_small(x) and s.domain.legal(x):
                    yield x
            for i in range(24):
                yield s.draw(rng, i + 2, size=5 + i % 5)

        return identify(s, oracle, models, challenges(), log)
    return []


@dataclass(frozen=True)
class UnionMeasure:
    axis: str
    window: Window
    selected: int
    skipped: int
    mod: int
    cumulative: bool

    def describe(self):
        return {"topology": "interval profile", "operator": "coverage", **asdict(self)}

    def evaluate(self, x):
        # Literal union on small coordinates, without the right-end projection.
        dp = {0: 1}
        for a, b in self.window.read(x):
            mask = ((1 << (b - a + 1)) - 1) << (a - 1)
            dest = {}
            for key, v in dp.items():
                dest[key] = dest.get(key, 0) + v * self.skipped
                dest[key | mask] = dest.get(key | mask, 0) + v * self.selected
            dp = dest
        row = [0] * x[self.axis]
        for mask, v in dp.items():
            if mask:
                row[mask.bit_count() - 1] += v
        if self.cumulative:
            for i in range(1, len(row)):
                row[i] += row[i - 1]
        return [v % self.mod for v in row]

    def bounded_evaluate(self, x):
        if x[self.window.size] < 13 and x[self.axis] <= 100:
            return self.evaluate(x)

    def plans(self, s):
        n, m = (s.fields[k]["max"] for k in (self.window.size, self.axis))
        if m >= self.mod:
            return
        cells = 14 * (m + 1) + 2 * n
        yield Plan(
            "marked-gaps",
            "O(M (M+N) log(M+1))",
            (m + 1) * ((m + 2 * n + 2) * m.bit_length() + 3 * m),
            cells,
            4 * cells + 64 * m + s.input_bytes() + 65536,
            "modint",
        )

    def cpp(self, plan):
        w = self.window
        return f"""
        #include <atcoder/modint>
        #include <atcoder/lazysegtree>
        using Weight=atcoder::static_modint<{self.mod}>;
        Weight join_weights(Weight a,Weight b){{return a+b;}}
        Weight no_weight(){{return 0;}}
        Weight scale_weight(Weight a,Weight b){{return a*b;}}
        Weight unit_scale(){{return 1;}}
        Answer solve(const Input& x){{
            int n=x.{w.size},m=x.{self.axis};
            Weight choices=1+Weight({self.selected})/{self.skipped};
            vector<vector<int>> start(m+1);
            for(int i=0;i<n;++i)start[{w.right.cpp()}].push_back({w.left.cpp()});
            // 未被覆点のうち k 個に印を付ける。直前の印が左端より手前なら区間を選べる。
            vector<Weight> dp(m+1),marked(m+1);
            dp[0]=Weight({self.skipped}).pow(n);
            for(int k=0;k<=m;++k){{
                atcoder::lazy_segtree<Weight,join_weights,no_weight,Weight,scale_weight,scale_weight,unit_scale> seg(m-k+1);
                Weight prev=0;
                for(int j=k;j<=m;++j){{
                    seg.set(j-k,dp[j]);
                    dp[j]=prev;
                    for(int l:start[j])if(k<l)seg.apply(0,l-k,choices);
                    prev=seg.all_prod();
                }}
                marked[k]=prev;
            }}
            // 未被覆点がちょうど t 個なら k 個の印の付け方は二項係数 C(t,k) 通り。
            vector<Weight> inv(m+1);
            for(int i=1;i<=m;++i)inv[i]=Weight(i).inv();
            for(int t=m;t>0;--t){{
                Weight ways=marked[t];
                for(int k=t-1;k>=0;--k){{
                    ways*=Weight(k+1)*inv[t-k];
                    marked[k]-=ways;
                }}
            }}
            Answer ans;
            Weight sum=0;
            for(int j=1;j<=m;++j){{
                sum{"+=" if self.cumulative else "="}marked[m-j];
                ans.push_back(sum.val());
            }}
            return ans;
        }}"""


def infer_union(s, oracle, seed, log):
    from series_product import prime

    if (
        s.kind != "vector"
        or not s.output.get("modulus")
        or len(s.lengths) != 1
        or len(s.fields) != 3
        or s.domain.cases
        or s.shifted
        or len(s.domain.constraints) != 2
        or any(t["kind"] != "bound" for t in s.domain.constraints)
    ):
        return []
    m = s.output["length"]
    (n,) = s.lengths
    mod = s.output["modulus"]
    if (
        m == n
        or m not in s.fields
        or s.fields[m]["type"] not in ("int", "int64")
        or s.fields[m]["min"] != 1
        or s.output.get("offset")
        or not 1000 < mod < 2**31
        or not prime(mod)
    ):
        return []
    if (
        s.small_bounds(n)[0] != 1
        or not 4 <= s.small_bounds(n)[1] <= 15
        or not 5 <= s.small_bounds(m)[1] <= 40
        or s.small_bounds(m)[0] != 1
    ):
        return []
    for w in windows(s, n, m):
        a, b = w.left, w.right
        if any(s.small_bounds(ref(c))[0] != 1 or s.small_bounds(ref(c))[1] < 5 for c in (a, b)):
            continue

        def point(data, w=w):
            return {n: len(data), m: 5, **make_rows((w.left, w.right), data)}

        single = oracle.ask(point([(1, 1)]))
        u = single[0]
        if not 1 <= u <= 100:
            continue
        cumulative = single[1] == u
        double = oracle.ask(point([(1, 1), (1, 1)]))[0]
        v = (double - u * u) * pow(2 * u, -1, mod) % mod
        if not 1 <= v <= 100:
            continue
        model = UnionMeasure(m, w, u, v, mod, cumulative)
        if not any(model.plans(s)):
            continue
        pairs = [(i, j) for i in range(1, 6) for j in range(i, 6)]
        rng = Random(seed)
        probes = [point(rng.choices(pairs, k=rng.randint(1, 4))) for _ in range(36)]
        if live := identify(s, oracle, [model], probes, log):
            return live
    return []


@dataclass(frozen=True)
class NeighborBlocks:
    window: Window
    mod: int
    single: int
    block: int
    left: bool
    right: bool

    def describe(self):
        return {"topology": "intervals", "operator": "neighbor blocks", **asdict(self)}

    def evaluate(self, x):
        a = list(self.window.read(x))
        by_end = [[] for _ in a]
        for i, (l, r) in enumerate(a):
            start = sum(t < l for _, t in a) if self.left else i
            last = sum(u < r for u, _ in a) - 1 if self.right else i
            by_end[last].append(start)
        dp = [1]
        for row in by_end:
            dp.append((self.single * dp[-1] + self.block * sum(dp[i] for i in row)) % self.mod)
        return dp[-1]

    def bounded_evaluate(self, x):
        if x[self.window.size] <= 60:
            return self.evaluate(x)

    def plans(self, s):
        n = s.fields[self.window.size]["max"]
        yield Plan("neighbor-blocks", "O(N)", 16 * n, 4 * n, 20 * n + s.input_bytes() + 65536, "modint")

    def cpp(self, plan):
        from recurrence import residue_cpp

        w = self.window
        return f"""
        #include <atcoder/modint>
        Answer solve(const Input& x){{
            using Mint=atcoder::static_modint<{self.mod}>;
            int n=x.{w.size};
            vector<int> start(n),end(n);
            for(int i=0;i<n;++i)start[i]={w.left.cpp()},end[i]={w.right.cpp()};
            // 交わる区間の範囲は両端とも単調に進む。
            vector<Mint> dp(n+1);
            dp[0]=1;
            int l=0,r=0,done=0;
            for(int i=0;i<n;++i){{
                {"while(end[l]<start[i])++l;" if self.left else "l=i;"}
                {"while(r<n&&start[r]<end[i])++r;" if self.right else "r=i+1;"}
                // 一つずつ進む寄与と、範囲全体を一度に使う寄与を足す。
                while(done<r){{
                    dp[done+1]=dp[done]*Mint({residue_cpp(self.single, self.mod)});
                    ++done;
                }}
                dp[r]+=dp[l]*Mint({residue_cpp(self.block, self.mod)});
            }}
            return dp.back().val();
        }}"""


@dataclass(frozen=True)
class NestedChains:
    window: Window
    limit: int

    def describe(self):
        return {"topology": "intervals", "operator": "separated nesting chains", **asdict(self)}

    def evaluate(self, x):
        edges = sorted((min(l, r), max(l, r)) for l, r in self.window.read(x))
        lengths = {}
        for l, r in reversed(edges):
            lengths[l, r] = 1 + max((v for (a, b), v in lengths.items() if a > l and b < r), default=0)
        dp = [0] * (2 * len(edges) + 1)
        for _ in range(self.limit):
            nxt = dp.copy()
            for (l, r), v in lengths.items():
                nxt[r] = max(nxt[r], dp[l - 1] + v)
            for j in range(1, len(dp)):
                nxt[j] = max(nxt[j], nxt[j - 1])
            dp = nxt
        return dp[-1]

    def bounded_evaluate(self, x):
        if x[self.window.size] <= 80:
            return self.evaluate(x)

    def plans(self, s):
        n = s.fields[self.window.size]["max"]
        yield Plan(
            "nested-chains",
            "O(N log(N+1)+K N)",
            n * (8 * n.bit_length() + 6 * self.limit),
            18 * n,
            s.input_bytes() + 88 * n + 65536,
        )

    def cpp(self, plan):
        w = self.window
        return f"""
        #include <atcoder/segtree>
        int larger_chain(int a,int b){{return max(a,b);}}
        int no_chain(){{return 0;}}
        Answer solve(const Input& x){{
            int n=x.{w.size};
            vector<int> left(2*n+1),length(2*n+1);
            for(int i=0;i<n;++i){{
                int a={w.left.cpp()},b={w.right.cpp()};
                left[max(a,b)]=min(a,b);
            }}
            // 右端が小さく左端が大きい区間を内側につなぐ。
            atcoder::segtree<int,larger_chain,no_chain> tree(2*n+1);
            for(int r=1;r<=2*n;++r)if(int l=left[r]){{
                length[r]=1+tree.prod(l+1,r);
                tree.set(l,length[r]);
            }}
            // 互いに離れた範囲から入れ子の列を選ぶ。
            vector<int> best(2*n+1),next(2*n+1);
            for(int i=0;i<{self.limit};++i){{
                for(int r=1;r<=2*n;++r){{
                    next[r]=next[r-1];
                    if(int l=left[r])next[r]=max(next[r],best[l-1]+length[r]);
                }}
                best.swap(next);
            }}
            return best.back();
        }}"""


def infer_endpoints(s, oracle, seed, log):
    from domains import paired_points

    if (
        len(s.fields) != 2
        or len(s.lengths) != 1
        or s.shifted
        or s.domain.cases
        or len(s.domain.structural) != 1
    ):
        return []
    (rule,) = s.domain.structural
    (n,) = s.lengths
    lo, hi = s.small_bounds(n)
    if rule["kind"] != "endpoints" or lo != 1 or not 4 <= hi <= 20:
        return []
    cols = {c.attr: c for c in columns(s, n)}
    if len(cols) != 2:
        return []
    w = Window(n, cols[rule["first"]], cols[rule["second"]])
    rng = Random(seed)

    def point(m, trial):
        a, b = paired_points(m, rule["ordered"], rng, trial)
        return {n: m, **make_rows((w.left, w.right), list(zip(a, b, strict=True)))}

    if rule["ordered"] and s.kind == "modular" and 1024 < s.output["modulus"] < 2**31:
        mod = s.output["modulus"]
        total = oracle.ask(point(1, 0))
        models = [
            NeighborBlocks(w, mod, v, (total - v) % mod, l, r)
            for v in range(17)
            for l, r in ((True, False), (False, True), (True, True))
            if v != total
        ]
    elif not rule["ordered"] and s.kind in ("int", "int64"):
        m = min(6, hi)
        limit = oracle.ask(point(m, 1))
        if not 1 <= limit < m or oracle.ask(point(m, 2)) != m or oracle.ask(point(m, 0)) != 1:
            return []
        models = [NestedChains(w, limit)]
    else:
        return []
    probes = [point(m, t) for m in (2, 3, 4) for t in range(3)]
    probes += [point(rng.randint(3, min(hi, 6)), t + 3) for t in range(40)]
    return identify(s, oracle, models, probes, log)


@dataclass(frozen=True)
class PivotReward:
    n: str
    window: Window
    values: tuple

    def describe(self):
        return {"topology": "intervals", "operator": "pivot reward", **asdict(self)}

    def evaluate(self, x):
        from functools import cache

        intervals = list(self.window.read(x))

        @cache
        def solve(l, r):
            if r < l:
                return 0
            return max(
                solve(l, j - 1)
                + solve(j + 1, r)
                + self.values[min(len(self.values) - 1, sum(l <= a <= j <= b <= r for a, b in intervals))]
                for j in range(l, r + 1)
            )

        return solve(1, x[self.n])

    def bounded_evaluate(self, x):
        if x[self.n] <= 24 and x[self.window.size] <= 120:
            return self.evaluate(x)

    def plans(self, s):
        n, m = (s.fields[t]["max"] for t in (self.n, self.window.size))
        cells = 2 * (n + 2) ** 2
        if max(n * max(self.values), 2 * m) >= 1 << 31:
            return
        yield Plan(
            "interval-pivot",
            "O(N³+M)",
            m + n * (n + 1) * (n + 2) + 6 * n * n,
            cells,
            s.input_bytes() + 4 * cells + 96 * n + 65536,
        )

    def cpp(self, plan):
        w = self.window
        return f"""
        Answer solve(const Input& x){{
            int n=x.{self.n};
            constexpr int reward[]={{{",".join(map(str, self.values))}}};
            vector<vector<int>> count(n+2,vector<int>(n+2)),best=count;
            for(int i=0;i<x.{w.size};++i)++count[{w.left.cpp()}][{w.right.cpp()}];
            // 各区間に両端が収まる入力の個数を求める。
            for(int l=n;l;--l)for(int r=l;r<=n;++r){{
                count[l][r]+=count[l+1][r]+count[l][r-1]-count[l+1][r-1];
                // 分割点を含む個数は、左右に収まる分を引けば得られる。
                for(int i=l;i<=r;++i){{
                    int hits=count[l][r]-count[l][i-1]-count[i+1][r];
                    int value=best[l][i-1]+best[i+1][r]+reward[min(hits,{len(self.values) - 1})];
                    best[l][r]=max(best[l][r],value);
                }}
            }}
            return best[1][n];
        }}"""


def infer_pivot_reward(s, oracle, seed, log):
    if (
        s.kind not in ("int", "int64")
        or s.shifted
        or s.domain.cases
        or len(s.lengths) != 1
        or len(s.fields) != 3
        or len(s.domain.constraints) not in (2, 3)
        or any(c["kind"] != "bound" for c in s.domain.constraints)
    ):
        return []
    (m,) = s.lengths
    cols = columns(s, m)
    if len(cols) != 2 or not cols[0].attr:
        return []
    (n,) = s.fields.keys() - {m, cols[0].array}
    if (
        s.fields[n]["type"] != "int"
        or not s.small_bounds(n)[0] <= 5 <= s.small_bounds(n)[1] <= 16
        or s.small_bounds(m)[0] != 1
        or s.small_bounds(m)[1] < 4
    ):
        return []
    for w in windows(s, m, n):
        if any(s.small_bounds(ref(c))[0] != 1 or s.small_bounds(ref(c))[1] < 5 for c in cols):
            continue

        def point(data, w=w):
            return {n: 5, m: len(data), **make_rows((w.left, w.right), data)}

        tests = [point([(2, 4)] * j) for j in range(1, 5)]
        if any(not s.domain.legal(x) for x in tests):
            continue
        vals = [0] + [oracle.ask(x) for x in tests]
        if min(vals) < 0 or vals[-1] != vals[-2] or not max(vals):
            continue
        while len(vals) > 2 and vals[-1] == vals[-2]:
            vals.pop()
        model = PivotReward(n, w, tuple(vals))
        pairs = [(i, j) for i in range(1, 6) for j in range(i, 6)]
        rng = Random(seed)
        probes = [point(rng.sample(pairs, rng.randint(2, 4))) for _ in range(24)]
        if live := identify(s, oracle, [model], (x for x in probes if s.domain.legal(x)), log):
            return live
    return []


@dataclass(frozen=True)
class DifferenceCount:
    n: str
    intervals: Window
    value: Column
    coefficient: tuple
    mod: int
    missing: int
    dimension: int

    def describe(self):
        return {"topology": "difference-constraints", "operator": "interval-count", **asdict(self)}

    def evaluate(self, x):
        n = x[self.n]
        lo = [None] * n
        constraints = [[] for _ in range(n + 1)]
        a, b, c = self.coefficient
        for j, (l, r) in enumerate(self.intervals.read(x)):
            target = a * self.value.value(x, j) + b * (r - l + 1) + c
            if target < 0:
                return 0
            constraints[r].append((l - 1, target))
            for t in range(l - 1, r):
                lo[t] = target if lo[t] is None else min(lo[t], target)
        prefix = [0]

        def visit(i):
            if i == n:
                return 1
            total = 0
            first, last = prefix[i], prefix[i] + (lo[i] or 0)
            for u, w in constraints[i + 1]:
                first = max(first, prefix[u] + w)
                last = min(last, prefix[u] + w)
            for v in range(first, last + 1):
                prefix.append(v)
                total += visit(i + 1)
                prefix.pop()
            return total

        count = visit(0)
        return self.missing if None in lo and count else count % self.mod

    def bounded_evaluate(self, x):
        if x[self.n] <= 5 and max(self.value.value(x, i) for i in range(x[self.intervals.size])) <= 12:
            return self.evaluate(x)

    def plans(self, s):
        n, m = self.dimension - 1, s.fields[self.intervals.size]["max"]
        yield Plan(
            "difference-count",
            "O(M + N^{O(N)})",
            m * 20 + max(1, n**n) * 12,
            100000,
            s.input_bytes() + 8 * 1024**2,
            "modint",
            ("integral difference bounds", "invertible discrete integrals"),
        )

    def cpp(self, plan):
        from pathlib import Path

        from linear_fit import linear_cpp

        code = Path(__file__).with_name("difference_count.cpp.in").read_text()
        weight = linear_cpp(self.coefficient, ["1LL*" + self.value.cpp(), "(b-a)", "1"])
        for token, v in {
            "MOD": self.mod,
            "DIM": self.dimension,
            "N": self.n,
            "MISSING": "LLONG_MIN" if self.missing == -(1 << 63) else self.missing,
            "M": self.intervals.size,
            "LEFT": self.intervals.left.cpp(),
            "RIGHT": self.intervals.right.cpp(),
            "WEIGHT": weight,
        }.items():
            code = code.replace("@" + token, str(v))
        return code


def infer_differences_count(s, oracle, seed, log):
    from math import comb

    from series_product import prime

    if (
        s.kind != "modular"
        or s.missing is None
        or s.shifted
        or s.domain.cases
        or len(s.lengths) != 1
        or len(s.domain.constraints) != 2
        or not 10000 < s.output["modulus"] < 2**31
        or not prime(s.output["modulus"])
    ):
        return []
    (m,) = s.lengths
    cols = columns(s, m)
    keys = s.fields.keys() - {m} - {c.array for c in cols}
    if len(cols) != 3 or len(keys) != 1:
        return []
    (n,) = keys
    if (
        s.fields[m]["type"] != "int"
        or s.fields[m]["min"] != 1
        or s.fields[n]["min"] != 1
        or s.fields[n]["max"] > 8
        or s.small_bounds(n)[0] != 1
        or not 4 <= s.small_bounds(n)[1] <= 5
        or s.small_bounds(m)[0] != 1
        or not 3 <= s.small_bounds(m)[1] <= 24
    ):
        return []
    for w in windows(s, m, n):
        (v,) = set(cols) - {w.left, w.right}
        lo, hi = s.small_bounds(ref(v))
        if (
            lo not in (0, 1)
            or not 6 <= hi <= 10
            or not 0 <= v.minimum <= v.maximum <= 10**10
            or any(s.small_bounds(ref(c))[0] != 1 or s.small_bounds(ref(c))[1] < 4 for c in (w.left, w.right))
        ):
            continue

        def point(length, rows, w=w, v=v):
            return {n: length, m: len(rows), **make_rows((w.left, w.right, v), rows)}

        # On a single interval, stars and bars exposes the right-hand side.
        y = oracle.ask(point(2, [(1, 2, 6)]))
        slope = y - oracle.ask(point(2, [(1, 2, 5)]))
        if not 1 <= slope <= 2 or not 2 <= y <= 18:
            continue
        total = y - 1
        z = oracle.ask(point(3, [(1, 3, 6)]))
        models = []
        for b in range(-3, 2):
            c = total - 6 * slope - 2 * b
            if total + b < 0 or comb(total + b + 2, 2) != z or abs(c) > 3:
                continue
            models.append(
                DifferenceCount(
                    n, w, v, (slope, b, c), s.output["modulus"], s.missing, s.fields[n]["max"] + 1
                )
            )
        rng = Random(seed)
        probes = [point(3, [(1, 1, 6)]), point(3, [(1, 1, 5), (1, 2, 2)]), point(3, [(1, 3, 6), (2, 3, 4)])]
        for i in range(18):
            probes.append(
                point(
                    4,
                    [
                        (a := rng.randint(1, 4), rng.randint(a, 4), rng.randint(1, 6))
                        for _ in range(i % 3 + 1)
                    ],
                )
            )
        return identify(s, oracle, models, probes, log)
    return []


@dataclass(frozen=True)
class PackingPlan(Plan):
    kinds: int = 0


@dataclass(frozen=True)
class PackingSeries:
    n: str
    values: str
    queries: str
    reverse: bool
    maximum: bool
    slope: int
    bias: int
    base: int

    def describe(self):
        return {"topology": "shared recurrence", "operator": "exact packing", **asdict(self)}

    def evaluate(self, x):
        v = x[self.values]
        if self.reverse:
            v = v[::-1]
        rewards = [t * self.slope + self.bias for t in v]
        choose = max if self.maximum else min
        dp = [self.base]
        for w in range(1, max(x[self.queries]) + 1):
            dp.append(choose(dp[w - j] + rewards[j - 1] for j in range(1, min(len(v), w) + 1)))
        return [dp[t] for t in x[self.queries]]

    def bounded_evaluate(self, x):
        if len(x[self.values]) * max(x[self.queries]) <= 50000:
            return self.evaluate(x)

    def plans(self, s):
        n = s.fields[self.n]["max"]
        item = s.fields[self.values]["element"]
        q = s.fields[s.fields[self.queries]["length"]]["max"]
        limit = s.fields[self.queries]["element"]["max"]
        r = max(abs(item[t] * self.slope + self.bias) for t in ("min", "max"))
        if max(n, q) >= 1 << 27 or max(limit, n) * r + abs(self.base) >= 1 << 61 or limit >= 1 << 61:
            return
        # Pick the lexicographically largest count vector at equal value.
        # Distinct subsets of its occupied slots cannot have the same
        # weight. Exchanging the worse one improves value or the tie break.
        d = 1
        while d < n and (1 << (d + 1)) <= (d + 1) * n + 1:
            d += 1
        end = min((n - 1) * n, limit)
        if end >= 1 << 28:
            return
        direct = min(end, d * n)
        work = n * direct + d * (end - direct + n) + end + q * 5
        yield PackingPlan(
            "packing-series",
            "O(N² log² N + Q)",
            work,
            end + 2 * d * (n + 1) + q + 4 * n,
            s.input_bytes() + 8 * end + 8 * q + (8 * d + 48) * (n + 1) + 65536,
            assumptions=(
                "one repeatable item per positive weight through N",
                "exact capacity",
                "linear rewards",
            ),
            kinds=d,
        )

    def cpp(self, plan):
        from pathlib import Path

        from linear_fit import linear_cpp

        # Use the actual input bound from the plan rather than selecting a
        # support limit from observed solutions.
        sign = 1 if self.maximum else -1
        index = "n-j" if self.reverse else "j-1"
        gain = linear_cpp(
            (sign * self.slope, sign * self.bias), (f"static_cast<long long>(x.{self.values}[{index}])", "1")
        )
        ans = linear_cpp((sign, self.base), ("value", "1"))
        return (
            (Path(__file__).with_name("packing_series.cpp.in").read_text())
            .replace("@N", self.n)
            .replace("@GAIN", gain)
            .replace("@D", str(plan.kinds))
            .replace("@QUERIES", self.queries)
            .replace("@ANSWER", ans)
        )


def infer_packing_series(s, oracle, seed, log):
    if (
        s.kind != "vector"
        or s.shifted
        or s.domain.cases
        or s.domain.constraints
        or len(s.fields) != 4
        or set(s.output) - {"type", "length", "line"}
        or len(s.lengths) != 2
        or s.output["length"] not in s.lengths
    ):
        return []
    q = s.output["length"]
    (n,) = s.lengths - {q}
    arrays = {
        v["length"]: k
        for k, v in s.fields.items()
        if v["type"] == "array" and v["element"]["type"] in ("int", "int64")
    }
    if set(arrays) != {n, q}:
        return []
    field, requests = arrays[n], arrays[q]
    a, b = s.small_bounds(field + "[$i]")
    l, h = s.small_bounds(requests + "[$i]")
    if not (
        s.fields[n]["min"] == s.fields[q]["min"] == 1
        and s.small_bounds(n)[0] == s.small_bounds(q)[0] == 1
        and s.fields[requests]["element"]["min"] >= 0
        and 0 <= l <= 1
        and h >= 6
        and h <= 5000
        and 3 <= s.small_bounds(n)[1] <= 128
        and b - a >= 2
    ):
        return []

    def obj(v, w):
        return {n: len(v), q: len(w), field: v, requests: w}

    def value(t, w):
        return oracle.ask(obj([t], [w]))[0]

    start = value(a, 1)
    base = 2 * start - value(a, 2)
    scale = value(a + 1, 1) - start
    bias = start - base - scale * a
    if not 0 < abs(scale) <= 1000 or max(abs(base), abs(bias)) > 10**12:
        return []
    models = [
        PackingSeries(n, field, requests, rev, opt, scale, bias, base)
        for rev in (False, True)
        for opt in (False, True)
    ]

    def probes():
        for row in ([a, b], [b, a], [b, b, a], [a, a, b]):
            for w in (1, 2, 5):
                yield obj(row, [w])
        rng = Random(seed)
        for _ in range(18):
            yield obj(
                [rng.randint(a, b) for _ in range(rng.randint(2, min(10, s.small_bounds(n)[1])))],
                [rng.randint(l, h) for _ in range(rng.randint(1, min(15, s.small_bounds(q)[1])))],
            )

    return identify(s, oracle, models, probes(), log)
