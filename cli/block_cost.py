"""Recover endpoint-dependent block costs from censored two-item optima."""

from dataclasses import asdict, dataclass
from itertools import product
from pathlib import Path
from random import Random

from choices import columns, make_rows, ref
from history import matches_observations
from indexed import Column, Plan
from label_inference import challenges
from linear_fit import fit_integer, linear_cpp


def dot(coeff, values):
    return coeff[0] + sum(w * v for w, v in zip(coeff[1:], values, strict=True))


@dataclass(frozen=True)
class BlockCost:
    length: str
    cols: tuple[Column, ...]
    params: tuple
    fee: tuple
    key: int
    order: int  # 0 input, +1 ascending, -1 descending
    rate: tuple

    def describe(self):
        return {"topology": "partition", "operator": "endpoint-cost", **asdict(self)}

    def evaluate(self, x):
        # Direct interval DP, without the prefix decomposition.
        rows = [tuple(c.value(x, i) for c in self.cols) for i in range(x[self.length])]
        if self.order:
            rows.sort(key=lambda row: self.order * row[self.key])
        fee = dot(self.fee, (x[p] for p in self.params))
        dp = [0]
        for r, row in enumerate(rows):
            cost = fee
            best = dp[-1] + fee
            for l in range(r - 1, -1, -1):
                cost += dot(self.rate, rows[l]) * (row[self.key] - rows[l][self.key])
                best = min(best, dp[l] + cost)
            dp.append(best)
        return dp[-1]

    def plans(self, schema):
        n = schema.fields[self.length]["max"]
        if n >= 2**28 or max(map(abs, (*self.fee, *self.rate))) >= 2**62:
            return
        fees = [
            dot(self.fee, v)
            for v in product(*[(schema.fields[k]["min"], schema.fields[k]["max"]) for k in self.params])
        ]
        if min(fees) < 0:
            return
        rates = [dot(self.rate, v) for v in product(*[(c.minimum, c.maximum) for c in self.cols])]
        mass = n * max(map(abs, rates))
        height = self.cols[self.key].maximum
        # Every item is charged once. Singletons bound the optimum from
        # above. Negative contributions can occur for an unsorted input.
        positive = bool(self.order) and all(self.order * w >= 0 for w in rates)
        total = n * max(fees) + mass * height
        terms = sum(abs(w) * v for w, v in zip(self.rate, (1, *(c.maximum for c in self.cols)), strict=True))
        fees_bound = abs(self.fee[0]) + sum(
            abs(w) * schema.fields[p]["max"] for w, p in zip(self.fee[1:], self.params, strict=True)
        )
        if max(total, mass, terms, fees_bound) >= 2**116:
            return
        if max(n * max(fees), 0 if positive else mass * height) >= 2 ** (31 if schema.kind == "int" else 63):
            return
        base = schema.input_bytes() + 65536
        scale = n.bit_length()
        if positive and 8 * mass * total < 2**125:
            yield Plan(
                "block-hull",
                "O(N log N)",
                n * (18 + 4 * scale),
                4 * n,
                base + 64 * n,
                "__int128",
                ("monotone slopes and queries", "bounded cross products"),
            )
        yield Plan("block-lines", "O(N log N)", n * (20 + 12 * scale), 8 * n, base + 184 * n, "__int128")

    def cpp(self, plan):
        key = self.cols[self.key].cpp()
        rate = linear_cpp(self.rate, ["1", *("Wide(" + c.cpp() + ")" for c in self.cols)])
        fee = linear_cpp(self.fee, ["1", *("Wide(x." + p + ")" for p in self.params)])
        sort = ""
        if self.order:
            op = "<" if self.order > 0 else ">"
            sort = f"""
            auto coordinate=[&](int i){{return {key};}};
            stable_sort(order.begin(),order.end(),[&](int l,int r){{return coordinate(l){op}coordinate(r);}});
            """
        if plan.schedule == "block-hull":
            envelope = Path(__file__).with_name("monotone_hull.cpp.in").read_text()
            add, query = "add(", "query(p)"
            sign = "-" if self.order < 0 else ""
        else:
            envelope = f"vector<long long> a; for(int i:order){{a.push_back({key});}}\n"
            envelope += Path(__file__).with_name("line_envelope.cpp.in").read_text()
            add, query = "add(add,1,0,d,", "query(query,1,0,d,p)"
            sign = ""
        insert = f"{add}Line{{-sum,value+moment}});"
        return f"""
        Answer solve(const Input& x){{
            int n=x.{self.length};
            vector<int> order(n);
            iota(order.begin(),order.end(),0);
            {sort}
            {envelope}
            Wide fee={fee},sum=0,moment=0,value=0;
            for(int i:order){{
                // 区切り位置ごとに、右端の座標に対する一次関数を追加する。
                {insert}
                Wide p={sign}Wide({key});
                Wide weight={sign}({rate});
                sum+=weight;
                moment+=weight*p;
                // 右端までの累積和に、最適な区切り位置の寄与を足す。
                value=fee+sum*p-moment+{query};
            }}
            return (long long)value;
        }}"""


def recover(probes, key, order):
    # A split into two singletons caps the observed difference at one
    # opening fee. Capped responses give inequalities, not equations.
    exact, bounds = [], []
    for a, b, delta, fee in probes:
        if order * (a[key] - b[key]) > 0:
            a, b = b, a
        d = b[key] - a[key]
        features = tuple(d * t for t in (1, *a))
        (exact if delta < fee else bounds).append((features, delta))
    rate = fit_integer(exact, unique=True)
    if not rate or not any(rate):
        return
    if all(sum(w * t for w, t in zip(rate, row, strict=True)) >= y for row, y in bounds):
        return rate


def infer_block_cost(schema, oracle, seed, log):
    if (
        schema.kind == "int64"
        and len(schema.fields) == 2
        and len(schema.lengths) == 1
        and (pool := infer_move_cost(schema, oracle, seed, log))
    ):
        return pool
    if schema.kind == "int64" and len(schema.fields) == 4 and not schema.domain.constraints:
        from interval_packing import infer_span_prices

        if pool := infer_span_prices(schema, oracle, seed, log):
            return pool
    if schema.kind == "int64" and len(schema.fields) == 3:
        from interval_packing import infer_occurrences

        if result := infer_occurrences(schema, oracle, seed, log):
            return result
    if schema.domain.constraints:
        from selection import infer_ranges

        if matches := infer_ranges(schema, oracle, seed, log):
            return matches
        from interval_packing import infer_frontier, infer_intervals

        if pool := infer_frontier(schema, oracle, log) or infer_intervals(schema, oracle, seed, log):
            return pool
    if schema.kind == "int64" and len(schema.fields) == 2:
        from segment_kernels import infer_duration

        if pool := infer_duration(schema, oracle, seed, log):
            return pool
    if schema.kind == "real" and len(schema.lengths) == 2:
        return infer_travel(schema, oracle, seed, log)
    if schema.kind == "real" and len(schema.lengths) == 1:
        return infer_metric(schema, oracle, seed, log)
    if schema.kind not in ("int", "int64") or len(schema.lengths) != 1 or schema.domain.constraints:
        return []
    n = next(iter(schema.lengths))
    cols = columns(schema)
    if not 1 <= len(cols) <= 3 or any(c.minimum < 0 or schema.fields[c.array].get("offset") for c in cols):
        return []
    lo, hi = schema.small_bounds(n)
    params = tuple(k for k in schema.fields if k != n and k not in {c.array for c in cols})
    if (
        lo > 1
        or hi < 4
        or len(params) > 2
        or any(
            schema.fields[k]["type"] not in ("int", "int64") or schema.fields[k]["min"] < 0 for k in params
        )
    ):
        return []

    def ask(rows, env):
        x = {n: len(rows), **dict(zip(params, env, strict=True)), **make_rows(cols, rows)}
        return oracle.ask(x)

    low = tuple(schema.small_bounds(ref(c))[0] for c in cols)
    high = tuple(min(v + 4, schema.small_bounds(ref(c))[1]) for v, c in zip(low, cols, strict=True))
    if any(l == h for l, h in zip(low, high, strict=True)):
        return []
    openings = []
    for env in product(*(schema.small_bounds(p) for p in params)):
        fee = ask([low], env)
        if fee < 0 or ask([high], env) != fee:
            return []
        openings.append(((1, *env), fee))
    opening = fit_integer(openings, unique=True)
    if not opening or not any(opening):
        return []
    (_, *env), fee = max(openings, key=lambda pair: pair[1])
    rng = Random(seed ^ 0xB10C)
    pool = [low, high]
    for i in range(len(cols)):
        for step in range(1, high[i] - low[i] + 1):
            row = list(low)
            row[i] += step
            pool.append(tuple(row))
    pool += [tuple(rng.randint(l, h) for l, h in zip(low, high, strict=True)) for _ in range(10)]
    if any(ask([row], env) != fee for row in pool):
        return []
    probes = []
    for a, b in [(low, row) for row in pool[1:]] + [tuple(rng.sample(pool, 2)) for _ in range(36)]:
        for u, v in ((a, b), (b, a)):
            delta = ask([u, v], env) - fee
            if delta > fee:
                return []
            probes.append((u, v, delta, fee))
    live = []
    for key, order in product(range(len(cols)), (0, 1, -1)):
        if rate := recover(probes, key, order):
            live.append(BlockCost(n, cols, params, opening, key, order, rate))
    for x in challenges(schema, n, cols, {}, params, rng):
        if not live:
            return []
        value = oracle.ask(x)
        live = [m for m in live if m.evaluate(x) == value]
    live = [m for m in live if matches_observations(schema, m, oracle)]
    if len(live) != 1:
        return []
    m = live[0]
    log("endpoint-cost", key=m.key, order=m.order, rate=m.rate, fee=m.fee)
    return live


@dataclass(frozen=True)
class MetricBlocks:
    length: str
    cols: tuple
    metric: str
    limit: str = ""
    hub: tuple = ()
    penalty: tuple = ()
    max_points: int = 0

    def describe(self):
        return {"topology": "partition", "operator": "metric path", **asdict(self)}

    def distance(self, p, q):
        from math import hypot

        terms = [abs(a - b) for a, b in zip(p, q, strict=True)]
        return (
            hypot(*terms) if self.metric == "euclidean" else (max if self.metric == "maximum" else sum)(terms)
        )

    def evaluate(self, x):
        # Enumerate all next stops on a short path, without truncating any penalty.
        n = x[self.length]
        row = [tuple(c.value(x, i) for c in self.cols) for i in range(n)]
        if self.limit:
            base = tuple(x[k] for k in self.hub)
            best = [0.0]
            for i in range(n):
                total = self.distance(row[i], base)
                v = float("inf")
                for j in range(i, max(-1, i - x[self.limit]), -1):
                    v = min(v, total + best[j] + self.distance(base, row[j]))
                    if j:
                        total += self.distance(row[j], row[j - 1])
                best.append(v)
            return best[-1]
        from itertools import combinations, pairwise

        fee, ratio = self.penalty

        def path(v):
            return sum(self.distance(row[a], row[b]) for a, b in pairwise(v))

        return min(
            (fee * ratio ** (n - 3 - i) if i < n - 2 else 0) + path((0, *t, n - 1))
            for i in range(n - 1)
            for t in combinations(range(1, n - 1), i)
        )

    def width(self):
        # Following the full path gives a feasible upper bound. An integer
        # L1 diameter bounds every supported distance, including Euclidean.
        n = self.max_points
        cap = (n - 1) * sum(c.maximum - c.minimum for c in self.cols)
        fee, ratio = self.penalty
        result = 1
        while fee <= cap and result < n - 1:
            result += 1
            fee *= ratio
        return result

    def plans(self, s):
        n = s.fields[self.length]["max"]
        if self.limit:
            yield Plan("metric-cuts", "O(N)", 100 * n, n + 1, 48 * (n + 1) + s.input_bytes(), "long double")
        elif s.fields[self.length]["min"] >= 2:
            width = self.width()
            yield Plan(
                "metric-skips",
                "O(N B²)",
                n * width * (20 + 3 * width),
                width * (width + 1),
                16 * width * (width + 1) + s.input_bytes() + 65536,
                "long double",
            )

    def distance_cpp(self):
        delta = ["abs(a[" + str(i) + "]-b[" + str(i) + "])" for i in range(len(self.cols))]
        return {
            "euclidean": "hypotl(" + ",".join(delta) + ")",
            "sum": "+".join(delta),
            "maximum": "max(" + ",".join(delta) + ")",
        }[self.metric]

    def cpp(self, plan):
        fields = ", ".join("(long double)" + c.cpp() for c in self.cols)
        dist = self.distance_cpp()
        head = f"""
            const int n=x.{self.length};
            using Point=array<long double,{len(self.cols)}>;
            auto at=[&](int i){{return Point{{{fields}}};}};
            auto cost=[](Point a,Point b){{return {dist};}};
        """
        if self.limit:
            return f"""Answer solve(const Input& x){{
                {head}
                const int k=x.{self.limit};
                const Point base={{{", ".join("(long double)x." + k for k in self.hub)}}};
                long double path=cost(base,at(0))+cost(at(n-1),base);
                deque<pair<int,long double>> cuts={{{{0,0}}}};
                // すべての点を順に通る距離に、区切る位置での往復の増分だけを加える。
                for(int i=1;i<n;++i){{
                    auto a=at(i-1), b=at(i);
                    long double edge=cost(a,b);
                    path+=edge;
                    while(cuts.front().first<i-k)cuts.pop_front();
                    long double value=cuts.front().second+max(0.L,cost(a,base)+cost(base,b)-edge);
                    // 直近 k 箇所の最小値を先頭に保つ。
                    while(!cuts.empty()&&cuts.back().second>=value)cuts.pop_back();
                    cuts.emplace_back(i,value);
                }}
                while(cuts.front().first<n-k)cuts.pop_front();
                return path+cuts.front().second;
            }}"""
        fee, ratio = self.penalty

        return f"""Answer solve(const Input& x){{
            {head}
            // すべての点を通る経路の上界から、調べる個数を制限する。
            constexpr int width={self.width()};
            constexpr long double inf=numeric_limits<long double>::infinity();
            array<array<long double,width>,width+1> dp;
            dp[0].fill(inf);
            dp[0][0]=0;
            for(int i=1;i<n;++i){{
                auto& now=dp[i%(width+1)];
                now.fill(inf);
                // 直前に通った点と、累計で飛ばした個数を選ぶ。
                for(int gap=0;gap<min(i,width);++gap){{
                    int j=i-gap-1;
                    long double edge=cost(at(i),at(j));
                    auto& prev=dp[j%(width+1)];
                    for(int t=gap;t<width;++t)now[t]=min(now[t],prev[t-gap]+edge);
                }}
            }}
            auto& last=dp[(n-1)%(width+1)];
            long double best=last[0],fee={fee};
            for(int t=1;t<width;++t,fee*={ratio})best=min(best,last[t]+fee);
            return best;
        }}"""


def infer_metric(s, oracle, seed, log):
    from itertools import permutations

    from identify import identify

    if s.shifted or s.domain.cases:
        return []
    cols = tuple(columns(s))
    if len(cols) != 2 or any(max(abs(c.minimum), abs(c.maximum)) > 10**10 for c in cols):
        return []
    (n,) = s.lengths
    lo, hi = s.small_bounds(n)
    if not 1 <= lo <= 2 or not 6 <= hi <= 14 or s.fields[n]["max"] >= 2**29:
        return []
    params = s.fields.keys() - {n, *(c.array for c in cols)}
    if len(params) not in (0, 3) or any(s.fields[p]["type"] != "int" for p in params):
        return []
    if s.domain.constraints and any(
        r["kind"] != "bound" or r["right"] != n or r["left"] not in params for r in s.domain.constraints
    ):
        return []
    bounds = [s.small_bounds(ref(c)) for c in cols]
    if any(b - a < 4 for a, b in bounds):
        return []
    metrics = ("euclidean", "sum", "maximum")
    candidates = []
    if params:
        for limit, *hub in permutations(sorted(params)):
            if s.fields[limit]["min"] < 1 or s.small_bounds(limit)[0] != 1 or s.small_bounds(limit)[1] < 3:
                continue
            candidates.extend(MetricBlocks(n, cols, m, limit, tuple(hub)) for m in metrics)
    else:
        if s.fields[n]["min"] < 2:
            return []

        def obj(points):
            return {n: len(points), **make_rows(cols, points)}

        origin = tuple(a for a, b in bounds)
        far = tuple(b for a, b in bounds)
        for metric in metrics:
            base = MetricBlocks(n, cols, metric)
            if not all(
                s.same(base.distance(origin, p), oracle.ask(obj([origin, p])))
                for p in ((origin[0] + 3, origin[1] + 4), far)
            ):
                continue
            # Separate the two endpoints from a distant cluster. By the
            # triangle inequality every nonempty subsequence in the cluster
            # costs at least the detour through one of its points.
            end = (origin[0] + 1, origin[1])
            middle = []
            fees = []
            gap = float("inf")
            for i in range(min(6, hi - 2, far[0] - origin[0] + 1)):
                p = (far[0] - i, far[1])
                middle.append(p)
                gap = min(gap, base.distance(origin, p) + base.distance(p, end))
                total = oracle.ask(obj([origin, *middle, end]))
                if total >= gap or s.same(total, gap):
                    break
                y = total - base.distance(origin, end)
                if y <= 0 or not s.same(y, round(y)):
                    return []
                fees.append(round(y))
            if len(fees) < 3:
                continue
            ratio = fees[1] // fees[0]
            if ratio <= 1 or any(y != fees[0] * ratio**i for i, y in enumerate(fees)):
                continue
            candidates.append(
                MetricBlocks(n, cols, metric, penalty=(fees[0], ratio), max_points=s.fields[n]["max"])
            )
    rng = Random(seed + 7234)

    def probes():
        for i in range(30):
            yield s.draw(rng, i + 2, size=min(hi, 2 + i % 6))

    return identify(s, oracle, candidates, probes(), log) if candidates else []


@dataclass(frozen=True)
class Travel:
    path: MetricBlocks
    extra: str
    cols: tuple
    closed: bool
    ratio: tuple

    def describe(self):
        return dict(topology="weighted route", **asdict(self))

    def evaluate(self, x):
        from functools import cache

        n = x[self.path.length]
        points = [
            tuple(c.value(x, i) for c in cols)
            for cols, m in ((self.path.cols, n), (self.cols, x[self.extra]))
            for i in range(m)
        ]
        k = len(points)
        points.append((0, 0))
        rate = self.ratio[0] / self.ratio[1]

        @cache
        def visit(mask, last):
            best = float("inf")
            if mask % (1 << n) == (1 << n) - 1:
                best = self.path.distance(points[last], points[k]) if self.closed else 0
            for j in range(k):
                if not (mask >> j & 1):
                    cost = self.path.distance(points[last], points[j])
                    best = min(best, cost + (rate if j >= n else 1) * visit(mask | 1 << j, j))
            return best

        return visit(0, k)

    def bounded_evaluate(self, x):
        if x[self.extra] + x[self.path.length] <= 11:
            return self.evaluate(x)

    def plans(self, s):
        k = s.fields[self.path.length]["max"] + s.fields[self.extra]["max"]
        if k > 20:
            return
        cells = (1 << k) * k + (k + 1) ** 2 + 4 * k
        yield Plan(
            "metric-subsets",
            "O(K² 2^K)",
            (k * k + 5 * k) * (1 << k),
            cells,
            16 * cells + 65536 + s.input_bytes(),
            "long double",
        )

    def cpp(self, plan):
        from route_fold import subset_routes

        def load(count, cols):
            point = ", ".join("(V)" + c.cpp() for c in cols)
            return f"for(int i=0;i<x.{count};++i)p.push_back({{{point}}});"

        def add(lhs, w):
            return f"{lhs}=min({lhs},v+rate*{w});"

        seeds = """for(int i=0;i<k;++i)dp[(1<<i)*k+i]=w[k][i];"""
        target = "v+rate*w[last][k]" if self.closed else "v"
        read = f"""
            // 訪問した任意の点の個数から、この先の距離に掛ける倍率を求める。
            V rate=factor[popcount(s>>n)];
            if((s&required)==required)ans=min(ans,{target});"""
        return f"""Answer solve(const Input& x){{
            using V=long double;
            int n=x.{self.path.length},m=x.{self.extra},k=n+m;
            unsigned required=(1U<<n)-1;
            using Point=array<V,2>;
            vector<Point> p;
            {load(self.path.length, self.path.cols)}
            {load(self.extra, self.cols)}
            p.push_back({{0,0}});
            auto dist=[](Point a,Point b){{return {self.path.distance_cpp()};}};
            vector w(k+1,vector<V>(k+1));
            for(int i=0;i<=k;++i)for(int j=0;j<=k;++j)w[i][j]=dist(p[i],p[j]);
            vector<V> factor(m+1,1);
            for(int j=1;j<=m;++j)factor[j]=factor[j-1]*{self.ratio[0]}/{self.ratio[1]};
            V ans=numeric_limits<V>::infinity();
            {subset_routes("ans", seeds, add, read=read)}
            return ans;
        }}"""


def infer_travel(s, oracle, seed, log):
    from fractions import Fraction

    from identify import identify

    if s.shifted or s.domain.cases or s.domain.constraints or s.exponential:
        return []
    n, m = sorted(s.lengths, key=lambda t: s.fields[t]["min"], reverse=True)
    a, b = columns(s, n), columns(s, m)
    if len(a) != 2 or len(b) != 2 or s.fields.keys() != {n, m, *(c.array for c in a + b)}:
        return []
    if (
        s.fields[n]["min"] != 1
        or s.fields[m]["min"] != 0
        or s.fields[n]["max"] + s.fields[m]["max"] > 20
        or s.small_bounds(n)[0] != 1
        or s.small_bounds(m)[0] != 0
        or s.small_bounds(n)[1] < 2
        or s.small_bounds(m)[1] < 1
        or s.small_bounds(n)[1] + s.small_bounds(m)[1] > 10
    ):
        return []
    for c in a + b:
        l, h = s.small_bounds(ref(c))
        if l > -2 or h < 2 or max(abs(c.maximum), abs(c.minimum)) > 10**10:
            return []

    def point(u, v=()):
        return {n: len(u), m: len(v), **make_rows(a, u), **make_rows(b, v)}

    # One unit trip identifies the return leg. Place an optional point
    # halfway to the destination: its detour is zero in every metric.
    first = oracle.ask(point([(1, 0)]))
    if not any(s.same(first, z) for z in (1.0, 2.0)):
        return []
    closed = first > 1.5
    value = oracle.ask(point([(2, 0)], [(1, 0)]))
    if not 1 < value < 2 * round(first):
        return []
    ratio = Fraction((value - 1) / (2 * round(first) - 1)).limit_denominator(4096)
    if not 0 < ratio < 1:
        return []
    models = [
        Travel(MetricBlocks(n, a, q), m, b, closed, (ratio.numerator, ratio.denominator))
        for q in ("euclidean", "maximum", "sum")
    ]

    def probes():
        yield point([(1, 2)])
        rng = Random(seed ^ 0x17C3)
        pts = [p for p in product(range(-2, 3), repeat=2) if p != (0, 0)]
        for i in range(24):
            u, v = min(s.small_bounds(n)[1], 1 + i % 4), min(s.small_bounds(m)[1], 1 + i % 3)
            draw = rng.sample(pts, u + v)
            yield point(draw[:u], draw[u:])

    return identify(s, oracle, models, probes(), log)


@dataclass(frozen=True)
class MoveMetric:
    length: str
    fee: Column
    axes: tuple
    terms: tuple

    def describe(self):
        return {"topology": "last visit", "operator": "separable distance", **asdict(self)}

    def evaluate(self, x):
        row = {(0, 0): 0}
        for i in range(x[self.length]):
            target = tuple(c.value(x, i) for c in self.axes)
            charge = self.fee.value(x, i)

            def distance(source, target=target):
                return sum(
                    rate * abs(u - v) ** d
                    for (u, v), (rate, d) in zip(zip(target, source, strict=True), self.terms, strict=True)
                )

            move = min(cost + distance(source) for source, cost in row.items())
            row = {source: cost + charge for source, cost in row.items()}
            row[target] = min(row.get(target, move), move)
        return min(row.values())

    def bounded_evaluate(self, x):
        if x[self.length] <= 120:
            return self.evaluate(x)

    def plans(self, s):
        n = s.fields[self.length]["max"]
        cases = s.domain.cases["max"] if s.domain.cases else 1
        total = s.domain.total.get(self.length, n * cases)
        h, w = (a.maximum + 1 for a in self.axes)
        cost = sum(v * a.maximum**p for a, (v, p) in zip(self.axes, self.terms, strict=True))
        if n * self.fee.maximum + 2 * cost >= 1 << 59 or h * w >= 1 << 27:
            return
        yield Plan(
            "move-metric",
            "O(T H W + sum of N × (H+W))",
            cases * h * w + total * (h + w + 18),
            h * w + 2 * (h + w),
            s.input_bytes() + 8 * h * w + 48 * (h + w) + 65536,
            "int64",
            (
                "skip fees independent of position",
                "additive coordinate distances",
                "initial position at origin",
            ),
        )

    def cpp(self, plan):
        a, b = self.axes

        def dist(i):
            rate, p = self.terms[i]
            return f"{rate}LL*d*d" if p == 2 else f"{rate}LL*abs(d)"

        return f"""
        Answer solve(const Input& x){{
            constexpr int h={a.maximum + 1},w={b.maximum + 1};
            vector<long long> dy(2*w),dx(2*h),dp(h*w,1LL<<61);
            for(int d=1-h;d<h;++d)dx[h+d]={dist(0)};
            for(int d=1-w;d<w;++d)dy[w+d]={dist(1)};
            for(int j=0;j<w;++j)dp[j]=dy[w+j];
            long long skip=0,best=0;
            for(auto t:x.{a.array}){{
                int u=t.{a.attr},v=t.{b.attr};
                // 全て見送る費用を基準にして、直前の移動先からの距離を一軸ずつ加える。
                long long cost=1LL<<61;
                for(int i=0;i<h;++i)cost=min(cost,dp[i*w+v]+dx[h+u-i]);
                skip+=t.{self.fee.attr};
                cost-=t.{self.fee.attr};
                best=min(best,cost);
                // 次の照会に備え、新しい位置と同じ行の寄与だけを更新する。
                for(int j=0;j<w;++j)dp[u*w+j]=min(dp[u*w+j],cost+dy[w+v-j]);
            }}
            return skip+best;
        }}"""


def infer_move_cost(s, oracle, seed, log):
    from identify import identify

    if s.shifted or s.missing is not None or any(r["kind"] != "sum" for r in s.domain.constraints):
        return []
    cols = columns(s)
    (n,) = s.lengths
    if len(cols) != 3 or s.small_bounds(n)[0] != 1 or not 4 <= s.small_bounds(n)[1] <= 16:
        return []
    bounds = {c: s.small_bounds(ref(c)) for c in cols}
    rng = Random(seed)
    for fee in cols:
        axes = tuple(c for c in cols if c != fee)
        low, high = bounds[fee]
        if (
            low < 1
            or high < 5
            or fee.minimum < 0
            or any(c.minimum != 0 or bounds[c][0] != 0 or bounds[c][1] < 2 for c in axes)
        ):
            continue

        def point(rows, cols=(*axes, fee)):
            return {n: len(rows), **make_rows(cols, rows)}

        if oracle.ask(point([(0, 0, high)])) != 0:
            continue
        terms = []
        for i in range(2):
            vals = [oracle.ask(point([(j * i, j * (1 - i), high)])) for j in (1, 2)]
            a, b = vals
            if not (0 < a and b in (2 * a, 4 * a) and b < high):
                break
            terms.insert(0, (a, 1 if b == 2 * a else 2))
        if len(terms) != 2:
            continue
        model = MoveMetric(n, fee, axes, tuple(terms))
        tests = []
        for _ in range(45):
            seq = [
                (
                    rng.randint(0, min(5, bounds[axes[0]][1])),
                    rng.randint(0, min(5, bounds[axes[1]][1])),
                    rng.randint(low, min(high, low + 30)),
                )
                for _ in range(rng.randint(2, 4))
            ]
            tests.append(point(seq))
        if result := identify(s, oracle, [model], tests, log):
            return result
    return []


@dataclass(frozen=True)
class RadialCost:
    length: str
    count: str
    weight: Column
    power: int
    profile: tuple

    def describe(self):
        return {"topology": "ordered cuts", "operator": "radial loss", **asdict(self)}

    def loss(self, d):
        if not d:
            return 0
        a, b, c = self.profile
        return a + b * (d - 1) + c * (d - 1) * (d - 2) // 2

    def evaluate(self, x):
        # Unoptimized, exact number of cuts. No penalty or convexity assumption.
        n = x[self.length]
        w = [t**self.power for t in x[self.weight.array]]
        d = [self.loss(i) for i in range(n + 1)]
        rows = []
        for j in range(n):
            rows.append([sum(w[t] * d[min(t - i, j - t)] for t in range(i + 1, j)) for i in range(j)])
        dp = [sum(w[t] * d[j - t] for t in range(j)) for j in range(n)]
        for k in range(1, x[self.count]):
            dp = [None if j < k else min(dp[i] + rows[j][i] for i in range(k - 1, j)) for j in range(n)]
        return min(
            v + sum(w[t] * d[t - j] for t in range(j + 1, n)) for j, v in enumerate(dp) if v is not None
        )

    def bounded_evaluate(self, x):
        if x[self.length] <= 64:
            return self.evaluate(x)

    def plans(self, s):
        from indexed import weight_cap

        n = s.fields[self.length]["max"]
        mass = weight_cap(s, self.length, self.weight) * self.weight.maximum ** (self.power - 1)
        total = self.loss(n) * mass
        a, b, c = self.profile
        if (
            n >= 2**28
            or mass * (a + b * n + c * n * n) >= 2**59
            or total >= 1 << (31 if s.kind == "int" else 59)
        ):
            return
        yield Plan(
            "monge-penalty",
            "O(N log N log V)",
            n * (n.bit_length() + 7) * 4 * (total.bit_length() + 2),
            6 * n,
            64 * n + s.input_bytes() + 65536,
            "int64",
            ("nonnegative nondecreasing loss", "Monge arcs", "integer marginal costs"),
        )

    def cpp(self, plan):
        a, b, c = self.profile
        # Only differences of weighted moments are multiplied by the center coordinate.
        m2 = "square[i]=square[i-1]+w*i*i;" if c else ""
        second = "long long two=square[r]-square[l-1]-2*z*t+z*z*m;" if c else ""
        quad = f"+{c}LL*((two-3*one+2*m)/2)" if c else ""
        first = "first[i]=first[i-1]+w*i;" if b or c else ""
        lin = "long long t=first[r]-first[l-1],one=abs(t-m*z);" if b or c else ""
        term = f"+{b}LL*(one-m)" if b else ""
        return f"""
        Answer solve(const Input& x){{
            int n=x.{self.length},end=n+1,need=x.{self.count};
            vector<long long> mass(n+1),first(n+1),square(n+1);
            for(int i=1;i<=n;i++){{
                long long w=x.{self.weight.array}[i-1];
                {"w*=w;" if self.power == 2 else ""}
                mass[i]=mass[i-1]+w;
                {first}{m2}
            }}
            // 隣り合う二点の間では、中点を境に近い側への費用を累積和で求める。
            auto side=[&](int l,int r,long long z)->long long{{
                if(l>r)return 0;
                long long m=mass[r]-mass[l-1];
                {lin}{second}
                return {a}LL*m{term}{quad};
            }};
            auto cost=[&](int i,int j)->long long{{
                if(!i&&j==end)return 1LL<<61;
                if(!i)return side(1,j-1,j);
                if(j==end)return side(i+1,n,i);
                int mid=(i+j)/2;
                return side(i+1,mid,i)+side(mid+1,j-1,j);
            }};
            long long bound=cost(1,end);
            {Path(__file__).with_name("monge.cpp.in").read_text()}
        }}
        """


def infer_radial(s, oracle, seed, log):
    from identify import identify

    cols = columns(s)
    if (
        s.kind not in ("int", "int64")
        or s.shifted
        or len(cols) != 1
        or len(s.fields) != 3
        or cols[0].attr
        or cols[0].minimum != 0
        or any(c["kind"] not in ("bound", "column_cap") for c in s.domain.constraints)
    ):
        return []
    col = cols[0]
    (n,) = s.lengths
    (k,) = s.fields.keys() - {n, col.array}
    if s.fields[k]["type"] not in ("int", "int64") or s.fields[k]["min"] < 1:
        return []
    bounds = [e for e in s.domain.constraints if e["kind"] == "bound"]
    if bounds != [{"kind": "bound", "left": k, "right": n}]:
        return []
    lo, hi = s.small_bounds(n)
    left, top = s.small_bounds(k)
    zero, big = s.small_bounds(ref(col))
    budget = min((r["max"] for r in s.domain.constraints if r["kind"] == "column_cap"), default=10**9)
    if lo > 2 or not 5 <= hi <= 30 or left != 1 or top < 3 or zero or min(big, budget // 2) < 3:
        return []

    def make(weights, how=1):
        return {n: len(weights), k: how, col.array: weights}

    # Two equal adjacent impulses isolate the weight response. A dominant
    # impulse pins a center, exposing the successive distance differences.
    y = oracle.ask(make([1, 1]))
    if y <= 0 or oracle.ask(make([1, 1], 2)) != 0:
        return []
    twice = oracle.ask(make([2, 2]))
    power = next((q for q in (1, 2) if y * 2**q == twice), None)
    if not power:
        return []
    w = min(big, budget - 1)
    a, b, c = [oracle.ask(make([w] + [0] * j + [1])) for j in range(3)]
    profile = (a, b - a, c - 2 * b + a)
    if a != y or min(profile) < 0:
        return []
    model = RadialCost(n, k, col, power, profile)
    rng = Random(seed)
    pool = []
    for _ in range(60):
        z = rng.randint(2, min(hi, 10))
        vals = [rng.randint(0, min(7, big, budget // z)) for _ in range(z)]
        if any(vals):
            pool.append(make(vals, rng.randint(1, min(z, top))))
    return identify(s, oracle, [model], pool, log)


@dataclass(frozen=True)
class SegmentBudget:
    rows: str
    budget: str
    factor: str
    price: str
    scale: int
    shift: int
    reverse: bool

    def describe(self):
        return dict(operator="affine multiset partition", **asdict(self))

    def evaluate(self, x):
        from fractions import Fraction

        data = [(self.scale * v[self.factor] + self.shift, v[self.price]) for v in x[self.rows]]
        cap = x[self.budget]
        n = len(data)
        cost = [[0] * (n + 1) for _ in range(n)]
        for i in range(n):
            for j in range(i + 1, n + 1):
                z = 0
                for a, b in sorted(data[i:j], key=lambda p: Fraction(p[0] - 1, p[1]), reverse=True):
                    z = a * z + b
                    if z > cap:
                        break
                cost[i][j] = z
        # Compare the production penalty search with exact-cardinality DP.
        dp = [0] + [cap + 1] * n
        for k in range(1, n + 1):
            dp = [cap + 1] + [min(dp[i] + cost[i][j] for i in range(j)) for j in range(1, n + 1)]
            if dp[n] <= cap:
                return [dp[n], k] if self.reverse else [k, dp[n]]
        raise ValueError("cost exceeds declared budget")

    def bounded_evaluate(self, x):
        if len(x[self.rows]) <= 24:
            return self.evaluate(x)

    def plans(self, s):
        n = s.fields[s.fields[self.rows]["length"]]["max"]
        cap = s.fields[self.budget]["max"]
        p = s.fields[self.rows]["element"]["fields"][self.factor]
        a = self.scale * p["max"] + self.shift
        if (
            cap >= 1 << 31
            or (a + 1) * cap >= 1 << 62
            or n * cap >= 1 << 60
            or self.scale * p["max"] >= 1 << 61
        ):
            return
        width = min(n, (cap + 1).bit_length() - 1)
        yield Plan(
            "segment-budget",
            "O(N log² X)",
            n * (width * (2 * width + cap.bit_length() + 8) + 64),
            n * (width + 8),
            s.input_bytes() + n * (8 * width + 160) + 65536,
            "int64",
            ("positive additive terms", "commutator order", "Monge costs", "convex integer frontier"),
        )

    def cpp(self, plan):
        from string import Template

        return Template(Path(__file__).with_name("segment_budget.cpp.in").read_text()).substitute(
            asdict(self), result="value,groups" if self.reverse else "groups,value"
        )


def infer_segment_budget(s, oracle, seed, log):
    from identify import identify, valid_probe

    if (
        s.kind != "vector"
        or s.output.get("length") != 2
        or set(s.output) - {"type", "length", "line"}
        or s.missing is not None
        or s.domain.cases
        or s.conditional
        or len(s.fields) != 3
        or len(s.domain.constraints) != 1
    ):
        return []
    rule = s.domain.constraints[0]
    if rule["kind"] != "column_limit":
        return []
    budget, rows, price = rule["target"], rule["array"], rule["members"][0]
    spec = s.fields[rows]
    length = spec["length"]
    fields = spec["element"].get("fields", {})
    if len(fields) != 2 or fields[price]["min"] <= 0 or s.fields[length]["min"] != 1:
        return []
    (factor,) = fields.keys() - {price}
    if fields[factor]["type"] not in ("int", "int64") or fields[factor]["min"] < 0:
        return []
    n0, n1 = s.small_bounds(length)
    a, b = s.small_bounds(rows + "[$i]." + factor)
    c, d = s.small_bounds(rows + "[$i]." + price)
    low, high = s.small_bounds(budget)
    if n0 != 1 or not 3 <= n1 <= 14 or b - a < 2 or c == d:
        return []

    def sample(items, cap=high):
        return {length: len(items), budget: cap, rows: [{factor: i, price: j} for i, j in items]}

    # Repeating one item reveals its multiplier if the budget allows it.
    # Three distinct measurements reject a nonlinear response at this step.
    single = oracle.ask(sample([(a, c + 1)])) if high > c else []
    if single not in ([1, c + 1], [c + 1, 1]):
        return []
    reverse = single[1] == 1
    factors = []
    for u in range(a, a + 3):
        x = sample([(u, c)] * 2)
        if not valid_probe(s, x):
            return []
        y = oracle.ask(x)
        k, v = y[::-1] if reverse else y
        if k != 1 or v % c:
            return []
        factors.append(v // c - 1)
    scale = factors[1] - factors[0]
    shift = factors[0] - a * scale
    if scale <= 0 or factors[2] != factors[1] + scale or scale * fields[factor]["min"] + shift < 1:
        return []
    model = SegmentBudget(rows, budget, factor, price, scale, shift, reverse)

    def probes():
        # Move the budget across the predicted cost of the best order.
        for items in ([(b, c), (a, d)], [(a, c), (b, d)], [(b, c), (a, d), (b, c)]):
            x = sample(items)
            if not valid_probe(s, x):
                continue
            y = model.evaluate(x)
            cap = y[int(not reverse)]
            for t in (cap - 1, cap, cap + 1, high):
                for z in (items, items[::-1]):
                    if low <= t <= high:
                        yield sample(z, t)
        rng = Random(seed)
        for i in range(24):
            yield s.draw(rng, i + 2)

    return identify(s, oracle, [model], (x for x in probes() if valid_probe(s, x)), log, audit=26)
