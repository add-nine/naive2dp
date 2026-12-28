"""Recover gap constraints from the cost of moving two points on a line."""

from dataclasses import asdict, dataclass
from itertools import accumulate, permutations, product
from math import factorial, inf
from pathlib import Path

from choice_ir import cpp
from choices import columns, make_rows, ref
from identify import identify, observations
from indexed import Column, Plan


@dataclass(frozen=True)
class Gap:
    distance: int
    exact: bool

    def cost(self, delta):
        slack = self.distance - delta
        return abs(slack) if self.exact else max(0, slack)


def fit(pairs, order, exact):
    # The cheapest correction to a pair has the magnitude of its violation.
    # One positive observation determines the boundary up to reflection.
    data = [(abs(d) if order == 0 else d * order, y) for d, y in pairs]
    if len({d for d, _ in data}) < 3:
        return
    d, y = min(data)
    # If equal positions are illegal, a zero cost for adjacent points
    # leaves both zero and unit separation possible. Resolve with triples.
    choices = range(d + 1) if not exact and not y else sorted({d + y, d - y})
    for k in choices:
        if k < 0:
            continue
        gap = Gap(k, exact)
        if all(gap.cost(t) == v for t, v in data):
            yield k


def line_cost(blocks):
    """Prefix minima over all breakpoints of a separable convex objective."""
    ticks = sorted({v for b in blocks for v in b})
    dp = [0] * len(ticks)
    for b in blocks:
        dp = list(accumulate((y + sum(abs(v - t) for v in b) for t, y in zip(ticks, dp, strict=True)), min))
    return dp[-1] if dp else 0


@dataclass(frozen=True)
class Projection:
    length: str
    position: Column
    order: int  # 1 / -1 for input order, 0 for free matching
    gap: Gap
    label: Column | None = None
    separation: int = 0
    drift: tuple = ()

    def describe(self):
        return {"topology": "line", "operator": "absolute-loss", **asdict(self)}

    def evaluate(self, x):
        n = x[self.length]
        a = [self.position.value(x, i) for i in range(n)]
        if self.drift:
            rise, fall, unit = self.drift
            blocks = []
            height = 0
            for i, v in enumerate(a):
                if i:
                    delta = v - a[i - 1]
                    height += rise * max(0, delta) + fall * max(0, -delta)
                blocks.append((-height, v - height))
            return unit * line_cost(blocks)
        k = self.gap.distance
        if not self.label:
            if not self.order:
                a.sort()
            values = [(self.order or 1) * v - i * k for i, v in enumerate(a)]
            return line_cost([values] if self.gap.exact else [[v] for v in values])

        # Use a subset DP on the small domain. After fixing the preceding
        # labels, their total width is independent of their internal order.
        groups = {}
        for i, v in enumerate(a):
            groups.setdefault(self.label.value(x, i), []).append(v)
        blocks = [[v - i * k for i, v in enumerate(sorted(b))] for b in groups.values()]
        widths = [(len(b) - 1) * k + self.separation for b in blocks]
        starts = [0]
        for w in widths:
            starts += [v + w for v in starts]
        ticks = sorted({v - start for start in starts for b in blocks for v in b})
        dp = [[0] * len(ticks)]
        for mask in range(1, len(starts)):
            row = [inf] * len(ticks)
            for j, block in enumerate(blocks):
                if mask >> j & 1:
                    prev = mask ^ (1 << j)
                    for i, t in enumerate(ticks):
                        loss = sum(abs(v - starts[prev] - t) for v in block)
                        row[i] = min(row[i], dp[prev][i] + loss)
            dp.append(list(accumulate(row, min)))
        return dp[-1][-1] if n else 0

    def plans(self, schema):
        n = schema.fields[self.length]["max"]
        step = max(self.gap.distance, self.separation)
        p = self.position
        if self.drift:
            rise, fall, unit = self.drift
            # Upward and downward movements each span the full interval
            # at most floor(n/2) times. Each pair across the median
            # contributes at most the transformed diameter.
            span = p.maximum - p.minimum
            width = span * (1 + (rise + fall) * (n // 2))
            if (
                n >= 1 << 28
                or width >= 1 << 61
                or n * unit * width >= 1 << (31 if schema.kind == "int" else 63)
            ):
                return
            yield Plan(
                "drift-median" if rise else "drift-isotonic",
                "O(N) expected" if rise else "O(N log N)",
                (18 if rise else 12 + 4 * n.bit_length()) * n,
                2 * n,
                schema.input_bytes() + 65536 + 24 * n,
                "int64",
                ("two absolute losses at each position", "additive lower gap"),
            )
            return
        span = p.maximum - p.minimum + n * step
        if n >= 2**30 or max(abs(p.maximum), abs(p.minimum)) + 2 * n * step >= 2**61:
            return
        if span * n >= 1 << (31 if schema.kind == "int" else 60):
            return
        common = ("unit absolute loss", "integer coordinates without endpoints")
        if self.label:
            m = self.label.maximum - self.label.minimum + 1
            if m > 30:  # The permutation mask must fit in an int.
                return
            # Shared permutation prefixes. A merge locates its median by rank
            # queries across the sorted lists, without copying their elements.
            nodes = sum(factorial(m) // factorial(i) for i in range(m))
            work = 2 * n * n.bit_length() + nodes * m * (span.bit_length() + 1) * max(
                1, (n // m).bit_length()
            )
            yield Plan(
                "isotonic-blocks",
                "O(N log N + K! K² log R log N)",
                work,
                4 * n + 4 * m * m,
                schema.input_bytes() + 40 * n + 65536,
                "int64",
                (*common, "one rigid block per label"),
            )
            return
        method = "median" if self.gap.exact else "isotonic"
        linear = self.order and self.gap.exact
        yield Plan(
            method,
            "O(N)" if linear else "O(N log N)",
            n * (8 if linear else 4 * n.bit_length() + 8),
            n * 2,
            schema.input_bytes() + 24 * n + 65536,
            "int64",
            common,
        )

    def cpp(self, plan):
        n, point = f"x.{self.length}", self.position.cpp()
        if self.drift:
            rise, fall, unit = self.drift
            if rise:
                # Both endpoint sequences decrease, so all neighbouring
                # blocks can be pooled without increasing the optimum.
                storage = "vector<long long> ticks; ticks.reserve(2*n);"
                absorb = "ticks.push_back(-height); ticks.push_back(v-height);"
                finish = """
                // 二つの折れ点はともに単調非増加。全区間の中央値を共通の目標にする。
                nth_element(ticks.begin(),ticks.begin()+n,ticks.end());
                for(long long t:ticks)ans+=abs(t-ticks[n]);"""
            else:
                storage = "priority_queue<long long> ticks;"
                absorb = """
                // 区間から外れた距離の 2 倍と、区間の幅を足す。
                long long right=max(0LL,v)-height;
                ticks.push(-height);
                ticks.push(v-height);
                ans+=abs(v)+2*(ticks.top()-right);
                ticks.pop();"""
                finish = ""
            return f"""Answer solve(const Input& x){{
                int n={n};
                {storage}
                long long ans=0,height=0,prev=0;
                for(int i=0;i<n;++i){{
                    long long v={point};
                    // 隣り合う値に必要な増分を累積し、引いた後の変数を単調非減少にする。
                    if(i)height+={rise}LL*max(0LL,v-prev)+{fall}LL*max(0LL,prev-v);
                    prev=v;
                    {absorb}
                }}
                {finish}
                return ans*{unit}LL;
            }}"""
        if self.label:
            template = Path(__file__).with_name("isotonic.cpp.in").read_text()
            return (
                template.replace("@COUNT@", str(self.label.maximum - self.label.minimum + 1))
                .replace("@N@", n)
                .replace("@KEY@", f"(long long){self.label.cpp()} - {cpp(self.label.minimum)}")
                .replace("@POINT@", f"(long long){point} - {cpp(self.position.minimum)}")
                .replace("@INNER@", str(self.gap.distance))
                .replace("@OUTER@", str(self.separation))
            )
        prepare = ""
        if not self.order:
            prepare = f"""
            vector<long long> points;
            for(int i=0;i<n;++i)points.push_back({point});
            sort(points.begin(),points.end());"""
            point = "points[i]"
        sign = "-" if self.order < 0 else ""
        v = f"{sign}(long long){point} - {self.gap.distance}LL*i"
        if self.gap.exact:
            body = f"""
            // 間隔の分を引くと全点の目標が一致する。絶対偏差の和は中央値で最小になる。
            vector<long long> a(n);
            for(int i=0;i<n;++i)a[i]={v};
            nth_element(a.begin(),a.begin()+n/2,a.end());
            for(auto z:a)ans+=abs(z-a[n/2]);"""
        else:
            body = f"""
            // 必要な間隔を引き、単調非減少になるまでの最小移動量を求める。
            priority_queue<long long> q;
            for(int i=0;i<n;++i){{
                long long z={v};
                q.push(z);
                if(q.top()>z){{
                    ans+=q.top()-z;
                    q.pop();
                    q.push(z);
                }}
            }}"""
        return f"""
        Answer solve(const Input& x){{
            int n={n};
            if(n<2)return 0;
            long long ans=0;
            {prepare}
            {body}
            return ans;
        }}"""


def infer_projection(schema, oracle, seed, log):
    if (
        schema.kind not in ("int", "int64")
        or schema.shifted
        or schema.exponential
        or len(schema.lengths) != 1
    ):
        return []
    cols = columns(schema)
    length = next(iter(schema.lengths))
    if len(cols) not in (1, 2) or set(schema.fields) != {length, *(c.array for c in cols)}:
        return []
    low, high = schema.small_bounds(length)
    if (
        low > 2
        or high < min(4, schema.fields[length]["max"])
        or high < 3
        or high > (10 if len(cols) == 2 else 256)
    ):
        return []
    if (
        len(cols) == 1
        and not schema.domain.constraints
        and (pool := infer_bottleneck(schema, oracle, seed, log))
    ):
        return pool
    if len(cols) == 1 and (pool := infer_drift(schema, oracle, length, cols[0], seed, log)):
        return pool
    for x, y in observations(schema, oracle):
        if y < 0 or (x[length] < 2 and y):
            return []

    live = []
    for oriented in permutations(cols):
        live.extend(infer_line(schema, oracle, log, length, oriented))
    return live if len(live) == 1 else []


def infer_line(schema, oracle, log, length, cols):
    position = cols[0]
    label = cols[1] if len(cols) == 2 else None
    a = b = 0
    if label:
        a, b = schema.small_bounds(ref(label))
        if a == b or label.maximum - label.minimum >= 30:
            return []
    lo, hi = schema.small_bounds(ref(position))
    size = min(8, hi - lo)
    if size < 3:
        return []

    def make(points, labels):
        obj = {
            length: len(points),
            **make_rows(cols, zip(points, labels, strict=True) if label else ((v,) for v in points)),
        }
        if schema.domain.legal(obj) and schema.within_small(obj):
            return obj

    def probes():
        # Three points cannot distinguish isotonic loss from the sum of
        # adjacent violations. Four consecutive points expose the overlap.
        if schema.fields[length]["max"] >= 4:
            run = tuple(range(lo, lo + 4))
            for p in (run, run[::-1], (lo,) * 4, (lo, lo + size, lo + 1, lo + 2)):
                if obj := make(p, (a, b, a, b)):
                    yield obj
        for pattern in ((a, b, a), (a, a, b), (b, a, a), (b, b, b)):
            for coords in ((lo, lo + 1, lo + 2), (lo + 1, lo + 2, lo + size)):
                for p in permutations(coords):
                    if obj := make(p, pattern):
                        yield obj

    def pairs(other):
        out = []
        for d in (0, 1, -1, size, -size, 2, -2):
            if obj := make((lo + max(0, -d), lo + max(0, d)), (a, other)):
                y = oracle.ask(obj)
                if y < 0:
                    return []
                out.append((d, y))
        return out

    same = pairs(a)
    if not any(y for _, y in same):
        return []
    if label:
        inner = list(fit(same, 0, True))
        if not inner:
            return []
        outer = list(fit(pairs(b), 0, False))
        candidates = [
            Projection(length, position, 0, Gap(i, True), label, j) for i, j in product(inner, outer)
        ]
    else:
        candidates = [
            Projection(length, position, direction, Gap(k, exact))
            for direction, exact in product((1, -1, 0), (False, True))
            for k in fit(same, direction, exact)
            if k or not exact or direction == 1
        ]
        # A two-item transfer over a unit edge isolates its directional
        # prices. Odd totals distinguish balancing from ordinary line loss.
        if (
            schema.kind == "int64"
            and not schema.domain.constraints
            and not position.attr
            and schema.fields[length]["min"] >= 1
            and size >= 4
            and len(same) == 7
        ):
            values = dict(same)
            p, q = values[-2], values[2]
            if (
                min(p, q) >= 0
                and p + q
                and all(values[d] == 0 for d in (0, 1, -1))
                and values[size] == size // 2 * q
                and values[-size] == size // 2 * p
            ):
                candidates.append(Transport(length, position.array, p, q))
    return identify(schema, oracle, [m for m in candidates if any(m.plans(schema))], probes(), log)


@dataclass(frozen=True)
class Transport:
    length: str
    field: str
    surplus: int
    deficit: int

    def describe(self):
        return dict(topology="scan", operator="convex prefix balance", **asdict(self))

    def evaluate(self, x):
        a = x[self.field]
        base, last = divmod(sum(a), len(a))
        dp = [0]
        prefix = 0
        for v in a:
            prefix += v - base
            dp = [
                min(dp[max(j - 1, 0) : j + 1])
                + self.surplus * max(0, prefix - j)
                + self.deficit * max(0, j - prefix)
                for j in range(len(dp) + 1)
            ]
        return dp[last]

    def bounded_evaluate(self, x):
        if x[self.length] <= 250:
            return self.evaluate(x)

    def plans(self, s):
        from math import gcd

        n = s.fields[self.length]["max"]
        elem = s.fields[self.field]["element"]
        bound = 1 + max(abs(elem["min"]), abs(elem["max"]))
        k = (self.surplus + self.deficit) // gcd(self.surplus, self.deficit)
        if n >= 2**30 or (2 * bound + 2) * n * n * (self.surplus + self.deficit) >= 2**63:
            return
        yield Plan(
            "convex-prefix",
            "O(N K log(N K))",
            n * k * (8 + 4 * (n * k).bit_length()),
            n * k,
            s.input_bytes() + 32 * n * k + 65536,
            "int64",
            ("integer slopes", "adjacent feasible increments", "convex loss on the cumulative balance"),
        )

    def cpp(self, plan):
        from math import gcd

        scale = gcd(self.surplus, self.deficit)
        a, b = self.surplus // scale, self.deficit // scale
        return convex_scan(
            self.length,
            f"""long long total=accumulate(x.{self.field}.begin(),x.{self.field}.end(),0LL);
            long long rem=(total%n+n)%n,base=(total-rem)/n,sum=0;""",
            f"""++hi;
            sum+=x.{self.field}[i]-base;
            long long center=sum;
            constexpr int p={a},q={b};""",
            """// 最後の状態は総和から一意に決まる。
            while(!left.empty()&&left.top()>rem){cost+=left.top()-rem;left.pop();}
            while(!right.empty()&&n-right.top()<rem){cost+=rem-n+right.top();right.pop();}""",
            scale,
        )


def infer_drift(s, oracle, length, col, seed, log):
    """Recover a moving lower bound from the extra cost of a round trip."""
    from random import Random

    lo, hi = s.small_bounds(ref(col))
    if lo > -1 or hi < 1 or s.small_bounds(length)[0] != 1 or s.domain.constraints:
        return []

    def obj(seq):
        return {length: len(seq), **make_rows((col,), ((v,) for v in seq))}

    unit = oracle.ask(obj([1]))
    if unit <= 0 or oracle.ask(obj([0])) != 0 or oracle.ask(obj([-1])) != unit:
        return []
    # Two endpoints (0,v) in each absolute loss. A fall from zero
    # measures the downward rate directly. A complete excursion measures
    # the sum of both rates independently of their split.
    drop = oracle.ask(obj([0, -1]))
    cycle = oracle.ask(obj([0, 1, 0]))
    fall, r = divmod(drop - unit, 2 * unit)
    rise, t = divmod(cycle - drop, 2 * unit)
    if r or t or min(rise, fall) < 0 or rise + fall == 0:
        return []
    model = Projection(length, col, 1, Gap(0, False), drift=(rise, fall, unit))
    if not list(model.plans(s)):
        return []
    rng = Random(seed ^ 0x223D)

    def probes():
        for i in range(32):
            n = rng.randint(3, min(9, s.small_bounds(length)[1]))
            a = rng.choices((lo, 0, hi, -1, 1), k=n)
            if not i % 3:
                a.sort(reverse=i % 2 == 1)
            yield obj(a)

    return identify(s, oracle, [model], probes(), log)


def convex_scan(length, setup, step, finish, scale):
    """Min-convolution with [Δlo,Δhi], followed by p(t-x)⁺+q(x-t)⁺.

    Left breakpoints store position-lo, right ones hi-position. Expanding
    the reachable interval then leaves all stored coordinates unchanged.
    """
    return f"""Answer solve(const Input& x){{
        int n=x.{length};
        {setup}
        // 凸な費用関数を最小値と左右の折れ点で表す。
        priority_queue<long long> left,right;
        long long lo=0,hi=0,cost=0;
        for(int i=0;i<n;++i){{
            {step}
            // 到達できる範囲の外の費用は定数項に移す。
            long long t=clamp(center,lo,hi);
            cost+=p*max(0LL,center-t)+q*max(0LL,t-center);
            for(int j=0;j<p;++j)left.push(t-lo);
            for(int j=0;j<q;++j)right.push(hi-t);
            while(!left.empty()&&!right.empty()&&lo+left.top()>hi-right.top()){{
                long long l=lo+left.top(),r=hi-right.top();
                left.pop();right.pop();
                cost+=l-r;
                left.push(r-lo);right.push(hi-l);
            }}
        }}
        {finish}
        return cost*{scale}LL;
    }}"""


@dataclass(frozen=True)
class MovingLoss:
    length: str
    time: Column
    point: Column
    mark: Column | None
    speed: tuple
    penalty: tuple
    scale: int

    def describe(self):
        return {"topology": "convex scan", "operator": "moving-hinges", **asdict(self)}

    def evaluate(self, x):
        prev, dp = 0, {0: 0}
        l, r = self.speed
        for i in range(x[self.length]):
            t = self.time.value(x, i)
            y = self.point.value(x, i)
            k = self.mark.value(x, i) - self.mark.minimum if self.mark else 0
            a, b = self.penalty[k]
            dp = {
                j: min(v for u, v in dp.items() if -l * (t - prev) <= j - u <= r * (t - prev))
                + a * max(0, y - j)
                + b * max(0, j - y)
                for j in range(-l * t, r * t + 1)
            }
            prev = t
        return self.scale * min(dp.values())

    def bounded_evaluate(self, x):
        if x[self.length] <= 16 and self.time.value(x, x[self.length] - 1) <= 36:
            return self.evaluate(x)

    def plans(self, s):
        n = s.fields[self.length]["max"]
        k = max(a + b for a, b in self.penalty)
        max_distance = max(-self.point.minimum, self.point.maximum) + sum(self.speed) * self.time.maximum
        if n * k * max_distance * self.scale >= 1 << (30 if s.kind == "int" else 61):
            return
        yield Plan(
            "convex-motion",
            "O(N K log(N K))",
            n * k * (8 + 4 * (n * k).bit_length()),
            n * k,
            s.input_bytes() + 32 * n * k + 65536,
            "int64",
            ("convex hinge costs", "additive interval of displacements"),
        )

    def cpp(self, plan):
        marks = f"{self.mark.cpp()}-({self.mark.minimum})" if self.mark else "0"
        l, r = self.speed
        penalties = ", ".join("{" + str(a) + ", " + str(b) + "}" for a, b in self.penalty)
        return convex_scan(
            self.length,
            f"constexpr int loss[][2]={{{penalties}}};",
            f"""// 時刻の差に応じて左右の折れ点を一括で移動する。
            lo=-{l}LL*{self.time.cpp()};
            hi={r}LL*{self.time.cpp()};
            auto [p,q]=loss[{marks}];
            long long center={self.point.cpp()};""",
            "",
            self.scale,
        )


def infer_motion(s, oracle, seed, log):
    from math import gcd
    from random import Random

    if (
        s.kind not in ("int64", "int")
        or s.shifted
        or len(s.lengths) != 1
        or s.domain.cases
        or len(s.domain.constraints) != 1
        or s.missing is not None
        or s.output.get("modulus_field")
    ):
        return []
    (n,) = s.lengths
    (rule,) = s.domain.constraints
    cols = columns(s, n)
    if (
        rule["kind"] != "increasing"
        or len(cols) not in (2, 3)
        or {n, *(c.array for c in cols)} != s.fields.keys()
        or s.small_bounds(n)[0] != 1
        or not 3 <= s.small_bounds(n)[1] <= 16
    ):
        return []
    t = next((c for c in cols if c.array == rule["array"] and c.attr == rule.get("member", "")), None)
    if not t or t.minimum < 0 or s.small_bounds(ref(t))[0] > 1 or not 5 <= s.small_bounds(ref(t))[1] <= 36:
        return []
    centers = [c for c in cols if s.small_bounds(ref(c))[0] <= -12 and s.small_bounds(ref(c))[1] >= 12]
    if len(centers) != 1:
        return []
    (y,) = centers
    mark = next((c for c in cols if c not in (t, y)), None)
    if mark and (
        mark.maximum - mark.minimum > 6 or s.small_bounds(ref(mark)) != (mark.minimum, mark.maximum)
    ):
        return []
    keys = (t, y, mark) if mark else (t, y)

    def point(rows):
        return {
            n: len(rows),
            **make_rows(keys, [(u, v, k + mark.minimum) if mark else (u, v) for u, v, k in rows]),
        }

    speed = [None, None]
    costs = []
    for k in range(1 + mark.maximum - mark.minimum if mark else 1):
        # Tail slopes determine the penalty. Moving the event by one time
        # unit then exposes the speed separately from the price.
        row = []
        for i, side in enumerate((-1, 1)):

            def ask(time, d, side=side, k=k):
                return oracle.ask(point([(time, side * d, k)]))

            z = ask(1, 12)
            slope = z - ask(1, 11)
            if not 0 <= slope <= 10**6 or not slope and z:
                return []
            if slope:
                v, rem = divmod(z - ask(2, 12), slope)
                if rem or not 0 <= v <= 5 or speed[i] not in (None, v) or z != slope * (12 - v):
                    return []
                speed[i] = v
            row.append(slope)
        costs.append(row[::-1])
    scale = gcd(*(p for row in costs for p in row))
    if not scale or any(sum(row) > scale * 24 for row in costs):
        return []
    model = MovingLoss(
        n, t, y, mark, tuple(v or 0 for v in speed), tuple((a // scale, b // scale) for a, b in costs), scale
    )
    rng = Random(seed)

    def probes():
        for i in range(30):
            times = sorted(rng.sample(range(1, 6), rng.randint(2, min(5, s.small_bounds(n)[1]))))
            yield point([(a, rng.randint(-12, 12), rng.randrange(len(costs))) for a in times])

    return identify(s, oracle, [model], probes(), log)


@dataclass(frozen=True)
class Bottleneck:
    n: str
    key: str
    gap: int
    divisor: int
    offset: int

    def describe(self):
        return {"topology": "ordered anchors", "operator": "minimax span", **asdict(self)}

    def evaluate(self, x):
        a = sorted(x[self.key])
        d = []
        for j, t in enumerate(a[1:]):
            d.append(min((max(d[i], t - a[i]) for i in range(j - self.gap + 1)), default=t - a[0]))
        width = min(max(a[-1] - a[i], v) for i, v in enumerate(d))
        return (width + self.offset) // self.divisor

    def bounded_evaluate(self, x):
        if x[self.n] <= 120:
            return self.evaluate(x)

    def plans(self, s):
        n = s.fields[self.n]["max"]
        e = s.fields[self.key]["element"]
        bound = e["max"] - e["min"]
        if bound >= 1 << 60 or n > 1 << 28:
            return
        yield Plan(
            "span-bottleneck",
            "O(N log N + N log(range))",
            n * (4 * n.bit_length() + 10 * bound.bit_length()),
            2 * n,
            s.input_bytes() + 16 * n + 65536,
            "int64",
            ("ordered coordinates", "fixed minimum separation", "latest eligible anchor dominates"),
        )

    def cpp(self, plan):
        return f"""
        Answer solve(const Input& x){{
            auto a=x.{self.key};
            sort(a.begin(),a.end());
            int n=a.size();
            // 幅を固定すると、間隔の条件を満たす候補のうち最後に到達できた位置だけを参照すればよい。
            vector<bool> reach(n);
            auto feasible=[&](long long width){{
                int last=0;
                for(int i=0;i+1<n;++i){{
                    if(i>={self.gap}&&reach[i-{self.gap}])last=i-{self.gap};
                    reach[i]=1LL*a[i+1]-a[last]<=width;
                    if(reach[i]&&1LL*a.back()-a[i]<=width)return true;
                }}
                return false;
            }};
            long long lo=-1,hi=1LL*a.back()-a.front();
            while(hi-lo>1){{
                long long mid=(lo+hi)/2;
                if(feasible(mid))hi=mid;
                else lo=mid;
            }}
            return (hi+{self.offset})/{self.divisor};
        }}"""


def infer_bottleneck(s, oracle, seed, log):
    from random import Random

    if s.kind != "int64" or s.missing is not None or not (layout := s.integer_sequence()):
        return []
    n, key, _ = layout
    lo, hi = s.small_bounds(n)
    a, b = s.small_bounds(key + "[$i]")
    if s.fields[n]["min"] != 2 or lo != 2 or not 6 <= hi <= 10 or b - a < 12:
        return []

    def point(t):
        return {n: len(t), key: [a + v for v in t]}

    if oracle.ask(point([0, 0])) != 0:
        return []
    y = oracle.ask(point([0, 12]))
    if y not in (3, 4, 6, 12):
        return []
    d = 12 // y
    models = [Bottleneck(n, key, g, d, t) for g in range(1, 4) for t in range(d)]
    tests = [point([0, i]) for i in range(1, 6)]
    tests.extend(point(list(range(i))) for i in range(3, 7))
    rng = Random(seed)
    tests.extend(point(rng.choices(range(13), k=rng.randint(3, 6))) for _ in range(40))
    return identify(s, oracle, models, tests, log)


@dataclass(frozen=True)
class ConvexPath:
    length: str
    point: Column
    parameters: tuple
    move: tuple
    loss: tuple
    start: bool
    end: bool
    greatest: bool

    def describe(self):
        return dict(topology="convex scan", operator="weighted path with traceback", **asdict(self))

    def evaluate(self, x):
        values = [self.point.value(x, i) for i in range(x[self.length])]
        a, b = (
            sum(w * v for w, v in zip(weights, (1, *(x[p] for p in self.parameters)), strict=True))
            for weights in (self.move, self.loss)
        )
        # Every extremal solution can be chosen among the input breakpoints.
        sign = -1 if self.greatest else 1
        sites = {0, *(sign * v for v in values)}
        dp = {j: (a * abs(j) if self.start else 0, ()) for j in sites}
        for v in values:
            dp = {
                j: min(
                    (cost + a * abs(i - j) + b * abs(sign * v - j), path + (j,))
                    for i, (cost, path) in dp.items()
                )
                for j in sites
            }
        ans, path = min((cost + (a * abs(i) if self.end else 0), path) for i, (cost, path) in dp.items())
        return [ans, *(sign * j for j in path)]

    def bounded_evaluate(self, x):
        if x[self.length] <= 32:
            return self.evaluate(x)

    def plans(self, s):
        n = s.fields[self.length]["max"]
        h = max(abs(self.point.minimum), abs(self.point.maximum))
        prices = [1, *(s.fields[k]["max"] for k in self.parameters)]
        a, b = (sum(w * v for w, v in zip(c, prices, strict=True)) for c in (self.move, self.loss))
        if max(h, a + b) >= 1 << 60 or 2 * (n + 1) * h * (a + b) >= 1 << 62:
            return
        yield Plan(
            "convex-path",
            "O(N log(N+1))",
            12 * n * (n.bit_length() + 2),
            6 * n + 4,
            s.input_bytes() + 160 * (n + 2) + 65536,
            "int64",
            ("linear nonnegative rates", "absolute deviation at each site", "lexicographic extreme"),
        )

    def cpp(self, plan):
        from linear_fit import linear_cpp

        terms = ["1", *("x." + k for k in self.parameters)]
        negate = "-" if self.greatest else ""
        start = (
            "slope[0]=2*move;"
            if self.start
            else f"""
            slope[{min(0, -self.point.maximum if self.greatest else self.point.minimum)}LL]+=move;
            slope[{max(0, -self.point.minimum if self.greatest else self.point.maximum)}LL]+=move;
        """
        )
        anchor = (
            "long long y=0;"
            if self.end
            else """
            // 最小値をとる区間の左端を選ぶ。
            long long y=0,rank=move;
            for(auto [v,w]:slope)if((rank-=w)<=0){y=v;break;}
        """
        )
        return f"""
        Answer solve(const Input& x){{
            const int n=x.{self.length};
            long long move={linear_cpp(self.move, terms)}, loss={linear_cpp(self.loss, terms)};
            // 費用関数の傾きが変わる位置と変化量を記録する。
            map<long long,long long> slope;
            {start}
            vector<pair<long long,long long>> bounds(n);
            auto trim=[&](bool left){{
                long long rem=loss,last=0;
                while(rem){{
                    auto it=left?slope.begin():prev(slope.end());
                    last=it->first;
                    long long take=min(rem,it->second);
                    rem-=take;
                    it->second-=take;
                    if(!it->second)slope.erase(it);
                }}
                return last;
            }};
            for(int i=0;i<n;++i){{
                // ずれの費用を加え、傾きの絶対値を移動単価以下に制限する。
                slope[{negate}1LL*{self.point.cpp()}]+=2*loss;
                long long lo=trim(true);
                trim(false);
                bounds[i]={{lo,slope.rbegin()->first}};
            }}
            {anchor}
            // 次の位置を各段階の区間に収めながら、最適な経路を逆向きに復元する。
            Answer ans(n+1);
            for(int i=n-1;i>=0;--i){{
                y=clamp(y,bounds[i].first,bounds[i].second);
                ans[i+1]={negate}y;
            }}
            for(int i=0;i<n;++i){{
                ans[0]+=loss*abs(ans[i+1]-{self.point.cpp()});
                if(i)ans[0]+=move*abs(ans[i+1]-ans[i]);
            }}
            {"ans[0]+=move*abs(ans[1]);" if self.start else ""}
            {"ans[0]+=move*abs(ans[n]);" if self.end else ""}
            return ans;
        }}"""


def infer_convex_path(s, oracle, seed, log):
    from itertools import pairwise
    from random import Random

    from identify import valid_probe
    from linear_fit import fit_integer

    if (
        s.kind != "vector"
        or s.output.get("offset") != 1
        or s.output.get("modulus")
        or s.output.get("modulus_field")
        or s.domain.constraints
        or len(s.lengths) != 1
        or s.labels
    ):
        return []
    n = s.output["length"]
    cols = columns(s, n)
    if len(cols) != 1 or n not in s.lengths or set(s.output) - {"type", "offset", "length", "line"}:
        return []
    point = cols[0]
    keys = tuple(k for k in s.fields if k not in (point.array, n))
    if (
        s.fields[point.array].get("offset")
        or s.fields[point.array].get("scale")
        or s.fields[point.array].get("power_of_two")
        or len(keys) > 3
        or any(s.fields[k]["type"] not in ("int", "int64") or s.fields[k]["min"] < 1 for k in keys)
        or not 3 <= s.small_bounds(n)[1] <= 16
    ):
        return []
    lo, hi = s.small_bounds(ref(point))
    rng = Random(seed)

    def examples():
        for j in range(18):
            yield s.draw(rng, j)
        for seq in ((lo, hi, lo), (hi, lo, hi), (0, hi, 0), (lo, 0, 0), (hi, hi, hi)):
            for values in product((1, 2, 3), repeat=len(keys)):
                x = {
                    n: len(seq),
                    **make_rows(cols, [(v,) for v in seq]),
                    **dict(zip(keys, values, strict=True)),
                }
                if valid_probe(s, x):
                    yield x

    # A returned path gives an equation for the objective without knowing
    # the states of the minimizing algorithm. Separate the endpoint policies.
    rows = {flags: [] for flags in product((False, True), repeat=2)}
    for j, x in enumerate(examples()):
        cost, *path = oracle.ask(x)
        if cost < 0 or len(path) != x[n]:
            return []
        movement = sum(abs(a - b) for a, b in pairwise(path))
        loss = sum(abs(y - point.value(x, i)) for i, y in enumerate(path))
        for (left, right), data in rows.items():
            distance = movement + left * abs(path[0]) + right * abs(path[-1])
            data.append(([t * v for t in (distance, loss) for v in (1, *(x[k] for k in keys))], cost))
        if j == 29:
            break
    candidates = []
    width = 1 + len(keys)
    for (left, right), data in rows.items():
        params = fit_integer(data, unique=True)
        if params and min(params) >= 0 and any(params[:width]) and any(params[width:]):
            for greatest in (False, True):
                candidates.append(
                    ConvexPath(
                        n, point, keys, tuple(params[:width]), tuple(params[width:]), left, right, greatest
                    )
                )
    if not candidates:
        return []
    return identify(s, oracle, candidates, examples(), log, audit=24)
