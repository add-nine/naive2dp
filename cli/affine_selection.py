"""Identify repeated affine actions and reduce selection to ordered subsequences."""

from dataclasses import asdict, dataclass
from fractions import Fraction
from itertools import pairwise, product

from choices import ref
from identify import identify
from indexed import Plan
from linear_fit import fit_integer, linear_cpp
from state_summary import samples


def select(items, initial, k, maximum, apply=lambda t, v: t[0] * v + t[1]):
    """The best accumulator for a given length dominates all other prefixes."""
    best = [initial]
    op = max if maximum else min
    for item in items:
        top = min(len(best), k)
        for i in range(top, 0, -1):
            v = apply(item, best[i - 1])
            if i == len(best):
                best.append(v)
            else:
                best[i] = op(v, best[i])
    return best


def scan_cpp(k, initial, maximum, *, binding="auto [a,b]", step="dp[j-1]*a+b"):
    opt = "max" if maximum else "min"
    return f"""
        vector<V> dp({k}+1);
        dp[0]={initial};
        int used=0;
        // 同じ要素を二度選ばないよう、選択数の大きい順に更新する。
        for({binding}:items){{
            used=min(used+1,{k}+1);
            for(int j=min(used,{k});j>=1;--j){{
                V y={step};
                dp[j]=j==used?y:{opt}(dp[j],y);
            }}
        }}
    """


@dataclass(frozen=True)
class Composition:
    layout: object
    start: int
    slope: tuple
    intercept: tuple
    sorted: bool
    high: bool

    def describe(self):
        return {"topology": "affine actions", **asdict(self)}

    def evaluate(self, x):
        def value(i, weights):
            return weights[0] + sum(w * c.value(x, i) for w, c in zip(weights[1:], self.layout.fields))

        items = [(value(i, self.slope), value(i, self.intercept)) for i in range(x[self.layout.length])]
        k = x[self.layout.parameters[0]]
        if self.sorted:
            # This ratio is independent of the input accumulator. The
            # identity commutes with every action and goes at one end.
            items.sort(key=lambda t: Fraction(t[0] - 1, t[1]) if t[1] else 2**100, reverse=not self.high)
        return select(items, self.start, k, self.high)[k]

    def plans(self, s):
        size = s.fields[self.layout.length]["max"]
        k = s.fields[self.layout.parameters[0]]["max"]
        if k > 128 or abs(self.start) >= 2**60:
            return
        bounds = []
        for coeff, min_value in ((self.slope, 1), (self.intercept, 0)):
            lo = hi = coeff[0]
            bound = abs(coeff[0])
            for c, w in zip(self.layout.fields, coeff[1:]):
                x, y = w * c.minimum, w * c.maximum
                lo += min(x, y)
                hi += max(x, y)
                bound += max(abs(x), abs(y), abs(w))
            if lo < min_value or bound >= 2**62:
                return
            bounds.append(hi)
        y = abs(self.start)
        for _ in range(k):
            y = bounds[0] * y + bounds[1]
            if y >= 2**63:
                return
        yield Plan(
            "affine-order" if self.sorted else "affine-pick",
            "O(N log N + NK)" if self.sorted else "O(NK)",
            size * (5 * k + 4 * len(self.layout.fields) + (3 * size.bit_length() if self.sorted else 0)),
            2 * size + k + 1,
            s.input_bytes() + 16 * size + 8 * k + 65536,
        )

    def cpp(self, plan):
        terms = ["1"] + [f"(1LL*{c.cpp()})" for c in self.layout.fields]
        order = ""
        if self.sorted:
            rel = ">" if self.high else "<"
            order = f"""
                // 隣り合う 2 操作を入れ替えた差は、直前の値によらない。
                sort(items.begin(),items.end(),[](auto x,auto y){{
                    auto [a,b]=x;
                    auto [c,d]=y;
                    if(!b || !d)return b{rel}d;
                    return (__int128)b*(c-1){rel}(__int128)d*(a-1);
                }});"""
        return f"""
        Answer solve(const Input& x){{
            using V=long long;
            const int n=x.{self.layout.length},k=x.{self.layout.parameters[0]};
            vector<pair<V,V>> items;
            items.reserve(n);
            for(int i=0;i<n;++i)items.emplace_back({linear_cpp(self.slope, terms)},{linear_cpp(self.intercept, terms)});
            {order}
            {scan_cpp("k", self.start, self.high)}
            return dp[k];
        }}"""


def infer_composition(s, oracle, layout, log):
    k = layout.parameters[0]
    if (
        s.kind != "int64"
        or s.fields[k]["min"] < 1
        or s.fields[k]["max"] > 128
        or {"kind": "bound", "left": k, "right": layout.length} not in s.domain.constraints
    ):
        return []
    lows, highs = zip(*(s.small_bounds(ref(c)) for c in layout.fields))
    center = tuple((a + min(b, a + 4)) // 2 for a, b in zip(lows, highs))
    if any(x == b for x, b in zip(center, highs)):
        return []
    slopes = []
    offsets = []
    initial = set()
    for j in range(-1, len(center)):
        row = tuple(v + (i == j) for i, v in enumerate(center))
        # All choices coincide for a forced selection of identical rows.
        # The ratio of successive increments gives the multiplier.
        y, z, w = (oracle.ask(layout.point({k: t}, [row] * t)) for t in (1, 2, 3))
        if y == z or (w - z) % (z - y):
            return []
        a = (w - z) // (z - y)
        b = z - a * y
        if a < 1 or b < 0 or (y - b) % a:
            return []
        initial.add((y - b) // a)
        if len(initial) > 1:
            return []
        slopes.append(((1, *row), a))
        offsets.append(((1, *row), b))
    a = fit_integer(slopes, unique=True)
    b = fit_integer(offsets, unique=True)
    if not a or not b or not any(a[1:]):
        return []
    start = initial.pop()
    pool = [
        Composition(layout, start, tuple(a), tuple(b), sort, high)
        for sort, high in product((False, True), repeat=2)
    ]
    pool = [m for m in pool if any(m.plans(s))]

    def probes():
        for i in range(len(center)):
            q = tuple(v + int(i == j) for j, v in enumerate(center))
            for rows in ([q, center], [center, q]):
                yield layout.point({k: 2}, rows)
                yield layout.point({k: 1}, rows)
        yield from samples(s, 17821)

    return identify(s, oracle, pool, probes(), log)


def rational(y):
    t = Fraction(y).limit_denominator(10000)
    return t if abs(t - y) <= 1e-10 and abs(t.numerator) < 10**10 else None


def ratio(x):
    return f"({x.numerator}.0L/{x.denominator})"


@dataclass(frozen=True)
class Discount:
    column: str
    decay: Fraction
    bias: Fraction
    price: Fraction
    exponent: int
    high: bool

    def describe(self):
        return {
            "topology": "normalized affine selection",
            **{k: str(v) if isinstance(v, Fraction) else v for k, v in asdict(self).items()},
        }

    def evaluate(self, x):
        rate = float(self.decay)
        items = [(rate, v) for v in x[self.column]]
        values = select(items, 0, len(items), self.high)
        weight = 0
        out = []
        for i, total in enumerate(values[1:], 1):
            weight = rate * weight + 1
            out.append(total / weight + float(self.bias) + float(self.price) * i ** (self.exponent / 2))
        return (max if self.high else min)(out)

    def bounded_evaluate(self, x):
        if len(x[self.column]) <= 128:
            return self.evaluate(x)

    def plans(self, s):
        n = s.fields[s.fields[self.column]["length"]]["max"]
        yield Plan(
            "normalized-selection",
            "O(N²)",
            3 * n * n,
            3 * n + 1,
            s.input_bytes() + 48 * n + 65536,
            "real",
            ("nonnegative discount and a length-dependent adjustment",),
        )

    def cpp(self, plan):
        factor = {-2: "(1.0L/j)", -1: "(1.0L/sqrtl(j))", 1: "sqrtl(j)", 2: "j"}[self.exponent]
        return f"""
        Answer solve(const Input& x){{
            using V=long double;
            const int n=x.{self.column}.size();
            constexpr V rate={ratio(self.decay)};
            vector<pair<V,V>> items;
            items.reserve(n);
            for(auto v:x.{self.column})items.emplace_back(rate,v);
            {scan_cpp("n", "0", self.high)}
            // 選択数ごとに重みの総和で割り、個数に応じた補正を加える。
            V ans=0,weight=0;
            for(int j=1;j<=n;++j){{
                weight=weight*rate+1;
                V score=dp[j]/weight+{ratio(self.bias)}+{ratio(self.price)}*{factor};
                ans=j==1?score:{"max" if self.high else "min"}(ans,score);
            }}
            return ans;
        }}"""


def infer_discount(s, oracle, seed, log):
    if s.kind != "real" or s.shifted or s.domain.constraints or s.domain.cases:
        return []
    if matches := infer_mixtures(s, oracle, seed, log):
        return matches
    if len(s.fields) != 2:
        return []
    for key, t in s.fields.items():
        if t["type"] != "array" or t["element"]["type"] not in ("int", "int64"):
            continue
        n = t["length"]
        lo, hi = s.small_bounds(key + "[$i]")
        if (
            s.small_bounds(n)[0] != 1
            or s.small_bounds(n)[1] < 5
            or hi - lo < 2
            or max(abs(lo), abs(hi)) > 10**7
        ):
            return []

        def ask(a, n=n, key=key):
            return oracle.ask({n: len(a), key: a})

        u = lo + 1
        if not s.same(ask([u]) + 1, ask([u + 1])):
            return []
        # On a uniform sequence, improvement at every length forces the
        # complete sequence. Two one-site perturbations reveal the weights.
        y = [ask([u] * j) - u for j in range(1, 6)]
        if s.same(y[0], y[1]):
            return []
        high = y[1] > y[0]
        if not all((b > a) == high and b != a for a, b in pairwise(y)):
            return []
        a = ask([u + 1, u]) - u - y[1]
        b = ask([u, u + 1]) - u - y[1]
        if min(a, b) <= 0 or not s.same(a + b, 1):
            return []
        decay = rational(a / b)
        if not decay or decay > 1:
            return []
        pool = []
        for exponent in (-2, -1, 1, 2):
            price = rational((y[1] - y[0]) / (2 ** (exponent / 2) - 1))
            if not price:
                continue
            bias = rational(y[0] - float(price))
            if bias is not None:
                pool.append(Discount(key, decay, bias, price, exponent, high))
        return identify(s, oracle, pool, samples(s, seed), log)
    return []


@dataclass(frozen=True)
class WordSelection:
    field: str
    count: str
    high: bool
    order: str

    def describe(self):
        return dict(topology="monotone actions", operator="prepend", **asdict(self))

    def evaluate(self, x):
        from functools import cmp_to_key

        items = x[self.field]
        if self.order == "exchange":

            def compare(a, b):
                return (a + b > b + a) - (a + b < b + a)

            items = sorted(items, key=cmp_to_key(compare), reverse=not self.high)
        elif self.order == "forward":
            items = items[::-1]
        k = x[self.count]
        return select(items, "", k, self.high, lambda u, v: u + v)[k]

    def bounded_evaluate(self, x):
        if len(x[self.field]) <= 30:
            return self.evaluate(x)

    def plans(self, s):
        t = s.fields[self.field]
        n = s.fields[t["length"]]["max"]
        w = t["element"]["max_size"]
        k = s.fields[self.count]["max"]
        yield Plan(
            "lexicographic-selection",
            "O(N B (log N + K²))",
            n * w * (6 * n.bit_length() + 4 * k * k),
            k + 1,
            s.input_bytes() + 65536 + 4 * w * (n + k * k + 4) + 128 * (n + k),
            "string",
            ("common prefix preserves order", "nonempty words"),
        )

    def cpp(self, plan):
        order = ""
        if self.order == "exchange":
            order = f"""
                // 2 語を連結した順序を比べ、後ろの語から順に処理する。
                sort(items.begin(),items.end(),[](const auto& a,const auto& b){{
                    return a+b{"<" if self.high else ">"}b+a;
                }});"""
        elif self.order == "forward":
            order = "reverse(items.begin(),items.end());"
        return f"""Answer solve(const Input& x){{
            using V=string;
            int k=x.{self.count};
            auto items=x.{self.field};
            {order}
            {scan_cpp("k", "V()", self.high, binding="const auto& word", step="word+dp[j-1]")}
            return dp[k];
        }}"""


def word_selection(s, oracle, log):
    if s.domain.cases or s.shifted or len(s.fields) != 3 or len(s.lengths) != 1:
        return []
    n = next(iter(s.lengths))
    f = next((k for k, t in s.fields.items() if t["type"] == "array"), None)
    if f is None:
        return []
    (k,) = s.fields.keys() - {n, f}
    e = s.fields[f]["element"]
    if (
        s.domain.constraints != [{"kind": "bound", "left": k, "right": n}]
        or e["type"] != "word"
        or len(e["alphabet"]) < 2
        or "total" in e
        or s.fields[k]["type"] != "int"
        or s.fields[k]["min"] != 1
        or s.small_bounds(k)[0] != 1
        or s.small_bounds(k)[1] < 3
        or s.small_bounds(n)[0] > 3
        or not 4 <= s.small_bounds(n)[1] <= 10
    ):
        return []
    lo, hi = s.word_bounds(e, False)
    if lo != 1 or hi < 2:
        return []
    a, b = e["alphabet"][:2]

    def probes():
        for seq in (
            (a, b, a + b),
            (b, a, a + b),
            (b + a, b, a),
            (a + b, b + a, b),
            (b, a, a + b, b + a),
            (a + a, a, b, b + a),
        ):
            for count in (1, 2, 3):
                yield {n: len(seq), f: list(seq), k: count}

    models = [
        WordSelection(f, k, opt, order)
        for opt, order in product((False, True), ("forward", "reverse", "exchange"))
    ]
    return identify(s, oracle, models, probes(), log)


@dataclass(frozen=True)
class Mixture:
    """Optimize the larger or smaller coordinate of a normalized convex combination."""

    length: str
    coords: tuple
    scale: object
    upper: bool
    reciprocal: bool
    blend: bool

    def describe(self):
        return {"topology": "convex envelope", "operator": "two coordinates", **asdict(self)}

    def evaluate(self, x):
        op, limit = (max, min) if self.upper else (min, max)
        points = []
        for i in range(x[self.length]):
            unit = self.scale.value(x, i) if self.scale else 1
            points.append(tuple(Fraction(t.value(x, i), unit) for t in self.coords))
        best = op(limit(p) for p in points)
        if self.blend:
            for a, b in points:
                for u, v in points:
                    if a > b and u < v:
                        best = op(best, (a * v - b * u) / (a - b + v - u))
        return float(1 / best if self.reciprocal else best)

    def plans(self, s):
        n = s.fields[self.length]["max"]
        h = max(c.maximum for c in self.coords)
        scale = self.scale.maximum if self.scale else 1
        if 6 * h * h * scale >= 1 << 126 or n >= 1 << 27 or s.tolerances[1] < 1e-13:
            return
        yield Plan(
            "mixture-hull",
            "O(N log N)",
            n * (14 * n.bit_length() + 48),
            6 * n,
            s.input_bytes() + 65536 + 112 * n,
            "int128 + long double",
            (
                "positive homogeneous coordinates",
                "unrestricted proportions" if self.blend else "single point",
            ),
        )

    def cpp(self, plan):
        a, b = (c.cpp() for c in self.coords)
        c = self.scale.cpp() if self.scale else "1"
        combine = "max" if self.upper else "min"
        bound = "min" if self.upper else "max"
        hull = ""
        if self.blend:
            hull = f"""
            // 座標を分数のまま比較し、最適値を与え得る側の凸包を作る。
            sort(points.begin(),points.end(),[](Point p,Point q){{
                if(p.a*q.c!=q.a*p.c)return p.a*q.c<q.a*p.c;
                return p.b*q.c<q.b*p.c;
            }});
            vector<Point> hull;
            auto turn=[](Point p,Point q,Point r){{
                return p.a*(q.b*r.c-q.c*r.b)-p.b*(q.a*r.c-q.c*r.a)+p.c*(q.a*r.b-q.b*r.a);
            }};
            for(auto r:points){{
                while(hull.size()>=2&&turn(hull[hull.size()-2],hull.back(),r){">=" if self.upper else "<="}0)
                    hull.pop_back();
                hull.push_back(r);
            }}
            // 辺の内部で最適になるのは二つの座標が等しくなる点だけ。
            for(int i=1;i<ssize(hull);++i){{
                auto p=hull[i-1],q=hull[i];
                if(p.a>p.b)swap(p,q);
                if(p.a>=p.b||q.a<=q.b)continue;
                auto u=q.a-q.b,v=p.b-p.a;
                best={combine}(best,(long double)(p.a*u+q.a*v)/(p.c*u+q.c*v));
            }}
            """
        return f"""Answer solve(const Input& x){{
            struct Point{{__int128 a,b,c;}};
            vector<Point> points;
            points.reserve(x.{self.length});
            for(int i=0;i<x.{self.length};++i)points.push_back({{{a},{b},{c}}});
            long double best={"0" if self.upper else "LDBL_MAX"};
            for(auto p:points)best={combine}(best,(long double){bound}(p.a,p.b)/p.c);
            {hull}
            return {"1/best" if self.reciprocal else "best"};
        }}"""


def infer_mixtures(s, oracle, seed, log):
    from itertools import combinations

    from choices import columns, make_rows

    cols = columns(s)
    if len(cols) not in (2, 3) or min(c.minimum for c in cols) < 1:
        return []
    n = next(iter(s.lengths))
    if (
        s.fields.keys() != {n, *(c.array for c in cols)}
        or s.small_bounds(n)[0] != 1
        or not 3 <= s.small_bounds(n)[1] <= 50
    ):
        return []
    lo = max(s.small_bounds(ref(c))[0] for c in cols)
    hi = min(s.small_bounds(ref(c))[1] for c in cols)
    if hi - lo < 4:
        return []
    models = []
    for pair in combinations(cols, 2):
        unit = next((c for c in cols if c not in pair), None)
        for upper, inv, blend in product((False, True), repeat=3):
            models.append(Mixture(n, pair, unit, upper, inv, blend))

    def probes():
        # Change one coordinate at a time. Opposing bottlenecks reveal
        # whether interpolation between rows can improve the objective.
        mid = (hi + lo) // 2
        for k in range(len(cols)):
            for v in (lo, hi):
                row = [mid] * len(cols)
                row[k] = v
                yield {n: 1, **make_rows(cols, [row])}
        for i, j in combinations(range(len(cols)), 2):
            for value in (hi, hi - (hi - lo) // 4):
                a, b = [mid] * len(cols), [mid] * len(cols)
                a[i], a[j] = lo, hi
                b[i], b[j] = value, lo
                yield {n: 2, **make_rows(cols, [a, b])}
        yield from samples(s, seed)

    return identify(s, oracle, models, probes(), log)
