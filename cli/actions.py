"""Infer a scalar action from batches, then accelerate the composition of its pieces."""

from dataclasses import asdict, dataclass
from itertools import product
from random import Random

from identify import identify
from indexed import Plan
from linear_fit import fit_integer, linear_cpp


def dot(a, b):
    return sum(x * y for x, y in zip(a, b, strict=True))


@dataclass(frozen=True)
class Band:
    events: str
    queries: str
    keys: tuple
    lower: str
    upper: str
    inside: tuple
    outside: tuple
    reverse: bool

    def describe(self):
        return {"topology": "piecewise translation", **asdict(self)}

    def evaluate(self, x):
        values = x[self.queries][:]
        for r in x[self.events][:: -1 if self.reverse else 1]:
            a, b = r.get(self.lower, 0), r[self.upper]
            u, v = (dot(coeff, [1, *(r[k] for k in self.keys)]) for coeff in (self.inside, self.outside))
            values = [max(0, t + (u if a <= t <= b else v)) for t in values]
        return values

    def bounds(self, s):
        data = s.fields[self.events]["element"]["fields"]
        hi = [1, *(data[k]["max"] for k in self.keys)]
        lo = [1, *(data[k]["min"] for k in self.keys)]

        def upper(co):
            return sum(c * (h if c >= 0 else l) for c, l, h in zip(co, lo, hi, strict=True))

        delta = [a - b for a, b in zip(self.inside, self.outside, strict=True)]
        ordered = upper(delta) <= 1 and (not self.lower or upper([-t for t in delta]) <= 1)
        # Outside the band, a nonpositive translation is independent of the current value.
        cap = data[self.upper]["max"] + max(0, upper(self.inside))
        scale = max(dot(list(map(abs, c)), hi) for c in (self.inside, self.outside))
        return ordered, cap if upper(self.outside) <= 0 else None, scale

    def plans(self, s):
        n, q = (s.fields[s.fields[k]["length"]]["max"] for k in (self.events, self.queries))
        ordered, cap, scale = self.bounds(s)
        if n * scale + s.fields[self.queries]["element"]["max"] >= 2**61:
            return
        if ordered:
            yield Plan(
                "ordered-actions",
                "O((N+Q) log Q)",
                (n * 28 + q * 6) * q.bit_length(),
                10 * q,
                192 * q + 65536,
            )
        if cap is not None and cap < 2**30:
            width = cap + 1
            yield Plan(
                "bounded-actions",
                "O(NB + Q log N)",
                n * (10 * width + 8) + q * (n.bit_length() + 9),
                2 * width + 4 * n + 3 * q,
                8 * width + 48 * (n + q) + 65536,
            )

    def cpp(self, plan):
        terms = ("1", *(f"(long long)e.{key}" for key in self.keys))
        pre = f"""
            const int n=x.{self.events}.size(), q=x.{self.queries}.size();
            Answer ans(q);
            auto event=[&](int i)->const auto&{{return x.{self.events}[{"n-1-i" if self.reverse else "i"}];}};
            auto inside=[](const auto& e){{return {linear_cpp(self.inside, terms)};}};
            auto outside=[](const auto& e){{return {linear_cpp(self.outside, terms)};}};
        """
        low = f"e.{self.lower}" if self.lower else "0"
        high = f"e.{self.upper}"
        if plan.schedule == "ordered-actions":
            return f"""#include <atcoder/lazysegtree>
            using V=long long;
            struct Change{{ V shift,floor; }};
            V combine(V a,V b){{return max(a,b);}}
            V empty_value(){{return LLONG_MIN;}}
            V apply_change(Change f,V x){{return x==LLONG_MIN?x:max(f.floor,x+f.shift);}}
            Change compose(Change f,Change g){{return {{f.shift+g.shift,apply_change(f,g.floor)}};}}
            Change identity_change(){{return {{0,LLONG_MIN}};}}
            Answer solve(const Input& x){{
                {pre}
                // 操作後も順位が逆転しないので、初期値の昇順に並べる。
                vector<int> order(q);
                iota(order.begin(),order.end(),0);
                const auto& initial=x.{self.queries};
                sort(order.begin(),order.end(),[&](int i,int j){{return initial[i]<initial[j];}});
                vector<V> values;
                for(int j:order)values.push_back(initial[j]);
                atcoder::lazy_segtree<V,combine,empty_value,Change,apply_change,compose,identity_change> tree(values);
                for(int i=0;i<n;++i){{
                    const auto& e=event(i);
                    // 更新前に両端を確定し、同じ規則に従う範囲を一括で動かす。
                    int l=tree.max_right(0,[&](V v){{return v<{low};}});
                    int r=tree.max_right(0,[&](V v){{return v<={high};}});
                    r=max(l,r);
                    tree.apply(0,l,Change{{outside(e),0}});
                    tree.apply(l,r,Change{{inside(e),0}});
                    tree.apply(r,q,Change{{outside(e),0}});
                }}
                for(int j=0;j<q;++j)ans[order[j]]=tree.get(j);
                return ans;
            }}"""
        # Use the actual thresholds to shrink the working set when possible.
        return f"""
        Answer solve(const Input& x){{
            {pre}
            long long cap=0;
            vector<long long> loss(n+1);
            for(int i=0;i<n;++i){{
                const auto& e=event(i);
                cap=max(cap,{high}+max(0LL,inside(e)));
                loss[i+1]=loss[i]-outside(e);
            }}
            // 上限を超えている間は減少量が一定なので、範囲に入る時点を二分探索する。
            vector<vector<pair<int,int>>> at(n+1);
            for(int j=0;j<q;++j){{
                long long t=x.{self.queries}[j];
                int i=lower_bound(loss.begin(),loss.end(),t-cap)-loss.begin();
                if(i>n)ans[j]=t-loss[n];
                else at[i].emplace_back(j,max(0LL,t-loss[i]));
            }}
            // 残りの操作の合成を末尾から作り、該当する問い合わせにその場で答える。
            vector<int> f(cap+1),g(cap+1);
            iota(f.begin(),f.end(),0);
            for(int i=n;i>=0;--i){{
                for(auto [j,t]:at[i])ans[j]=f[t];
                if(!i)break;
                const auto& e=event(i-1);
                for(int t=0;t<=cap;++t){{
                    auto step={low}<=t && t<={high}?inside(e):outside(e);
                    g[t]=f[max(0LL,t+step)];
                }}
                f.swap(g);
            }}
            return ans;
        }}"""


def infer_actions(s, oracle, seed, log):
    if s.kind != "vector" or s.output.get("modulus") or len(s.fields) != 4 or s.shifted:
        return []
    arrays = {v["length"]: k for k, v in s.fields.items() if v["type"] == "array"}
    q = s.output["length"]
    if len(arrays) != 2 or q not in arrays or not set(arrays) <= s.fields.keys():
        return []
    (n,) = arrays.keys() - {q}
    a, b = arrays[n], arrays[q]
    query = s.fields[b]["element"]
    fields = s.fields[a]["element"].get("fields", {})
    if (
        len(fields) > 4
        or query["type"] != "int"
        or query["min"] < 0
        or any(t["type"] != "int" or t["min"] < 0 for t in fields.values())
        or any(
            s.fields[k]["type"] != "int"
            or s.fields[k]["min"] < 1
            or s.fields[k]["max"] >= 2**30
            or s.small_bounds(k)[0] != 1
            or not 4 <= s.small_bounds(k)[1] <= 64
            for k in (n, q)
        )
    ):
        return []
    keys = tuple(fields)
    rng = Random(seed + 8017)

    def obj(events, points):
        return {n: len(events), q: len(points), a: events, b: points}

    if s.fields[a]["element"]["type"] == "int":
        return ranked_lines(s, oracle, log, obj, a, b, rng)
    if not fields:
        return []
    bounds = [s.small_bounds(f"{a}[$i].{k}") for k in keys]
    lo, hi = s.small_bounds(b + "[$i]")
    width = s.small_bounds(q)[1]
    rows = []
    # Batch both sides of potential breakpoints in a single oracle call.
    for _ in range(130):
        t = tuple(rng.randint(l, min(h, l + 7)) for l, h in bounds)
        event = dict(zip(keys, t, strict=True))
        if event in rows:
            continue
        if s.domain.legal(obj([event], [lo])):
            rows.append(event)
        if len(rows) >= 20:
            break
    if len(rows) < 6:
        return []
    samples = []
    for r in rows:
        points = list(
            dict.fromkeys(
                [lo, min(hi, lo + 10), *(v + d for d in (0, 1, -1) for v in r.values() if lo <= v + d <= hi)]
            )
        )[:width]
        x = obj([r], points)
        if not s.within_small(x) or not s.domain.legal(x):
            return []
        z = oracle.ask(x)
        if any(y < 0 for y in z):
            return []
        samples.extend((r, i, y) for i, y in zip(points, z, strict=True))
    models = []
    for left, right in product(("", *keys), keys):
        if left == right:
            continue
        group = ([], [])
        for r, i, y in samples:
            if y > 0:
                group[int(r.get(left, 0) <= i <= r[right])].append(((1, *r.values()), y - i))
        outside, inside = (fit_integer(g, unique=True) for g in group)
        if not inside or not outside or inside == outside:
            continue
        for reverse in (False, True):
            m = Band(a, b, keys, left, right, inside, outside, reverse)
            if any(m.plans(s)):
                models.append(m)

    def probes():
        for i in range(30):
            events = rng.choices(rows, k=2 + i % 3)
            points = [rng.randint(lo, min(lo + 10, hi)) for _ in range(width)]
            x = obj(events, points)
            if s.within_small(x) and s.domain.legal(x):
                yield x

    return identify(s, oracle, models, probes(), log) if models else []


def tensor(v, r, t):
    return (1, v, r, v * r, t, v * t, t * r, v * t * r)


@dataclass(frozen=True)
class RankedLines:
    values: str
    queries: str
    coeff: tuple
    descending: bool
    maximum: bool

    def describe(self):
        return {"topology": "ranked lines", **asdict(self)}

    def evaluate(self, x):
        rank = {}
        for i, v in enumerate(sorted(x[self.values], reverse=self.descending), 1):
            rank[v] = i
        op = max if self.maximum else min
        return [op(dot(self.coeff, tensor(v, r, t)) for v, r in rank.items()) for t in x[self.queries]]

    def plans(self, s):
        n, q = (s.fields[s.fields[k]["length"]]["max"] for k in (self.values, self.queries))
        v, t = (
            max(abs(s.fields[k]["element"][z]) for z in ("min", "max")) for k in (self.values, self.queries)
        )
        # Hull orientation multiplies an intercept difference by a slope difference.
        bounds = tensor(v, n, max(1, t))
        if dot(list(map(abs, self.coeff)), bounds) >= 2**60:
            return
        yield Plan(
            "ranked-lines",
            "O(N log N + Q log Q)",
            6 * (n * n.bit_length() + q * q.bit_length()) + 20 * (n + q),
            4 * n + 2 * q,
            100 * n + 20 * q + 65536,
        )

    def cpp(self, plan):
        from pathlib import Path

        hull = Path(__file__).with_name("monotone_hull.cpp.in").read_text()
        sign = -1 if self.maximum else 1

        def part(row):
            return linear_cpp([sign * t for t in row], ("1", "v", "r", "(v*r)"))

        return f"""
        Answer solve(const Input& x){{
            {hull}
            auto values=x.{self.values};
            const auto& points=x.{self.queries};
            const int n=values.size(),q=points.size();
            // 同じ値は最後の順位にまとめ、問い合わせの値に関する直線を作る。
            sort(values.begin(),values.end(),{"greater" if self.descending else "less"}<>());
            vector<Line> lines;
            for(int i=0;i<n;++i){{
                if(i+1<n && values[i]==values[i+1])continue;
                Wide v=values[i],r=i+1;
                lines.push_back({{{part(self.coeff[4:])},{part(self.coeff[:4])}}});
            }}
            sort(lines.begin(),lines.end(),[](Line a,Line b){{return a.m>b.m;}});
            for(auto f:lines)add(f);
            // 座標の小さい順に調べ、答えを元の順番に戻す。
            vector<int> order(q);
            iota(order.begin(),order.end(),0);
            sort(order.begin(),order.end(),[&](int i,int j){{return points[i]<points[j];}});
            Answer ans(q);
            for(int j:order)ans[j]={"-" if self.maximum else ""}query(points[j]);
            return ans;
        }}"""


def ranked_lines(s, oracle, log, obj, a, b, rng):
    if s.domain.constraints:
        return []
    u, v = s.small_bounds(a + "[$i]")
    l, h = s.small_bounds(b + "[$i]")
    v = min(v, u + 17)
    h = min(h, l + 17)
    if v - u < 3 or h - l < 3:
        return []
    eq = []
    # If all keys are equal there is only one possible line, at rank len(keys).
    for m, k in product((1, 2, 4), (u, u + 2, v)):
        points = [l, l + 1, h]
        x = obj([k] * m, points)
        if not s.within_small(x) or not s.domain.legal(x):
            return []
        eq.extend((tensor(k, m, t), y) for t, y in zip(points, oracle.ask(x), strict=True))
    fit = fit_integer(eq, unique=True)
    if not fit or not any(fit[4:]) or not any(fit[j] for j in (2, 3, 6, 7)):
        return []
    candidates = [RankedLines(a, b, fit, d, m) for d, m in product((False, True), repeat=2)]

    def probes():
        for arr in ([u, u, v], [v, v, u], [u, v - 1, v], [u + 1, v, u + 1, u]):
            yield obj(arr, [l, h, l + 1])
        for i in range(30):
            yield obj([rng.randint(u, v) for _ in range(2 + i % 3)], [rng.randint(l, h) for _ in range(4)])

    return identify(s, oracle, candidates, probes(), log)


def spend_features(k, used):
    return (1, k, used, k * k, k * used, used * used)


def spent(values, k, scale, bias):
    left = k
    for v in values:
        price = scale * v + bias
        if left >= price:
            left -= price
    return k - left


@dataclass(frozen=True)
class BudgetSweep:
    length: str
    limit: str
    array: str
    backward: bool
    scale: int
    bias: int
    reducer: str
    coeff: tuple

    def describe(self):
        return {"topology": "piecewise translation", "operator": "budget sweep", **asdict(self)}

    def evaluate(self, x):
        values = x[self.array][::-1] if self.backward else x[self.array]
        ans = 0
        for k in range(1, x[self.limit] + 1):
            val = dot(self.coeff, spend_features(k, spent(values, k, self.scale, self.bias)))
            ans = ans + val if self.reducer == "sum" else ans ^ val
        return ans

    def bounded_evaluate(self, x):
        if x[self.length] * x[self.limit] <= 60000:
            return self.evaluate(x)

    def plans(self, s):
        n = s.fields[self.length]["max"]
        m = s.fields[self.limit]["max"]
        a = s.fields[self.array]["element"]
        if (
            self.scale * a["min"] + self.bias <= 0
            or self.scale * a["max"] + self.bias >= 1 << 61
            or max(n, m) >= 1 << 30
        ):
            return
        bound = dot(tuple(map(abs, self.coeff)), spend_features(m, m))
        if (self.reducer == "xor" and min(self.coeff) < 0) or bound * (
            m if self.reducer == "sum" else 1
        ) >= 1 << 63:
            return
        cases = (s.domain.cases or {}).get("max", 1)
        nsum = s.domain.total.get(self.length, n * cases)
        msum = s.domain.total.get(self.limit, m * cases)
        size = n.bit_length()
        cells = n * (size + 6)
        yield Plan(
            "budget-sweep",
            "O(N log N + M)",
            4 * size * nsum + 8 * msum,
            cells,
            s.input_bytes() + cells * 4 + 8 * n + 65536,
            "int64",
            (
                "a positive affine price is deducted exactly when affordable",
                "the response folds a polynomial of the budget and the total deducted",
            ),
        )

    def cpp(self, plan):
        from pathlib import Path

        price = linear_cpp((self.scale, self.bias), ["1LL*v", "1"])
        value = linear_cpp(self.coeff, ["1", "k", "used", "k*k", "k*used", "used*used"])
        return (
            Path(__file__)
            .with_name("budget_sweep.cpp.in")
            .read_text()
            .replace("@N", self.length)
            .replace("@M", self.limit)
            .replace("@ROW", f"x.{self.array}[{'n-1-i' if self.backward else 'i'}]")
            .replace("@PRICE", price)
            .replace("@VALUE", value)
            .replace("@FOLD", "+=" if self.reducer == "sum" else "^=")
        )


def infer_sweep(s, oracle, seed, log):
    if s.kind != "int64" or s.missing is not None or len(s.fields) != 3 or len(s.lengths) != 1:
        return []
    (n,) = s.lengths
    arrays = [k for k, v in s.fields.items() if v["type"] == "array"]
    if len(arrays) != 1:
        return []
    a = arrays[0]
    (m,) = s.fields.keys() - {n, a}
    f = s.fields[a]
    if (
        f.keys() - {"type", "element", "length"}
        or f["element"]["type"] not in ("int", "int64")
        or s.fields[m]["type"] not in ("int", "int64")
        or s.output.get("modulus_field")
        or s.fields[n]["min"] < 1
        or f["element"]["min"] != 1
        or s.fields[m]["min"] != 1
        or [c for c in s.domain.constraints if c["kind"] != "sum"]
        != [{"kind": "bound", "left": a + "[*]", "right": m}]
    ):
        return []
    lo, hi = s.small_bounds(n)
    l, u = s.small_bounds(m)
    r, v = s.small_bounds(a + "[$i]")
    if lo != 1 or l != 1 or r != 1 or hi < 4 or u < 10 or v < 5 or hi * u > 100000:
        return []

    def point(row, k):
        return {n: len(row), m: k, a: row}

    # Invert the outer fold on adjacent legal budgets. The differences
    # depend only on one starting value, even when no path is observable.
    obs = []
    for row in ([1], [2], [3], [4], [1, 1], [2, 3], [3, 1], [1, 4, 2], [5, 5, 3]):
        prev = oracle.ask(point(row, max(row)))
        for k in range(max(row) + 1, 11):
            y = oracle.ask(point(row, k))
            obs.append((row, k, prev, y))
            prev = y
    if not any(a != b for _, _, a, b in obs):
        return []
    models = []
    for backward, scale, bias in product((False, True), range(1, 4), range(-2, 4)):
        if scale + bias <= 0:
            continue
        features = [
            spend_features(k, spent(row[::-1] if backward else row, k, scale, bias)) for row, k, _, _ in obs
        ]
        for op in ("sum", "xor"):
            vals = [y - x if op == "sum" else x ^ y for _, _, x, y in obs]
            coeff = fit_integer(zip(features, vals, strict=True), unique=True)
            if coeff and any(coeff[j] for j in (2, 4, 5)):
                models.append(BudgetSweep(n, m, a, backward, scale, bias, op, tuple(coeff)))

    def probes():
        rng = Random(seed)
        for i in range(24):
            yield s.draw(rng, i)

    return identify(s, oracle, models, probes(), log)
