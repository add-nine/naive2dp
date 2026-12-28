"""Learn a two-population threshold integral from binary-valued experiments."""

from dataclasses import asdict, dataclass
from functools import cache
from itertools import groupby, pairwise, product
from random import Random

from identify import identify, observations
from indexed import Plan
from linear_fit import extend_basis, fit_integer, linear_cpp


@dataclass(frozen=True)
class Bands:
    groups: int
    extra: int

    def counts(self, n, h):
        # Partition ranks into equal bands and insert the remainder
        # at a learned position. h counts values above the current level.
        q, r = divmod(n, self.groups)
        widths = [q] * self.groups
        if r:
            widths.insert(self.extra, r)
        counts = [1, q]
        for w in widths:
            counts.append(min(max(0, h), w))
            h -= w
        return counts

    def basis(self, limit):
        groups = []
        for r in range(self.groups):
            pivots = {}
            rows = []
            for size in range(r or self.groups, limit + 1, self.groups):
                for h in range(size + 1):
                    x = self.counts(size, h)
                    if extend_basis(pivots, x):
                        rows.append((size, h, x))
            if len(rows) != 2 + self.groups + bool(r):
                return None
            groups.append(rows)
        return groups

    def cpp(self):
        # A zero-width remainder is omitted on divisible lengths.
        return f"""[](int n,int h){{
            int q=n/{self.groups},r=n%{self.groups};
            array<long long,{self.groups + 3}> a{{1,q}};
            for(int i=0;i<{self.groups}+(r>0);++i){{
                int width=(r && i=={self.extra})?r:q;
                a[i+2]=clamp(h,0,width);
                h-=width;
            }}
            return a;
        }}"""


def cross(a, b):
    return [u * v for u in a for v in b]


@dataclass(frozen=True)
class Integral:
    fields: tuple
    left: Bands
    right: Bands
    matrices: tuple

    def describe(self):
        return dict(topology="threshold sweep", operator="bilinear rank bands", **asdict(self))

    def evaluate(self, x):
        a, b = (x[k] for k in self.fields)
        n, m = len(a), len(b)
        weights = self.matrices[n % self.left.groups * self.right.groups + m % self.right.groups]
        above = [n, m]
        total = last = 0
        for value, tag in sorted((v, j) for j, row in enumerate((a, b)) for v in row):
            if value != last:
                terms = cross(self.left.counts(n, above[0]), self.right.counts(m, above[1]))
                total += (value - last) * sum(c * t for c, t in zip(weights, terms, strict=True))
                last = value
            above[tag] -= 1
        return total

    def plans(self, s):
        a, b = (s.fields[k] for k in self.fields)
        n, m = (s.fields[t["length"]]["max"] for t in (a, b))
        lim = max(a["element"]["max"], b["element"]["max"])
        bound = max(sum(map(abs, row)) for row in self.matrices)
        if n + m >= 1 << 29 or n * m * lim * bound >= 1 << (31 if s.kind == "int" else 63):
            return
        yield Plan(
            "threshold-integral",
            "O((N+M) log(N+M))",
            (n + m) * (2 * (n + m).bit_length() + 100),
            2 * (n + m),
            s.input_bytes() + 48 * (n + m) + 65536,
            assumptions=(
                "values are invariant under independent permutations",
                "successive level sets add without interactions",
                "rank bands and their bilinear coefficients persist at larger sizes",
            ),
        )

    def cpp(self, plan):
        a, b = self.fields
        expressions = []
        p, q = self.left.groups, self.right.groups
        for k, weights in enumerate(self.matrices):
            r, t = divmod(k, q)
            u = [f"u[{i}]" for i in range(p + 2 + bool(r))]
            v = [f"v[{j}]" for j in range(q + 2 + bool(t))]
            expr = linear_cpp(weights, [f"{x}*{y}" for x, y in product(u, v)])
            expressions.append(f"case {k}:return {expr};")
        cases = "\n".join(expressions)
        return f"""
        Answer solve(const Input& x){{
            int n=x.{a}.size(),m=x.{b}.size();
            vector<pair<long long,int>> events;
            events.reserve(n+m);
            for(auto v:x.{a})events.emplace_back(v,0);
            for(auto v:x.{b})events.emplace_back(v,1);
            sort(events.begin(),events.end());
            // 境界以上の要素が各順位区間にいくつあるかを数える。
            auto left={self.left.cpp()};
            auto right={self.right.cpp()};
            auto gain=[&](int i,int j)->long long{{
                auto u=left(n,i);
                auto v=right(m,j);
                switch((n%{p})*{q}+(m%{q})){{
                    {cases}
                }}
                return 0;
            }};
            // 個数が変わらない範囲をまとめて足す。
            int count[]={{n,m}};
            long long ans=0,prev=0;
            for(auto [value,id]:events){{
                if(prev!=value)ans+=(value-prev)*gain(count[0],count[1]);
                --count[id];
                prev=value;
            }}
            return ans;
        }}"""


def infer_integral(s, oracle, seed, log):
    if (
        s.kind not in ("int", "int64")
        or len(s.lengths) not in (1, 2)
        or len(s.fields) != len(s.lengths) + 2
        or s.shifted
        or s.domain.cases
        or s.domain.constraints
        or s.missing is not None
    ):
        return []
    fields = tuple(
        k for k, f in s.fields.items() if f["type"] == "array" and f["element"]["type"] in ("int", "int64")
    )
    if len(fields) != 2:
        return []
    a, b = fields
    n, m = (s.fields[k]["length"] for k in fields)
    if min(s.fields[k]["element"]["min"] for k in fields) < 0:
        return []
    if n == m:
        return infer_level_tree(s, oracle, seed, log, n, fields)
    ranges = [s.small_bounds(k + "[$i]") for k in fields]
    low = max(t[0] for t in ranges)
    if min(t[1] for t in ranges) < low + 2 or any(
        s.small_bounds(k)[0] != 1 or s.small_bounds(k)[1] < 4 for k in (n, m)
    ):
        return []

    def point(u, v):
        return {n: len(u), m: len(v), a: u, b: v}

    @cache
    def binary(i, j, h, k):
        return oracle.ask(point([low + 1] * h + [low] * (i - h), [low + 1] * k + [low] * (j - k)))

    def level(i, j, h, k):
        return binary(i, j, h, k) - binary(i, j, 0, 0)

    # Reject order dependence or nonlinear scaling before fitting ranks.
    changes = False
    for i, j in [(3, 4), (4, 2), (2, 3)]:
        layers = level(i, j, i, j), level(i, j, 1, j - 1), level(i, j, 1, 1)
        u = [low] * (i - 1) + [low + 2]
        v = [low + 2] + [low + 1] * (j - 2) + [low]
        expected = low * layers[0] + layers[1] + layers[2]
        if (
            low * layers[0] != binary(i, j, 0, 0)
            or oracle.ask(point(u, v)) != expected
            or oracle.ask(point(u[::-1], v[::-1])) != expected
        ):
            return []
        changes |= any(layers)
    if not changes:
        return []

    def options(key):
        for p in range(1, 4):
            for j in range(p + 1 if p > 1 else 1):
                bands = Bands(p, j)
                basis = bands.basis(min(6, s.small_bounds(key)[1]))
                if basis:
                    yield bands, basis

    rng = Random(seed)

    def probes():
        for i in range(48):
            yield s.draw(rng, i + 3)

    axes = sorted(product(options(n), options(m)), key=lambda ab: ab[0][0].groups * ab[1][0].groups)
    for width, group in groupby(axes, key=lambda ab: ab[0][0].groups * ab[1][0].groups):
        models = []
        for (left, u), (right, v) in group:
            matrices = []
            for xs, ys in product(u, v):
                rows = [(cross(x, y), level(i, j, h, k)) for (i, h, x), (j, k, y) in product(xs, ys)]
                w = fit_integer(rows, unique=True)
                if not w:
                    break
                matrices.append(w)
            else:
                candidate = Integral(fields, left, right, tuple(matrices))
                if all(candidate.evaluate(x) == y for x, y in observations(s, oracle)):
                    models.append(candidate)
        if models:
            result = identify(s, oracle, models, probes(), log)
            if result:
                log("rank-bands", blocks=width, observations=binary.cache_info().misses)
                return result
    return []


@dataclass(frozen=True)
class LevelTree:
    height: str
    priority: str
    price: tuple
    largest: bool
    clip: bool
    active: str

    def describe(self):
        return dict(topology="threshold sweep", operator="dynamic Cartesian tree", **asdict(self))

    def evaluate(self, x):
        heights, values = x[self.height], x[self.priority]
        top = max if self.largest else min

        def fold(l, r, t):
            if l == r:
                return 0
            i = top(range(l, r), key=values.__getitem__)
            price = self.price[0] + self.price[1] * values[i]
            y = fold(l, i, t) + fold(i + 1, r, t)
            if heights[i] < t:
                return min(price, y) if self.clip else y
            if self.active == "sum":
                return price + y
            return max(price, y) if self.active == "max" else price

        ans = last = 0
        for t in sorted(set(heights)):
            ans += (t - last) * fold(0, len(values), t)
            last = t
        return ans

    def bounded_evaluate(self, x):
        if len(x[self.height]) <= 60:
            return self.evaluate(x)

    def plans(self, s):
        n = s.fields[s.fields[self.height]["length"]]["max"]
        spec = s.fields[self.priority]["element"]
        h = s.fields[self.height]["element"]["max"]
        a, b = self.price
        cost = [a + b * spec[t] for t in ("min", "max")]
        limit = max(cost) * (1 if self.clip and self.active == "replace" else n)
        if min(cost) < 0 or max(abs(a), abs(b) * spec["max"], limit) >= 1 << 60 or n >= 1 << 27:
            return
        if limit * h >= 1 << (31 if s.kind == "int" else 63):
            return
        yield Plan(
            "threshold-tree",
            "O(N log² N)",
            n * (12 * n.bit_length() ** 2 + 55),
            n * 40,
            n * 320 + s.input_bytes() + 65536,
            assumptions=(
                "successive level sets add without interactions",
                "a subtree is determined by its extreme and the sum of its two child values",
            ),
        )

    def cpp(self, plan):
        from pathlib import Path
        from string import Template

        from tree_updates import chain_layout

        return Template(Path(__file__).with_name("threshold_tree.cpp.in").read_text()).substitute(
            height=self.height,
            priority=self.priority,
            layout=chain_layout(),
            extreme="最大値" if self.largest else "最小値",
            cmp="<" if self.largest else ">",
            price=linear_cpp(self.price, ("1", "(long long)priority[v]")),
            active={"max": "{y,max(y,c),inf}", "replace": "{0,c,c}", "sum": "{y+c,y+c,inf}"}[self.active],
            idle="{y,min(y,c),c}" if self.clip else "{y,y,inf}",
        )


def infer_level_tree(s, oracle, seed, log, n, fields):
    if s.small_bounds(n)[0] != 1 or not 4 <= s.small_bounds(n)[1] <= 14:
        return []
    models = []
    for h, p in (fields, fields[::-1]):
        lo, hi = s.small_bounds(h + "[$i]")
        a, b = s.small_bounds(p + "[$i]")
        if hi - lo < 2 or b - a < 2:
            continue
        # A one-node subtree determines the weight of an active root.
        rows = []
        for value in (a, a + 1, a + 2):
            y = oracle.ask({n: 1, h: [lo + 1], p: [value]})
            rows.append(((lo + 1, value * (lo + 1)), y))
        price = fit_integer(rows, unique=True)
        if not price or not price[1]:
            continue
        for largest, clip, active in product((True, False), (True, False), ("replace", "sum", "max")):
            # Pointwise addition is independent of the shape of the tree.
            if not clip and active == "sum" and not largest:
                continue
            models.append(LevelTree(h, p, price, largest, clip, active))
    if not models:
        return []

    def probes():
        for h, p in (fields, fields[::-1]):
            lo, hi = s.small_bounds(h + "[$i]")
            a, b = s.small_bounds(p + "[$i]")
            if hi - lo < 2 or b - a < 2:
                continue
            # Hold the root below the level of both children, then
            # reverse the test. Move the price through their combined cost.
            for z in (1, 2):
                for root in (0, 2):
                    for high in (1, 0):
                        yield {n: 3, h: [lo + high, lo + 1 - high, lo + high], p: [a + z, a + root, a + z]}
        rng = Random(seed)
        for i in range(25):
            yield s.draw(rng, i + 2, size=4 + i % 3)

    return identify(s, oracle, models, probes(), log)


def deficits(row, reverse, penalty, step):
    # Picking a higher level can open more free choices but reserves
    # resources. Keep all smaller levels available as well.
    n = len(row)
    by_level = [0] * n
    for i, a in enumerate(row):
        by_level[i - a if reverse else a] += 1
    total = best = j = 0
    out = [0] * n
    for k in range(n, 0, -1):
        while j * step <= n - k:
            total += by_level[j]
            best = max(best, total - penalty * j)
            j += 1
        out[k - 1] = max(0, k - best)
    return out


@dataclass(frozen=True)
class LevelEnvelope:
    length: str
    array: str
    base: int
    reverse: bool
    penalty: int
    step: int
    values: tuple

    def describe(self):
        return {"topology": "level sets", "operator": "resource-constrained prefix maximum", **asdict(self)}

    def evaluate(self, x):
        n = x[self.length]
        row = [a - self.base for a in x[self.array]]
        b, u, v, c = self.values
        # Directly optimize over all feasible levels for each requested size.
        score = [
            sum((i - a if self.reverse else a) <= j for i, a in enumerate(row)) - self.penalty * j
            for j in range(n // self.step + 1)
        ]
        return [
            b + u * n + v * k + c * max(0, k - max(score[: (n - k) // self.step + 1]))
            for k in range(1, n + 1)
        ]

    def bounded_evaluate(self, x):
        if x[self.length] <= 128:
            return self.evaluate(x)

    def plans(self, s):
        n = s.fields[self.length]["max"]
        if 4 * n >= 1 << 30 or sum(map(abs, self.values)) * n >= 1 << 62:
            return
        yield Plan(
            "level-envelope",
            "O(N)",
            24 * n,
            2 * n,
            s.input_bytes() + 16 * n + 65536,
            "int64",
            (
                "only the histogram of normalized levels matters",
                "the feasible level and the charge for raising it are linear in the resource budget",
            ),
        )

    def cpp(self, plan):
        idx = "i-v" if self.reverse else "v"
        formula = linear_cpp(self.values, ("1", "1LL*n", "1LL*k", "1LL*missing"))
        return f"""
        Answer solve(const Input& x){{
            int n=x.{self.length};
            vector<int> count(n);
            for(int i=0;i<n;++i){{
                int v=x.{self.array}[i]-({self.base});
                ++count[{idx}];
            }}
            Answer ans(n);
            int pos=0,total=0,best=0;
            // 要求する個数を減らすと、試せるしきい値の範囲が広がる。
            for(int k=n;k>=1;--k){{
                while(pos*{self.step}<=n-k){{
                    total+=count[pos];
                    best=max(best,total-{self.penalty}*pos);
                    ++pos;
                }}
                // しきい値を上げるために使った分を除き、不足分だけを補う。
                int missing=max(0,k-best);
                ans[k-1]={formula};
            }}
            return ans;
        }}"""


def infer_level_envelope(s, oracle, seed, log):
    if (
        s.kind != "vector"
        or s.missing is not None
        or s.domain.cases
        or len(s.lengths) != 1
        or len(s.fields) != 2
        or len(s.domain.constraints) != 2
    ):
        return []
    (n,) = s.lengths
    (a,) = s.fields.keys() - {n}
    rule = next((t for t in s.domain.constraints if t["kind"] == "index_upper"), None)
    if (
        not rule
        or rule["array"] != a
        or s.output.keys() - {"length", "type", "line"}
        or s.output["length"] != n
    ):
        return []
    base = rule["offset"] + 1
    l, u = s.small_bounds(n)
    lo, hi = s.small_bounds(a + "[$i]")
    if not (
        abs(base) < 1 << 29
        and base == lo == s.fields[a]["element"]["min"]
        and 1 <= l <= 4
        and 5 <= u <= 32
        and hi >= base + 4
    ):
        return []

    def point(row):
        return {n: len(row), a: [v + base for v in row]}

    # Two opposite corners and one moving threshold identify whether a
    # level counts from the lower or upper end of its row.
    samples = []
    for size in (4, 5):
        for row in (
            [0] * size,
            list(range(size)),
            [min(i, 1) for i in range(size)],
            [0] * (size - 1) + [size - 1],
            [i // 2 for i in range(size)],
        ):
            samples.append((row, oracle.ask(point(row))))
    models = []
    for rev, loss, step in product((False, True), range(4), range(1, 4)):
        eq = []
        for row, values in samples:
            changes = deficits(row, rev, loss, step)
            eq.extend(
                ((1, len(row), k, d), y) for k, (d, y) in enumerate(zip(changes, values, strict=True), 1)
            )
        if (fit := fit_integer(eq, unique=True)) and fit[-1]:
            models.append(LevelEnvelope(n, a, base, rev, loss, step, tuple(fit)))

    def probes():
        for t in range(1, 5):
            for gap in range(1, 5):
                yield point([min(i, t) if i != gap else 0 for i in range(5)])
        rng = Random(seed)
        for i in range(30):
            yield s.draw(rng, i)

    return identify(s, oracle, models, probes(), log)


@dataclass(frozen=True)
class LevelCosts:
    matrix: str
    rate: str
    opening: tuple
    unit: int
    refill: int
    mod: int

    def describe(self):
        return dict(topology="level sets", operator="weighted clipped cost difference", **asdict(self))

    def evaluate(self, x):
        data = x[self.matrix]
        limit = self.opening[0] + x[self.rate] * self.opening[1]
        total = prev = 0
        for height in sorted({a for row in data for a in row}):
            # Track the normalized costs of ending outside/inside a segment.
            states = {(0, limit): (1, 0)}
            for row in data:
                high = sum(t >= height for t in row)
                new = {}
                for (a, b), (cnt, cost) in states.items():
                    for bit, w in enumerate((len(row) - high, high)):
                        if not w:
                            continue
                        l = min(a, b) + bit * self.unit
                        r = min(a + limit, b) + (1 - bit) * self.refill
                        paid = min(l, r)
                        pair = (l - paid, r - paid)
                        u, v = new.get(pair, (0, 0))
                        new[pair] = u + w * cnt, v + w * (cost + paid * cnt)
                states = new
            total += (height - prev) * sum(cost for _, cost in states.values())
            prev = height
        return total % self.mod

    def bounded_evaluate(self, x):
        a = x[self.matrix]
        if len(a) * len(a[0]) <= 90:
            return self.evaluate(x)

    def plans(self, s):
        a = s.fields[self.matrix]
        n, k = s.fields[a["length"]]["max"], s.fields[a["element"]["length"]]["max"]
        price = self.opening[0] + s.fields[self.rate]["max"] * self.opening[1]
        cap = min(price, n * self.unit)
        if max(n * k, price, self.unit, self.refill, cap) >= 1 << 28:
            return
        yield Plan(
            "level-costs",
            "O(N² K (1+C) + NK log(NK+1))",
            n * k * (16 * n * (cap + 1) + (n * k).bit_length()),
            n * k + 4 * (cap + 1) + n,
            s.input_bytes() + 48 * n * k + 48 * (cap + 1) + 65536,
            "modint",
            ("additivity over levels", "independent row choices", "saturation of one cost difference"),
        )

    def cpp(self, plan):
        charge = linear_cpp(self.opening, ["1", "x." + self.rate])
        return f"""#include <atcoder/modint>
        Answer solve(const Input& x){{
            using Mint=atcoder::static_modint<{self.mod}>;
            const auto& a=x.{self.matrix};
            int n=a.size(), k=a[0].size();
            int cap=min<long long>({charge},1LL*n*{self.unit});
            vector<pair<long long,int>> events;
            for(int i=0;i<n;++i)for(auto v:a[i])events.emplace_back(v,i);
            sort(events.begin(),events.end());
            vector<int> high(n,k);
            struct State{{Mint count,cost;}};
            vector<State> dp(cap+1),next(cap+1);
            long long prev=0;
            Mint ans=0;
            for(auto [height,row]:events){{
                if(prev<height){{
                    // 各行の選択肢を、この高さに届くものと届かないものに分ける。
                    fill(dp.begin(),dp.end(),State{{}});
                    dp[cap].count=1;
                    for(int w:high){{
                        fill(next.begin(),next.end(),State{{}});
                        for(int d=0;d<=cap;++d){{
                            // 区間の内外での費用差を添字にし、選び方の数と費用の総和を移す。
                            auto [cnt,cost]=dp[d];
                            int paid=min(d,{self.unit});
                            auto& hi=next[d-paid];
                            hi.count+=cnt*w;
                            hi.cost+=(cost+cnt*paid)*w;
                            auto& lo=next[min(d+{self.refill},cap)];
                            lo.count+=cnt*(k-w);
                            lo.cost+=cost*(k-w);
                        }}
                        dp.swap(next);
                    }}
                    Mint layer=0;
                    for(auto state:dp)layer+=state.cost;
                    ans+=layer*(height-prev);
                    prev=height;
                }}
                --high[row];
            }}
            return ans.val();
        }}"""


def infer_level_costs(s, oracle, seed, log):
    from identify import consistent, valid_probe

    if (
        s.kind != "modular"
        or s.output.get("modulus", 0) < 1000
        or len(s.fields) != 4
        or s.missing is not None
        or s.domain.cases
    ):
        return []
    key = next((k for k, f in s.fields.items() if f.get("element", {}).get("type") == "row"), None)
    if key is None:
        return []
    spec = s.fields[key]
    n, k = spec["length"], spec["element"].get("length")
    if not k or k == n or spec["element"]["min"] < 0 or set(spec) - {"length", "element", "type"}:
        return []
    (rate,) = set(s.fields) - {n, k, key}
    if (
        s.fields[rate]["type"] not in ("int", "int64")
        or s.fields[rate]["min"] < 1
        or any(r != {"kind": "bound", "left": rate, "right": n} for r in s.domain.constraints)
    ):
        return []
    size = s.small_bounds(n)[1]
    low, high = s.small_bounds(key + "[$i]")
    if not 5 <= size <= 14 or high <= low or s.small_bounds(k)[0] != 1 or s.small_bounds(k)[1] < 2:
        return []
    start, stop = s.small_bounds(rate)
    configs = range(start, min(stop, start + 4) + 1)

    def word(c, bits):
        return {n: size, k: 1, rate: c, key: [[low + v] for v in bits]}

    if not all(valid_probe(s, word(c, [1] * size)) for c in configs):
        return []
    mod = s.output["modulus"]
    baseline = {c: oracle.ask(word(c, [0] * size)) for c in configs}

    def at(c, ones, gap=0):
        block = [1] * ones
        if gap:
            block = block + [0] * gap + block
        return (oracle.ask(word(c, block + [0] * (size - len(block)))) - baseline[c]) % mod

    # A solid run exposes the unit cost and the saturation threshold.
    unit = max(at(c, 1) for c in configs)
    if not 1 <= unit <= mod // (2 * size):
        return []
    caps = [(c, at(c, size)) for c in configs]
    opening = fit_integer([([1, c], v) for c, v in caps if v < size * unit], unique=True)
    if not opening or min(opening) < 0 or not any(opening):
        return []
    refill = set()
    for c, price in caps:
        if price != min(unit * size, opening[0] + opening[1] * c):
            return []
        width = (price + unit - 1) // unit
        if 2 * width + 1 <= size:
            # Two saturated runs with one low point measure the cost of crossing a gap.
            delta = at(c, width, 1) - price
            if not 0 <= delta <= price:
                return []
            if delta < price:
                refill.add(delta)
    if len(refill) != 1:
        return []
    model = LevelCosts(key, rate, tuple(opening), unit, refill.pop(), mod)
    rng = Random(seed)
    for i in range(18):
        x = s.draw(rng, i + 2)
        if oracle.ask(x) != model.evaluate(x):
            return []
    if consistent(s, oracle, [model]):
        log("level-costs", **model.describe())
        return [model]
    return []


@dataclass(frozen=True)
class BinaryMargins:
    rows: str
    endpoints: tuple
    deficit: int
    surplus: int
    reverse: bool
    interleave: bool
    carry: bool

    def describe(self):
        return dict(topology="balanced intervals", operator="bounded margin", **asdict(self))

    def evaluate(self, x):
        l, r = self.endpoints
        rows = [(t[l], t[r]) for t in x[self.rows]]
        if self.reverse:
            rows = [(-b, -a) for a, b in rows]
        points = sorted({u for row in rows for u in row})
        cost = 0
        for left, right in pairwise(points):
            d = [self.surplus if b <= left else -self.deficit if a > left else 0 for a, b in rows]
            base = -sum(v for v in d if v < 0)
            while len(d) > 1:
                m = len(d) // 2
                pairs = (d[:m], d[m:]) if self.interleave else (d[::2], d[1::2])
                d = [
                    min(a + b, self.surplus if self.carry or min(a, b) > 0 else 0)
                    for a, b in zip(*pairs, strict=True)
                ]
            cost += (base + min(d[0], 0)) * (right - left)
        return cost

    def bounded_evaluate(self, x):
        if len(x[self.rows]) <= 64:
            return self.evaluate(x)

    def plans(self, s):
        k = s.fields[s.fields[self.rows]["length"]]["max"]
        n = 1 << k
        l, r = (s.fields[self.rows]["element"]["fields"][u] for u in self.endpoints)
        if s.kind == "int" and (r["max"] - l["min"]) * n * self.deficit >= 1 << 31:
            return
        if (
            max(abs(l["min"]), abs(r["max"]), r["max"] - l["min"], 1) * n * max(self.deficit, self.surplus)
            >= 1 << 61
        ):
            return
        yield Plan(
            "binary-margins",
            "O(M log M)",
            n * (42 + 19 * k),
            10 * n,
            s.input_bytes() + 96 * n + 65536,
            "int64",
            ("M is the number of intervals", "additive level costs", "binary grouping"),
        )

    def cpp(self, plan):
        l, r = self.endpoints
        left, right = (f"-1LL*p.{r}", f"-1LL*p.{l}") if self.reverse else (f"p.{l}", f"p.{r}")
        index = (
            """int j=0;
                  for(int a=i,b=n;b>1;a>>=1,b>>=1)j=j*2+(a&1);"""
            if self.interleave
            else "int j=i;"
        )
        cap = "surplus" if self.carry else "min(a,b)>0?surplus:0LL"
        return f"""
        Answer solve(const Input& x){{
            int n=x.{self.rows}.size();
            constexpr long long deficit={self.deficit}LL,surplus={self.surplus}LL;
            vector<tuple<long long,int,int>> events;
            events.reserve(2*n);
            for(int i=0;i<n;++i){{
                const auto& p=x.{self.rows}[i];
                {index}
                events.emplace_back({left},0,n+j);
                events.emplace_back({right},1,n+j);
            }}
            sort(events.begin(),events.end());
            // 各葉の不足量を基準にして、二つの部分木で融通できる量を差分で持つ。
            vector<long long> d(2*n,-deficit);
            for(int v=n-1;v>0;--v)d[v]=d[2*v]+d[2*v+1];
            long long base=n*deficit,prev=get<0>(events.front()),ans=0;
            // 端点の間では費用が一定なので、変わった葉から根までだけ更新する。
            for(auto [t,kind,v]:events){{
                ans+=(t-prev)*(base+min(d[1],0LL));
                prev=t;
                if(!kind)base-=deficit;
                d[v]=kind?surplus:0;
                for(v/=2;v;v/=2){{
                    long long a=d[2*v],b=d[2*v+1];
                    d[v]=min(a+b,{cap});
                }}
            }}
            return ans;
        }}"""


def infer_binary_margins(s, oracle, seed, log):
    from identify import valid_probe

    if (
        len(s.fields) != 2
        or s.kind not in ("int", "int64")
        or s.domain.cases
        or s.conditional
        or s.missing is not None
    ):
        return []
    (height, _), (rows, spec) = s.fields.items()
    if not spec.get("power_of_two") or len(s.domain.constraints) != 1 or spec["element"]["type"] != "record":
        return []
    attrs = spec["element"]["fields"]
    if len(attrs) != 2 or s.fields[height]["min"] < 1 or not 3 <= s.small_bounds(height)[1] <= 6:
        return []
    edge = s.domain.constraints[0]
    if edge["kind"] != "bound":
        return []
    l, r = (edge[k].partition("].")[2] for k in ("left", "right"))
    if {l, r} != set(attrs) or edge != {
        "kind": "bound",
        "left": rows + "[*]." + l,
        "right": rows + "[*]." + r,
    }:
        return []
    lo = max(s.small_bounds(rows + "[$i]." + k)[0] for k in attrs)
    hi = min(s.small_bounds(rows + "[$i]." + k)[1] for k in attrs)
    if hi - lo < 2 or s.small_bounds(height)[0] != 1:
        return []

    def sample(word, reverse=False):
        return {
            height: len(word).bit_length() - 1,
            rows: [{l: lo + int((u ^ reverse) == 1), r: lo + int((u ^ reverse) != 0)} for u in word],
        }

    def measure(word, reverse=False):
        return oracle.ask(sample(word, reverse))

    unit = measure([0, 1])
    if unit <= 0:
        return []
    models = []
    for reverse, interleave in product((False, True), repeat=2):
        # A single deficit can meet one saturated sibling per level. A
        # homogeneous half meets a single surplus at the root. Reject
        # either rate when only a lower bound on it is observable.
        deficit = measure([1] + [0] * 7, reverse)
        surplus = measure([1, 0] * 4 if interleave else [1] * 4 + [0] * 4, reverse)
        if min(deficit, surplus) == unit and deficit < 3 * surplus and surplus < 4 * deficit:
            for carry in (False, True):
                models.append(BinaryMargins(rows, (l, r), deficit, surplus, reverse, interleave, carry))

    def probes():
        for w in product(range(3), repeat=4):
            if 0 in w and 1 in w:
                yield sample(w)
        rng = Random(seed)
        for i in range(28):
            yield s.draw(rng, i)

    return identify(s, oracle, models, (x for x in probes() if valid_probe(s, x)), log, audit=12)
