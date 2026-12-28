"""Lift forced selections into a family of linear objectives over ranked elements."""

from dataclasses import asdict, dataclass
from itertools import product

from choices import ref
from history import matches_observations
from indexed import Plan
from subset import Layout


@dataclass(frozen=True)
class Form:
    # Coefficients of 1, rank within the selection, and required cardinality.
    terms: tuple[tuple[int, int, int], ...]
    bias: int

    def value(self, fields, x, i, j, k):
        return self.bias + sum(
            (a + b * j + c * k) * field.value(x, i)
            for field, (a, b, c) in zip(fields, self.terms, strict=True)
        )

    def expression(self, fields):
        terms = [f"{self.bias}LL"] if self.bias else []
        for field, (a, b, c) in zip(fields, self.terms, strict=True):
            coefficient = "+".join(
                t
                for t in (
                    f"{a}LL" if a else "",
                    f"{b}LL*j" if b else "",
                    f"{c}LL*k" if c else "",
                )
                if t
            ).replace("+-", "-")
            if coefficient:
                terms.append(f"({coefficient})*{field.cpp()}")
        return "+".join(terms) or "0LL"


@dataclass(frozen=True)
class Envelope:
    layout: Layout
    forms: tuple[Form, ...]
    maximum: bool

    def describe(self):
        return {"learner": "ranked-envelope", "topology": "scan", **asdict(self)}

    def evaluate(self, x):
        n, k = x[self.layout.length], x[self.layout.parameters[0]]
        if k > n:
            return 0
        choose = max if self.maximum else min
        answers = []
        for f in self.forms:
            dp = {0: 0}
            for i in range(n):
                after = dp.copy()
                for j, v in dp.items():
                    if j < k:
                        s = v + f.value(self.layout.fields, x, i, j + 1, k)
                        after[j + 1] = choose(after.get(j + 1, s), s)
                dp = after
            answers.append(dp[k])
        return choose(answers)

    def plans(self, schema):
        n = schema.fields[self.layout.length]["max"]
        k = min(n, schema.fields[self.layout.parameters[0]]["max"])
        if n >= 2**31 - 1:
            return
        ordered = False
        for form in self.forms:
            bound = abs(form.bias)
            for col, (a, b, c) in zip(self.layout.fields, form.terms, strict=True):
                bound += (abs(a) + k * (abs(b) + abs(c))) * max(1, abs(col.minimum), abs(col.maximum))
                ordered |= b != 0
            if max(1, k) * bound >= 1 << (31 if schema.kind == "int" else 63):
                return
        count = len(self.forms)
        if ordered:
            yield Plan("ranked-scan", "O(F N K)", count * n * (k + 1), k + 1, 8 * (k + 1))
        else:
            yield Plan("linear-sort", "O(F N log(N+1))", count * n * (1 + n.bit_length()), n, 8 * n)

    def cpp(self, plan):
        op, init, compare = (
            ("max", "LLONG_MIN", "greater<>") if self.maximum else ("min", "LLONG_MAX", "less<>")
        )
        code = f"""Answer solve(const Input& x){{
            const int n=x.{self.layout.length};
            if(x.{self.layout.parameters[0]}>n)return 0;
            const int k=x.{self.layout.parameters[0]};
            long long best={init};
        """
        if plan.schedule == "linear-sort":
            code += """// 順位によらない得点なら、各式で得点の良い順に k 個取る。
            vector<long long> scores(n);
            """
            for f in self.forms:
                code += f"""
                for(int i=0;i<n;++i)scores[i]={f.expression(self.layout.fields)};
                sort(scores.begin(),scores.end(),{compare}());
                best={op}(best,accumulate(scores.begin(),scores.begin()+k,0LL));
                """
        else:
            code += """// 選んだ個数を添字にして、同じ要素を二度選ばないよう降順に更新する。
            vector<long long> dp(k+1);
            """
            for f in self.forms:
                code += f"""
                dp[0]=0;
                for(int i=0;i<n;++i)for(int j=min(k,i+1);j>0;--j){{
                    long long v=dp[j-1]+({f.expression(self.layout.fields)});
                    dp[j]=j>i?v:{op}(dp[j],v);
                }}
                best={op}(best,dp[k]);
                """
        return code + "return best;}"


def differentiate(layout, oracle, center):
    # At N = K a fixed-size selection has no freedom. Vary one coordinate
    # at one rank, and fit its discrete derivative as an affine function.
    gradients = {}
    base = {}

    def ask(rows):
        return oracle.ask(layout.point({layout.parameters[0]: len(rows)}, rows))

    for k in (1, 2, 3):
        rows = [list(center) for _ in range(k)]
        base[k] = ask(rows)
        for i, row in enumerate(rows):
            for t in range(len(row)):
                row[t] += 1
                gradients[k, i + 1, t] = ask(rows) - base[k]
                row[t] -= 1
    terms = []
    for t in range(len(center)):
        b = gradients[2, 2, t] - gradients[2, 1, t]
        c = gradients[2, 1, t] - gradients[1, 1, t]
        a = gradients[1, 1, t] - b - c
        if any(a + b * j + c * 3 != gradients[3, j, t] for j in (1, 2, 3)):
            return None
        terms.append((a, b, c))
    bias = base[1] - sum(v * gradients[1, 1, t] for t, v in enumerate(center))
    for k in (2, 3):
        if base[k] != bias * k + sum(
            v * gradients[k, j, t] for j in range(1, k + 1) for t, v in enumerate(center)
        ):
            return None
    return Form(tuple(terms), bias)


def infer_envelope(schema, oracle, log):
    layout = Layout.from_schema(schema)
    if (
        not layout
        or schema.kind not in ("int", "int64")
        or schema.domain.structural
        or schema.domain.bounds.rows
        or len(layout.parameters) != 1
        or len(layout.fields) > 4
    ):
        return []
    k = layout.parameters[0]
    if schema.fields[k]["min"] < 0:
        return []
    for name in (layout.length, k):
        low, high = schema.small_bounds(name)
        if low > 1 or high < 3:
            return []
    if any(not schema.domain.legal({layout.length: i, k: i}) for i in (1, 2, 3)):
        return []
    anchors = []
    for field in layout.fields:
        low, high = schema.small_bounds(ref(field))
        if low == high:
            return []
        anchors.append(tuple(dict.fromkeys(min(high - 1, max(low, v)) for v in (-3, 2))))
    forms = []
    for point in product(*anchors):
        f = differentiate(layout, oracle, point)
        if f is None:
            from affine_selection import infer_composition

            return infer_composition(schema, oracle, layout, log)
        if f not in forms:
            forms.append(f)
    if not any(any(t) for f in forms for t in f.terms):
        return []
    candidates = [Envelope(layout, tuple(forms), op) for op in (True, False)]
    result = [m for m in candidates if matches_observations(schema, m, oracle)]
    log("ranked-envelope", pieces=len(forms), consistent=len(result))
    return result


@dataclass(frozen=True)
class PriceRange:
    field: str
    weight: int
    lo: tuple
    hi: tuple

    def bounds(self, i, j, n):
        return tuple(a + b * i + c * j + d * (n - 1) for a, b, c, d in (self.lo, self.hi))


@dataclass(frozen=True)
class MarkedSelection:
    n: str
    marks: str
    ranges: tuple
    fee: int
    reverse: bool

    def describe(self):
        return {"topology": "selection", "operator": "nested price ranges", **asdict(self)}

    def evaluate(self, x):
        n = x[self.n]
        fixed = {n - v if self.reverse else v - 1 for v in x[self.marks]}
        dp = {0: 0}
        for i in range(n):
            nx = {} if i in fixed else dp.copy()
            for j, cost in dp.items():
                val = cost + self.fee
                for r in self.ranges:
                    l, h = r.bounds(i, j, n)
                    val += r.weight * min(x[r.field][l : h + 1])
                nx[j + 1] = min(nx.get(j + 1, val), val)
            dp = nx
        return min(dp.values())

    def bounded_evaluate(self, x):
        if x[self.n] <= 120:
            return self.evaluate(x)

    def plans(self, s):
        n = s.fields[self.n]["max"]
        top = abs(self.fee) + sum(r.weight * s.fields[r.field]["element"]["max"] for r in self.ranges)
        if n >= 1 << 28 or top * n >= 1 << 60:
            return
        yield Plan(
            "rank-minima",
            "O(N²)",
            (2 + 2 * len(self.ranges)) * n * n,
            3 * n,
            65536 + 24 * n + s.input_bytes(),
            "int64",
            ("bounds checked at the vertices of 0 <= count <= position < length",),
        )

    def cpp(self, plan):
        from linear_fit import linear_cpp

        setup = []
        step = []
        prices = [str(self.fee) + "LL"]
        for t, r in enumerate(self.ranges):
            lo, hi = (linear_cpp(a, ("1", "(long long)i", "(long long)j", "(n-1LL)")) for a in (r.lo, r.hi))
            if lo == hi:
                prices.append(f"{r.weight}LL*x.{r.field}[{lo}]")
                continue
            start = linear_cpp(r.lo[:2] + r.lo[3:], ("1", "(long long)i", "(n-1LL)"))
            setup.append(f"int l{t}={start},r{t}=l{t}; long long price{t}=inf;")
            if r.lo[2]:
                step.append(f"while(l{t}>({lo}))price{t}=min<long long>(price{t},x.{r.field}[--l{t}]);")
            step.append(f"while(r{t}<=({hi}))price{t}=min<long long>(price{t},x.{r.field}[r{t}++]);")
            prices.append(f"{r.weight}LL*price{t}")
        return f"""Answer solve(const Input& x){{
            int n=x.{self.n};
            vector<bool> required(n);
            for(int p:x.{self.marks})required[{"n-p" if self.reverse else "p-1"}]=true;
            constexpr long long inf=1LL<<61;
            vector<long long> dp(n+1,inf),next(n+1);
            dp[0]=0;
            for(int i=0;i<n;++i){{
                fill(next.begin(),next.end(),inf);
                {"".join(setup)}
                // 選択済みの個数 j が増えるたびに、新しく使える範囲の料金だけを調べる。
                for(int j=0;j<=i;++j){{
                    {"".join(step)}
                    if(dp[j]==inf)continue;
                    if(!required[i])next[j]=min(next[j],dp[j]);
                    next[j+1]=dp[j]+({"+".join(prices)});
                }}
                dp.swap(next);
            }}
            return *min_element(dp.begin(),dp.end());
        }}"""


def infer_ranges(s, oracle, seed, log):
    from random import Random

    from choices import columns
    from identify import identify
    from linear_fit import fit_integer

    if s.kind != "int64" or s.domain.cases or s.shifted or len(s.lengths) != 2:
        return []
    for n, m in (tuple(sorted(s.lengths)), tuple(sorted(s.lengths, reverse=True))):
        cols = columns(s, n)
        marks = columns(s, m)
        if (
            len(marks) != 1
            or not 1 <= len(cols) <= 3
            or any(c.attr or c.minimum < 0 for c in cols + marks)
            or marks[0].minimum != 1
            or s.fields.keys() != {n, m, *(c.array for c in cols + marks)}
        ):
            continue
        field = marks[0].array
        if (
            len(s.domain.constraints) != 2
            or any(
                r not in [{"kind": "bound", "left": p, "right": n} for p in (m, field + "[*]")]
                for r in s.domain.constraints
            )
            or {r["left"] for r in s.domain.constraints} != {m, field + "[*]"}
        ):
            continue
        break
    else:
        return []
    if any(s.small_bounds(k)[0] != 1 or s.small_bounds(k)[1] < 5 for k in (n, m, ref(marks[0]))):
        return []
    center = {}
    for col in cols:
        a, b = s.small_bounds(ref(col))
        if b - a < 4 or b >= 2**51:
            return []
        center[col.array] = min(a + 16, b - 1)

    def sample(size, indices, key="", discounts=(1,)):
        x = {n: size, m: len(indices), field: indices, **{k: [v] * size for k, v in center.items()}}
        if key:
            x[key] = [center[key] - d for d in discounts]
        return oracle.ask(x)

    unit = sample(1, [1])
    weights = {k: unit - sample(1, [1], k) for k in center}
    if unit <= 0 or min(weights.values()) <= 0 or unit <= max(weights.values()):
        return []
    fee = unit - sum(w * center[k] for k, w in weights.items())
    if fee + sum(weights[c.array] * c.minimum for c in cols) < 0:
        return []

    def fit(reverse):
        # Isolate the additional item's attainable prices by subtracting
        # the objective for the same instance without its last marked row.
        # The four vertices of 0 <= j <= i <= n-1 <= span determine
        # every affine endpoint. The singleton has only index zero.
        tables = {k: [((1, 0, 0, 0), 0, 0)] for k in center}
        size = 4
        span = size - 1
        order = list(range(1, size + 1))
        if reverse:
            order.reverse()
        for i, j in ((0, 0), (span, 0), (span, span)):
            row = (1, i, j, span)
            before = order[:j]
            after = sorted(before + [order[i]])
            before.sort()
            if sample(size, after) != (j + 1) * unit:
                return
            for k, w in weights.items():

                def support(discounts, size=size, after=after, before=before, k=k, w=w):
                    delta = sample(size, after, k, discounts) - (
                        sample(size, before, k, discounts) if before else 0
                    )
                    value, rem = divmod(unit - delta, w)
                    return -1 if rem or not 0 <= value <= max(discounts) else value

                if unit > size * (size - 1) * w:
                    # All prices move at once. Linear perturbations
                    # in opposite directions expose both endpoints.
                    hi = support(range(size))
                    lo = size - 1 - support(range(size - 1, -1, -1))
                    if not 0 <= lo <= hi < size:
                        return
                    # Two extreme points do not imply convexity.
                    # Test inner prices separately for holes.
                    for p in range(lo + 1, hi):
                        if support([int(t == p) for t in range(size)]) != 1:
                            return
                else:
                    v = [support([int(t == p) for t in range(size)]) for p in range(size)]
                    if max(v) != 1 or min(v) < 0:
                        return
                    lo, hi = v.index(1), size - 1 - v[::-1].index(1)
                    if sum(v) != hi - lo + 1:
                        return
                tables[k].append((row, lo, hi))
        ranges = []
        for k, rows in tables.items():
            lower, upper = (fit_integer([(r[0], r[h]) for r in rows], unique=True) for h in (1, 2))
            if not lower or not upper or lower[2] > 0 or upper[2] < 0:
                return
            r = PriceRange(k, weights[k], lower, upper)
            for size in (1, s.fields[n]["max"]):
                for i, j in ((0, 0), (size - 1, 0), (size - 1, size - 1)):
                    l, h = r.bounds(i, j, size)
                    if not 0 <= l <= h < size:
                        return
            ranges.append(r)
        if any(r.lo[2] or r.hi[2] for r in ranges):
            return MarkedSelection(n, field, tuple(ranges), fee, reverse)

    models = [a for d in (False, True) if (a := fit(d))]

    def probes():
        rng = Random(seed ^ 0x7AB8)
        for i in range(28):
            size = min(s.small_bounds(n)[1], s.small_bounds(ref(marks[0]))[1], 5 + i % 4)
            k = rng.randint(1, min(size, s.small_bounds(m)[1]))
            x = {n: size, m: k, field: sorted(rng.sample(range(1, size + 1), k))}
            for name, v in center.items():
                a, b = s.small_bounds(name + "[$i]")
                x[name] = [rng.choice((a, v, min(v + 22, b))) for _ in range(size)]
            yield x

    return identify(s, oracle, models, probes(), log) if models else []


@dataclass(frozen=True)
class GroupSelection:
    n: str
    k: str
    fields: tuple
    width: int
    forms: tuple
    bias: int
    sign: int

    def describe(self):
        return {"topology": "selection", "operator": "group-residues", **asdict(self)}

    def evaluate(self, x):
        # Direct assignment by counts; the schedule eliminates most of these counts.
        d = len(self.forms)
        want = x[self.k] * self.width
        dp = {(0,) * d: 0}
        for i in range(x[self.n]):
            v = [a.value(x, i) for a in self.fields]
            scores = [sum(a * b for a, b in zip(w, v, strict=True)) for w in self.forms]
            more = dp.copy()
            for state, z in dp.items():
                if sum(state) >= want:
                    continue
                for j, w in enumerate(scores):
                    key = state[:j] + (state[j] + 1,) + state[j + 1 :]
                    value = z + w
                    if key not in more or more[key] < value:
                        more[key] = value
            dp = more
        best = max(
            z for state, z in dp.items() if sum(state) == want and all(i % self.width == 0 for i in state)
        )
        return best * self.sign + self.bias * x[self.k]

    def bounded_evaluate(self, x):
        if x[self.n] <= 14:
            return self.evaluate(x)

    def shape(self):
        # An optimal assignment differs from the unrestricted one by
        # recolorings and swaps. Delete any zero-sum subset of changes.
        d = len(self.forms)
        size = self.width ** (d - 1)
        radius = d - 1 if self.width == 2 else size - 1
        return d, size, radius

    def plans(self, s):
        n = s.fields[self.n]["max"]
        values = max(sum(abs(a) * c.maximum for c, a in zip(self.fields, w, strict=True)) for w in self.forms)
        if (values + abs(self.bias)) * n >= 1 << 60:
            return
        d, size, radius = self.shape()
        cells = n * d + (2 * radius + 2 + d) * size
        total = n * (s.domain.cases or {}).get("max", 1)
        for r in s.domain.constraints:
            if r["kind"] == "sum" and r["field"] == self.n:
                total = min(total, r["max"])
        yield Plan(
            "group-residues",
            "O(N (D R B + log N))",
            total * (d * size * (radius + 1) + d * n.bit_length()),
            cells,
            s.input_bytes() + 8 * cells + 65536,
            "int64",
            ("colored groups of equal size", "zero-sum exchange"),
        )

    def cpp(self, plan):
        from linear_fit import linear_cpp

        d, size, radius = self.shape()
        rows = [linear_cpp(w, ["1LL*" + a.cpp() for a in self.fields]) for w in self.forms]
        return f"""
        Answer solve(const Input& x){{
            constexpr int d={d},width={self.width},states={size},radius={radius};
            int n=x.{self.n},need=x.{self.k}*width;
            vector<array<long long,d>> items(n);
            for(int i=0;i<n;++i)items[i]={{{", ".join(rows)}}};
            // 各要素に最も有利な種類を選んだ場合の得点で並べる。
            auto best=[](const auto& a){{return *max_element(a.begin(),a.end());}};
            sort(items.begin(),items.end(),[&](const auto& a,const auto& b){{return best(a)>best(b);}});
            // 種類別の個数は組の大きさで割った余りだけが必要で、最後の種類は総数から決まる。
            int to[states][d];
            for(int s=0;s<states;++s){{
                int unit=1;
                for(int c=0;c<d-1;++c,unit*=width)
                    to[s][c]=s+unit*(s/unit%width==width-1?1-width:1);
                to[s][d-1]=s;
            }}
            constexpr long long neg=-(1LL<<62);
            using Table=array<array<long long,states>,radius+1>;
            Table dp;
            for(auto& row:dp)row.fill(neg);
            dp[0][0]=0;
            // 入れ替えのうち余りを変えない組は省ける。選択数の遅れが小さい場合だけ残す。
            for(int i=0;i<n;++i){{
                Table next;
                for(auto& row:next)row.fill(neg);
                for(int j=0;j<=radius;++j)for(int s=0;s<states;++s){{
                    long long v=dp[j][s];
                    if(v==neg)continue;
                    int h=j+(i<need);
                    if(h<=radius)next[h][s]=max(next[h][s],v);
                    if(h>0)for(int c=0;c<d;++c){{
                        auto& dst=next[h-1][to[s][c]];
                        dst=max(dst,v+items[i][c]);
                    }}
                }}
                dp=next;
            }}
            return {self.sign}*dp[0][0]+({self.bias}LL)*x.{self.k};
        }}"""


def infer_group_selection(s, oracle, seed, log):
    from random import Random

    from choices import columns, make_rows
    from identify import identify

    if (
        s.kind != "int64"
        or s.shifted
        or s.missing is not None
        or s.output.get("modulus_field")
        or len(s.lengths) != 1
        or any(r["kind"] not in ("bound", "sum") for r in s.domain.constraints)
    ):
        return []
    (n,) = s.lengths
    cols = columns(s, n)
    scalar = s.fields.keys() - {n} - {c.array for c in cols}
    if len(scalar) != 1 or not 2 <= len(cols) <= 5:
        return []
    (k,) = scalar
    bound = [r for r in s.domain.constraints if r["kind"] == "bound"]
    if len(bound) != 1:
        return []
    r = bound[0]
    w = r.get("coeff", [0])[-1]
    if (
        r != {"kind": "bound", "left": k, "right": n, "coeff": [0, 1, 0, w]}
        or not 2 <= w <= 4
        or any(s.small_bounds(name)[1] > maximum for name, maximum in s.domain.total.items())
        or s.fields[n]["type"] != "int"
        or s.fields[k]["type"] != "int"
        or s.fields[n]["min"] != w
        or s.fields[k]["min"] != 1
        or s.small_bounds(k)[0] != 1
        or s.small_bounds(k)[1] < 2
        or s.small_bounds(n)[0] != w
        or not 2 * w <= s.small_bounds(n)[1] <= 14
        or any(
            c.minimum != 0 or s.small_bounds(ref(c))[0] != 0 or s.small_bounds(ref(c))[1] < 12 for c in cols
        )
    ):
        return []

    def point(rows, t=1):
        return {n: len(rows), k: t, **make_rows(cols, rows)}

    zero = (0,) * len(cols)

    def measure(a, b=zero):
        return oracle.ask(point([a, b] + [zero] * (w - 2)))

    bias = measure(zero)
    if abs(bias) > 10**8:
        return []
    axes = [tuple(int(i == j) for i in range(len(cols))) for j in range(len(cols))]
    # Force a corner of the unknown piecewise linear objective, then
    # measure its slope by perturbing a different member of the same group.
    forms = set()
    for j in range(len(cols)):
        for anchor in (tuple(12 * v for v in axes[j]), tuple(12 * (1 - v) for v in axes[j])):
            value = measure(anchor)
            form = tuple(measure(anchor, axis) - value for axis in axes)
            if max(map(abs, form)) > 10**6:
                return []
            if sum(a * b for a, b in zip(anchor, form, strict=True)) == value - bias:
                forms.add(form)
    if not 2 <= len(forms) <= 5:
        return []
    models = [
        GroupSelection(n, k, cols, w, tuple(sorted(tuple(sign * a for a in f) for f in forms)), bias, sign)
        for sign in (1, -1)
    ]
    rng = Random(seed)
    probes = [
        point(
            [
                tuple(rng.randint(0, 12) for _ in cols)
                for j in range(2 * w + i % (s.small_bounds(n)[1] - 2 * w + 1))
            ],
            i % 2 + 1,
        )
        for i in range(18)
    ]
    return identify(s, oracle, models, probes, log)
