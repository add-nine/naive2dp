"""Scalar recurrences with a nonzero first legal index and an unused validation tail."""

from dataclasses import asdict, dataclass

from indexed import Plan
from linear_fit import fit_integer, solve_mod


def solve(samples, order, mod):
    equations = [[*samples[i - order : i], samples[i]] for i in range(order, len(samples))]
    if mod:
        return solve_mod(equations, mod)
    coeff = fit_integer(((row[:-1], row[-1]) for row in equations), unique=True)
    if coeff and all(abs(x) < 2**30 for x in coeff):
        return coeff


@dataclass(frozen=True)
class Sequence:
    name: str
    start: int
    seeds: tuple
    weights: tuple
    mod: int

    def describe(self):
        return {
            "topology": "scalar recurrence",
            "start": self.start,
            "order": len(self.weights),
            "weights": self.weights,
            "initial": self.seeds,
            "modulus": self.mod,
        }

    def evaluate(self, obj):
        n = obj[self.name] - self.start
        d = list(self.seeds)
        if n < len(d):
            return d[n]
        for _ in range(len(d), n + 1):
            v = sum(a * b for a, b in zip(d, self.weights))
            d = d[1:] + [v % self.mod if self.mod else v]
        return d[-1]

    def plans(self, schema):
        n = schema.fields[self.name]["max"] - self.start
        d = len(self.seeds)
        if self.mod:
            yield rational_plan(n, d, d * d)
        yield Plan(
            "linear-sequence",
            "O(N × order)",
            (n + 1) * d,
            2 * d,
            16 * d + 256,
            "int128",
            ("all legal outputs fit the declared integer type",),
        )

    def cpp(self, plan):
        d = len(self.weights)

        def values(seq):
            return ", ".join("LLONG_MIN" if x == -(2**63) else f"{x}LL" for x in seq)

        if plan.schedule == "rational-coefficient":
            return f"""#include <atcoder/modint>
            Answer solve(const Input& x){{
                using Mint=atcoder::static_modint<{self.mod}>;
                long long n=x.{self.name}-{self.start};
                vector<Mint> p={{{values(self.seeds)}}}, q={{1,{values([-v for v in reversed(self.weights)])}}};
                // 初期値の多項式に分母を掛け、次数が分母より小さい部分を残す。
                for(int i={d}-1;i>0;--i)
                    for(int j=1;j<=i;++j)p[i]+=q[j]*p[i-j];
                {rational_cpp()}
            }}"""
        reduce = f"%{self.mod}" if self.mod else ""
        return f"""
        Answer solve(const Input& x){{
            // 最小の有効な添字から始め、直近の {d} 項を循環させる。
            array<long long,{d}> row={{{values(self.seeds)}}};
            constexpr array<long long,{d}> weight={{{values(self.weights)}}};
            long long n=x.{self.name}-{self.start};
            for(long long i={d};i<=n;++i){{
                __int128 sum=0;
                for(int j=0;j<{d};++j)sum+=(__int128)row[(i+j)%{d}]*weight[j];
                row[i%{d}]=sum{reduce};
            }}
            return row[n%{d}];
        }}
        """


def infer_sequence(schema, oracle, log):
    if len(schema.fields) == 2:
        return infer_delays(schema, oracle, log)
    if len(schema.fields) != 1 or schema.kind not in ("modular", "int", "int64"):
        return []
    name, spec = next(iter(schema.fields.items()))
    if spec["type"] not in ("int", "int64") or not 0 <= spec["min"] <= spec["max"] <= (
        2**63 - 1 if schema.kind == "modular" else 500_000_000
    ):
        return []
    lo, hi = schema.small_bounds(name)
    if lo != spec["min"] or hi - lo < 12:
        return []
    mod = schema.output.get("modulus")
    # Use a bounded prefix only. Even a finite declared range must have
    # observations that were never used to construct the coefficients.
    samples = [oracle.ask({name: i}) for i in range(lo, lo + min(40, (hi - lo) * 2 // 3))]
    if len(set(samples)) <= 1:
        return []
    for d in range(1, min(16, len(samples) // 2) + 1):
        oracle.budget.remaining()
        if not (coeff := solve(samples, d, mod)):
            continue
        model = Sequence(name, lo, tuple(samples[:d]), tuple(coeff), mod)
        if any(model.evaluate({name: lo + i}) != v for i, v in enumerate(samples)):
            continue
        for i in range(lo + len(samples), min(lo + len(samples) + 3, hi)):
            x = {name: i}
            if oracle.ask(x) != model.evaluate(x):
                return []
        for text in oracle.observed:
            x = schema.parse(text)
            if x[name] - lo > 512 or text in oracle.cache and oracle.cache[text] != model.evaluate(x):
                return []
        log("recurrence", order=d, terms=len(samples))
        return [model]
    return []


def rational_cpp():
    return """
    // Q(-x) を掛けると分母には偶数次の項しか残らない。
    // 求める次数の偶奇に合わせて分子を間引き、次数を半分にする。
    while(n){
        vector<Mint> a(p.size()), b(q.size());
        for(int j=0; j<int(q.size()); ++j){
            Mint v = j%2 ? -q[j] : q[j];
            for(int i=(n^j)&1; i<int(p.size()); i+=2) a[(i+j)/2] += p[i]*v;
            for(int i=j&1; i<int(q.size()); i+=2) b[(i+j)/2] += q[i]*v;
        }
        p.swap(a);
        q.swap(b);
        n >>= 1;
    }
    return p[0].val();"""


def rational_plan(n, d, extra=0, storage=0):
    # The constant term of the denominator stays one, even in a composite ring.
    return Plan(
        "rational-coefficient",
        "O(D² log N)",
        extra + (d + 1) ** 2 * (n.bit_length() + 1),
        4 * d + 2 + storage,
        16 * d + 4 * storage + 512,
        "modint",
    )


@dataclass(frozen=True)
class Boundary:
    initial: tuple
    weights: tuple

    def values(self, size, mod):
        a = list(self.initial)
        for _ in range(len(a), size):
            a.append(sum(c * a[-1 - i] for i, c in enumerate(self.weights)) % mod)
        return a[:size]

    def cpp(self, name, size, mod):
        from recurrence import weighted_sum

        initial = ", ".join(str(c if c <= mod // 2 else c - mod) for c in self.initial)
        terms = [(c, f"{name}[i-{j + 1}]") for j, c in enumerate(self.weights) if c]
        return f"""
        vector<Mint> {name}={{{initial}}};
        {name}.reserve({size});
        for(int i={len(self.initial)};i<{size};++i)
            {name}.push_back({weighted_sum(terms, mod)});"""


def boundary(samples, mod):
    # A boundary is a sequence in its own right. Require a surplus equation.
    if len(samples) >= 3 and not any(samples):
        return Boundary((0,), (0,))
    for d in range(1, min(4, (len(samples) - 1) // 2) + 1):
        if weights := solve(samples, d, mod):
            return Boundary(tuple(samples[:d]), tuple(reversed(weights)))


@dataclass(frozen=True)
class Delayed:
    index: str
    parameter: str
    start: int | None
    base: int
    terms: tuple
    left: Boundary
    middle: Boundary
    right: Boundary | None
    mod: int

    def describe(self):
        return {"topology": "parametric recurrence", **asdict(self)}

    def order(self, k):
        return max(a * k + b for a, b, _ in self.terms)

    def evaluate(self, obj):
        k = obj[self.parameter]
        n = obj[self.index] - (k if self.start is None else self.start)
        size = k - self.base + 1
        p = [self.left.values(size, self.mod)[-1]] + self.middle.values(self.order(k) - 1, self.mod)
        if self.right:
            p[-1] = self.right.values(size, self.mod)[-1]
        for i in range(n + 1):
            if i >= len(p):
                p.append(0)
            for a, b, c in self.terms:
                j = i - a * k - b
                if j >= 0:
                    p[i] += c * p[j]
            p[i] %= self.mod
        return p[n]

    def plans(self, schema):
        n = schema.fields[self.index]["max"]
        k = schema.fields[self.parameter]["max"]
        d = self.order(k)
        if max(k, d) >= 2**30:
            return
        extra = 4 * (2 * k + d)
        if n < 2**30:
            yield Plan(
                "delayed-sequence",
                "O(N × terms + K)",
                extra + (n + 1) * len(self.terms),
                2 * k + 2 * d + n + 1,
                4 * (2 * k + 3 * d + n + 1) + 512,
                "modint",
            )
        yield rational_plan(n, d, extra, 2 * k + d)

    def cpp(self, plan):
        pos = "k" if self.start is None else str(self.start)
        lags = [
            (f"k{b:+d}" if a else str(b), c if c <= self.mod // 2 else c - self.mod) for a, b, c in self.terms
        ]
        order = max(b for a, b, _ in self.terms if a)
        code = f"""#include <atcoder/modint>
        Answer solve(const Input& x){{
            using Mint=atcoder::static_modint<{self.mod}>;
            int k=x.{self.parameter}, d=k{order:+d};
            long long n=x.{self.index}-{pos};
            // 分母の漸化式を適用する前に、境界の寄与を分子に並べる。
            int len=k-{self.base}+1;
            {self.left.cpp("first", "len", self.mod)}
            {self.middle.cpp("inside", "d-1", self.mod)}
            vector<Mint> p(d);
            p[0]=first[len-1];
            for(int i=1;i<d;++i)p[i]=inside[i-1];
        """
        if self.right:
            code += self.right.cpp("last", "len", self.mod) + "p.back()=last[len-1];"
        if plan.schedule == "delayed-sequence":
            code += "p.resize(n+1); for(int i=0;i<=n;++i){"
            for lag, c in lags:
                code += f"if(i>=({lag}))p[i]+=p[i-({lag})]*({c});"
            code += "}return p[n].val();"
        else:
            code += "vector<Mint> q(d+1);q[0]=1;"
            for lag, c in lags:
                code += f"q[{lag}]-=Mint({c});"
            code += rational_cpp()
        return code + "}"


def numerator(rows, terms, mod):
    # Q(x)Y(x) has degree below deg Q. Its ends may depend on the
    # parameter; the intervening coefficients are shared by all rows.
    left, right, inner = [], {}, {}
    for k, row in rows.items():
        d = max(a * k + b for a, b, _ in terms)
        for i, y in enumerate(row):
            h = (y - sum(c * row[i - a * k - b] for a, b, c in terms if i >= a * k + b)) % mod
            if i == 0:
                left.append(h)
            elif i == d - 1:
                right[k] = h
            elif i < d:
                if inner.setdefault(i, h) != h:
                    return
            elif h:
                return
    first = boundary(left, mod)
    # When the first legal index is k, the last few rows can end before
    # the right boundary. Only the consecutive observed prefix can train it.
    if not first or not right or list(right) != list(rows)[: len(right)]:
        return
    for shared in (True, False):
        values = dict(inner)
        last = None
        if shared:
            if any(
                values.setdefault(max(a * k + b for a, b, _ in terms) - 1, h) != h for k, h in right.items()
            ):
                continue
        elif not (last := boundary(list(right.values()), mod)):
            continue
        if sorted(values) != list(range(1, len(values) + 1)):
            continue
        if body := boundary([values[i] for i in sorted(values)], mod):
            return first, body, last


def infer_delays(schema, oracle, log):
    from history import matches_observations
    from recurrence import sparse_laws

    if (
        schema.kind != "modular"
        or len(schema.fields) != 2
        or any(spec["type"] not in ("int", "int64") or spec["min"] < 0 for spec in schema.fields.values())
    ):
        return []
    mod = schema.output["modulus"]
    names = tuple(schema.fields)
    # Learn shifts rather than fitting a separate model for every order.
    lags = ((0, 1), (0, 2), (1, -1), (1, 0), (1, 1), (1, 2))
    for n, k in sorted((names, names[::-1]), key=lambda pair: -schema.fields[pair[0]]["max"]):
        lo, hi = schema.small_bounds(n)
        low, high = schema.small_bounds(k)
        if (
            hi > 100000
            or high > 100000
            or lo != schema.fields[n]["min"]
            or low != schema.fields[k]["min"]
            or not 2 <= low <= 8
            or high - low < 5
        ):
            continue
        moving = bool(schema.domain.constraints)
        if moving and (schema.domain.constraints != [{"kind": "bound", "left": k, "right": n}] or lo > low):
            continue
        if hi - lo < 12 or hi - lo < low + 7:
            continue
        rows = {}
        # Keep the highest parameter unseen. Never extend the oracle to illegal indices.
        for m in range(low, min(low + 9, high)):
            start = m if moving else lo
            if start > hi:
                break
            rows[m] = [oracle.ask({n: i, k: m}) for i in range(start, min(start + 24, hi + 1))]
        eq = [
            [row[i - a * m - b] for a, b in lags] + [row[i]]
            for m, row in rows.items()
            for i in range(m + 2, len(row))
        ]
        if len(eq) < 12:
            continue
        for law in sparse_laws(eq, mod, oracle.budget, 3):
            terms = tuple((*lags[j], c) for j, c in law)
            order = max((b for a, b, _ in terms if a), default=None)
            if order is None or low + order < 3:
                continue
            if edges := numerator(rows, terms, mod):
                model = Delayed(n, k, None if moving else lo, low, terms, *edges, mod)
                if matches_observations(schema, model, oracle):
                    log("recurrence", terms=terms, rows=len(rows))
                    return [model]
    return []
