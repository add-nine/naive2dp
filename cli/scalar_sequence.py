"""Scalar recurrences with a nonzero first legal index and an unused validation tail."""

from dataclasses import asdict, dataclass
from math import comb

from indexed import Plan
from linear_fit import ObservedSystem, fit_integer, recurrence_frontier, solve_mod
from series_product import convolution_plan, prime


def solve(samples, order, mod):
    equations = [[*samples[i - order : i], samples[i]] for i in range(order, len(samples))]
    if mod:
        return solve_mod(equations, mod)
    coeff = fit_integer(((row[:-1], row[-1]) for row in equations), unique=True)
    if coeff and all(abs(x) < 2**30 for x in coeff):
        return coeff


def polynomial_cpp(powers, row, mod, sign=1):
    from recurrence import weighted_sum

    def term(i):
        if not i:
            return "Mint(1)"
        t = "inv" if i < 0 else "base"
        return t if abs(i) == 1 else f"{t}.pow({abs(i)})"

    return weighted_sum([((sign * c) % mod, term(i)) for i, c in zip(powers, row, strict=True) if c], mod)


@dataclass(frozen=True)
class Sequence:
    name: str
    start: int
    seeds: tuple
    weights: tuple
    mod: int
    parameter: str = ""
    powers: tuple = ()

    def describe(self):
        return {
            "topology": "scalar recurrence",
            "start": self.start,
            "order": len(self.weights),
            "weights": self.weights,
            "initial": self.seeds,
            "modulus": self.mod,
            **({"parameter": self.parameter, "powers": self.powers} if self.parameter else {}),
        }

    def evaluate(self, obj):
        n = obj[self.name] - self.start
        if self.parameter:
            # Specialize the same equations at this input. The coefficients
            # are functions in the original coordinates, never state names
            # from separately minimized realizations.
            basis = [pow(obj[self.parameter], j, self.mod) for j in self.powers]

            def resolve(rows):
                return tuple(sum(w * b for w, b in zip(row, basis, strict=True)) % self.mod for row in rows)

            return Sequence(
                self.name, self.start, resolve(self.seeds), resolve(self.weights), self.mod
            ).evaluate(obj)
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
            yield rational_plan(n, d, d * d + (100 + 4 * d * len(self.powers) if self.parameter else 0))
            if self.parameter:
                return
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

        def values(seq, sign=1):
            if self.parameter:

                def expression(row):
                    return polynomial_cpp(self.powers, row, self.mod, sign)

                return ", ".join(map(expression, seq))
            seq = [sign * x for x in seq]
            return ", ".join("LLONG_MIN" if x == -(2**63) else f"{x}LL" for x in seq)

        if plan.schedule == "rational-coefficient":
            setup = ""
            if self.parameter:
                setup = f"const Mint base=x.{self.parameter};"
                if min(self.powers) < 0:
                    setup += "const Mint inv=base.inv();"
            return f"""#include <atcoder/modint>
            Answer solve(const Input& x){{
                using Mint=atcoder::static_modint<{self.mod}>;
                long long n=x.{self.name}-{self.start};
                {setup}
                vector<Mint> p={{{values(self.seeds)}}}, q={{1,{values(reversed(self.weights), -1)}}};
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
    if len(schema.fields) == 3:
        from binomial_planes import infer_planes
        from digit_blocks import infer_runs

        return (
            infer_diagonal(schema, oracle, log)
            or infer_sums(schema, oracle, log)
            or infer_runs(schema, oracle, log)
            or infer_planes(schema, oracle, log)
        )
    if len(schema.fields) == 2:
        from algebraic_plane import infer_algebraic
        from component_laws import infer_labels
        from cycle_index import infer_moments
        from divisor_sums import infer_divisor_sum
        from exponential_rows import infer_exponential_rows
        from factor_series import infer_exclusion, infer_products
        from patches import infer_strip

        return (
            infer_labels(schema, oracle, log)
            or infer_window_recurrence(schema, oracle, log)
            or infer_delays(schema, oracle, log)
            or infer_dilations(schema, oracle, log)
            or infer_coefficients(schema, oracle, log)
            or infer_moments(schema, oracle, log)
            or infer_inverses(schema, oracle, log)
            or infer_exclusion(schema, oracle, log)
            or infer_products(schema, oracle, log)
            or infer_divisor_sum(schema, oracle, log)
            or infer_exponential_rows(schema, oracle, log)
            or infer_algebraic(schema, oracle, log)
            or infer_strip(schema, oracle, log)
        )
    if len(schema.fields) != 1 or schema.kind not in ("modular", "int", "int64"):
        return []
    name, spec = next(iter(schema.fields.items()))
    if spec["type"] not in ("int", "int64") or not 0 <= spec["min"] <= spec["max"] <= 2**63 - 1:
        return []
    lo, hi = schema.small_bounds(name)
    if lo != spec["min"]:
        return []
    if hi - lo < 12:
        if schema.kind == "modular":
            from cycle_index import infer_mixture

            return infer_mixture(
                schema, oracle, log, name, lo, hi, schema.output["modulus"]
            ) or infer_implicit(schema, oracle, log, name, lo, hi, schema.output["modulus"])
        return []
    mod = schema.output.get("modulus")
    if not mod and spec["max"] > 500_000_000:
        from digit_blocks import infer_transfers
        from digit_fold import infer_envelopes, infer_radices

        args = (schema, oracle, log, name, lo, hi)
        return (
            infer_staircase(*args) or infer_radices(*args) or infer_transfers(*args) or infer_envelopes(*args)
        )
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
    if not mod:
        from additive_closure import infer_chain

        return infer_chain(schema, oracle, log, name, lo, hi)
    if mod and lo == 1:
        from factor_series import infer_factors

        return (
            balanced(schema, oracle, log, name, samples, mod)
            or infer_factors(schema, oracle, log, name, samples, mod)
            or infer_implicit(schema, oracle, log, name, lo, hi, mod)
        )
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
class Kernel:
    """One coefficient sequence shared by all sizes, optionally in a binomial basis."""

    multiplicity: bool
    series: Boundary

    def values(self, n, mod):
        w = self.series.values(n + 1, mod)
        return [(v * comb(n, i)) % mod for i, v in enumerate(w)] if self.multiplicity else w

    def cpp(self, mod):
        choose = "fact[s]*inv[j]*inv[s-j]*" if self.multiplicity else ""
        tables = (
            ""
            if not choose
            else """
            vector<Mint> fact(n+1,1),inv(n+1);
            for(int i=1;i<=n;++i)fact[i]=fact[i-1]*i;
            inv[n]=fact[n].inv();
            for(int i=n;i>0;--i)inv[i-1]=inv[i]*i;"""
        )
        return f"""
            {self.series.cpp("w", "n+1", mod)}
            {tables}
            auto polynomial=[&](int s){{
                vector<Mint> f(s+1);
                for(int j=0;j<=s;++j)f[j]={choose}w[j];
                return f;
            }};"""


def kernels(row, mod):
    n = len(row) - 1
    for mult in (False, True):
        values = [v * pow(comb(n, i) if mult else 1, -1, mod) % mod for i, v in enumerate(row)]
        if seq := boundary(values, mod):
            yield Kernel(mult, seq)


@dataclass(frozen=True)
class Dilated:
    size: str
    index: str
    mod: int
    radix: int
    kernel: Kernel

    def describe(self):
        return dict(topology="F(z)=W(z) F(z^d)", **asdict(self))

    def evaluate(self, x):
        # Compare with the forward recurrence, independent of sectioning.
        w = self.kernel.values(x[self.size], self.mod)
        y = [1]
        for t in range(1, x[self.index] + 1):
            y.append(
                sum(
                    w[j] * y[(t - j) // self.radix]
                    for j in range(t % self.radix, min(t + 1, len(w)), self.radix)
                )
                % self.mod
            )
        return y[-1]

    def plans(self, s):
        n = s.fields[self.size]["max"]
        m = s.fields[self.index]["max"]
        if n >= min(self.mod, 1 << 28):
            return
        yield from convolution_plan("series-section", self.mod, m, n, 2 * n + 2, 10 * n, s.input_bytes())

    def cpp(self, plan):
        return f"""#include <atcoder/convolution>
        Answer solve(const Input& x){{
            using Mint=atcoder::static_modint<{self.mod}>;
            const int n=x.{self.size};
            long long k=x.{self.index};
            constexpr int d={self.radix};
            // 一段分の係数を全ての桁で共有する。
            {self.kernel.cpp(self.mod)}
            auto f=polynomial(n);
            vector<Mint> q{{1}};
            while(k){{
                // 後続の多項式の次数は d の倍数なので、余りが k と同じ項だけ残す。
                auto r=atcoder::convolution(q,f);
                q.clear();
                for(int j=k%d;j<ssize(r);j+=d)q.push_back(r[j]);
                if(q.empty())return 0;
                k/=d;
            }}
            return q[0].val();
        }}"""


def infer_dilations(s, oracle, log):
    from identify import identify
    from state_summary import samples

    if (
        s.kind != "modular"
        or s.domain.constraints
        or s.domain.cases
        or any(f["type"] not in ("int", "int64") or f["min"] < 0 for f in s.fields.values())
    ):
        return []
    p = s.output["modulus"]
    if p <= 7 or not prime(p):
        return []
    models = []
    fields = tuple(s.fields)
    for n, t in (fields, fields[::-1]):
        low, high = s.small_bounds(n)
        start, end = s.small_bounds(t)
        if low > 3 or not 6 <= high <= 64 or start > 1 or not 7 <= end <= 128:
            continue
        # W_0=1. Read a single connected slice and divide by F(z^d)
        # as a formal series. Never ask for coefficient zero if it is hidden.
        if not start and oracle.ask({n: 6, t: 0}) != 1:
            continue
        y = [1] + [oracle.ask({n: 6, t: i}) for i in range(1, 7)]
        if not any(y[1:]):
            continue
        for d in range(2, 6):
            w = [1]
            for i, v in enumerate(y[1:], 1):
                w.append((v - sum(w[i - j * d] * y[j] for j in range(1, i // d + 1))) % p)
            for kernel in kernels(w, p):
                models.append(Dilated(n, t, p, d, kernel))
    if not models:
        return []

    def tests():
        for m in models:
            lo, hi = s.small_bounds(m.index)
            for n in (3, 5, s.small_bounds(m.size)[1]):
                for i in (lo, 2, 3, 6, hi):
                    yield {m.size: n, m.index: i}
        yield from samples(s, 7391)

    return identify(s, oracle, models, tests(), log)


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


def reciprocal(row, exponential, mod):
    """With unit constant term both products are triangular involutions."""
    result = []
    for i, y in enumerate(row, 1):
        y += sum(result[i - j - 1] * row[j - 1] * (comb(i, j) if exponential else 1) for j in range(1, i))
        result.append(-y % mod)
    return result


@dataclass(frozen=True)
class Reciprocal:
    kernel: Sequence
    exponential: bool

    def describe(self):
        return {
            "topology": "reciprocal series",
            "product": "binomial" if self.exponential else "ordinary",
            "constant": 1,
            "kernel": self.kernel.describe(),
        }

    def evaluate(self, x):
        k = self.kernel
        row = [k.evaluate({**x, k.name: i}) for i in range(1, x[k.name] + 1)]
        return reciprocal(row, self.exponential, k.mod)[-1] if row else 1

    def plans(self, s):
        k = self.kernel
        n = s.fields[k.name]["max"]
        if self.exponential and n >= k.mod:
            return
        if (k.mod - 1) % (1 << (2 * n).bit_length()):
            return
        yield Plan(
            "reciprocal-series",
            "O(N log N + N × order)",
            n * (36 * max(1, n.bit_length()) + len(k.weights) + 6),
            24 * (n + 1),
            96 * (n + 1) + 4096,
            "modint",
            ("unit constant term", "radix-two transforms available at every doubling"),
        )

    def cpp(self, plan):
        from series_product import inverse_series

        k = self.kernel
        d = len(k.weights)

        def values(rows):
            return ", ".join(polynomial_cpp(k.powers, row, k.mod) for row in rows)

        inv = "const Mint inv=base.inv();" if min(k.powers) < 0 else ""
        norm = ""
        factor = ""
        if self.exponential:
            norm = """
            // 二項係数付きの積を通常の畳み込みに変える。
            Mint fact=1;
            for(int i=1;i<=n;++i)fact*=i;
            Mint invfact=fact.inv();
            for(int i=n;i>=1;--i){f[i]*=invfact; invfact*=i;}"""
            factor = "*fact"
        return f"""#include <atcoder/convolution>
        Answer solve(const Input& x){{
            using Mint=atcoder::static_modint<{k.mod}>;
            const int n=x.{k.name};
            const Mint base=x.{k.parameter};
            {inv}
            // 逆数側の係数を短い漸化式で生成する。
            const Mint weight[]={{{values(k.weights)}}};
            vector<Mint> f={{1, {values(k.seeds)}}};
            f.resize(n+1);
            for(int i={d + 1};i<=n;++i){{
                for(int j=0;j<{d};++j)f[i]+=weight[j]*f[i-{d}+j];
            }}
            {norm}
            {inverse_series()}
            return (reciprocal(f,n+1)[n]{factor}).val();
        }}"""


def infer_inverses(s, oracle, log):
    if (
        s.kind != "modular"
        or s.domain.constraints
        or s.domain.cases
        or any(v["type"] not in ("int", "int64") or v["min"] < 0 for v in s.fields.values())
    ):
        return []
    mod = s.output["modulus"]
    if mod >= 2**31 or not prime(mod):
        return []
    for index in s.fields:
        lo, hi = s.small_bounds(index)
        n = s.fields[index]["max"]
        if not (lo == s.fields[index]["min"] == 1 and 6 <= hi <= 128 and n < mod):
            continue
        if (mod - 1) % (1 << (2 * n).bit_length()):
            continue
        for exponential in (False, True):
            if result := infer_coefficients(s, oracle, log, (index, exponential)):
                return result
    return []


def infer_coefficients(schema, oracle, log, transform=None):
    """Fit a single shift equation on disjoint slices of two independent axes."""
    from history import matches_observations

    if (
        schema.kind != "modular"
        or schema.domain.constraints
        or any(spec["type"] not in ("int", "int64") or spec["min"] < 0 for spec in schema.fields.values())
    ):
        return []
    mod = schema.output["modulus"]
    if not prime(mod):
        return []
    names = tuple(schema.fields)
    for order in range(1, 5):
        for index, param in (names, names[::-1]):
            if transform and index != transform[0]:
                continue
            start, end = schema.small_bounds(index)
            low, high = schema.small_bounds(param)
            count = min(8, end - start)
            if (
                start != schema.fields[index]["min"]
                or not 5 <= end - start <= 512
                or high - low < 5
                or count < 2 * order
            ):
                continue
            can_invert = 0 < schema.fields[param]["min"] <= schema.fields[param]["max"] < mod

            def point(m, i, index=index, param=param, start=start):
                return {index: start + i, param: m}

            rows = {
                m: [oracle.ask(point(m, i)) for i in range(order)] for m in range(low, min(high, low + 7))
            }
            convert = None
            if transform:
                rows = {m: reciprocal(y, transform[1], mod) for m, y in rows.items()}

                # Both unit series transformations have the form
                # original[i] = offset(transformed[:i]) - transformed[i].
                # Inferred earlier terms remain local to the search.
                def convert(prefix, actual):
                    return (reciprocal([*prefix, 0], transform[1], mod)[-1] - actual) % mod

            systems = {}
            initial = {}
            basis = {}
            for span in range(1, min(4, len(rows) - 2) + 1):
                for neg in range(span + 1 if can_invert else 1):
                    powers = tuple(range(-neg, span - neg + 1))
                    if len(rows) * (count - order) < order * len(powers) + 2:
                        continue
                    b = {m: [pow(m, j, mod) for j in powers] for m in rows}
                    seeds = tuple(
                        solve_mod([b[m] + [y[i]] for m, y in rows.items()], mod) for i in range(order)
                    )
                    if not all(seeds):
                        continue
                    systems[powers] = ObservedSystem(order * len(powers), mod)
                    initial[powers] = seeds
                    basis[powers] = b
            if not systems:
                continue

            def features(h, m, y, basis=basis, order=order):
                return [a * b % mod for a in y[-order:] for b in basis[h][m]]

            fits = recurrence_frontier(
                schema, oracle, rows, count, systems, point, features, log, convert=convert
            )
            for powers, coeff in fits.items():
                step = len(powers)
                if not any(coeff[:step]) and not (transform and any(coeff)):
                    continue
                weights = tuple(coeff[j : j + step] for j in range(0, len(coeff), step))
                model = Sequence(index, start, initial[powers], weights, mod, param, powers)
                if transform:
                    model = Reciprocal(model, transform[1])
                if not matches_observations(schema, model, oracle):
                    continue
                # Check both a new parameter and an additional step.
                tests = [point(high, i) for i in dict.fromkeys((0, order, count, end - start))] + [
                    point(m, count) for m in (low, low + 2)
                ]
                if any(oracle.ask(x) != model.evaluate(x) for x in tests):
                    continue
                if not any(len({model.evaluate(point(m, i)) for i in range(count)}) > 1 for m in rows):
                    continue
                log("recurrence", order=order, axis=index, parameter=param, powers=powers)
                return [model]
    return []


@dataclass(frozen=True)
class Diagonal:
    """An observable diagonal supplies all the initial values before a moving boundary."""

    index: str
    cutoff: str
    parameter: str
    start: int
    seeds: tuple
    weights: tuple
    terms: tuple
    mod: int

    def describe(self):
        return {"topology": "diagonal extension", **asdict(self)}

    def evaluate(self, x):
        k = x[self.cutoff]
        c = x[self.parameter]
        row = [0] * self.start + [
            sum(a * pow(c, j, self.mod) for j, a in enumerate(p)) % self.mod for p in self.seeds
        ]
        for i in range(len(row), k + 1):
            row.append(
                sum(a * b for a, b in zip(self.weights, row[-len(self.weights) :], strict=True)) % self.mod
            )
        del row[k + 1 :]
        for i in range(k + 1, x[self.index] + 1):
            row.append(sum((u + v * c) * row[i - a * k - b] for a, b, u, v in self.terms) % self.mod)
        return row[-1]

    def plans(self, schema):
        size = schema.fields[self.index]["max"] + len(self.seeds) + 1
        yield Plan(
            "delayed-sequence",
            "O(N × terms)",
            size * (len(self.terms) * 3 + len(self.weights)) + 128,
            size,
            4 * size + 256,
            "modint",
        )

    def cpp(self, plan):
        from recurrence import weighted_sum

        d = len(self.weights)
        init = "".join(
            f"dp[{self.start + j}]={polynomial_cpp(range(len(p)), p, self.mod)};"
            for j, p in enumerate(self.seeds)
        )
        edge = weighted_sum([(a, f"dp[i - {d - j}]") for j, a in enumerate(self.weights) if a], self.mod)
        tail = []
        for a, b, u, v in self.terms:
            sub = "i" + (" - k" if a else "") + (f"{-b:+}" if b else "")
            tail.append(f"({polynomial_cpp(range(2), (u, v), self.mod)}) * dp[{sub}]")
        return f"""#include <atcoder/modint>
        Answer solve(const Input& x){{
            using Mint=atcoder::static_modint<{self.mod}>;
            const int n=x.{self.index}, k=x.{self.cutoff};
            const Mint base=x.{self.parameter};
            vector<Mint> dp(n+{d + 1});
            // 添字と境界が等しいときの値を順に求める。
            {init}
            for(int i={self.start + d};i<=k;++i)dp[i]={edge};
            // 境界を固定し、手前の項は対角線上の値で補う。
            for(int i=k+1;i<=n;++i)dp[i]={"+".join(tail)};
            return dp[n].val();
        }}"""


def infer_diagonal(s, oracle, log):
    from history import matches_observations
    from linear_fit import back_substitute

    rules = s.domain.constraints
    if (
        s.kind != "modular"
        or s.domain.cases
        or len(rules) != 1
        or rules[0]["kind"] != "bound"
        or any(t["type"] not in ("int", "int64") or t["min"] < 0 for t in s.fields.values())
    ):
        return []
    n, k = rules[0]["right"], rules[0]["left"]
    if (
        rules != [{"kind": "bound", "left": k, "right": n}]
        or n not in s.fields
        or k not in s.fields
        or n == k
    ):
        return []
    (c,) = s.fields.keys() - {n, k}
    m, h = s.small_bounds(n)
    low, high = s.small_bounds(k)
    lo, hi = s.small_bounds(c)
    mod = s.output["modulus"]
    if not (
        m == low == s.fields[k]["min"] == s.fields[n]["min"]
        and 1 <= m <= 8
        and m + 5 <= h <= 512
        and high >= m + 4
        and hi - lo >= 3
        and s.fields[n]["max"] < 2**30
        and 2 < mod < 2**31
        and prime(mod)
    ):
        return []

    def point(i, j, t):
        return {n: i, k: min(i, j), c: t}

    rows = {t: [oracle.ask(point(i, i, t)) for i in range(m, m + 5)] for t in range(lo, lo + 4)}
    for d in range(1, 3):
        weights = solve_mod([y[i - d : i + 1] for y in rows.values() for i in range(d, len(y))], mod)
        if weights:
            break
    else:
        return []
    seeds = tuple(solve_mod([[1, t, t * t, y[i]] for t, y in rows.items()], mod) for i in range(d))
    if not all(seeds):
        return []
    # At i=k+1 every predecessor must already exist, even for k=m.
    lags = ((0, 1), (1, 1 - m))
    system = ObservedSystem(2 * len(lags), mod)
    for j in range(m, m + 3):
        for i in (j + 1, j + 2):
            for t in rows:
                if len(system.pivots) == system.width:
                    break
                values = [oracle.ask(point(i - a * j - b, j, t)) for a, b in lags]
                features = [u for y in values for u in (y, t * y)]
                if system.predict(features) is None:
                    system.add(features, oracle.ask(point(i, j, t)), (i, j, t))
                    if system.failure:
                        return []
    if len(system.pivots) != system.width:
        return []
    coeff = back_substitute(system.pivots, mod)
    terms = tuple(
        (a, b, *coeff[2 * j : 2 * j + 2]) for j, (a, b) in enumerate(lags) if any(coeff[2 * j : 2 * j + 2])
    )
    if not any(a for a, *_ in terms):
        return []
    model = Diagonal(n, k, c, m, seeds, weights, terms, mod)
    if not matches_observations(s, model, oracle):
        return []
    for j in {m, m + 1, m + 3, m + 4}:
        x = point(m + 5, j, hi)
        if model.evaluate(x) != oracle.ask(x):
            return []
    log("recurrence", boundary=d, terms=terms, equations=system.evidence())
    return [model]


@dataclass(frozen=True)
class Staircase:
    """Recurrences whose forward differences are supported on integer powers."""

    name: str
    power: int
    first: int
    base: int
    coeff: tuple

    def describe(self):
        return {"topology": "sparse differences", **asdict(self)}

    def evaluate(self, x):
        # Evaluate the original recurrence directly on the observation window.
        n = x[self.name]
        if n == 1:
            return self.first
        a, b, c = self.coeff
        row = [0, self.first]
        total = self.base
        i = j = 2
        while i**self.power <= n:
            while j**self.power <= i:
                total += a + b * j + c * row[j]
                j += 1
            row.append(total)
            i += 1
        return self.base + sum(a + b * k + c * y for k, y in enumerate(row[2:], 2))

    def plans(self, s):
        n = s.fields[self.name]["max"]
        d = self.power

        def root(x):
            a, b = 0, 1 << ((x.bit_length() + d - 1) // d)
            while b - a > 1:
                m = (a + b) // 2
                if m**d <= x:
                    a = m
                else:
                    b = m
            return a

        r = root(n)
        width = root(r)
        a, b, c = map(abs, self.coeff)
        # A nonnegative majorant bounds every partial sum, including after
        # exchanging the order of the two sums.
        y = abs(self.base)
        bound = y + (r - 1) * (a + c * y) + b * (r * (r + 1) // 2 - 1)
        jumps = [0, 0]
        j = 2
        for i in range(2, width + 1):
            while j**d <= i:
                y += jumps[j]
                j += 1
            jumps.append(a + b * i + c * y)
            bound += c * jumps[-1] * (r - i**d + 1)
        if bound >= 2 ** (31 if s.kind == "int" else 63):
            return
        cases = (s.domain.cases or {}).get("max", 1)
        yield Plan(
            "power-difference",
            "O(N^(1/d²))",
            cases * (256 + width * 30),
            width + 1,
            16 * (width + 1) + 1024,
            "int128",
        )

    def cpp(self, plan):
        a, b, c = self.coeff
        return f"""
        Answer solve(const Input& x){{
            using Wide=__int128_t;
            long long n=x.{self.name};
            if(n==1)return {self.first}LL;
            auto power=[](Wide t){{return {"*".join(["t"] * self.power)};}};
            long long left=1,right=1LL<<{(63 + self.power - 1) // self.power};
            while(right-left>1){{
                long long mid=(left+right)/2;
                if(power(mid)<=n)left=mid;
                else right=mid;
            }}
            const Wide r=left, a={a}LL,b={b}LL,c={c}LL;
            Wide value={self.base}LL;
            // 差分が現れる添字だけを数え、定数項と一次の項を先に足す。
            Wide ans=value+(r-1)*(a+c*value)+b*(r*(r+1)/2-1);
            vector<Wide> delta(2);
            int j=2;
            for(int i=2;power(i)<=r;++i){{
                // 和の順序を交換し、同じ差分が参照される回数を掛ける。
                while(power(j)<=i)value+=delta[j++];
                delta.push_back(a+b*i+c*value);
                ans+=c*delta.back()*(r-power(i)+1);
            }}
            return ans;
        }}"""


def infer_staircase(s, oracle, log, name, lo, hi):
    from history import matches_observations

    if not (lo == 1 and 100 <= hi <= 10**6 and s.kind in ("int", "int64")):
        return []

    def f(i):
        return oracle.ask({name: i})

    for d in (2, 3, 4):
        stop = 2**d + 4
        if (stop + 1) ** d > hi:
            break
        if any(f(i) != f(2) for i in range(3, 2**d)):
            continue
        eq = [((1, i, f(i)), f(i**d) - f(i**d - 1)) for i in range(2, stop + 1)]
        if any(f(i**d) != f(i**d + 1) for i in range(2, stop)):
            continue
        coeff = fit_integer(eq, unique=True)
        if not coeff or not coeff[-1] or max(map(abs, (*coeff, f(1), f(2)))) >= 2**40:
            continue
        model = Staircase(name, d, f(1), f(2), coeff)
        if not any(model.plans(s)) or not matches_observations(s, model, oracle):
            continue
        if all(model.evaluate({name: i}) == f(i) for i in ((stop + 1) ** d - 1, (stop + 1) ** d, hi)):
            log("recurrence", support=d, coeff=coeff)
            return [model]
    return []


@dataclass(frozen=True)
class Balanced:
    key: str
    seeds: tuple
    arity: int
    product: bool
    mod: int

    def describe(self):
        return {"topology": "balanced split", **asdict(self)}

    def evaluate(self, x):
        from functools import cache

        @cache
        def visit(n):
            if n <= len(self.seeds):
                return self.seeds[n - 1]
            q, r = divmod(n, self.arity)
            a, b = visit(q), visit(q + 1) if r else 0
            if self.product:
                return pow(a, self.arity - r, self.mod) * pow(b, r, self.mod) % self.mod
            return ((self.arity - r) * a + r * b) % self.mod

        return visit(x[self.key])

    def plans(self, s):
        bits = s.fields[self.key]["max"].bit_length()
        yield Plan(
            "balanced-fold",
            "O(log N)",
            50 * bits,
            4 * bits,
            4096 + 512 * bits,
            "modint",
            ("at most two adjacent sizes per depth",),
        )

    def cpp(self, plan):
        d = len(self.seeds)
        k = self.arity
        return f"""#include <atcoder/modint>
        Answer solve(const Input& x){{
            using Mint=atcoder::static_modint<{self.mod}>;
            const Mint base[]={{{", ".join(map(str, self.seeds))}}};
            // ほぼ等分した後の大きさは、商と商に 1 を加えた値の二通り。
            map<long long,Mint> memo;
            auto f=[&](auto&& self,long long n)->Mint{{
                if(n<={d})return base[n-1];
                if(auto it=memo.find(n);it!=memo.end())return it->second;
                long long q=n/{k};
                int r=n%{k};
                auto a=self(self,q), b=r?self(self,q+1):Mint(0);
                return memo[n]={"a.pow(" + str(k) + "-r)*b.pow(r)" if self.product else "a*(" + str(k) + "-r)+b*r"};
            }};
            return f(f,x.{self.key}).val();
        }}"""


def balanced(s, oracle, log, name, y, mod):
    from identify import identify

    if not 24 <= len(y) or s.small_bounds(name)[1] > 512:
        return []
    for k in range(2, 7):
        models = []
        for multiply in (False, True):
            # Earliest valid boundary. Smaller prefixes are observations,
            # not recursive calls with size zero.
            cut = k - 1
            for n in range(k, len(y) + 1):
                q, r = divmod(n, k)
                a, b = y[q - 1], y[q]
                v = a ** (k - r) * b**r if multiply else a * (k - r) + b * r
                if v % mod != y[n - 1]:
                    cut = n
            if cut <= min(10, len(y) // 4):
                models.append(Balanced(name, tuple(y[:cut]), k, multiply, mod))
        if models:
            probes = ({name: i} for i in range(len(y) + 1, s.small_bounds(name)[1] + 1))
            return identify(s, oracle, models, probes, log)
    return []


@dataclass(frozen=True)
class Summation:
    axis: str
    depth: str
    exponent: str
    mod: int

    def describe(self):
        return {"topology": "finite differences", "operator": "iterated sum", **asdict(self)}

    def evaluate(self, x):
        n = x[self.axis]
        d = x[self.depth]
        k = x[self.exponent]
        if not d:
            return pow(n, k, self.mod)
        return sum(comb(n - i + d - 1, d - 1) * pow(i, k, self.mod) for i in range(1, n + 1)) % self.mod

    def plans(self, s):
        depth = s.fields[self.depth]["max"]
        power = s.fields[self.exponent]["max"]
        d = depth + power
        if d >= self.mod:
            return
        yield Plan(
            "sum-interpolation",
            "O((K+M) (M+log K))",
            (d + 1) * (2 * power.bit_length() + depth + 14),
            3 * d + 4,
            12 * d + 65536,
            "modint",
            ("degree K + M below the prime modulus",),
        )

    def cpp(self, plan):
        return f"""#include <atcoder/modint>
        Answer solve(const Input& x){{
            using Mint=atcoder::static_modint<{self.mod}>;
            const int m=x.{self.depth},k=x.{self.exponent},d=m+k;
            const Mint n=x.{self.axis};
            // 累積和を 1 回取るたびに多項式の次数が 1 上がる。
            int end=min(d,n.val());
            vector<Mint> y(end+1);
            for(int i=1;i<=end;++i)y[i]=Mint(i).pow(k);
            for(int t=0;t<m;++t)partial_sum(y.begin(),y.end(),y.begin());
            if(end<d||n==d)return y[end].val();
            // 等間隔の点でラグランジュ補間する。分子は左右からの積に分ける。
            vector<Mint> inv(d+1),left(d+1,1);
            Mint fac=1;
            for(int i=1;i<=d;++i){{
                fac*=i;
                left[i]=left[i-1]*(n-(i-1));
            }}
            inv[d]=fac.inv();
            for(int i=d;i>0;--i)inv[i-1]=inv[i]*i;
            Mint ans=0,right=1;
            for(int i=d;i>=0;--i){{
                Mint v=y[i]*left[i]*right*inv[i]*inv[d-i];
                ans+=((d-i)%2?-v:v);
                right*=n-i;
            }}
            return ans.val();
        }}"""


def infer_sums(s, oracle, log):
    from itertools import permutations

    from identify import identify

    if (
        s.kind != "modular"
        or s.domain.constraints
        or s.domain.cases
        or any(
            f["type"] not in ("int", "int64") or f["min"] < 0 or s.small_bounds(k)[1] > 128
            for k, f in s.fields.items()
        )
    ):
        return []
    p = s.output["modulus"]
    if not prime(p):
        return []
    probes = []
    models = []
    for n, m, k in permutations(s.fields):
        if not (
            s.fields[k]["min"] >= 1
            and s.small_bounds(m)[0] == 0
            and s.small_bounds(n)[0] == 0
            and min(s.small_bounds(j)[1] for j in (n, m, k)) >= 3
            and s.small_bounds(k)[0] == 1
            and s.fields[k]["max"] + s.fields[m]["max"] < p
        ):
            continue
        # The boundary is a power. Each increase of the second coordinate
        # must invert one backward difference in the first coordinate.
        for b in (2, 1, 3):
            for i, j in ((2, 0), (3, 0), (0, 1), (1, 1), (2, 1), (3, 1), (3, 2), (3, 3)):
                probes.append({n: i, m: j, k: b})
        models.append(Summation(n, m, k, p))
    return identify(s, oracle, models, probes, log)


@dataclass(frozen=True)
class SplitSeries:
    length: str
    degree: str
    mod: int
    first: int
    delta: int

    def describe(self):
        return {
            "topology": "series product",
            "operator": "split root",
            "exponents": [self.first, self.delta],
            **asdict(self),
        }

    def exponent(self, k):
        return self.first * k + self.delta * k * (k - 1) // 2

    def evaluate(self, x):
        n, m = x[self.length], x[self.degree]
        total = 0
        for k in range(n):
            shift = self.exponent(k)
            if shift > m:
                break
            dp = [1] + [0] * (m - shift)
            for cost in [n, *[self.exponent(i) for side in (k, n - 1 - k) for i in range(1, side + 1)]]:
                for i in range(cost, len(dp)):
                    dp[i] = (dp[i] + dp[i - cost]) % self.mod
            total += dp[-1]
        return total % self.mod

    def bounded_evaluate(self, x):
        if max(x.values()) <= 64:
            return self.evaluate(x)

    def plans(self, s):
        from math import isqrt

        n, m = s.fields[self.length]["max"], s.fields[self.degree]["max"]
        if max(m, n) > 10**7:
            return
        active = min(n, isqrt(2 * m // self.delta) + 2)
        yield Plan(
            "split-product",
            "O(M min(N,sqrt(M)))",
            (m + 1) * (4 * active + 5),
            2 * (m + 1),
            8 * (m + 1) + 65536,
            "modint",
        )

    def cpp(self, plan):
        return f"""
        #include <atcoder/modint>
        Answer solve(const Input& x){{
            using Mint=atcoder::static_modint<{self.mod}>;
            int n=x.{self.length},m=x.{self.degree};
            auto cost=[&](long long i){{return min(m+1LL,{self.first}*i+{self.delta}*i*(i-1)/2);}};
            vector<Mint> row(m+1),ans(m+1);
            row[0]=1;
            // 初めは全ての因子を右側に置く。目標次数より大きい因子は省略できる。
            for(int i=1;i<n&&cost(i)<=m;++i){{
                int d=cost(i);
                for(int j=d;j<=m;++j)row[j]+=row[j-d];
            }}
            for(int k=0;k<n&&cost(k)<=m;++k){{
                int shift=cost(k);
                for(int j=shift;j<=m;++j)ans[j]+=row[j-shift];
                if(k==n-1)break;
                // 分割点を一つ動かし、右端の因子を消してから左側の因子を加える。
                int r=cost(n-1-k),l=cost(k+1);
                for(int j=m;j>=r;--j)row[j]-=row[j-r];
                for(int j=l;j<=m;++j)row[j]+=row[j-l];
            }}
            Mint result=0;
            for(int j=m;j>=0;j-=n)result+=ans[j];
            return result.val();
        }}"""


def split_root(s, oracle, n, m, mod, seed, log):
    from random import Random

    from identify import identify

    h = s.small_bounds(m)[1]
    if not 8 <= h <= 30 or not 5 <= s.small_bounds(n)[1] <= 20:
        return []
    h = min(h, 12)
    # If G(z,q) is the generating series after removing the common
    # factor 1/(1-q^n), the proposed convolution is (1-z) B(z,q)^2.
    if any(oracle.ask({n: 1, m: i}) != 1 for i in (1, 2, 3)):
        return []
    acc = [0] * (h + 1)
    root = []
    shifts = []
    for i in range(1, 6):
        data = [1] + [oracle.ask({n: i, m: j}) for j in range(1, h + 1)]
        for j in range(h + 1):
            acc[j] = (acc[j] + data[j] - (data[j - i] if j >= i else 0)) % mod
        if i == 1:
            root.append(acc.copy())
            continue
        row = acc.copy()
        for l in range(1, i - 1):
            a, b = root[l], root[i - 1 - l]
            for j in range(h + 1):
                row[j] -= sum(a[k] * b[j - k] for k in range(j + 1))
        row = [t * pow(2, -1, mod) % mod for t in row]
        diff = [(a - b) % mod for a, b in zip(row, root[-1])]
        d = next((j for j, v in enumerate(diff) if v), None)
        if d is None:
            break
        if not d or diff[d:] != row[:-d]:
            return []
        shifts.append(d)
        root.append(row)
    if len(shifts) < 3:
        return []
    delta = shifts[1] - 2 * shifts[0]
    if not 1 <= delta <= 12:
        return []
    candidate = SplitSeries(n, m, mod, shifts[0], delta)
    if any(candidate.exponent(i) != v for i, v in enumerate(shifts, 1)) or not any(candidate.plans(s)):
        return []
    log("series-root", shifts=shifts)
    pts = [{n: i, m: j} for i in range(1, 6) for j in range(1, h + 1)]
    Random(seed).shuffle(pts)
    return identify(s, oracle, [candidate], pts, log)


@dataclass(frozen=True)
class ImplicitSeries:
    name: str
    mod: int
    p: tuple
    q: tuple

    def describe(self):
        return {"topology": "series", "operator": "F Q(F) = z P(F)", **asdict(self)}

    def evaluate(self, x):
        n = x[self.name]
        width = max(len(self.p), len(self.q) + 1)
        powers = [[0] * (n + 1) for _ in range(width)]
        powers[0][0] = 1
        # In F^j with j>=2, [z^i] uses only coefficients strictly below i.
        for i in range(1, n + 1):
            for j in range(2, min(i + 1, width)):
                powers[j][i] = sum(powers[j - 1][k] * powers[1][i - k] for k in range(1, i)) % self.mod
            v = sum(c * powers[j][i - 1] for j, c in enumerate(self.p))
            v -= sum(self.q[j] * powers[j + 1][i] for j in range(1, len(self.q)))
            powers[1][i] = v % self.mod
        return powers[1][n]

    def bounded_evaluate(self, x):
        if x[self.name] <= 64:
            return self.evaluate(x)

    def plans(self, s):
        n = s.fields[self.name]["max"]
        d = len(self.p) + len(self.q) - 2
        if n >= self.mod or not d:
            return
        yield Plan(
            "lagrange-series",
            "O(N D)",
            n * (8 * d + 3),
            4 * d,
            65536 + 40 * d,
            "modint",
            ("1..N and P(0) are units",),
        )

    def cpp(self, plan):
        from recurrence import residue_cpp

        d = len(self.p) + len(self.q) - 2
        h = [0] * (d + 1)
        t = [0] * (d + 1)
        for i, a in enumerate(self.p):
            for j, b in enumerate(self.q):
                h[i + j] += a * b
                t[i + j] += (i - j) * a * b

        def coeff(row):
            return ", ".join(
                residue_cpp(v % self.mod, self.mod)
                if v % self.mod <= 32 or v % self.mod >= self.mod - 32
                else str(v % self.mod)
                for v in row
            )

        return f"""
        #include <atcoder/modint>
        Answer solve(const Input& x){{
            using Mint=atcoder::static_modint<{self.mod}>;
            int n=x.{self.name};
            // ラグランジュ反転で (P/Q)^n の n-1 次係数を求め、n で割る。
            // 対数微分に使う P Q と x(P'Q-P Q') の係数を用意する。
            constexpr int d={d};
            const Mint h[]={{{coeff(h)}}},t[]={{{coeff(t)}}};
            Mint recent[d]={{1}},factorial=1;
            // k 次係数に k! と h[0] の k-n 乗を掛け、途中の除算を省く。
            for(int k=1;k<n;++k){{
                Mint next=0,scale=1;
                for(int i=1;i<=min(k,d);++i){{
                    next+=(t[i]*n-h[i]*(k-i))*scale*recent[i-1];
                    scale*=h[0]*(k-i);
                }}
                for(int i=d-1;i;--i)recent[i]=recent[i-1];
                recent[0]=next;
                factorial*=k+1;
            }}
            return (recent[0]*h[0]/factorial).val();
        }}"""


def infer_implicit(s, oracle, log, name, lo, hi, mod):
    # Solve the implicit equation directly on powers of the observed series.
    # Leave two equations beyond the number of parameters and two unseen terms.
    if lo != 1 or hi < 6 or not s.fields[name]["max"] < mod or not prime(mod):
        return []
    m = min(16, hi - 2)
    seq = [0] + [oracle.ask({name: i}) for i in range(1, m + 1)]
    if not seq[1]:
        return []
    cap = min(m - 3, 8)
    powers = [[1] + [0] * m, seq]
    for _ in range(cap):
        powers.append([sum(seq[j] * powers[-1][i - j] for j in range(1, i)) % mod for i in range(m + 1)])
    for degree in range(1, cap + 1):
        models = []
        for left in range(degree + 1):
            right = degree - left
            rows = []
            for i in range(2, m + 1):
                row = [powers[j][i - 1] for j in range(1, left + 1)]
                row.extend(-powers[j + 1][i] for j in range(1, right + 1))
                rows.append([*row, seq[i]])
            if (w := solve_mod(rows, mod)) is None:
                continue
            model = ImplicitSeries(name, mod, (seq[1], *w[:left]), (1, *w[left:]))
            if all(model.evaluate({name: i}) == seq[i] for i in range(1, m + 1)):
                models.append(model)
        if models:
            if len(models) != 1:
                return []
            log("implicit-series", model=models[0].describe(), terms=m)
            return models
    return []


@dataclass(frozen=True)
class WindowRecurrence:
    index: str
    width: str
    initial: Boundary
    lags: Boundary
    submasks: bool
    mod: int

    def describe(self):
        return {"topology": "recurrence", "operator": "growing order", **asdict(self)}

    def evaluate(self, x):
        n, d = x[self.index], x[self.width]
        y = self.initial.values(min(d, n + 1), self.mod)
        if d <= n:
            coeff = self.lags.values(d, self.mod)
            for i in range(d, n + 1):
                y.append(sum(w * y[i - j - 1] for j, w in enumerate(coeff)) % self.mod)
        return sum(v for j, v in enumerate(y) if not j & ~n) % self.mod if self.submasks else y[n]

    def bounded_evaluate(self, x):
        if x[self.index] * min(x[self.index] + 1, x[self.width]) <= 20000:
            return self.evaluate(x)

    def plans(self, s):
        d = s.fields[self.width]["max"]
        n = s.fields[self.index]["max"]
        b = 1 << (2 * d + 2).bit_length()
        if (self.mod - 1) % b or d >= 1 << 27:
            return
        work = 3 * b * (b.bit_length() - 1) * (n.bit_length() + 1)
        yield Plan(
            "subset-coefficient" if self.submasks else "window-coefficient",
            "O(D log D log N)",
            work,
            16 * b,
            64 * b + 65536,
            "modint",
            ("common initial sequence and common lag coefficients",),
        )

    def cpp(self, plan):
        from series_product import rational_halving

        return f"""
        #include <atcoder/convolution>
        Answer solve(const Input& x){{
            using Mint=atcoder::static_modint<{self.mod}>;
            using Poly=vector<Mint>;
            int d=x.{self.width};
            long long k=x.{self.index};
            // 初期値と漸化式の係数を、それぞれ指定された長さまで延ばす。
            {self.initial.cpp("init", "d", self.mod)}
            {self.lags.cpp("lag", "d", self.mod)}
            Poly q(d+1);
            q[0]=1;
            for(int i=0;i<d;i++)q[i+1]=-lag[i];
            init.resize(d);
            Poly p=atcoder::convolution(init,q);
            p.resize(d);
            {rational_halving(submasks=self.submasks)}
            return (p[0]/q[0]).val();
        }}
        """


def infer_window_recurrence(s, oracle, log):
    from history import matches_observations

    if (
        s.kind != "modular"
        or s.domain.constraints
        or s.domain.cases
        or s.missing is not None
        or any(f["type"] not in ("int", "int64") for f in s.fields.values())
    ):
        return []
    n, d = sorted(s.fields, key=lambda name: s.fields[name]["min"])
    if s.fields[n]["min"] != 0 or s.fields[d]["min"] != 1:
        return []
    a, b = s.small_bounds(n)
    lo, hi = s.small_bounds(d)
    mod = s.output["modulus"]
    width = min(hi - 1, (b - 4) // 2, 10)
    if a != 0 or lo != 1 or width < 5 or hi > 10000 or b > 5000 or not prime(mod):
        return []

    def observed(k):
        return [oracle.ask({n: i, d: k}) for i in range(2 * k + 4)]

    samples = observed(width)
    models = []
    for submasks in (False, True):
        y = samples.copy()
        if submasks:
            # The numerical prefix [0,t] is closed under taking submasks.
            # Undo the zeta transform even when its length isn't a power of two.
            for j in range(len(y).bit_length()):
                bit = 1 << j
                for i in range(len(y)):
                    if bit & i:
                        y[i] = (y[i] - y[i ^ bit]) % mod
        coef = solve(y, width, mod)
        if not coef:
            continue
        first = boundary(y[:width], mod)
        weights = boundary(coef[::-1], mod)
        if not first or not weights:
            continue
        model = WindowRecurrence(n, d, first, weights, submasks, mod)
        for k in (1, 2, width - 1, width + 1):
            probes = [{n: i, d: k} for i in sorted({0, k - 1, k, k + 1, 2 * k + 1, 2 * k + 2, b})]
            if any(model.evaluate(x) != oracle.ask(x) for x in probes):
                break
        else:
            if matches_observations(s, model, oracle):
                models.append(model)
    if len(models) != 1:
        return []
    log("window-recurrence", submasks=models[0].submasks, order=width)
    return models


@dataclass(frozen=True)
class ShiftProduct:
    """A product of step ratios that cancel except at the two ends."""

    slope: int
    offset: int
    shift: int

    def factor(self, n, k, mod):
        x = self.slope * n + self.offset
        v = 1
        for i in range(abs(self.shift)):
            v = v * (x + k + i) * pow(x + i, -1, mod) % mod
        return v if self.shift > 0 else pow(v, -1, mod)

    def cpp(self):
        term = "Mint(n)" if self.slope == 1 else f"Mint(n)*{self.slope}"
        start = f"Mint base={term}{self.offset:+d};"
        return f"""
        // 隣り合う項の比を掛けると、両端以外の因子は打ち消し合う。
        {start}
        Mint a=1,b=1;
        for(int i=0;i<{abs(self.shift)};++i){{
            a*=base+k+i;
            b*=base+i;
        }}
        Mint scale={"a/b" if self.shift > 0 else "b/a"};
        """


def infer_shift_product(rows, mod, low, high, last):
    # Unknown amplitude cancels between consecutive observations at
    # the same input. Solve for the common slope and the two offsets.
    # f(k+1) (s*n+k+b) = f(k) (s*n+k+a)
    eq = [[(v - u) * n, -u, v, (u - v) * k] for n, k, u, v in rows]
    if len(eq) < 5 or not (coef := solve_mod(eq, mod)):
        return None
    slope, top, bottom = (next((i for i in range(-16, 17) if i % mod == c), None) for c in coef)
    if None in (slope, top, bottom) or slope < 0 or top == bottom:
        return None
    if slope * low + min(top, bottom) < 1 or slope * high + last + max(top, bottom) > mod:
        return None
    return ShiftProduct(slope, min(top, bottom), top - bottom)
