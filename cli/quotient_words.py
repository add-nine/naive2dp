"""View a ratio as a word, with a cheap inverse for prefix/suffix experiments."""

from dataclasses import asdict, dataclass
from functools import cache
from itertools import pairwise
from random import Random

from history import matches_observations
from indexed import Plan
from linear_fit import linear_cpp
from residual import Unsupported
from series_product import prime
from vector_series import PolynomialSeries, fit_polynomial_series


def ratio(word):
    # The empty continuation represents equality. Stopping there instead of
    # at zero makes every word over positive integers canonical, even [...,1].
    u = v = 1
    for q in reversed(word):
        u, v = v, u + q * v
    return u, v


def quotients(u, v):
    while u != v:
        q = (v - 1) // u
        yield q
        u, v = v - q * u, u


def step_bound(span, minimum):
    # Deleting smaller letters and decreasing the others can only shrink
    # the reconstructed pair. For minimum=1 this gives the Fibonacci bound.
    u = v = 1
    n = 0
    while u + v <= span:
        u, v = v, u + minimum * v
        n += 1
    return n - 1


@dataclass(frozen=True)
class QuotientWords:
    fields: tuple
    zero: tuple
    series: PolynomialSeries

    def describe(self):
        return {"topology": "Euclidean quotient word", **asdict(self)}

    def evaluate(self, x):
        values = [x[k] for k in self.fields]
        u, v = sorted(values if len(values) == 2 else [b - a for a, b in pairwise(values)])
        if not u:
            return self.zero[int(v > 0)]
        return self.series.evaluate({"digits": tuple(quotients(u, v))})

    bounded_evaluate = evaluate

    def plans(self, s):
        a = s.fields[self.fields[0]]
        span = 2 * a["max"] if len(self.fields) == 2 else a["max"] - a["min"]
        r = len(self.series.access)
        edges = self.series.edges
        weights = [sum(bool(x) for x in row) for row in edges]
        steps, nonunit = (step_bound(span, k) for k in (1, 2))
        work = steps * (weights[0] + 4) + nonunit * (sum(weights[1:]) + (len(edges) - 1) * r)
        cells = sum(weights) + 5 * r
        yield Plan(
            "quotient-words",
            "O(rank² degree log(span))",
            (work + 2 * r + 3) * (s.domain.cases or {}).get("max", 1),
            cells,
            s.input_bytes() + 65536 + 8 * cells,
            "modint",
            (
                "invariant under reflection and uniform scaling of positive gaps",
                "common polynomial realization on positive Euclidean quotients",
            ),
        )

    def cpp(self, plan):
        m = self.series
        rank = len(m.access)
        terms = [f"dp[{i}]" for i in range(rank)]

        def linear(row):
            return linear_cpp([v if v <= m.mod // 2 else v - m.mod for v in row], terms)

        def step(j):
            result = ""
            for e in m.edges[:0:-1]:
                term = linear(e[j::rank])
                if result:
                    result = f"({result})*z"
                    if term != "0LL":
                        result += f"+({term})"
                elif term != "0LL":
                    result = term
            return f"next[{j}]+=({result})*z;" if result else ""

        fields = [f"x.{k}" for k in self.fields]
        a, b = fields if len(fields) == 2 else [f"(long long){v}-{u}" for u, v in pairwise(fields)]
        base = ", ".join(linear(m.edges[0][j::rank]) for j in range(rank))
        extra = "\n".join(filter(None, map(step, range(rank))))
        return f"""
        #include <atcoder/modint>
        Answer solve(const Input& x){{
            using Mint=atcoder::static_modint<{m.mod}>;
            long long u={a},v={b};
            if(u>v)swap(u,v);
            if(!u)return v?{self.zero[1]}:{self.zero[0]};
            array<Mint,{rank}> dp{{{", ".join(map(str, m.initial[0]))}}};
            // 余りが 0 のときは商を 1 減らし、二数が等しくなったところで止める。
            while(u!=v){{
                long long q=(v-1)/u;
                v-=q*u;
                swap(u,v);
                // 商が 1 のときは定数項だけで更新できる。
                array<Mint,{rank}> next{{{base}}};
                {f"if(q>1){{Mint z=q-1; {extra}}}" if extra else ""}
                dp=next;
            }}
            return Mint({linear(m.terminal[0])}).val();
        }}"""


def infer_quotients(s, oracle, seed, log):
    keys = tuple(s.fields)
    f = s.fields[keys[0]]
    if (
        s.missing is not None
        or f["type"] not in ("int", "int64")
        or any(t != f for t in s.fields.values())
        or len({s.small_bounds(k) for k in keys}) != 1
    ):
        return []
    lo, hi = s.small_bounds(keys[0])
    if len(keys) == 3:
        if (
            s.domain.constraints != [{"kind": "bound", "left": a, "right": b} for a, b in pairwise(keys)]
            or f["max"] - f["min"] >= 1 << 63
        ):
            return []
    elif s.domain.constraints or lo != f["min"] or lo not in (0, 1):
        return []
    p = s.output["modulus"]
    if hi - lo < 24 or p < 7 or not prime(p):
        return []

    def observe(u, v, shift=0):
        values = (u, v) if len(keys) == 2 else (lo + shift, lo + shift + u, lo + shift + u + v)
        if max(values) > hi:
            raise Unsupported("ratio outside observation range")
        return oracle.ask(dict(zip(keys, values, strict=True)))

    # Establish the quotient projection before spending queries on a minor.
    zero = (observe(0, 0), observe(0, 1)) if len(keys) == 3 or lo == 0 else (0, 0)
    for u, v in ((0, 0), (0, 1), (1, 1), (1, 3), (2, 3), (3, 5)):
        if u == 0 and len(keys) == 2 and lo:
            continue
        expected = observe(u, v)
        if (
            observe(v, u) != expected
            or observe(2 * u, 2 * v) != expected
            or (len(keys) == 3 and observe(u, v, 7) != expected)
        ):
            return []

    @cache
    def query(w):
        return (observe(*ratio(tuple(v + 1 for v in w))),)

    # Infer degree on several sections, retaining at least one excess point.
    degree = 0
    for left, right in (((), ()), ((0,), ()), ((), (0,)), ((0,), (0,))):
        values = [query(left + (a,) + right)[0] for a in range(5)]
        for t in range(1, 5):
            values = [(b - a) % p for a, b in pairwise(values)]
            if any(values):
                degree = max(degree, t)
    if degree == 4:
        return []
    rng = Random(seed ^ 0x4712)
    try:
        params = fit_polynomial_series(query, degree, 0, 5, 1, p, rng, probe_symbols=2)
    except Unsupported as exc:
        log("quotient-words", declined=str(exc))
        return []
    series = PolynomialSeries("length", "digits", p, 1, 0, 0, 1, True, *params)
    model = QuotientWords(keys, zero, series)
    for _ in range(44):
        u = rng.randint(1, (hi - lo) // 2)
        v = rng.randint(u, hi - lo - u)
        if series.evaluate({"digits": tuple(quotients(u, v))}) != observe(u, v):
            return []
    if not matches_observations(s, model, oracle):
        return []
    log("quotient-words", degree=degree, rank=len(series.access), queries=query.cache_info().currsize)
    return [model]
