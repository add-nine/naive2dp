"""Isolate the contribution of two endpoints, then learn a synchronous bit scan."""

from dataclasses import dataclass
from functools import cache, cached_property, lru_cache
from itertools import product
from random import Random

from history import matches_observations
from indexed import Plan
from linear_fit import pivot_mod, reduce_mod
from residual import Unsupported
from series_product import prime
from vector_series import Letters, VectorSeries, reconstruct
from weighted_history import multiply


def well_formed(m):
    """Prove zero padding and zero output on every word whose left >= right.
    This is a property of the recovered machine, not of the unknown function.
    """
    start = m.initial[0]
    if m.depth or multiply(start, m.matrices[0], m.mod) != start:
        return False
    # Follow equality/greater prefixes and close each reachable linear span.
    pivots = ({}, {})
    queue = [(0, start)]
    for larger, row in queue:
        if multiply(row, m.output, m.mod)[0]:
            return False
        residual = reduce_mod(row, pivots[larger], m.mod)
        if not any(residual):
            continue
        if not pivot_mod(residual, pivots[larger], m.mod, False):
            return False
        for a, mat in enumerate(m.matrices):
            i, j = a & 1, (a >> 1) & 1
            if larger or i >= j:
                queue.append((larger or i > j, multiply(residual, mat, m.mod)))
    return True


def word(i, j, v):
    return tuple(
        ((i >> b) & 1) + 2 * ((j >> b) & 1) + 4 * ((v >> b) & 1)
        for b in reversed(range((i | j | v).bit_length()))
    )


@dataclass(frozen=True)
class Interval:
    lower: str
    upper: str
    extra: str
    series: VectorSeries

    def describe(self):
        m = self.series
        return {
            "topology": "interval sum",
            "axes": [self.lower, self.upper],
            "extra": self.extra,
            "dimension": len(m.output),
            "basis": m.coordinates,
            "observables": m.observables,
            "checked": ["leading zero invariant", "zero on reversed endpoints"],
        }

    @cached_property
    def aggregate(self):
        # Sum over suffixes using terminal column vectors. The generated
        # program propagates row vectors in the opposite direction.
        m = self.series

        @lru_cache(maxsize=8192)
        def suffix(w, free_l, free_r):
            if not w:
                return tuple(v[0] for v in m.output)
            a = w[0]
            lo = a & 1
            hi = (a >> 1) & 1
            sums = [0] * len(m.output)
            for i in range(0 if free_l else lo, 2):
                for j in range(2 if free_r else hi + 1):
                    tail = suffix(w[1:], free_l or i > lo, free_r or j < hi)
                    rows = m.maps.matrices[(a & 4) + i + 2 * j]
                    for z, row in zip(tail, rows, strict=True):
                        if z:
                            for k, c in row:
                                sums[k] += z * c
            return tuple(v % m.mod for v in sums)

        return suffix

    def evaluate(self, x):
        w = word(x[self.lower] - 1, x[self.upper], x.get(self.extra, 0))
        tail = self.aggregate(w, False, False)
        return sum(v * w for v, w in zip(self.series.initial[0], tail, strict=True)) % self.series.mod

    def plans(self, s):
        d = len(self.series.output)
        for shared in (False, True):
            work, cells = self.series.maps.cost(shared)
            yield Plan(
                "interval-bits",
                "O(log(U) × (rank + nonzeros per symbol))",
                63 * 16 * (work + 2 * d),
                10 * d + cells,
                65536 + 8 * (10 * d + cells),
                "modint",
                ("shared sums" if shared else "independent rows",),
            )

    def cpp(self, plan):
        m = self.series
        tables, body = m.maps.cpp(plan.assumptions[0] == "shared sums")
        alpha = ", ".join(map(str, m.initial[0]))
        beta = ", ".join(str(t[0]) for t in m.output)
        return f"""#include <atcoder/modint>
        Answer solve(const Input& x){{
            using Mint=atcoder::static_modint<{m.mod}>;
            constexpr int d={len(m.output)};
            using Row=array<Mint,d>;
            const Row initial={{{alpha}}},finish={{{beta}}};
            {tables}
            long long l=x.{self.lower}-1,r=x.{self.upper},v={"x." + self.extra if self.extra else "0"};
            // 左端が下限を超えたか、右端が上限を下回ったかを 2 ビットで持つ。
            array<Row,4> state{{}};
            state[0]=initial;
            for(int bit=62;bit>=0;--bit){{
                array<Row,4> total{{}};
                int lo=l>>bit&1,hi=r>>bit&1;
                for(int t=0;t<4;++t){{
                    const auto& dp=state[t];
                    for(int u=(t&1)?0:lo;u<2;++u)for(int w=0;w<=((t&2)?1:hi);++w){{
                        int a=u+2*w+4*(v>>bit&1);
                        int to=t|(u>lo)|((w<hi)<<1);
                        Row next{{}};
                        {body}
                        for(int i=0;i<d;++i)total[to][i]+=next[i];
                    }}
                }}
                state=total;
            }}
            Mint ans=0;
            for(auto& row:state)for(int i=0;i<d;++i)ans+=row[i]*finish[i];
            return ans.val();
        }}"""


def interval_models(s, oracle, log):
    rules = s.domain.constraints
    if (
        len(rules) != 1
        or rules[0]["kind"] != "bound"
        or rules[0].get("coeff")
        or s.domain.cases
        or any(v["type"] not in ("int", "int64") for v in s.fields.values())
    ):
        return []
    a, b = rules[0]["left"], rules[0]["right"]
    extra = next(iter(s.fields.keys() - {a, b}), "")
    if a == b or a not in s.fields or b not in s.fields:
        return []
    mod = s.output["modulus"]
    if mod >= 2**31 or not prime(mod):
        return []
    if any(s.fields[k]["min"] != 1 or s.small_bounds(k)[0] != 1 for k in (a, b)):
        return []
    if extra and (s.fields[extra]["min"] != 0 or s.small_bounds(extra)[0] != 0):
        return []
    bits = 2 if extra else 3
    size = 2 ** (2 * bits)
    limits = [s.small_bounds(k)[1] for k in (a, b)]
    if min(limits) < size - 1 or max(limits) > 128 or extra and s.small_bounds(extra)[1] < size - 1:
        return []

    def obj(i, j, v):
        return {a: i + 1, b: j, **({extra: v} if extra else {})}

    @cache
    def score(i, j, v):
        if i >= j:
            return 0
        x = obj(i, j, v)
        if not s.within_small(x) or not s.domain.legal(x):
            raise Unsupported("unavailable endpoint")
        return oracle.ask(x)

    def query(w):
        i = j = v = 0
        for sym in w:
            i = 2 * i + (sym & 1)
            j = 2 * j + ((sym >> 1) & 1)
            v = 2 * v + (sym >> 2)
        if i >= j:
            return (0,)
        y = score(i, j, v) - score(i + 1, j, v) - score(i, j - 1, v) + score(i + 1, j - 1, v)
        return (y % mod,)

    symbols = "abcdefgh" if extra else "abcd"

    def evidence():
        yield from product(range(len(symbols)), repeat=2)

    try:
        ms = reconstruct(
            Letters("", (), "", symbols), 12345, 0, 2 * bits + 1, mod, 1, query, evidence, block=bits
        )
        if not ms or not well_formed(ms[0]):
            return []
        m = ms[0]
        # Audit sparse events on longer words: draw both zero and nonzero
        # predictions, rather than allowing a constant predictor to dominate.
        rng = Random(29656)
        hits = misses = 0
        for _ in range(2048):
            j = rng.randint(size - 1, limits[1])
            i = rng.randrange(min(j, limits[0] - 1))
            v = rng.randrange(min(s.small_bounds(extra)[1] + 1, 2 * j + 1)) if extra else 0
            w = word(i, j, v)
            pred = m.predict(w)
            if (pred[0] and hits < 12) or (not pred[0] and misses < 18):
                if pred != query(w):
                    return []
                hits += int(bool(pred[0]))
                misses += int(not pred[0])
            if hits >= 12 and misses >= 18:
                break
        if hits < 3:
            return []
    except Unsupported:
        return []
    log(
        "interval-bits",
        rank=len(m.output),
        positive=hits,
        zero=misses,
        observations=score.cache_info().currsize,
    )
    # The two coordinate bases are equivalent by construction.
    return (
        [Interval(a, b, extra, q) for q in ms]
        if matches_observations(s, Interval(a, b, extra, m), oracle)
        else []
    )
