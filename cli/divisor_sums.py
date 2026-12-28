"""Recover multiplicative local factors from a two-parameter summatory function."""

from dataclasses import asdict, dataclass
from functools import lru_cache
from itertools import permutations
from math import comb, isqrt

from identify import identify
from indexed import Plan
from series_product import prime


@lru_cache(maxsize=2048)
def factors(n):
    row = []
    p = 2
    while p * p <= n:
        if n % p == 0:
            k = 0
            while n % p == 0:
                k += 1
                n //= p
            row.append((p, k))
        p += 1
    if n > 1:
        row.append((n, 1))
    return tuple(row)


def sieve_cost(n):
    root = isqrt(n)
    composite = bytearray(root + 1)
    sieve = active = 0
    for p in range(2, root + 1):
        if composite[p]:
            continue
        for j in range(p * p, root + 1, p):
            composite[j] = 1
        power = p * p
        while power <= n:
            size = max(0, root - power + 1) + min(n // (root + 1), n // power)
            if power == p * p:
                sieve += size
            active += size
            power *= p
    return sieve, active


@dataclass(frozen=True)
class DivisorSum:
    bound: str
    length: str
    q: int
    degree: int
    complement: bool
    mod: int

    def describe(self):
        return dict(topology="multiplicative series", operator="prime power filter", **asdict(self))

    def accept(self, p, e):
        return sum(pow(p, self.degree * j, self.q) for j in range(e + 1)) % self.q != 0

    def term(self, n, m):
        value = 1
        good = True
        for p, e in factors(n):
            good &= self.accept(p, e)
            value = value * comb(m + e - 1, e) % self.mod
        return value if good != self.complement else 0

    def evaluate(self, x):
        return sum(self.term(i, x[self.length]) for i in range(1, x[self.bound] + 1)) % self.mod

    def bounded_evaluate(self, x):
        if x[self.bound] <= 2048:
            return self.evaluate(x)

    def plans(self, s):
        n = s.fields[self.bound]["max"]
        if n > 10**11 or n.bit_length() >= self.mod:
            return
        size = isqrt(n) + n // (isqrt(n) + 1)
        sieve, active = sieve_cost(n)
        cells = (size + 1) * (self.q + 3)
        yield Plan(
            "prime-quotients",
            "O(q N^(3/4) / log N)",
            (2 * self.q + 4) * sieve + 12 * active + cells,
            cells,
            8 * cells + 65536,
            "modint",
            (
                "first differences are a product of prime-power weights, possibly complemented",
                "each exponent splits freely over the sequence positions",
                "the nonzero local factors are geometric sums modulo a prime",
            ),
        )

    def cpp(self, plan):
        from pathlib import Path
        from string import Template

        return Template(Path(__file__).with_suffix(".cpp.in").read_text()).substitute(
            MOD=self.mod,
            N=self.bound,
            M=self.length,
            Q=self.q,
            BASE=", ".join(str(pow(r, self.degree, self.q)) for r in range(self.q)),
            ANSWER="total[size] - keep[size]" if self.complement else "keep[size] + 1",
        )


def infer_divisor_sum(s, oracle, log):
    if (
        s.kind != "modular"
        or len(s.fields) != 2
        or s.domain.constraints
        or s.domain.cases
        or any(f["type"] not in ("int", "int64") or f["min"] != 1 for f in s.fields.values())
    ):
        return []
    mod = s.output["modulus"]
    if not prime(mod):
        return []
    for n, m in permutations(s.fields):
        lo, a = s.small_bounds(n)
        low, b = s.small_bounds(m)
        if not (lo == low == 1 and 16 <= a <= 2048 and 2 <= b and s.fields[n]["max"] <= 10**11):
            continue
        unit = oracle.ask({n: 1, m: 1})
        if unit not in (0, 1):
            continue
        models = [DivisorSum(n, m, q, d, unit == 0, mod) for q in (2, 3, 5, 7) for d in range(q)]
        # Differences at prime powers isolate each local factor. Mixed
        # products are left to test the factorization independently.
        for v in range(2, min(128, a) + 1):
            if len(factors(v)) != 1 or len({h.term(v, 1) for h in models}) < 2:
                continue
            diff = (oracle.ask({n: v, m: 1}) - oracle.ask({n: v - 1, m: 1})) % mod
            models = [h for h in models if h.term(v, 1) == diff]
            if not models:
                break
        probes = (
            {n: i, m: j}
            for i in (2, 3, 4, 5, 6, 7, 8, 9, 10, 12, 14, 15, 16, a)
            for j in range(2, min(4, b) + 1)
        )
        if found := identify(s, oracle, models, probes, log):
            return found
    return []
