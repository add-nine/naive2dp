"""Diagonal of shifted two-term powers with a learned first-return factor."""

from dataclasses import asdict, dataclass
from math import comb, prod

from identify import consistent
from indexed import Plan
from series_product import inverse_series, prime


@dataclass(frozen=True)
class DiagonalMoments:
    coordinates: tuple
    time: str
    stride: int
    scale: int
    ratios: tuple
    first: bool
    mod: int

    def describe(self):
        return dict(topology="diagonal product", operator="shifted binomial moments", **asdict(self))

    def evaluate(self, x):
        t = x[self.time]
        p = self.mod
        start = [x[k] for k in self.coordinates]
        origin = min(start)
        if any((v - origin) % self.stride for v in start):
            return 0

        def diagonal(d, n):
            y = sum(
                prod(comb(n, k - a) * pow(r, k - a, p) for a, r in zip(d, self.ratios, strict=True))
                for k in range(max(d), n + 1)
            )
            return pow(self.scale, n, p) * y % p

        d = [(v - origin) // self.stride for v in start]
        if not self.first:
            return diagonal(d, t)
        ret = [diagonal([0] * len(d), n) for n in range(t + 1)]
        a = []
        for n in range(t + 1):
            a.append((diagonal(d, n) - sum(v * ret[n - i] for i, v in enumerate(a))) % p)
        return a[-1]

    def bounded_evaluate(self, x):
        if x[self.time] <= 40:
            return self.evaluate(x)

    def plans(self, s):
        n = s.fields[self.time]["max"]
        w = 1 << (2 * n + 1).bit_length()
        p = self.mod
        if n > 1000000 or 2 * n >= p or (self.first and (p - 1) % w):
            return
        r = len(self.ratios)
        work = (1 + int(self.first)) * n * (2 * r**3 + 9 * r * r + 10)
        if self.first:
            work += 9 * w * w.bit_length()
        cells = 8 * n + 12 * w
        yield Plan(
            "diagonal-moments",
            "O(R³ T + T log T)" if self.first else "O(R³ T)",
            work,
            cells,
            4 * cells + 65536,
            "modint",
            ("independent two-term powers with identical stride", "translation invariant diagonal"),
        )

    def cpp(self, plan):
        from pathlib import Path
        from string import Template

        extract = "return a[t].val();"
        if self.first:
            extract = (
                inverse_series()
                + """
            // 初めてそろった後は同じ位置から再開する。その寄与を母関数の割り算で除く。
            auto b=reciprocal(diagonal({}),t+1);
            Mint ans=0;
            for(int i=0;i<=t;++i)ans+=a[i]*b[t-i];
            return ans.val();"""
            )
        return Template(Path(__file__).with_suffix(".cpp.in").read_text()).substitute(
            MOD=self.mod,
            R=len(self.ratios),
            T=self.time,
            STRIDE=self.stride,
            SCALE=self.scale,
            START=", ".join("x." + k for k in self.coordinates),
            WEIGHTS=", ".join(map(str, self.ratios)),
            EXTRACT=extract,
        )


def identify_axes(s, oracle, time, coords, p):
    def ask(t, start):
        return oracle.ask({time: t, **dict(zip(coords, start, strict=True))})

    r = len(coords)
    if ask(0, [1] * r) != 1 or ask(0, [0] * (r - 1) + [1]):
        return
    limit = min(s.small_bounds(k)[1] for k in coords)
    stride = next((v for v in range(1, limit // 2 + 1) if ask(1, [0] + [v] * (r - 1))), None)
    if not stride:
        return
    # A meeting in one step across the whole stride forces every move.
    # R singletons and one pair determine the rank-one product, including scale.
    single = [ask(1, [0 if i == j else stride for i in range(r)]) for j in range(r)]
    pair = ask(1, [0, 0] + [stride] * (r - 2))
    if not pair or not all(single):
        return
    scale = single[0] * single[1] * pow(pair, -1, p) % p
    ratios = tuple(v * pow(scale, -1, p) % p for v in single)
    for bits in range(1, (1 << r) - 1):
        if (
            ask(1, [0 if bits >> i & 1 else stride for i in range(r)])
            != scale * prod(ratios[i] for i in range(r) if bits >> i & 1) % p
        ):
            return
    ask(1, [0] * r)
    ask(2, [0] + [stride] * (r - 1))
    ask(3, [0, stride] + [2 * stride] * (r - 2))
    models = [DiagonalMoments(coords, time, stride, scale, ratios, first, p) for first in (False, True)]
    live = consistent(s, oracle, models)
    if len(live) == 1:
        return live[0]


def infer_diagonal(s, oracle, log):
    if (
        s.kind != "modular"
        or s.domain.cases
        or s.domain.constraints
        or s.missing is not None
        or not 4 <= len(s.fields) <= 6
        or any(
            f["type"] not in ("int", "int64")
            or f["min"] != 0
            or s.small_bounds(k)[0] != 0
            or not 3 <= s.small_bounds(k)[1] <= 24
            for k, f in s.fields.items()
        )
    ):
        return []
    p = s.output["modulus"]
    if not prime(p):
        return []
    for time in reversed(s.fields):
        coords = tuple(k for k in s.fields if k != time)
        if model := identify_axes(s, oracle, time, coords, p):
            log("identify", model=model.describe())
            return [model]
    return []
