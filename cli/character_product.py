"""Recover local multiplicity series by observing alphabets of size one and two."""

from dataclasses import asdict, dataclass
from itertools import permutations
from math import factorial

from identify import consistent
from indexed import Plan
from linear_fit import solve_mod
from series_product import prime


def logarithmic_derivative(series, p):
    # Solve D F' = U F, D(0)=1. Leave two independent orders unused
    # as checks on the degree of the logarithmic derivative.
    n = len(series) - 1
    for width in range(1, min(n - 1, 7)):
        for deg in range(width):
            rows = []
            for i in range(1, n + 1):
                rows.append(
                    [
                        *(series[i - 1 - j] if j < i else 0 for j in range(width - deg)),
                        *(-(i - j) * series[i - j] if j < i else 0 for j in range(1, deg + 1)),
                        i * series[i],
                    ]
                )
            if solution := solve_mod(rows, p):
                cut = width - deg
                return solution[:cut], (1, *solution[cut:])


def reflect_product(row, den, p):
    # R(z) D(-z). Both signs use this product with opposite argument.
    out = [0] * (len(row) + len(den) - 1)
    for i, u in enumerate(row):
        for j, w in enumerate(den):
            out[i + j] = (out[i + j] + (-1 if j % 2 else 1) * u * w) % p
    return tuple(out)


@dataclass(frozen=True)
class CharacterProduct:
    axes: tuple
    mod: int
    lower: int
    exclusive: bool
    ordered: bool
    numerator: tuple
    denominator: tuple

    def describe(self):
        return dict(topology="group product", operator="multiplicity series", **asdict(self))

    def evaluate(self, x):
        # Direct product on the small XOR group, independent of character grouping.
        n, m, t = (x[k] for k in self.axes)
        f = [1]
        p = self.mod
        for i in range(1, n + 1):
            u = sum(c * f[i - 1 - j] for j, c in enumerate(self.numerator[:i]))
            v = sum(c * (i - j) * f[i - j] for j, c in enumerate(self.denominator[1:i], 1))
            f.append((u - v) * pow(i, -1, p) % p)
        w = 1 << m.bit_length()
        if t >= w:
            return 0
        dp = [[0] * w for _ in range(n + 1)]
        dp[0][0] = 1
        for v in range(self.lower, m + 1 - self.exclusive):
            for i in range(n, 0, -1):
                for j in range(1, i + 1):
                    if f[j]:
                        for r, b in enumerate(dp[i - j]):
                            y = r ^ v if j & 1 else r
                            dp[i][y] = (dp[i][y] + b * f[j]) % p
        return dp[n][t] * (factorial(n) if self.ordered else 1) % p

    def bounded_evaluate(self, x):
        if x[self.axes[0]] <= 18 and x[self.axes[1]] <= 24:
            return self.evaluate(x)

    def plans(self, s):
        n, m, _ = (s.fields[k]["max"] for k in self.axes)
        d = len(self.denominator) + max(len(self.denominator) - 1, len(self.numerator)) - 1
        if n >= self.mod or n > 1000000 or m >= 1 << 61:
            return
        cells = 2 * (n + 1) + 2 * d
        yield Plan(
            "character-product",
            "O(D N log(M+2))",
            (1 + 2 * m.bit_length()) * (6 * d + 3) * n,
            cells,
            4 * cells + 65536,
            "modint",
            (
                "independent multiplicities over a consecutive alphabet",
                "XOR aggregation",
                "rational logarithmic derivative",
            ),
        )

    def cpp(self, plan):
        from pathlib import Path
        from string import Template

        u, d = self.numerator, self.denominator

        def product(row):
            return ", ".join(
                str(x if x <= self.mod // 2 else x - self.mod) for x in reflect_product(row, d, self.mod)
            )

        return Template(Path(__file__).with_suffix(".cpp.in").read_text()).substitute(
            MOD=self.mod,
            N=self.axes[0],
            M=self.axes[1],
            X=self.axes[2],
            LOW=self.lower,
            ADD=int(not self.exclusive),
            U=product(u),
            D=product(d),
            SCALE="for(int i=2;i<=n;++i)ans*=i;" if self.ordered else "",
        )


def identify_product(axes, s, oracle, p):
    n, m, t = axes
    if (
        s.fields[n]["min"] != 1
        or s.fields[t]["min"] != 0
        or s.fields[m]["min"] not in (0, 1)
        or s.small_bounds(n)[1] < 6
        or min(s.small_bounds(k)[1] for k in (m, t)) < 5
    ):
        return

    def ask(a, b, c):
        return oracle.ask({n: a, m: b, t: c})

    unit = ask(1, 3, 1)
    if not unit or ask(1, 3, 2) != unit or ask(1, 3, 4):
        return
    low = int(ask(1, 3, 0) == 0)
    exclusive = ask(1, 3, 3) == 0
    single = low + exclusive
    if single < s.fields[m]["min"]:
        return
    # Two distinct symbols with multiplicity one have one or two orders.
    factor = ask(2, single + 1, low ^ (low + 1)) * pow(unit, -2, p) % p
    if factor not in (1, 2):
        return
    ordered = factor == 2
    f = [1]
    for i in range(1, min(9, s.small_bounds(n)[1]) + 1):
        y = ask(i, single, low * (i % 2))
        f.append(y * pow(factorial(i) if ordered else 1, -1, p) % p)
    if not (ratio := logarithmic_derivative(f, p)):
        return
    model = CharacterProduct(axes, p, low, exclusive, ordered, *ratio)
    for a, b, c in ((2, 3, 0), (3, 3, 2), (2, 4, 5), (5, 2, 1), (4, 5, 3)):
        if model.evaluate({n: a, m: b, t: c}) != ask(a, b, c):
            return
    if consistent(s, oracle, [model]):
        return model


def infer_character(s, oracle, log):
    if (
        s.kind != "modular"
        or s.domain.cases
        or s.domain.constraints
        or s.missing is not None
        or len(s.fields) != 3
        or any(
            f["type"] not in ("int", "int64")
            or f["min"] not in (0, 1)
            or s.small_bounds(k)[0] != f["min"]
            or s.small_bounds(k)[1] > 24
            for k, f in s.fields.items()
        )
    ):
        return []
    p = s.output["modulus"]
    if p <= 11 or not prime(p):
        return []
    for axes in permutations(s.fields):
        if model := identify_product(axes, s, oracle, p):
            log("identify", model=model.describe())
            return [model]
    return []
