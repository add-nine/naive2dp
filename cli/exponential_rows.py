"""Recover a growing, triangular basis of exponential polynomials.

Differences reveal the bases, independently of their coefficients.
Two boundary sequences of the coefficient triangle reveal latent
normalization factors before fitting its nearest-neighbor recurrence.
"""

import itertools
from dataclasses import asdict, dataclass
from math import isqrt

from identify import consistent
from indexed import Plan
from linear_fit import linear_cpp, solve_mod
from series_product import prime


def difference(row, root, p):
    return [(b - root * a) % p for a, b in itertools.pairwise(row)]


def root_of(row, p):
    """Find the unique nonzero r for y(i)=(a+b i) r^i."""
    if len(row) < 4:
        return None
    a, b, c, d = row[:4]
    det = (a * c - b * b) % p
    if det:
        r = (a * d - b * c) * pow(2 * det, -1, p) % p
    elif a:
        r = b * pow(a, -1, p) % p
    else:
        return None
    if r and not any(difference(difference(row, r, p), r, p)):
        return r
    return None


def decompose(row, bases, p):
    matrix = []
    for j, v in enumerate(row, 1):
        terms = []
        for r in bases:
            z = pow(r, j, p)
            terms.extend([z, z * j])
        matrix.append(terms + [v])
    return solve_mod(matrix, p)


def normalize(rows, p):
    # b[n,k] = (1 + u*(n-1) + v*(k-1)) c[n,k]. At k=1,
    # c is geometric. At k=2, c is a sum of two geometric sequences
    # and one root is known, hence removable by two differences.
    first = [r[0] for r in rows]
    r = root_of(first, p)
    if r is None or not first[0]:
        return None
    u = (first[1] * pow(first[0] * r, -1, p) - 1) % p
    if not u:
        return 0, 0
    second = [0] + [r[1] for r in rows[1:]]
    t = root_of(difference(difference(second, r, p), r, p), p)
    if t is None:
        return None
    h = 1
    for j in range(2, len(second)):
        h = (r * h + pow(t, j - 1, p)) % p
        if h:
            scale = (second[j] * pow(h, -1, p) - second[1]) * pow(u * (j - 1), -1, p) % p
            if scale:
                return u, (second[1] * pow(scale, -1, p) - 1 - u) % p
    return None


def neighbors(row):
    return enumerate(zip(row + [0], [0] + row), 1)


def transfer(rows, p):
    equations = []
    for prev, cur in itertools.pairwise(rows):
        for k, (stay, move) in neighbors(prev):
            equations.append([stay, k * stay, move, k * move, cur[k - 1]])
    return solve_mod(equations, p)


def fit(rows, p):
    constant = [list(r[::2]) for r in rows]
    linear = [list(r[1::2]) for r in rows]
    marked = any(any(row) for row in linear)
    if not marked:
        coeff = transfer(constant, p)
        if coeff:
            return False, (0, 0), constant[0][0], 0, coeff, (0,) * 6
        return None
    scale = normalize(linear, p)
    if not scale:
        return None
    u, v = scale
    weights = []
    for i, row in enumerate(linear):
        den = [(1 + u * i + v * j) % p for j in range(len(row))]
        if not all(den):
            return None
        weights.append([a * pow(t, -1, p) % p for a, t in zip(row, den)])
    coeff = transfer(weights, p)
    if not coeff:
        return None
    # The constant channel propagates with the same transfer, plus
    # a quadratic local contribution from the unmarked weights.
    a, b, c, d = coeff
    equations = []
    for i, prev in enumerate(constant[:-1]):
        for (k, (x, y)), (_, (z, w)) in zip(neighbors(prev), neighbors(weights[i])):
            rhs = constant[i + 1][k - 1] - (a + b * k) * x - (c + d * k) * y
            equations.append([z, k * z, k * k * z, w, k * w, k * k * w, rhs])
    toll = solve_mod(equations, p)
    if toll:
        return True, scale, weights[0][0], constant[0][0], coeff, toll
    return None


@dataclass(frozen=True)
class ExponentialRows:
    axes: tuple
    mod: int
    root: int
    step: int
    marked: bool
    scale: tuple
    seed: int
    initial: int
    coeff: tuple
    toll: tuple

    def describe(self):
        return dict(topology="triangular array", operator="exponential modes", **asdict(self))

    def evaluate(self, x):
        n, m = sorted(x[k] for k in self.axes)
        p = self.mod
        row = [self.seed]
        cost = [self.initial]
        a, b, c, d = self.coeff
        e, f, g, h, i, j = self.toll
        for _ in range(1, n):
            nr = []
            nc = []
            for (k, (x0, y0)), (_, (x1, y1)) in zip(neighbors(row), neighbors(cost)):
                nr.append(((a + b * k) * x0 + (c + d * k) * y0) % p)
                nc.append(
                    (
                        (a + b * k) * x1
                        + (c + d * k) * y1
                        + (e + f * k + g * k * k) * x0
                        + (h + i * k + j * k * k) * y0
                    )
                    % p
                )
            row, cost = nr, nc
        u, v = self.scale
        return (
            sum(
                (s + (1 + (n - 1) * u + k * v) * w * (m if self.marked else 1))
                * pow(self.root + k * self.step, m, p)
                for k, (s, w) in enumerate(zip(cost, row))
            )
            % p
        )

    def bounded_evaluate(self, x):
        if min(x[k] for k in self.axes) <= 32:
            return self.evaluate(x)

    def plans(self, s):
        a, b = self.axes
        n, m = sorted([s.fields[a]["max"], s.fields[b]["max"]])
        bound = s.domain.bounds.products
        n = min(n, isqrt(bound.get((a, b), bound.get((b, a), n * m))))
        if n >= 1 << 30:
            return
        yield Plan(
            "exponential-rows",
            "O(min(H,W)^2 + min(H,W) log max(H,W))",
            16 * n * n + 2 * n * m.bit_length(),
            6 * (n + 1),
            24 * (n + 1) + 65536,
            "modint",
            (
                "symmetric in both arguments",
                "exponential bases in arithmetic progression with multiplicity at most two",
                "triangular coefficient recurrence with affine weights and quadratic local score",
            ),
        )

    def cpp(self, plan):
        a, b = self.axes

        def expr(row, terms=("1", "z", "z*z")):
            reduced = [x % self.mod for x in row]
            return linear_cpp(
                [w if w <= self.mod // 2 else w - self.mod for w in reduced], terms[: len(row)]
            ).replace("LL", "")

        stay = expr(self.coeff[:2])
        move = expr(self.coeff[2:])
        base = expr((self.root - self.step, self.step), ("1", "Mint(k)"))
        init = update = weight = ""
        term = "ways[k]"
        if self.marked:
            u, v = self.scale
            init = f"vector<Mint> cost(n+1); cost[1]={self.initial};"
            update = f"""
                Mint add={expr(self.toll[:3])}, inc={expr(self.toll[3:])};
                cost[k]=stay*cost[k]+move*cost[k-1]+add*ways[k]+inc*ways[k-1];"""
            weight = f"Mint weight={expr((1 - u - v, u, v), ('1', 'Mint(n)', 'Mint(k)'))};"
            term = "(cost[k]+ways[k]*weight*m)"
        return f"""#include <atcoder/modint>
        Answer solve(const Input& x){{
            using Mint=atcoder::static_modint<{self.mod}>;
            int n=min<long long>(x.{a},x.{b});
            long long m=max<long long>(x.{a},x.{b});
            vector<Mint> ways(n+1);
            ways[1]={self.seed};
            {init}
            // 各項の係数を隣り合う二つの項から更新する。
            for(int size=2;size<=n;++size){{
                for(int k=size;k>=1;--k){{
                    Mint z=k;
                    Mint stay={stay},move={move};
                    {update}
                    ways[k]=stay*ways[k]+move*ways[k-1];
                }}
            }}
            // 長い方向は、等比数列とその係数をまとめて評価する。
            Mint ans=0;
            for(int k=1;k<=n;++k){{
                Mint base={base};
                {weight}
                ans+={term}*base.pow(m);
            }}
            return ans.val();
        }}"""


def infer_exponential_rows(s, oracle, log):
    if (
        s.kind != "modular"
        or len(s.fields) != 2
        or s.domain.cases
        or s.missing is not None
        or any(r["kind"] != "product_bound" for r in s.domain.constraints)
        or any(f["type"] not in ("int", "int64") or f["min"] != 1 for f in s.fields.values())
    ):
        return []
    p = s.output["modulus"]
    if p <= 31 or not prime(p):
        return []
    a, b = sorted(s.fields, key=lambda k: s.small_bounds(k)[1])
    if (
        s.small_bounds(a)[0] != 1
        or s.small_bounds(b)[0] != 1
        or s.small_bounds(a)[1] < 6
        or s.small_bounds(b)[1] < 12
        or not s.domain.legal({a: 6, b: 12})
    ):
        return []
    for h, w in ((1, 2), (2, 3), (2, 5), (4, 3)):
        if oracle.ask({a: h, b: w}) != oracle.ask({a: w, b: h}):
            return []
    roots = []
    rows = []
    for n in range(1, 7):
        y = [oracle.ask({a: n, b: j}) for j in range(1, min(12, 2 * n + 2) + 1)]
        if n <= 2:
            filtered = y
            for r in roots:
                filtered = difference(difference(filtered, r, p), r, p)
            root = root_of(filtered, p)
            if root is None or root in roots:
                return []
            roots.append(root)
        else:
            roots.append((2 * roots[-1] - roots[-2]) % p)
        row = decompose(y, roots, p)
        if row is None:
            return []
        rows.append(row)
    args = fit(rows, p)
    if not args:
        return []
    model = ExponentialRows((a, b), p, roots[0], (roots[1] - roots[0]) % p, *args)
    if consistent(s, oracle, [model]):
        log("identify", model=model.describe(), probes=sum(map(len, rows)))
        return [model]
    return []
