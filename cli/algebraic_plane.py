"""Infer and lower quadratic ordinary generating functions in two variables."""

from dataclasses import asdict, dataclass
from itertools import product
from math import comb

from identify import consistent, discriminate
from indexed import Plan
from linear_fit import solve_mod
from series_product import prime


def convolution(left, right, i, j):
    return sum(left[u, v] * right[i - u, j - v] for u in range(1, i) for v in range(1, j))


def fit(observed, free, empty, sequence, p):
    # Undo any independent choices of unused rows/columns. Then undo
    # sequence composition by solving F = C + C F at positive degrees.
    def value(i, j):
        if not i * j:
            return empty
        return observed[i, j]

    block = {}
    atom = {}
    equations = []
    for i, j in product(range(1, 4), repeat=2):
        indices = [range(k + 1) if b else [k] for k, b in zip((i, j), free)]
        block[i, j] = (
            sum(
                (-1) ** (i - u + j - v) * comb(i, u) * comb(j, v) * (value(u, v) - empty)
                for u, v in product(*indices)
            )
            % p
        )
        atom[i, j] = (block[i, j] - sequence * convolution(atom, block, i, j)) % p
        equations.append(
            [
                int(i == j == 1),
                atom.get((i - 1, j), 0),
                atom.get((i, j - 1), 0),
                convolution(atom, atom, i, j),
                atom[i, j],
            ]
        )
    coeff = solve_mod(equations, p)
    if coeff and coeff[0] and coeff[1] and coeff[2]:
        return coeff
    return None


@dataclass(frozen=True)
class AlgebraicPlane:
    axes: tuple
    mod: int
    free: tuple
    empty: int
    sequence: bool
    coeff: tuple

    def describe(self):
        return dict(topology="bivariate series", operator="quadratic equation", **asdict(self))

    def evaluate(self, x):
        n, m = (x[k] for k in self.axes)
        a, b, c, d = self.coeff
        atom = {}
        row = {}
        ans = self.empty
        for i, j in product(range(1, n + 1), range(1, m + 1)):
            single = b * atom.get((i - 1, j), 0) + c * atom.get((i, j - 1), 0)
            atom[i, j] = (a * (i == j == 1) + single + d * convolution(atom, atom, i, j)) % self.mod
            row[i, j] = (atom[i, j] + self.sequence * convolution(atom, row, i, j)) % self.mod
            if (self.free[0] or i == n) and (self.free[1] or j == m):
                ans += row[i, j] * comb(n, i) * comb(m, j)
        return ans % self.mod

    def bounded_evaluate(self, x):
        if max(x[k] for k in self.axes) <= 14:
            return self.evaluate(x)

    def plans(self, s):
        n = sum(s.fields[k]["max"] for k in self.axes)
        a, b, c, d = self.coeff
        if n + 2 >= self.mod:
            return
        # At total degree t, summing min(i,t-i) takes floor(t^2/4) terms.
        work = sum(t * t // 4 for t in range(n + 2)) if a * d % self.mod != b * c % self.mod else 0
        cells = (n + 2) * (n + 10)
        yield Plan(
            "quadratic-plane",
            "O((H+W)³)" if work else "O((H+W)²)",
            3 * work + 16 * cells,
            cells,
            4 * cells + 128 * (n + 2) + 65536,
            "modint",
            (
                "a binomial transform may insert unused positions on either axis",
                "the connected part satisfies C=a xy + (b x+c y)C+d C²",
                "the answer counts one part or a nonempty ordered sequence of parts",
            ),
        )

    def cpp(self, plan):
        from pathlib import Path
        from string import Template

        a, b, c, d = self.coeff
        h, w = self.axes
        if a * d % self.mod == b * c % self.mod:
            # Vandermonde collapses the inner sum when both products agree.
            atom = """return a*px[i-1]*py[j-1]*fact[i+j-2]*fact[i+j-1]*inv[i]*inv[j];"""
        else:
            atom = """Mint z=0;
            for(int k=1;k<=min(i,j);++k)z+=weight[k]*px[i-k]*py[j-k];
            return fact[i+j-2]*z;"""
        return Template(Path(__file__).with_suffix(".cpp.in").read_text()).substitute(
            MOD=self.mod,
            H=h,
            W=w,
            A=a,
            B=b,
            C=c,
            D=d,
            ATOM=atom,
            EMPTY=self.empty,
            SEQ=str(self.sequence).lower(),
            ROWS=str(self.free[0]).lower(),
            COLS=str(self.free[1]).lower(),
        )


def infer_algebraic(s, oracle, log):
    if (
        s.kind != "modular"
        or len(s.fields) != 2
        or s.domain.constraints
        or s.domain.cases
        or s.missing is not None
        or any(
            f["type"] not in ("int", "int64")
            or f["min"] != 1
            or f["max"] > 3000
            or s.small_bounds(k)[0] != 1
            or not 4 <= s.small_bounds(k)[1] <= 16
            for k, f in s.fields.items()
        )
    ):
        return []
    h, w = s.fields
    p = s.output["modulus"]
    if not prime(p) or p <= 7:
        return []
    data = {(i, j): oracle.ask({h: i, w: j}) for i, j in product(range(1, 4), repeat=2)}
    models = []
    for free in product((False, True), repeat=2):
        for empty, seq in product((0, 1), (False, True)):
            if coeff := fit(data, free, empty, seq, p):
                models.append(AlgebraicPlane((h, w), p, free, empty, seq, coeff))
    live = consistent(s, oracle, models)
    probes = ({h: i, w: j} for i, j in ((4, 2), (2, 4), (4, 4), (3, 4), (4, 3), (4, 1), (1, 4)))
    live, n = discriminate(s, oracle, live, probes, audit=2)
    if len(live) == 1:
        log("identify", model=live[0].describe(), probes=9 + n)
        return live
    return []
