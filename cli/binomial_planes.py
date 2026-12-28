"""Identify separable binomial convolutions of two labelled axes."""

from dataclasses import asdict, dataclass
from itertools import combinations, product
from math import comb

from identify import consistent
from indexed import Plan
from linear_fit import linear_cpp, solve_mod
from series_product import prime


def mixed(f, i, j, r):
    return sum(
        comb(i, a) * comb(j, b) * r ** (a + b - 2) * f[i - a, j - b]
        for a in range(1, i + 1)
        for b in range(1, j + 1)
    )


def recover(table, p, project):
    # Invert the observed transform one row/column at a time. Its
    # diagonal at (i,j) is i*j times the observed unit.
    if project:
        unit = table[1, 1]
        if not unit:
            return None
        inv = pow(unit, -1, p)
        r = (table[1, 2] * inv - 2) % p
        f = {}
        for i, j in product(range(1, 4), repeat=2):
            pos = i - 1, j - 1
            f[pos] = 0
            f[pos] = (table[i, j] * inv - mixed(f, i, j, r)) * pow(i * j, -1, p) % p
        if any(f[i, 0] != 1 or f[0, i] != 1 for i in range(3)):
            return None
    else:
        unit, r = 1, p - 1
        f = {(i, j): table[i, j] if i * j else 1 for i, j in product(range(3), repeat=2)}
    equations = []
    for i, j in product((1, 2), repeat=2):
        # Fit the two lowest univariate coefficients and one coupling.
        row = [comb(i, t) * f.get((i - t, j), 0) + comb(j, t) * f.get((i, j - t), 0) for t in (1, 2)]
        equations.append([*row, mixed(f, i, j, r), f[i, j]])
    v = solve_mod(equations, p)
    if v and v[0]:
        a, b, c = v
        return unit, r, a, b * pow(a, -1, p) % p, c
    return None


@dataclass(frozen=True)
class BinomialPlane:
    axes: tuple
    param: str
    mod: int
    projected: bool
    coeff: tuple

    def describe(self):
        return dict(topology="labelled rectangle", operator="separable binomial transform", **asdict(self))

    def evaluate(self, x):
        p = self.mod
        h, w = (x[k] for k in self.axes)
        unit, r, a, b, c = [(v + x[self.param] * u) % p for v, u in self.coeff]
        f = {}
        for i, j in product(range(h + 1), range(w + 1)):
            if not i * j:
                f[i, j] = 1
                continue
            row = sum(comb(i, t) * pow(b, t - 1, p) * f[i - t, j] for t in range(1, i + 1))
            col = sum(comb(j, t) * pow(b, t - 1, p) * f[i, j - t] for t in range(1, j + 1))
            both = mixed(f, i, j, r)
            f[i, j] = (a * (row + col) + c * both) % p
        return unit * both % p if self.projected else f[h, w]

    def bounded_evaluate(self, x):
        if max(x[k] for k in self.axes) <= 12:
            return self.evaluate(x)

    def plans(self, s):
        h, w = (s.fields[k]["max"] for k in self.axes)
        n = max(h, w) + 1
        cells = 2 * (h + 1) * (w + 1) + 2 * n * n + 2 * n
        yield Plan(
            "binomial-plane",
            "O(H W (H+W))",
            2 * h * w * (h + w + 7) + 3 * n * n,
            cells,
            4 * cells + 256 * n + 65536,
            "modint",
            (
                "both axes have the same geometric binomial kernel",
                "mixed terms separate as a product of two binomial transforms",
                "the kernel parameters are affine in the third input",
            ),
        )

    def cpp(self, plan):
        def expr(row):
            return linear_cpp([x - self.mod if x > self.mod // 2 else x for x in row], ("1", "t")).replace(
                "LL", ""
            )

        unit, r, a, b, c = map(expr, self.coeff)
        h, w = self.axes
        return f"""#include <atcoder/modint>
        Answer solve(const Input& x){{
            using Mint=atcoder::static_modint<{self.mod}>;
            const int h=x.{h},w=x.{w},n=max(h,w);
            const Mint t=x.{self.param};
            const Mint first={a},ratio={b},coupling={c},shift={r};
            // 各軸から選ぶ要素の個数ごとに二項係数と重みを用意する。
            vector choose(n+1,vector<Mint>(n+1));
            vector<Mint> power(n+1,1),cross(n+1,1);
            for(int i=0;i<=n;++i){{
                choose[i][0]=1;
                for(int j=1;j<=i;++j)choose[i][j]=choose[i-1][j-1]+choose[i-1][j];
                if(i>0)power[i]=power[i-1]*ratio,cross[i]=cross[i-1]*shift;
            }}
            vector kernel=choose;
            for(int i=1;i<=n;++i)for(int j=1;j<=i;++j){{
                kernel[i][j]*=power[j-1];
                choose[i][j]*=cross[j-1];
            }}
            vector f(h+1,vector<Mint>(w+1,1)), part(h+1,vector<Mint>(w+1));
            Mint both;
            for(int i=1;i<=h;++i){{
                for(int j=0;j<=w;++j){{
                    // 両軸を同時に選ぶ項は、縦の結果を横方向の和に使い回す。
                    Mint single=0;
                    for(int k=1;k<=i;++k){{
                        single+=kernel[i][k]*f[i-k][j];
                        part[i][j]+=choose[i][k]*f[i-k][j];
                    }}
                    if(!j)continue;
                    both=0;
                    for(int k=1;k<=j;++k){{
                        single+=kernel[j][k]*f[i][j-k];
                        both+=choose[j][k]*part[i][j-k];
                    }}
                    f[i][j]=first*single+coupling*both;
                }}
            }}
            return {f"(({unit})*both)" if self.projected else "f[h][w]"}.val();
        }}"""


def infer_planes(s, oracle, log):
    if (
        s.kind != "modular"
        or len(s.fields) != 3
        or s.domain.cases
        or s.domain.constraints
        or s.missing is not None
        or any(
            f["type"] not in ("int", "int64") or f["min"] != 1 or s.small_bounds(k)[0] != 1
            for k, f in s.fields.items()
        )
    ):
        return []
    p = s.output["modulus"]
    if p <= 7 or not prime(p):
        return []
    live = []
    for axes in combinations(s.fields, 2):
        u, v = axes
        key = next(k for k in s.fields if k not in axes)
        if s.small_bounds(key)[1] < 4 or any(
            s.fields[k]["max"] > 2000 or not 3 <= s.small_bounds(k)[1] <= 16 for k in axes
        ):
            continue
        if any(oracle.ask({u: 1, v: 2, key: k}) != oracle.ask({u: 2, v: 1, key: k}) for k in (2, 3)):
            continue
        samples = {
            k: {(i, j): oracle.ask({u: i, v: j, key: k}) for i, j in product(range(1, 4), repeat=2)}
            for k in (3, 4)
        }
        for projection in (False, True):
            points = [(k, t) for k, table in samples.items() if (t := recover(table, p, projection))]
            if len(points) < 2:
                continue
            coeff = tuple(solve_mod([[1, k, t[j]] for k, t in points], p) for j in range(5))
            if all(coeff):
                live.append(BinomialPlane(axes, key, p, projection, coeff))
    remaining = consistent(s, oracle, live)
    if len(remaining) == 1:
        log("identify", model=remaining[0].describe(), probes=20)
        return remaining
    return []
