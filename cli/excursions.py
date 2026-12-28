"""Identify bounded excursions by the first moment lost at each cutoff."""

from dataclasses import asdict, dataclass
from itertools import pairwise

from identify import consistent
from indexed import Plan
from linear_fit import forward, rational_step, term
from series_product import matrix_product, prime, rational_halving


def scale_ratio(values, p, limit):
    # The narrowest strip has exactly one path. It measures every factor
    # depending only on length. Fit consecutive ratios with a spare equation.
    rows = ((a, b, (1, i, i * i, i**3)) for i, (a, b) in enumerate(pairwise(values)))
    if ratio := rational_step(rows, p, width=4, denominator=2):
        q = ratio[1]
        if len(q) == 2 and q[1] and (-pow(q[1], -1, p)) % p < limit:
            return
        if len(q) == 3 and any((1 + i * (q[1] + i * q[2])) % p == 0 for i in range(limit)):
            return
        return ratio


def polynomial(row, i):
    expr = f"Mint({row[-1]})"
    for c in reversed(row[:-1]):
        expr = f"(({expr})*{i}+{c})"
    return expr


@dataclass(frozen=True)
class Excursion:
    n: str
    height: str
    mod: int
    weights: tuple
    scale: tuple

    def describe(self):
        return dict(topology="bounded walk", operator="Stieltjes fraction", **asdict(self))

    def evaluate(self, x):
        n, h = x[self.n], min(x[self.height], x[self.n])
        p = self.mod
        down = [0] + [term(self.weights, i) % p for i in range(h)]
        dp = [1] + [0] * h
        for _ in range(2 * n):
            dp = [
                ((dp[i - 1] if i else 0) + (dp[i + 1] * down[i + 1] if i < h else 0)) % p
                for i in range(h + 1)
            ]
        a, b = dp[0], 1
        for i in range(n):
            u, v = (sum(c * i**j for j, c in enumerate(q)) for q in self.scale)
            a, b = a * u % p, b * v % p
        return a * pow(b, -1, p) % p

    def bounded_evaluate(self, x):
        if x[self.n] <= 100:
            return self.evaluate(x)

    def plans(self, s):
        n = s.fields[self.n]["max"]
        h = min(n, s.fields[self.height]["max"])
        width = 1 << (h + 2).bit_length()
        if (self.mod - 1) % width:
            return
        b = h.bit_length()
        cells = 16 * width + 24 * h
        yield Plan(
            "continued-fraction",
            "O(N + H log H log N)",
            8 * h * b * b + 4 * n.bit_length() * width * b + 6 * n,
            cells,
            4 * cells + 65536,
            "modint",
            (
                "a length scale with nonsingular consecutive ratios",
                "one up and down weight product per height",
            ),
        )

    def cpp(self, plan):
        from math import factorial

        factors = []
        for i, c in enumerate(self.weights):
            prod = "".join(f"*(l-{j})" for j in range(i))
            factors.append(f"Mint({c * pow(factorial(i), -1, self.mod) % self.mod})" + prod)
        leaf = f"""
        // 一度上がり、同じ高さに戻る区間を繰り返す。下の段の級数 F を 1/(1-wzF) に移す。
        Mint w={"+".join(factors)};
        a[0][1]={{1}};
        a[1][0]={{0,-w}};
        a[1][1]={{1}};
        """
        u, v = self.scale
        return f"""
        #include <atcoder/convolution>
        Answer solve(const Input& x){{
            using Mint=atcoder::static_modint<{self.mod}>;
            using Poly=vector<Mint>;
            int n=x.{self.n},h=min(n,int(x.{self.height})),k=n;
            {matrix_product(leaf, 2, "h")}
            // 上限では空の経路しかないので、分子と分母の初期値はともに 1。
            for(auto& row:a){{
                row[0].resize(max(row[0].size(),row[1].size()));
                for(int j=0;j<int(row[1].size());++j)row[0][j]+=row[1][j];
            }}
            auto p=move(a[0][0]),q=move(a[1][0]);
            {rational_halving()}
            // 長さだけに依存する係数を戻す。
            for(int i=0;i<n;++i){{
                p[0]*={polynomial(u, "i")};
                q[0]*={polynomial(v, "i")};
            }}
            return (p[0]/q[0]).val();
        }}"""


def infer_excursion(s, oracle, log):
    if (
        s.kind != "modular"
        or s.domain.cases
        or len(s.fields) != 2
        or s.missing is not None
        or any(
            f["type"] not in ("int", "int64")
            or f["min"] != 1
            or s.small_bounds(k)[0] != 1
            or not 6 <= s.small_bounds(k)[1] <= 48
            for k, f in s.fields.items()
        )
    ):
        return []
    p = s.output["modulus"]
    if not prime(p) or p <= 5:
        return []
    for n, h in (tuple(s.fields), tuple(reversed(s.fields))):
        if s.domain.constraints and s.domain.constraints != [{"kind": "bound", "left": h, "right": n}]:
            continue
        limit = s.fields[n]["max"]
        if limit > 2000000 or s.fields[h]["max"] > 2000000:
            continue

        def ask(i, j, n=n, h=h):
            return oracle.ask({n: i, h: j})

        if not ask(1, 1) or not ask(2, 1) or ask(2, 2) == ask(2, 1):
            continue
        base = [1] + [ask(i, 1) for i in range(1, 7)]
        if not all(base) or not (scale := scale_ratio(base, p, limit)):
            continue
        # At semilength i exactly one walk reaches height i. Its weight
        # divided by the previous one isolates the new local coefficient.
        product = 1
        weights = [1]
        for i in range(2, 7):
            diff = (ask(i, i) - ask(i, i - 1)) * pow(base[i], -1, p) % p
            if not diff:
                break
            weights.append(diff * pow(product, -1, p) % p)
            product = diff
        if len(weights) < 6 or not (rule := forward(weights, p)):
            continue
        model = Excursion(n, h, p, rule, scale)
        ask(5, 2)
        ask(6, 3)
        if consistent(s, oracle, [model]):
            log("identify", model=model.describe(), cutoffs=len(weights))
            return [model]
    return []


def jacobi(rows, p):
    """Recover a tridiagonal operator up to diagonal rescaling of its states."""
    if not rows or rows[0] != 1:
        return
    flat = []
    down = [0]
    while len(rows) >= 2:
        # First returns give 1-1/F(z) = h*z + d*z^2*G(z).
        first = [0]
        for i, v in enumerate(rows[1:], 1):
            first.append((v - sum(first[j] * rows[i - j] for j in range(1, i))) % p)
        flat.append(first[1])
        if len(first) < 3:
            break
        if not first[2]:
            return
        down.append(first[2])
        inv = pow(first[2], -1, p)
        rows = [v * inv % p for v in first[2:]]
    a = forward(flat, p)
    b = forward(down, p)
    if a and b:
        return a, b


@dataclass(frozen=True)
class OrderedBarrier:
    axis: str
    events: str
    limits: str
    reverse: bool
    start: int
    flat: tuple
    down: tuple
    slope: int
    offset: int
    mod: int

    def describe(self):
        return {
            "topology": "ordered merge",
            "operator": "tridiagonal walk with lower barriers",
            **asdict(self),
        }

    def evaluate(self, x):
        p = self.mod
        dp = [1]
        t = r = 0
        for _, is_limit in sorted(
            [(v, False) for v in x[self.events]] + [(v, True) for v in x[self.limits]], reverse=self.reverse
        ):
            if is_limit:
                r += 1
                if t < self.start:
                    return 0
                need = r + self.slope * t + self.offset
                for j in range(min(len(dp), need)):
                    dp[j] = 0
            else:
                t += 1
                if t <= self.start:
                    continue
                nxt = [0] * (len(dp) + 1)
                for j, w in enumerate(dp):
                    nxt[j + 1] += w
                    nxt[j] += w * term(self.flat, j)
                    if j:
                        nxt[j - 1] += w * term(self.down, j)
                dp = [w % p for w in nxt]
        return dp[0]

    def bounded_evaluate(self, x):
        if x[self.axis] <= 120:
            return self.evaluate(x)

    def plans(self, s):
        n = s.fields[self.axis]["max"]
        yield Plan(
            "ordered-barrier",
            "O(N²)",
            8 * n * n + 30 * n,
            8 * n,
            s.input_bytes() + 80 * n + 65536,
            "modint",
            (
                "only the interleaving of the sorted lists matters",
                "the recovered three-term recurrence applies at all heights",
                "each test of the running height uses an affine lower bound",
            ),
        )

    def cpp(self, plan):
        def table(row):
            return "{" + ", ".join(map(str, row)) + "}"

        order = "r" if self.reverse else ""
        comp = ">" if self.reverse else "<"
        initial = "if(b.front()" + comp + "a.front())return 0;" if self.start else ""
        return f"""
        #include <atcoder/modint>
        using Mint=atcoder::static_modint<{self.mod}>;
        Answer solve(const Input& x){{
            auto a=x.{self.events};
            auto b=x.{self.limits};
            int n=x.{self.axis};
            sort(a.{order}begin(),a.{order}end());
            sort(b.{order}begin(),b.{order}end());
            {initial}
            // 階差から各高さでの横移動と下降の重みを復元する。
            auto weights=[&](vector<Mint> diff){{
                vector<Mint> v;
                for(int j=0;j<=n;++j){{
                    v.push_back(diff[0]);
                    for(int k=1;k<int(diff.size());++k)diff[k-1]+=diff[k];
                }}
                return v;
            }};
            auto stay=weights({table(self.flat)}),down=weights({table(self.down)});
            vector<Mint> dp(n+2),next(n+2);
            dp[0]=1;
            int pos=0;
            for(int i={self.start};i<=n;++i){{
                // もう一方の列で、次の要素より手前にある個数から高さの下限を求める。
                int prev=pos;
                while(pos<int(b.size())&&(i==n||b[pos]{comp}a[i]))++pos;
                int low=prev==pos?0:max(0,pos+({self.slope})*i+({self.offset}));
                int h=i-{self.start};
                for(int j=0;j<low&&j<=h;++j)dp[j]=0;
                if(i==n)break;
                for(int j=0;j<=h+1;++j){{
                    next[j]=j?dp[j-1]:Mint(0);
                    if(j<=h)next[j]+=dp[j]*stay[j];
                    if(j<h)next[j]+=dp[j+1]*down[j+1];
                }}
                dp.swap(next);
            }}
            return dp[0].val();
        }}"""


def infer_barriers(s, oracle, seed, log):
    from itertools import product
    from random import Random

    from identify import identify, valid_probe

    p = s.output.get("modulus", 0)
    if (
        s.kind != "modular"
        or s.domain.cases
        or s.missing is not None
        or len(s.domain.constraints) != 1
        or len(s.lengths) != 1
        or len(s.fields) != 3
        or not 1000 < p < 1 << 31
        or not prime(p)
    ):
        return []
    (n,) = s.lengths
    rule = s.domain.constraints[0]
    if rule["kind"] != "disjoint" or set(rule["fields"]) != s.fields.keys() - {n} or rule["exclude"]:
        return []
    a, b = sorted(rule["fields"], key=lambda k: s.fields[k].get("offset", 0))
    lo, hi = s.small_bounds(n)
    delta = s.fields[b].get("offset", 0)
    if (
        lo != 1
        or not 8 <= hi <= 20
        or delta not in (0, 1)
        or s.fields[a].get("offset")
        or any(
            s.fields[k]["type"] != "array" or s.fields[k].get("scale") or s.fields[k].get("power_of_two")
            for k in (a, b)
        )
    ):
        return []
    low, high = s.small_bounds(a + "[$i]")
    other_low, other_high = s.small_bounds(b + "[$i]")
    low, high = max(low, other_low), min(high, other_high)
    if high - low + 1 < 2 * hi + delta:
        return []

    def point(size, t, r, rev=False):
        values = list(range(low, low + size * 2 + delta))
        if rev:
            values.reverse()
        return {n: size, a: values[:t] + values[t + r : size + r], b: values[t : t + r] + values[size + r :]}

    models = []
    for rev in (False, True):
        free = [oracle.ask(point(i, i, 0, rev)) for i in range(1, hi + 1)]
        if not any(free[:3]):
            continue
        for start in (0, 1):
            coeff = jacobi(free if start else [1, *free], p)
            if not coeff:
                continue
            models.extend(
                OrderedBarrier(n, a, b, rev, start, *coeff, u, v, p)
                for u, v in product((-1, -2, 0), range(-3, 3))
            )
    if not models:
        return []

    def probes():
        for i in (4, 5, 6):
            for t in range(i):
                for r in range(1, i + delta + 1):
                    yield point(i, t, r)
        rng = Random(seed)
        for i in range(24):
            yield s.draw(rng, i)

    models = identify(s, oracle, models, probes(), log)
    if len(models) != 1:
        return []
    model = models[0]
    # Single cuts only constrain marginal height distributions. Test
    # interleavings imposing multiple cuts on the same path.
    rng = Random(seed)
    for _ in range(18):
        i = rng.randint(5, min(hi, 8))
        x = point(i, i, 0)
        seq = x[a] + x[b]
        rng.shuffle(seq)
        x[a], x[b] = seq[:i], seq[i:]
        if not valid_probe(s, x) or oracle.ask(x) != model.evaluate(x):
            return []
    return models
