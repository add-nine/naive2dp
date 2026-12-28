"""Separate a discovered polynomial of an interval sum into two endpoint functions."""

from dataclasses import asdict, dataclass
from random import Random

from history import matches_observations
from indexed import Plan
from linear_fit import ObservedSystem, select_probe, solve_mod
from recurrence import sparse_laws


def value(poly, x, p):
    y = 0
    for c in reversed(poly):
        y = (y * x + c) % p
    return y


def equation(poly, a, dp, target, p):
    """Observe F[n] - H(P[n]) as a linear form in carry, scale and offset."""
    offset = scaled = total = 0
    for j in range(len(a) - 1, 0, -1):
        total += a[j]
        h = value(poly, total, p)
        scaled += dp[j] * h
        offset += h
    return [dp[-1], scaled, offset, (target - value(poly, total + a[0], p)) % p]


@dataclass(frozen=True)
class PolynomialCut:
    array: str
    parameter: str | None
    first: int
    mod: int
    rules: tuple

    def describe(self):
        return {
            "topology": "polynomial-cut",
            "columns": ["carry", "scale", "offset", "polynomial"],
            **asdict(self),
        }

    def evaluate(self, x):
        k = x[self.parameter] - self.first if self.parameter else 0
        b, c, d, h = self.rules[k]
        y = [0]
        a = x[self.array]
        for r in range(len(a)):
            result = b * y[-1]
            total = 0
            for j in range(r, -1, -1):
                total += a[j]
                result += (c * y[j] + d if j else 1) * value(h, total, self.mod)
            y.append(result % self.mod)
        return y[-1]

    def plans(self, schema):
        n = schema.fields[schema.fields[self.array]["length"]]["max"]
        width = max(len(h) for *_, h in self.rules)
        cells = (width + len(self.rules) + 3) * (width + 4)
        work = max(8 * len(h) + 6 * sum(i + 1 for i, c in enumerate(h) if c) for *_, h in self.rules)
        yield Plan(
            "cut-moments",
            "O(N D²)",
            work * n,
            cells,
            schema.input_bytes() + 4 * cells + 65536,
            "modint",
            ("a polynomial of the difference of prefix sums",),
        )

    def cpp(self, plan):
        degree = max(len(h) for *_, h in self.rules) - 1
        rows = []
        for b, c, d, h in self.rules:
            coeff = ", ".join(map(str, h))
            rows.append(f"{{{len(h) - 1}, {b}, {c}, {d}, {{{coeff}}}}}")
        table = ",\n        ".join(rows)
        k = f"x.{self.parameter}-({self.first}LL)" if self.parameter else "0"
        return f"""
        #include <atcoder/modint>
        Answer solve(const Input& x){{
            using Mint=atcoder::static_modint<{self.mod}>;
            constexpr int D={degree};
            struct Rule {{ int degree, carry, scale, offset; int poly[D+1]; }};
            // clang-format off
    static constexpr Rule rules[] = {{
        {table}
    }};
            // clang-format on
            const auto& rule=rules[{k}];
            Mint choose[D+1][D+1]={{}};
            for(int i=0;i<=D;++i){{
                choose[i][0]=1;
                for(int j=1;j<=i;++j) choose[i][j]=choose[i-1][j-1]+choose[i-1][j];
            }}
            // 切れ目ごとに、符号を反転した累積和の各べきを重み付きで合計する。
            Mint moment[D+1]={{1}}, prefix=0, ans=0;
            for(auto v:x.{self.array}){{
                prefix+=v;
                Mint power[D+1]={{1}};
                for(int i=1;i<=rule.degree;++i) power[i]=power[i-1]*prefix;
                // 区間和を両端の累積和の差とみなし、二項展開して寄与を求める。
                ans*=rule.carry;
                for(int i=0;i<=rule.degree;++i)if(rule.poly[i]){{
                    Mint term=0;
                    for(int j=0;j<=i;++j) term+=choose[i][j]*power[i-j]*moment[j];
                    ans+=term*rule.poly[i];
                }}
                Mint weight=rule.scale*ans+rule.offset;
                for(int i=0;i<=rule.degree;++i){{
                    moment[i]+=weight;
                    weight*=-prefix;
                }}
            }}
            return ans.val();
        }}
        """


def infer_polynomial_cut(schema, oracle, seed, log):
    if schema.kind != "modular" or not (layout := schema.integer_sequence(1)):
        return []
    n, key, parameters = layout
    if schema.fields[n]["min"] != 1:
        return []
    param = parameters[0] if parameters else None
    first = last = 0
    if param:
        spec = schema.fields[param]
        first, last = spec["min"], spec["max"]
        if last - first >= 16 or (first, last) != tuple(schema.small_bounds(param)) or first <= -(2**63):
            return []
    low, high = schema.small_bounds(n)
    left, right = schema.small_bounds(key + "[$i]")
    if low != 1 or high < 5 or right - left < 6:
        return []
    p = schema.output["modulus"]
    width = min(13, right - left - 1)
    start = max(left, min(0, right - width - 1))
    rng = Random(seed ^ 0xC709)
    rules = []
    for k in range(first, last + 1):
        params = {param: k} if param else {}

        def ask(word, params=params):
            return oracle.ask({n: len(word), key: word, **params})

        # Two extra abscissas constrain the degree. Reject nonunit pivots.
        rows = [[*(pow(t, j, p) for j in range(width)), ask([t])] for t in range(start, start + width + 2)]
        h = solve_mod(rows, p)
        if not h or not any(h[1:]):
            return []
        h = h[: 1 + max(i for i, c in enumerate(h) if c)]
        # The singleton table already contains the first prefix of every word.
        # Ask only for extensions that add information, plus a consistency check.
        words = [tuple(rng.choices(range(start, start + width + 2), k=4)) for _ in range(3)]
        known = {(t,): row[-1] for t, row in zip(range(start, start + width + 2), rows, strict=True)}
        system = ObservedSystem(3, p)
        while not system.failure:
            frontier = {}
            for word in words:
                dp = [0, known[word[:1]]]
                for i in range(2, len(word) + 1):
                    w = word[:i]
                    if w not in known:
                        frontier[w] = equation(h, w, dp, 0, p)
                        break
                    dp.append(known[w])
            if not frontier:
                break
            w, _ = select_probe(sorted(frontier, key=len), lambda w, s=system, f=frontier: ((s, f[w][:-1]),))
            row = frontier[w]
            known[w] = ask(list(w))
            complete = len(system.pivots) == system.width
            system.add(row[:-1], (known[w] + row[-1]) % p, w)
            if complete:
                break
        log(
            "linear-probes",
            family="cut-moments",
            modulus=p,
            parameter=k,
            polynomial=h,
            observed=len(known),
            answers=list(known.items()),
            systems=[system.evidence()],
        )
        if system.failure:
            return []
        rule = next(sparse_laws(list(system.pivots.values()), p, oracle.budget, 3), None)
        if not rule:
            return []
        coefficients = dict(rule)
        rules.append((*(coefficients.get(i, 0) for i in range(3)), h))
    model = PolynomialCut(key, param, first, p, tuple(rules))
    if not matches_observations(schema, model, oracle):
        return []
    for i in range(max(16, 2 * len(rules))):
        size = rng.randint(5, min(10, high))
        obj = {n: size, key: [rng.randint(left, right) for _ in range(size)]}
        if param:
            obj[param] = first + i % len(rules)
        if model.evaluate(obj) != oracle.ask(obj):
            return []
    log("cut-moments", degrees=[len(h) - 1 for *_, h in rules])
    return [model]
