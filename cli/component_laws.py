"""Identify a latent labelling by taking shuffle powers of a two-axis counting series."""

from dataclasses import asdict, dataclass
from functools import cache
from math import comb, gcd

from identify import consistent, discriminate
from indexed import Plan


@dataclass(frozen=True)
class Labels:
    objects: str
    actions: str
    mod: int
    colors: int
    single: int
    same: int
    cross: int

    def describe(self):
        return {"topology": "component product", "operator": "shuffle-root", **asdict(self)}

    def evaluate(self, x):
        n, m = x[self.objects], x[self.actions]
        mod, q = self.mod, self.colors

        # Recover the root by direct enumeration of splits of the labelled
        # objects and actions among factors. This is only the small interpreter.
        @cache
        def root(i, j):
            if i == 0:
                return int(j == 0)
            if j == 0:
                return 1

            def visit(k, left, used):
                if k == 1:
                    return pow(self.single * i + used + self.same * comb(left, 2), j, mod)
                return (
                    sum(
                        comb(left, t)
                        * visit(k - 1, left - t, used + self.same * comb(t, 2) + self.cross * t * (left - t))
                        for t in range(left + 1)
                    )
                    % mod
                )

            target = visit(q, i, 0)

            @cache
            def split(k, v, e):
                if k == 0:
                    return int(v == e == 0)
                return (
                    sum(
                        comb(v, t) * comb(e, h) * root(t, h) * split(k - 1, v - t, e - h)
                        for t in range(min(i - 1, v) + 1)
                        for h in range(e + 1)
                    )
                    % mod
                )

            return (target - split(q, i, j)) * pow(q, -1, mod) % mod

        return root(n, m)

    def plans(self, s):
        n = s.fields[self.objects]["max"]
        if n > 60:
            return

        def width(i):
            return comb(i, 2) * max(self.same, self.cross) + 1

        cells = sum(width(i) for i in range(n + 1))
        shifts = sum(width(i) * width(j) for i in range(1, n) for j in range(1, n + 1 - i))
        yield Plan(
            "shuffle-root",
            "O(N² D² + D log M)",
            8 * shifts + cells * n * self.colors + width(n) * 128,
            cells * 3,
            cells * 48 + 65536,
            "modint",
            ("empty action sequence has unit weight", "shuffle power counts all labellings"),
        )

    def cpp(self, plan):
        return f"""
        #include <atcoder/modint>
        Answer solve(const Input& x){{
            using Mint=atcoder::static_modint<{self.mod}>;
            int n=x.{self.objects};
            constexpr int colors={self.colors};
            vector choose(n+1,vector<Mint>(n+1));
            for(int i=0;i<=n;++i){{
                choose[i][0]=1;
                for(int j=1;j<=i;++j)choose[i][j]=choose[i-1][j-1]+choose[i-1][j];
            }}
            // 各色に割り当てる個数を決め、1 回の操作の選択肢数ごとに集計する。
            using Row=vector<Mint>;
            vector<Row> all(n+1),ans(n+1);
            for(int i=0;i<=n;++i)all[i].resize({max(self.same, self.cross)}*i*(i-1)/2+1);
            all[0][0]=1;
            for(int c=0;c<colors;++c){{
                for(int i=n;i>=1;--i)for(int j=1;j<=i;++j){{
                    int shift={self.same}*j*(j-1)/2+{self.cross}*j*(i-j);
                    for(int d=0;d<int(all[i-j].size());++d)
                        all[i][d+shift]+=choose[i][j]*all[i-j][d];
                }}
            }}
            // 全体の生成関数を A、求めるものを F として、A' F = colors A F' を使う。
            Mint inv=Mint(colors).inv();
            for(int i=1;i<=n;++i){{
                ans[i]=all[i];
                for(int j=1;j<i;++j){{
                    Mint factor=choose[i-1][j-1]-colors*choose[i-1][j];
                    for(int a=0;a<int(all[j].size());++a)if(all[j][a].val()){{
                        Mint w=factor*all[j][a];
                        for(int b=0;b<int(ans[i-j].size());++b)
                            ans[i][a+b]+=w*ans[i-j][b];
                    }}
                }}
                for(auto& v:ans[i])v*=inv;
            }}
            // それぞれの選択肢数を操作回数だけ累乗する。
            Mint result=0;
            for(int d=0;d<int(ans[n].size());++d)
                result+=ans[n][d]*Mint(d+{self.single}*n).pow(x.{self.actions});
            return result.val();
        }}"""


def infer_labels(s, oracle, log):
    if s.kind != "modular" or s.domain.constraints or s.domain.cases or s.lengths or len(s.fields) != 2:
        return []
    n, m = sorted(s.fields, key=lambda k: s.fields[k].get("max", 0))
    if (
        any(
            s.fields[k]["type"] not in ("int", "int64")
            or s.fields[k]["min"] != 1
            or s.small_bounds(k)[0] != 1
            or not 3 <= s.small_bounds(k)[1] <= 7
            for k in (n, m)
        )
        or s.fields[n]["max"] > 60
        or s.fields[m]["max"] <= s.fields[n]["max"]
    ):
        return []
    mod = s.output["modulus"]
    # A singleton fixes the unary contribution. With two objects, the
    # first moment determines same+(q-1)*cross for each possible q.
    a = oracle.ask({n: 1, m: 1})
    if a > 8:
        return []
    pair = oracle.ask({n: 2, m: 1}) - 2 * a
    if not 1 <= pair <= 16:
        return []
    models = []
    for q in range(2, 6):
        if gcd(q, mod) != 1:
            continue
        for c in range(pair // (q - 1) + 1):
            b = pair - (q - 1) * c
            if b == c:
                continue
            candidate = Labels(n, m, mod, q, a, b, c)
            if any(candidate.plans(s)):
                models.append(candidate)
    # Force a cycle as well as one- and two-action observations. Leave
    # the largest rectangle unused for independent checks.
    probes = ({n: i, m: j} for i, j in ((2, 2), (2, 3), (3, 2), (3, 3), (1, 3), (3, 1)))
    live, _ = discriminate(s, oracle, consistent(s, oracle, models), probes, audit=6)
    if len(live) != 1:
        return []
    log("shuffle-root", colors=live[0].colors, rates=[a, live[0].same, live[0].cross])
    return live


def matching_stats(x, n, left, right, mod):
    # All pairings inside a set are counted by one factorial if the two
    # totals match. Separate the block containing the lowest set bit.
    from collections import Counter
    from math import factorial

    a, b = Counter(x[left]), Counter(x[right])
    size = 1 << x[n]
    count = [0] * size
    diff = [0] * size
    all_ways = [1] * size
    connected = [0] * size
    for mask in range(1, size):
        v = (mask & -mask).bit_length()
        rest = mask & (mask - 1)
        count[mask] = count[rest] + a[v]
        diff[mask] = diff[rest] + a[v] - b[v]
        all_ways[mask] = 0 if diff[mask] else factorial(count[mask]) % mod
        if diff[mask]:
            continue
        z = all_ways[mask]
        t = rest
        while t:
            z -= connected[mask ^ t] * all_ways[t]
            t = (t - 1) & rest
        connected[mask] = z % mod
    stats = [0] * 7
    for mask in range(1, size):
        k, h = mask.bit_count(), count[mask]
        weight = connected[mask] * all_ways[size - 1 - mask]
        for j, v in enumerate((1, k, h, k * k, k * h, h * h, int(h == 0))):
            stats[j] += v * weight
    return tuple(v % mod for v in stats), all_ways[-1]


@dataclass(frozen=True)
class Pairings:
    n: str
    m: str
    left: str
    right: str
    mod: int
    average: bool
    coefficients: tuple

    def describe(self):
        return {"topology": "component product", "operator": "paired-components", **asdict(self)}

    def evaluate(self, x):
        row, total = matching_stats(x, self.n, self.left, self.right, self.mod)
        y = sum(w * f for w, f in zip(self.coefficients, row, strict=True))
        return (y * pow(total, -1, self.mod) if self.average else y) % self.mod

    def plans(self, s):
        n, m = s.fields[self.n]["max"], s.fields[self.m]["max"]
        count = 1 << n
        yield Plan(
            "paired-components",
            "O(M + 3^N)",
            3 * m + 2 * 3**n + count * 16,
            4 * count + m,
            65536 + s.input_bytes() + 4 * (4 * count + m + 2 * n),
            "modint",
        )

    def cpp(self, plan):
        from partitions import anchored
        from recurrence import weighted_sum

        expressions = ("Mint(1)", "k", "h", "k*k", "k*h", "h*h", "Mint(red[s]==0)")
        score = weighted_sum(
            [(w, t) for w, t in zip(self.coefficients, expressions, strict=True) if w], self.mod
        )
        split = anchored(
            "if(t)connected[s]-=connected[s^t]*all[t];",
            prepare="if(red[s]!=blue[s])continue;connected[s]=all[s];",
        )
        return f"""
        #include <atcoder/modint>
        Answer solve(const Input& x){{
            using Mint=atcoder::static_modint<{self.mod}>;
            int n=x.{self.n},m=x.{self.m},size=1<<n;
            vector<Mint> fact(m+1,1),all(size),connected(size);
            for(int i=1;i<=m;++i)fact[i]=fact[i-1]*i;
            vector<int> red(size),blue(size);
            for(int i:x.{self.left})++red[1<<(i-1)];
            for(int i:x.{self.right})++blue[1<<(i-1)];
            // 集合内で両側の個数が一致すれば、内部の対応は階乗通り。
            all[0]=1;
            for(int s=1;s<size;++s){{
                int t=s&(s-1);
                if(t){{
                    red[s]=red[t]+red[s^t];
                    blue[s]=blue[t]+blue[s^t];
                }}
                if(red[s]==blue[s])all[s]=fact[red[s]];
            }}
            {split}
            // この集合がちょうど一つの成分になる場合の寄与を加える。
            Mint ans=0;
            for(int s=1;s<size;++s){{
                [[maybe_unused]] Mint k=popcount(unsigned(s)),h=red[s];
                ans+=connected[s]*all[size-1-s]*({score});
            }}
            return (ans{"/fact[m]" if self.average else ""}).val();
        }}"""


def infer_pairings(s, oracle, seed, log):
    from random import Random

    from identify import identify
    from linear_fit import ObservedSystem, back_substitute
    from series_product import prime

    if len(s.fields) != 4 or len(s.lengths) != 1 or s.domain.cases or s.shifted or s.missing is not None:
        return []
    m = next(iter(s.lengths))
    arrays = [
        k
        for k, t in s.fields.items()
        if t["type"] == "array" and t["element"]["type"] in ("int", "int64") and t["element"]["min"] == 1
    ]
    if len(arrays) != 2:
        return []
    n = next(iter(s.fields.keys() - {m, *arrays}))
    mod = s.output["modulus"]
    if (
        s.fields[n]["type"] != "int"
        or not 3 <= s.fields[n]["max"] <= 17
        or s.fields[m]["max"] >= min(mod, 10**7)
        or not prime(mod)
        or s.small_bounds(n)[0] != 1
        or s.small_bounds(m)[0] != 1
        or not 4 <= s.small_bounds(n)[1] <= 9
        or not 4 <= s.small_bounds(m)[1] <= 12
        or len(s.domain.constraints) != 2
        or any(
            {"kind": "bound", "left": a + "[*]", "right": n} not in s.domain.constraints
            or s.small_bounds(a + "[$i]")[0] != 1
            or s.small_bounds(a + "[$i]")[1] < 4
            for a in arrays
        )
    ):
        return []
    left, right = arrays
    systems = {avg: ObservedSystem(7, mod) for avg in (False, True)}
    rng = Random(seed)
    tests = []
    for vertices in range(1, 5):
        for items in range(1, 5):
            tests.append({n: vertices, m: items, left: [1] * items, right: [vertices] * items})
    tests.extend(s.draw(rng, i + 3, size=i % 4 + 2) for i in range(28))
    for x in tests:
        row, total = matching_stats(x, n, left, right, mod)
        predictions = {avg: z.predict(row) for avg, z in systems.items()}
        if (
            None not in predictions.values()
            and len({v * pow(total, -int(avg), mod) % mod for avg, v in predictions.items()}) == 1
        ):
            continue
        y = oracle.ask(x)
        for avg, z in list(systems.items()):
            z.add(row, y * total if avg else y, x)
            if z.failure:
                del systems[avg]
        if not systems:
            return []
    models = []
    for avg, z in systems.items():
        if len(z.pivots) == 7:
            c = back_substitute(z.pivots, mod)
            if any(c[i] for i in (0, 3, 4, 5, 6)):
                models.append(Pairings(n, m, left, right, mod, avg, c))
                log("linear-probes", **z.evidence())
    return identify(s, oracle, models, (s.draw(rng, i + 2) for i in range(18)), log)


@dataclass(frozen=True)
class Species:
    # For size >= 3 use c * t! * t^a. Isolated points and pairs may
    # have additional symmetry and are measured separately.
    point: int
    pair: int
    power: int
    numerator: int
    denominator: int

    def value(self, t):
        from math import factorial

        if t <= 2:
            return self.point if t == 1 else self.pair
        return (
            factorial(t + self.power if self.power < 0 else t)
            * self.numerator
            * (t if self.power == 1 else 1)
            // self.denominator
        )

    def expr(self):
        term = {-1: "fact[t-1]", 0: "fact[t]", 1: "fact[t]*t"}[self.power]
        return f"t==1?Mint({self.point}):t==2?Mint({self.pair}):{term}*{self.numerator}/{self.denominator}"


def species_law(values, point):
    from fractions import Fraction
    from math import factorial

    pair, *rest = values
    for a in (-1, 0, 1):
        scale = Fraction(rest[0], factorial(3 + a if a < 0 else 3) * (3 if a == 1 else 1))
        if (
            scale.numerator > 48
            or scale.denominator > 6
            or factorial(3 + a if a < 0 else 3) % scale.denominator
        ):
            continue
        rule = Species(point, pair, a, scale.numerator, scale.denominator)
        if all(rule.value(i) == y for i, y in enumerate(values, 2)):
            return rule


@dataclass(frozen=True)
class Extremal:
    n: str
    m: str
    size: str
    mod: int
    atoms: tuple
    cumulative: bool

    def describe(self):
        return {"topology": "component product", "operator": "extreme size", **asdict(self)}

    def evaluate(self, x):
        n, d, l = x[self.n], x[self.n] - x[self.m], x[self.size]

        @cache
        def ways(i, j, b):
            if j < 0 or j > i:
                return 0
            if not i:
                return 1
            return (
                sum(
                    comb(i - 1, t - 1) * a.value(t) * ways(i - t, j - r, b)
                    for t in range(1, min(i, b) + 1)
                    for r, a in enumerate(self.atoms)
                )
                % self.mod
            )

        return (ways(n, d, l) - (0 if self.cumulative else ways(n, d, l - 1))) % self.mod

    def bounded_evaluate(self, x):
        if x[self.n] <= 12:
            return self.evaluate(x)

    def plans(self, s):
        n = s.fields[self.n]["max"]
        cells = 2 * (n + 1) ** 2 + 8 * n
        yield Plan(
            "extreme-size", "O(N^2 L)", n**3 * 4 + 64 * n, cells, 4 * cells + 256 * n + 65536, "modint"
        )

    def cpp(self, plan):
        return f"""
        #include <atcoder/modint>
        Answer solve(const Input& x){{
            using Mint=atcoder::static_modint<{self.mod}>;
            int n=x.{self.n},d=n-x.{self.m},limit=x.{self.size};
            vector choose(n+1,vector<Mint>(n+1));
            vector<Mint> fact(n+1,1),same(n+1),less(n+1);
            choose[0][0]=1;
            // 成分の大きさと、頂点数から辺数を引いた差ごとに係数を用意する。
            for(int t=1;t<=n;++t){{
                choose[t][0]=1;
                for(int j=1;j<=t;++j)choose[t][j]=choose[t-1][j-1]+choose[t-1][j];
                fact[t]=fact[t-1]*t;
                same[t]={self.atoms[0].expr()};
                less[t]={self.atoms[1].expr()};
            }}
            auto prefix=[&](int bound){{
                // 最小のラベルを含む成分を取り出すことで、成分の順序の重複を避ける。
                vector dp(n+1,vector<Mint>(d+1));
                dp[0][0]=1;
                for(int i=1;i<=n;++i)for(int t=1;t<=min(i,bound);++t){{
                    Mint a=choose[i-1][t-1]*same[t],b=choose[i-1][t-1]*less[t];
                    for(int j=0;j<=min(i-t,d);++j){{
                        dp[i][j]+=a*dp[i-t][j];
                        if(j<d)dp[i][j+1]+=b*dp[i-t][j];
                    }}
                }}
                return dp[n][d];
            }};
            return (prefix(limit){"" if self.cumulative else "-prefix(limit-1)"}).val();
        }}"""


def infer_extreme(s, oracle, seed, log):
    from itertools import permutations
    from random import Random

    from identify import identify

    bounds = s.domain.constraints
    if (
        len(bounds) != 2
        or len(s.fields) != 3
        or s.lengths
        or any(v["type"] not in ("int", "int64") for v in s.fields.values())
        or any(c["kind"] != "bound" or "coeff" in c for c in bounds)
    ):
        return []
    n = bounds[0]["right"]
    if (
        n not in s.fields
        or any(c["right"] != n for c in bounds)
        or {c["left"] for c in bounds} != s.fields.keys() - {n}
        or s.fields[n]["min"] != 2
        or s.small_bounds(n)[0] != 2
        or not 5 <= s.small_bounds(n)[1] <= 10
        or s.fields[n]["max"] > 450
    ):
        return []
    if any(
        s.small_bounds(k)[0] != 1 or s.small_bounds(k)[1] < 5 or s.fields[k]["min"] != 1
        for k in s.fields
        if k != n
    ):
        return []
    mod = s.output["modulus"]
    if not 100000 < mod < 2**31 or gcd(6, mod) != 1:
        return []
    models = []
    for m, l in permutations(sorted(s.fields.keys() - {n})):
        for cumulative in (False, True):
            vals = [[], []]
            for t in range(2, 6):
                for diff in (0, 1):
                    v = oracle.ask({n: t, m: t - diff, l: t})
                    if cumulative:
                        v -= oracle.ask({n: t, m: t - diff, l: t - 1})
                    vals[diff].append(v % mod)
            first = species_law(vals[0], 0)
            if not first or not any(vals[1]):
                continue
            for point in (0, 1, 2):
                second = species_law(vals[1], point)
                if second:
                    models.append(Extremal(n, m, l, mod, (first, second), cumulative))
    probes = [
        {n: i, a: j, b: k}
        for a, b in [sorted(s.fields.keys() - {n})]
        for i in range(2, 6)
        for j in range(1, i + 1)
        for k in range(1, i + 1)
    ]
    Random(seed).shuffle(probes)
    return identify(s, oracle, models, probes, log) if models else []


@dataclass(frozen=True)
class Contractions:
    n: str
    row: str
    col: str
    mod: int
    collision: int
    divisor: int

    def describe(self):
        return {"topology": "component product", "operator": "double contractions", **asdict(self)}

    def evaluate(self, x):
        from math import factorial

        a = sum(x[self.row])
        if a != sum(x[self.col]):
            return 0
        u, v = x[self.row].count(2), x[self.col].count(2)
        total = sum(
            comb(u, k) * comb(v, k) * factorial(k) * self.collision**k * factorial(a - 2 * k)
            for k in range(min(u, v) + 1)
        )
        return total * pow(self.divisor, -u - v, self.mod) % self.mod

    def bounded_evaluate(self, x):
        if x[self.n] <= 30:
            return self.evaluate(x)

    def plans(self, s):
        n = s.fields[self.n]["max"]
        if 2 * n < self.mod:
            yield Plan("pair-contractions", "O(N)", n * 30 + 200, 4 * n + 2, 32 * n + 65536, "modint")

    def cpp(self, plan):
        return f"""
        #include <atcoder/modint>
        Answer solve(const Input& x){{
            using Mint=atcoder::static_modint<{self.mod}>;
            int total=accumulate(x.{self.row}.begin(),x.{self.row}.end(),0);
            if(total!=accumulate(x.{self.col}.begin(),x.{self.col}.end(),0))return 0;
            int a=count(x.{self.row}.begin(),x.{self.row}.end(),2);
            int b=count(x.{self.col}.begin(),x.{self.col}.end(),2);
            vector<Mint> fact(total+1,1),inv(total+1);
            for(int i=1;i<=total;++i)fact[i]=fact[i-1]*i;
            inv[total]=fact[total].inv();
            for(int i=total;i>0;--i)inv[i-1]=inv[i]*i;
            // 二つずつ対応する組を k 組選んで縮約し、残りを自由に対応させる。
            Mint ans=0,power=1;
            for(int k=0;k<=min(a,b);++k){{
                ans+=power*inv[a-k]*inv[b-k]*inv[k]*fact[total-2*k];
                power*={self.collision};
            }}
            return (ans*fact[a]*fact[b]/Mint({self.divisor}).pow(a+b)).val();
        }}"""


def infer_contractions(s, oracle, seed, log):
    from random import Random

    from identify import identify
    from series_product import prime

    if len(s.lengths) != 1 or len(s.fields) != 3 or s.domain.constraints:
        return []
    (n,) = s.lengths
    if s.fields[n]["min"] < 1 or s.small_bounds(n)[0] > 2 or not 4 <= s.small_bounds(n)[1] <= 10:
        return []
    keys = sorted(s.fields.keys() - {n})
    for k in keys:
        f = s.fields[k]
        if f["type"] != "array" or f["length"] != n or f["element"]["type"] not in ("int", "int64"):
            return []
        if f["element"]["min"] != 0 or f["element"]["max"] != 2 or s.small_bounds(k + "[$i]") != (0, 2):
            return []
    a, b = keys
    mod = s.output["modulus"]
    if not 10000 <= mod < 2**31 or not prime(mod):
        return []

    def pair(l, r):
        return oracle.ask({n: 2, a: l, b: r})

    if pair([1, 1], [1, 1]) != 2 or pair([1, 1], [1, 0]):
        return []
    # A single repeated endpoint fixes the symmetry divisor, and two
    # repeated endpoints isolate the extra weight of a paired collision.
    y = pair([2, 0], [1, 1])
    if y not in (1, 2):
        return []
    div = 2 // y
    w = pair([2, 0], [2, 0]) * div**2 - 2
    if abs(w) > 64:
        return []
    model = Contractions(n, a, b, mod, w, div)
    if not any(model.plans(s)):
        return []
    rng = Random(seed)
    probes = []
    for i in range(36):
        t = 3 + i % 2
        u = [rng.randrange(3) for j in range(t)]
        v = u[:]
        for _ in range(5):
            j, k = rng.sample(range(t), 2)
            if v[j] > 0 and v[k] < 2:
                v[j] -= 1
                v[k] += 1
        rng.shuffle(v)
        probes.append({n: t, a: u, b: v})
    return identify(s, oracle, [model], probes, log)


def infer_products(s, oracle, seed, log):
    if s.kind != "modular" or s.domain.cases or s.shifted or s.exponential or s.missing is not None:
        return []
    if (
        len(s.fields) == 2
        and not s.lengths
        and not s.domain.constraints
        and all(
            v["type"] in ("int", "int64") and v["min"] == s.small_bounds(k)[0] for k, v in s.fields.items()
        )
    ):
        from itertools import permutations

        from scalar_sequence import split_root
        from series_product import prime

        mod = s.output["modulus"]
        if 10000 < mod < 2**31 and prime(mod):
            for n, m in permutations(s.fields):
                if candidates := ordered_cuts(s, oracle, n, m, mod, seed, log):
                    return candidates
                if (
                    s.fields[n]["min"] == s.fields[m]["min"] == 1
                    and s.fields[n]["max"] >= 100
                    and (models := split_root(s, oracle, n, m, mod, seed, log))
                ):
                    return models
    if len(s.fields) == 4:
        return infer_incidence(s, oracle, seed, log)
    if len(s.fields) == 3:
        return (infer_contractions if s.lengths else infer_extreme)(s, oracle, seed, log)
    return []


@dataclass(frozen=True)
class Incidence:
    rows: str
    cols: str
    first: str
    second: str
    mod: int
    forbid: tuple
    mode: str

    def describe(self):
        return {"topology": "component product", "operator": "axis exclusion", **asdict(self)}

    def evaluate(self, x):
        from math import perm

        n, m, b, w = (x[k] for k in (self.rows, self.cols, self.first, self.second))
        pick = {
            "subset": comb,
            "ordered": perm,
            "multiset": lambda a, t: comb(a + t - 1, t),
            "function": pow,
        }[self.mode]
        total = 0
        for i in range(1, n + 1):
            for j in range(1, m + 1):
                # Direct inclusion-exclusion over every occupied rectangle.
                ways = sum(
                    (-1) ** (i + j - a - c) * comb(i, a) * comb(j, c) * pick(a * c, b)
                    for a in range(i + 1)
                    for c in range(j + 1)
                )
                rest = (n - i * self.forbid[0]) * (m - j * self.forbid[1])
                total += comb(n, i) * comb(m, j) * ways * pick(rest, w)
        return total % self.mod

    def bounded_evaluate(self, x):
        if max(x.values()) <= 10:
            return self.evaluate(x)

    def plans(self, s):
        n, m, b, w = (s.fields[k]["max"] for k in (self.rows, self.cols, self.first, self.second))
        size = n * m + max(b, w) + 1
        if size < self.mod:
            yield Plan(
                "axis-exclusion",
                "O(N M (N+M)+B+W)",
                size * 12 + n * m * (n + m + 128),
                size * 5,
                size * 24 + 128 * n + 65536,
                "modint",
            )

    def cpp(self, plan):
        pick = {
            "subset": "choose(n,k)",
            "ordered": "n<k?Mint(0):fact[n]*inv[n-k]",
            "multiset": "choose(n+k-1,k)",
            "function": "Mint(n).pow(k)",
        }[self.mode]
        return f"""
        #include <atcoder/modint>
        Answer solve(const Input& x){{
            using Mint=atcoder::static_modint<{self.mod}>;
            int n=x.{self.rows},m=x.{self.cols},b=x.{self.first},w=x.{self.second};
            int size=n*m+max(b,w);
            vector<Mint> fact(size+1,1),inv(size+1);
            for(int i=1;i<=size;++i)fact[i]=fact[i-1]*i;
            inv[size]=fact[size].inv();
            for(int i=size;i>0;--i)inv[i-1]=inv[i]*i;
            auto choose=[&](int n,int k){{return k>n?Mint(0):fact[n]*inv[k]*inv[n-k];}};
            auto pick=[&](int n,int k){{return {pick};}};
            vector dp(n+1,vector<Mint>(m+1));
            Mint ans=0;
            for(int i=1;i<=n;++i)for(int j=1;j<=m;++j){{
                // 各軸で二項反転し、指定した行と列をすべて使う配置だけを取り出す。
                dp[i][j]=pick(i*j,b);
                for(int r=1;r<i;++r)dp[i][j]-=choose(i,r)*dp[r][j];
            }}
            for(int i=1;i<=n;++i)for(int j=1;j<=m;++j){{
                for(int c=1;c<j;++c)dp[i][j]-=choose(j,c)*dp[i][c];
                // 使用した行・列を選び、もう一方を残りの領域に配置する。
                int rest=({"n-i" if self.forbid[0] else "n"})*({"m-j" if self.forbid[1] else "m"});
                ans+=choose(n,i)*choose(m,j)*dp[i][j]*pick(rest,w);
            }}
            return ans.val();
        }}"""


def infer_incidence(s, oracle, seed, log):
    from itertools import combinations, product
    from random import Random

    from identify import identify
    from series_product import prime

    if (
        s.lengths
        or s.domain.constraints
        or any(
            f["type"] not in ("int", "int64")
            or f["min"] != 1
            or s.small_bounds(k)[0] != 1
            or not 3 <= s.small_bounds(k)[1] <= 8
            for k, f in s.fields.items()
        )
    ):
        return []
    mod = s.output["modulus"]
    if mod > 2**31 - 1 or not prime(mod):
        return []
    models = []
    for n, m in combinations(s.fields, 2):
        if max(s.fields[n]["max"], s.fields[m]["max"]) > 200:
            continue
        b, w = sorted(s.fields.keys() - {n, m})
        # One coloured point in each class determines which coordinate
        # equalities are excluded. Multiple points separate the local laws.
        for f in ((1, 1), (1, 0), (0, 1)):
            if any(
                oracle.ask({n: i, m: j, b: 1, w: 1}) != i * j * (i - f[0]) * (j - f[1]) % mod
                for i, j in ((2, 2), (2, 3), (3, 2))
            ):
                continue
            for mode in ("subset", "ordered", "multiset", "function"):
                a = Incidence(n, m, b, w, mod, f, mode)
                if any(a.plans(s)):
                    models.append(a)
    if not models:
        return []
    probes = [dict(zip(s.fields, t)) for t in product((1, 2, 3), repeat=4)]
    Random(seed).shuffle(probes)
    return identify(s, oracle, models, probes, log)


@dataclass(frozen=True)
class OrderedCuts:
    size: str
    degree: str
    mod: int
    coeff: tuple

    def describe(self):
        return {
            "topology": "component product",
            "operator": "ordered cuts",
            "basis": "binomial(number of cuts, k)",
            **asdict(self),
        }

    def evaluate(self, x):
        # Enumerate all ordered blocks by peeling the first block. Count
        # free pairs at the end, independently of the polynomial schedule.
        n, m = x[self.size], x[self.degree]

        def visit(left, k, cross, free):
            if k == 0:
                return comb(free + left * (left - 1) // 2, m - cross) if m >= cross else 0
            total = 0
            for mask in range(1, (1 << left) - 1):
                j = mask.bit_count()
                if j > left - k:
                    continue
                cost = sum(i for i in range(left) if mask >> i & 1) - j * (j - 1) // 2
                total += visit(left - j, k - 1, cross + cost, free + j * (j - 1) // 2)
            return total

        return sum(w * visit(n, d, 0, 0) for d, w in enumerate(self.coeff) if w) % self.mod

    def bounded_evaluate(self, x):
        if x[self.size] <= 8:
            return self.evaluate(x)

    def plans(self, s):
        n = s.fields[self.size]["max"]
        t = n * (n - 1) // 2 + 1
        # Before convolution a group of j labels has only C(j,2) pairs.
        # Charge each product by the sizes of the actual two factors.
        work = 6 * t * (n + 1) ** 2

        def multiply(a, b):
            if min(a, b) <= 60:
                return 2 * a * b
            r = (a + b - 2).bit_length()
            return 6 * r * (1 << r)

        for d in range(1, len(self.coeff)):
            for i in range(d + 1, n + 1):
                for j in range(1, i - d + 1):
                    a, b = comb(j, 2) + 1, comb(i - j, 2) + 1
                    work += multiply(a, b) + multiply(j * (i - j) + 1, a + b - 1)
        cells = t * ((n + 1) ** 2 + 6 * (n + 1))
        yield Plan("ordered-cuts", "O(D N^2 M^2)", work, cells, 8 * cells + 65536, "modint")

    def cpp(self, plan):
        weights = ", ".join(map(str, self.coeff))
        return f"""
        #include <atcoder/modint>
        #include <atcoder/convolution>
        Answer solve(const Input& x){{
            using Mint=atcoder::static_modint<{self.mod}>;
            using Poly=vector<Mint>;
            int n=x.{self.size},m=x.{self.degree};
            if(m>n*(n-1)/2)return 0;
            auto add=[&](Poly& dst,const Poly& src,int shift){{
                int last=min(m+1,shift+int(src.size()));
                if(last>int(dst.size()))dst.resize(last);
                for(int i=shift;i<last;++i)dst[i]+=src[i-shift];
            }};
            auto mul=[&](const Poly& a,const Poly& b){{
                auto r=atcoder::convolution(a,b);
                if(int(r.size())>m+1)r.resize(m+1);
                return r;
            }};
            // 組の向きを自由に選ぶ多項式と、二群の間の転倒数を数える多項式を作る。
            vector<Poly> free(n+1);
            vector choose(n+1,vector<Poly>(n+1));
            choose[0][0]=free[0]={{1}};
            for(int i=1;i<=n;++i){{
                free[i]=free[i-1];
                for(int j=1;j<i;++j){{
                    auto old=free[i];
                    add(free[i],old,1);
                }}
                for(int j=0;j<=i;++j){{
                    add(choose[i][j],choose[i-1][j],0);
                    if(j)add(choose[i][j],choose[i-1][j-1],i-j);
                }}
            }}
            // 区切りを一つ追加するたび、最初の群を選んで残りの分割と結合する。
            constexpr int weights[]={{{weights}}};
            auto row=free;
            Mint ans=0;
            for(int d=0;d<int(size(weights));++d){{
                if(d){{
                    vector<Poly> after(n+1);
                    for(int i=d+1;i<=n;++i)for(int j=1;j<=i-d;++j){{
                        auto term=mul(choose[i][j],mul(free[j],row[i-j]));
                        add(after[i],term,0);
                    }}
                    row.swap(after);
                }}
                if(m<int(row[n].size()))ans+=weights[d]*row[n][m];
            }}
            return ans.val();
        }}"""


def ordered_cuts(s, oracle, n, m, mod, seed, log):
    from random import Random

    from identify import identify

    if not (
        s.fields[n]["min"] == 1
        and s.fields[m]["min"] == 0
        and 5 <= s.small_bounds(n)[1] <= 8
        and s.small_bounds(m)[1] >= 6
        and 5 <= s.fields[n]["max"] <= 32
        and mod == 998244353
    ):
        return []
    # At degree zero every adjacent pair of labels can be cut. Differences
    # recover the coefficients before any nontrivial label interleavings.
    w = []
    for i in range(5):
        y = oracle.ask({n: i + 1, m: 0})
        w.append((y - sum(comb(i, j) * v for j, v in enumerate(w))) % mod)
    if w[-1] or w[-2] or not any(w[1:3]):
        return []
    while not w[-1]:
        w.pop()
    model = OrderedCuts(n, m, mod, tuple(w))
    if not any(model.plans(s)):
        return []
    probes = [
        {n: i, m: j} for i in range(2, 6) for j in range(1, min(s.small_bounds(m)[1], i * (i - 1) // 2) + 1)
    ]
    Random(seed).shuffle(probes)
    return identify(s, oracle, [model], probes, log)


@dataclass(frozen=True)
class BoundaryProduct:
    """F = 1 + z (z F)' B; infer the coefficients of B after dividing the series."""

    n: str
    modulus: str | int
    labelled: bool
    gaps: bool
    links: int
    copies: int

    def describe(self):
        return {"topology": "component product", "operator": "interval boundaries", **asdict(self)}

    def evaluate(self, x):
        from math import factorial

        n = x[self.n]
        mod = x[self.modulus] if isinstance(self.modulus, str) else self.modulus
        # Keep the right boundary explicit in the small interpreter. A block of
        # length d has d possible starting positions for its final interval.
        f = [1]
        u = [1]
        for t in range(1, n + 1):
            g = [0]
            for j in range(1, t + 1):
                count = j * f[j - 1]
                for i in range(1, j):
                    d = j - i
                    count += g[i] * f[d - 1] * (self.links * d * (t - j + 1) + self.copies)
                g.append(count % mod)
            f.append(g[-1])
            u.append((f[t] + self.gaps * sum(f[i] * u[t - 1 - i] for i in range(t))) % mod)
        return u[n] * (factorial(n) if self.labelled else 1) % mod

    def bounded_evaluate(self, x):
        if x[self.n] < 65:
            return self.evaluate(x)

    def plans(self, s):
        n = s.fields[self.n]["max"]
        yield Plan("boundary-product", "O(N²)", 9 * n * n, 3 * (n + 1), 16 * (n + 1) + 65536, "modint")

    def cpp(self, plan):
        return f"""
        #include <atcoder/modint>
        Answer solve(const Input& x){{
            {modular_setup(self.modulus)}
            int n=x.{self.n};
            vector<Mint> f(n+1,1),b(n+1,1),total(n+1,1);
            Mint scale=1;
            // 右端に届く最後の区間で分け、右側の長さごとに接続方法をまとめる。
            for(int i=1;i<=n;++i){{
                f[i]=b[i]=0;
                for(int j=0;j<i;++j){{
                    int d=i-j;
                    Mint ways=f[d-1]*b[j];
                    f[i]+=ways*d;
                    b[i]+=ways*(Mint({self.links})*d*(j+1)+{self.copies});
                }}
                total[i]=f[i];
                {"// 最初の空き位置で分ける。" + chr(10) + "for(int j=0;j<i;++j)total[i]+=f[j]*total[i-1-j];" if self.gaps else ""}
                {"scale*=i;" if self.labelled else ""}
            }}
            return (total[n]*scale).val();
        }}"""


def modular_setup(mod):
    if isinstance(mod, str):
        return f"using Mint=atcoder::modint;Mint::set_mod(x.{mod});"
    return f"using Mint=atcoder::static_modint<{mod}>;"


def boundary_products(n, mod, values):
    from itertools import product
    from math import factorial

    # Try ordinary and labelled assemblies. Strip the optional first gap:
    # U = F + z F U. Only exact small-integer coefficients enter this fit.
    for labelled, gaps in product((False, True), repeat=2):
        if 1 in values and values[1] != 1 + gaps:
            continue
        if labelled and any(y % factorial(i) for i, y in values.items()):
            continue
        u = [1, 1 + gaps] + [values[i] // (factorial(i) if labelled else 1) for i in (2, 3, 4)]
        f = [1]
        b = [1]
        for j in range(1, 5):
            f.append(u[j] - gaps * sum(f[i] * u[j - 1 - i] for i in range(j)))
            if j >= 2:
                b.append(f[j] - sum(d * f[d - 1] * b[j - d] for d in range(2, j + 1)))
        if min(f + b) <= 0:
            continue
        # b[1]=links+copies and b[2]=(b[1]+1)*(2*links+copies).
        t, rem = divmod(b[2], b[1] + 1)
        links, copies = t - b[1], 2 * b[1] - t
        if rem or min(links, copies) < 0 or max(links, copies) > 32:
            continue
        if b[3] != sum(b[j] * f[2 - j] * (links * (3 - j) * (j + 1) + copies) for j in range(3)):
            continue
        yield BoundaryProduct(n, mod, labelled, gaps, links, copies)


@dataclass(frozen=True)
class SetProduct:
    n: str
    modulus: str | int
    gaps: bool
    radix: int

    def describe(self):
        return {"topology": "component product", "operator": "set partitions", **asdict(self)}

    def evaluate(self, x):
        n = x[self.n]
        mod = x[self.modulus] if isinstance(self.modulus, str) else self.modulus

        # Choose disjoint terminal classes, using inclusion-exclusion on their count.
        @cache
        def partitions(k, t):
            if not t:
                return int(k == 0)
            return 0 if k < t else t * partitions(k - 1, t) + partitions(k - 1, t - 1)

        @cache
        def rec(m):
            if not m:
                return 1
            v = int(self.gaps)
            for k in range(1, m + 1):
                terms = sum(partitions(k, j) * (-(self.radix ** (n - m))) ** j for j in range(1, k + 1))
                v -= comb(m, k) * terms * rec(m - k)
            return v % mod

        return rec(n)

    def bounded_evaluate(self, x):
        if x[self.n] < 28:
            return self.evaluate(x)

    def plans(self, s):
        n = s.fields[self.n]["max"]
        yield Plan(
            "terminal-partitions",
            "O(N³)",
            n**3 + 10 * n * n,
            (n + 1) ** 2,
            8 * (n + 1) ** 2 + 65536,
            "modint",
        )

    def cpp(self, plan):
        return f"""
        #include <atcoder/modint>
        Answer solve(const Input& x){{
            {modular_setup(self.modulus)}
            int n=x.{self.n};
            // k 個の要素を j 個の空でない集合に分ける方法を求める。
            vector<vector<Mint>> groups(n+1,vector<Mint>(n+1));
            groups[0][0]=1;
            for(int k=1;k<=n;++k)for(int j=1;j<=k;++j)
                groups[k][j]=groups[k-1][j-1]+groups[k-1][j]*j;
            vector<Mint> ways(n+1),choose(n+1);
            ways[0]=choose[0]=1;
            for(int m=1;m<=n;++m){{
                for(int j=m;j;--j)choose[j]+=choose[j-1];
                ways[m]={int(self.gaps)};
                // 既に取り除いた要素への接続を含め、最後に残る集合の重複を包除原理で除く。
                Mint ratio=-Mint({self.radix}).pow(n-m);
                for(int k=1;k<=m;++k){{
                    Mint value=0;
                    for(int j=k;j;--j)value=(value+groups[k][j])*ratio;
                    ways[m]-=value*choose[k]*ways[m-k];
                }}
            }}
            return ways[n].val();
        }}"""


def infer_boundary_product(s, oracle, seed, log):

    if s.domain.cases or s.lengths or s.domain.constraints or s.shifted or s.exponential:
        return []
    mod = s.output.get("modulus_field") or s.output.get("modulus")
    if not mod or s.kind not in ("int64", "modular"):
        return []
    keys = s.fields.keys() - {mod}
    if len(keys) != 1:
        return []
    (n,) = keys
    if s.fields[n]["type"] != "int" or not 1 <= s.fields[n]["min"] <= 2 or s.fields[n]["max"] > 7400:
        return []
    lo, hi = s.small_bounds(n)
    if lo > 2 or not 4 <= hi <= 15:
        return []
    a, b = s.small_bounds(mod) if isinstance(mod, str) else (mod, mod)
    if b < 10000:
        return []

    def point(i, p=b):
        return {n: i, **({mod: p} if isinstance(mod, str) else {})}

    # The uniform basis needs a further size for verification.
    if hi == 4 and a == b:
        return []
    values = {i: oracle.ask(point(i)) for i in range(lo, 5)}
    if any(not y for y in values.values()):
        return []
    models = list(boundary_products(n, mod, values))
    if lo == 1 and values[1] in (1, 2) and s.fields[n]["max"] <= 780:
        models.extend(SetProduct(n, mod, values[1] == 2, r) for r in range(1, 9))
    candidates = consistent(s, oracle, models)
    if len(candidates) != 1:
        return []
    model = candidates[0]
    # Avoid spending a held-out length just to recheck a single hypothesis.
    log("component-division", values=values, model=model.describe())
    return [model]
