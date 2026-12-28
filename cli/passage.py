"""Identify a first-passage law from threshold probes and compose it with a readout."""

from dataclasses import asdict, dataclass
from itertools import chain, permutations, product
from math import fsum, isfinite
from random import Random

from identify import identify
from indexed import Plan
from state_summary import samples


@dataclass(frozen=True)
class Steps:
    field: str
    denominator: int = 0
    complement: bool = False

    def masses(self, x):
        if not self.denominator:
            m = x[self.field]
            return [0] + [1 / m] * m
        p = [1.0]
        for a in x[self.field]:
            v = a / self.denominator
            if self.complement:
                v = 1 - v
            p = [(1 - v) * y + v * z for y, z in zip(p + [0], [0] + p, strict=True)]
        return p

    def width(self, s):
        f = s.fields[self.field]
        return s.fields[f["length"]]["max"] if self.denominator else f["max"]


@dataclass(frozen=True)
class Passage:
    threshold: str
    kernel: Steps
    restart: str = ""
    ceiling: str = ""
    ties: bool = False
    failure: int = -1

    def describe(self):
        return {
            "topology": "first passage",
            "operator": "stopping" if self.ceiling else "renewal",
            **asdict(self),
        }

    def evaluate(self, x):
        # Forward probability flow of one excursion. Self-loops are
        # accounted for by the expected time spent before moving.
        t = x[self.threshold]
        p = self.kernel.masses(x)
        m = len(p) - 1
        leave = fsum(p[1:])
        visits = [1.0] + [0.0] * (t + m - 1)
        cost = 0.0
        stops = set(x.get(self.restart, []))
        for i in range(t):
            if i in stops:
                continue
            q = visits[i] / leave
            cost += q
            for j in range(1, m + 1):
                visits[i + j] += p[j] * q
        if not self.ceiling:
            success = fsum(visits[t:])
            return cost / success if success else self.failure
        limit = x[self.ceiling]
        v = [0.0] * (limit + 1 + m)
        for i in range(limit, -1, -1):
            finish = fsum(visits[j] for j in range(t, t + m) if j > limit or j < i + self.ties)
            cont = fsum(p[j] * v[i + j] for j in range(1, m + 1)) / leave
            v[i] = max(finish, cont)
        return v[0]

    def plans(self, s):
        t = s.fields[self.threshold]["max"]
        m = self.kernel.width(s)
        n = s.fields[self.ceiling]["max"] if self.ceiling else 0
        if self.kernel.denominator:
            ops = 3 * m * m + 3 * t * m + 6 * (t + m)
            cells = 2 * (t + m + 2)
            schedule = "distribution-renewal"
            cost = "O(M² + TM)"
        else:
            ops = 20 * (n + t + m)
            cells = 5 * (n + t + m + 1)
            schedule = "stopping-walk" if n else "restart-walk"
            cost = "O(N + T + M)"
        if n + t + m < 2**30:
            yield Plan(
                schedule,
                cost,
                ops,
                cells,
                cells * 16 + s.input_bytes() + 65536,
                "long double",
                ("independent repeated increments", "positive probability of a nonzero increment"),
            )

    def cpp(self, plan):
        law = self.kernel
        if law.denominator:
            probability = f"(long double)v/{law.denominator}"
            return f"""
            Answer solve(const Input& x){{
                const int t=x.{self.threshold},m=x.{law.field}.size();
                // 独立な二択を順に合成し、1 回で進む距離の分布を作る。
                vector<long double> p(m+1);
                p[0]=1;
                int used=0;
                for(auto v:x.{law.field}){{
                    long double q={"1-" if law.complement else ""}{probability};
                    for(int j=++used;j>0;--j)p[j]=p[j]*(1-q)+p[j-1]*q;
                    p[0]*=1-q;
                }}
                // 進まない場合の自己ループを左辺に移す。
                long double leave=accumulate(p.begin()+1,p.end(),0.L);
                vector<long double> dp(t+1);
                for(int i=1;i<=t;++i){{
                    long double v=1;
                    for(int j=1;j<=min(i,m);++j)v+=p[j]*dp[i-j];
                    dp[i]=v/leave;
                }}
                return dp[t];
            }}"""
        head = f"""
        Answer solve(const Input& x){{
            const int t=x.{self.threshold},m=x.{law.field};
            // 直近 m 個の非負の値を、古い値の引き算をせずに合計する。
            vector<long double> left,right;
            long double sum=0;
            auto push=[&](long double v){{
                if(ssize(left)+ssize(right)==m){{
                    if(left.empty()){{
                        while(!right.empty()){{
                            left.push_back(right.back()+(left.empty()?0:left.back()));
                            right.pop_back();
                        }}
                        sum=0;
                    }}
                    left.pop_back();
                }}
                right.push_back(v);
                sum+=v;
            }};
            auto average=[&](){{return (sum+(left.empty()?0:left.back()))/m;}};"""
        if self.ceiling:
            return (
                head
                + f"""
            const int n=x.{self.ceiling};
            // 最初にしきい値に達した位置ごとの確率を求める。
            vector<long double> below(n+2);
            long double over=0;
            for(int i=0;i<t+m;++i){{
                long double v=i==0?1:average();
                push(i<t?v:0);
                if(i>=t){{
                    if(i>n)over+=v;
                    else below[i+1]=v;
                }}
            }}
            partial_sum(below.begin(),below.end(),below.begin());
            // 同じ分布でさらに進む場合と、現在位置で終了する場合を比較する。
            left.clear(); right.clear(); sum=0;
            long double best=0;
            for(int i=n;i>=0;--i){{
                best=max(over+below[i+{int(self.ties)}],average());
                push(best);
            }}
            return best;
        }}"""
            )
        holes = f"for(auto i:x.{self.restart})if(i<t)reset[i]=true;" if self.restart else ""
        return (
            head
            + f"""
            vector<bool> reset(t);
            {holes}
            // 1 回の試行で各位置に着く確率を求め、終了までの手数と成功率を集計する。
            long double cost=0,success=0;
            for(int i=0;i<t+m;++i){{
                long double v=i==0?1:average();
                if(i>=t)success+=v;
                else if(!reset[i])cost+=v;
                push(i<t&&!reset[i]?v:0);
            }}
            return success>0?cost/success:{self.failure};
        }}"""
        )


def increments(s, oracle, n, key, t):
    f = s.fields[key]["element"]
    if (
        s.fields[n]["min"] != 1
        or s.fields[t]["min"] != 1
        or f["min"] < 0
        or f["max"] > 10**7
        or not 2 <= s.small_bounds(n)[1] <= 64
        or not 2 <= s.small_bounds(t)[1] <= 80
    ):
        return []
    lo, hi = s.small_bounds(key + "[$i]")
    if lo >= hi:
        return []
    # The time to advance by one exposes the chance of making progress.
    # Recover an affine Bernoulli probability from its two endpoints.
    xs = [{n: 1, key: [i], t: 1} for i in (lo, hi)]
    if not all(s.within_small(x) and s.domain.legal(x) for x in xs):
        return []
    a, b = map(oracle.ask, xs)
    if min(a, b) < 1 or 1 / a == 1 / b:
        return []
    inverse = (hi - lo) / (1 / b - 1 / a)
    if not isfinite(inverse) or abs(inverse) > 10**7 or abs(inverse) < 1:
        return []
    unit = round(abs(inverse))
    rev = inverse < 0
    if f["max"] > unit or (f["max"] == unit if rev else f["min"] == 0):
        return []
    return [Passage(t, Steps(key, unit, rev))]


def infer_passage(s, oracle, seed, log):
    if s.kind == "modular":
        return infer_options(s, oracle, seed, log)
    if s.kind != "real" or s.shifted or s.domain.cases or len(s.fields) not in (3, 4):
        return []
    shape = s.integer_sequence(2, constraints=("bound",))
    models = []
    probes = []
    if shape:
        n, key, axes = shape
        if len(axes) == 1:
            models = increments(s, oracle, n, key, axes[0])
        else:
            if s.fields[key]["element"]["min"] < 1 or s.small_bounds(n)[0] != 0 or s.small_bounds(n)[1] > 64:
                return []
            rng = Random(seed ^ 0x5A81)
            for t, m in permutations(axes):
                if any(s.fields[k]["min"] < 1 or s.small_bounds(k)[1] > 96 for k in (t, m)):
                    continue
                # A consecutive blocked interval isolates an impossible
                # crossing. Probe the same interval with a wider step.
                for width in (1, 2):
                    for d in (width, width + 1):
                        x = {n: width, key: list(range(1, width + 1)), t: width + 2, m: d}
                        if s.within_small(x) and s.domain.legal(x):
                            probes.append(x)
                for _ in range(10):
                    u = rng.randint(3, 8)
                    a = rng.sample(range(1, u), rng.randint(1, min(u - 1, 3)))
                    x = {n: len(a), key: sorted(a), t: u, m: rng.randint(1, u)}
                    if s.within_small(x) and s.domain.legal(x):
                        probes.append(x)
                # On a reachable board, each cluster of forbidden sites
                # has length < m. Bypass any first obstacle ahead with at
                # least one roll out of m. At most K such rolls suffice.
                if s.fields[n]["max"] * s.fields[m]["max"].bit_length() <= 900:
                    models.extend(Passage(t, Steps(m), restart=key, failure=v) for v in (-1, 0))
    elif len(s.fields) == 3 and all(
        v["type"] in ("int", "int64") and v["min"] >= 1 for v in s.fields.values()
    ):
        if any(s.small_bounds(k)[1] > 80 for k in s.fields):
            return []
        for t, m, limit in permutations(s.fields):
            for i, j, k in ((1, 1, 1), (2, 3, 3), (1, 3, 4), (3, 2, 4), (4, 3, 5)):
                x = {t: i, m: j, limit: k}
                if s.within_small(x) and s.domain.legal(x):
                    probes.append(x)
            models.extend(Passage(t, Steps(m), ceiling=limit, ties=b) for b in (False, True))
    return identify(s, oracle, models, chain(probes, samples(s, seed)), log)


@dataclass(frozen=True)
class CircularElimination:
    length: str
    mass: str
    mod: int
    ratio: int
    direction: int
    exponent: int

    def describe(self):
        return {"topology": "cycle", "operator": "geometric elimination", **asdict(self)}

    def evaluate(self, x):
        n = x[self.length]
        p = self.mod
        weights = [v**self.exponent for v in x[self.mass]]
        total = sum(weights)
        scale = [0, 0] + [
            pow(total * sum(pow(self.ratio, j, p) for j in range(i)), -1, p) for i in range(2, n + 1)
        ]
        dp = [0] * (1 << n)
        dp[-1] = 1
        for mask in range(len(dp) - 1, 0, -1):
            live = mask.bit_count()
            if live <= 1 or not dp[mask]:
                continue
            for i, w in enumerate(weights):
                part = dp[mask] * scale[live] * w % p
                for t in range(n):
                    bit = 1 << ((i + t * self.direction) % n)
                    if mask & bit:
                        dp[mask ^ bit] = (dp[mask ^ bit] + part) % p
                        part = part * self.ratio % p
        return [dp[1 << i] for i in range(n)]

    def bounded_evaluate(self, x):
        if x[self.length] <= 9:
            return self.evaluate(x)

    def plans(self, s):
        n = s.fields[self.length]["max"]
        cells = 4 * n * n + 10 * (n + 1)
        visits = n * n * n * (n + 1) * (n + 2) // 6
        yield Plan(
            "geometric-elimination",
            "O(N⁵)",
            visits * 18 + 24 * n**4,
            cells,
            s.input_bytes() + cells * 8 + 65536,
            "modint",
            (
                "successive eliminations have independent origins",
                "removal probabilities form a geometric progression in cyclic order",
            ),
        )

    def cpp(self, plan):
        from pathlib import Path

        return (
            Path(__file__)
            .with_name("geometric_elimination.cpp.in")
            .read_text()
            .replace("@MOD", str(self.mod))
            .replace("@RATIO", str(self.ratio))
            .replace("@DIR", str(self.direction))
            .replace("@EXP", str(self.exponent))
            .replace("@SIZE", self.length)
            .replace("@FIELD", self.mass)
        )


def infer_elimination(s, oracle, seed, log):
    from series_product import prime

    if s.kind != "vector" or not (layout := s.integer_sequence(constraints=("constant_sum",))):
        return []
    n, a, _ = layout
    p = s.output.get("modulus", 0)
    if (
        len(s.domain.constraints) != 1
        or s.output["length"] != n
        or s.output.keys() - {"type", "length", "line", "modulus"}
        or not 7 < p < 1 << 31
        or not prime(p)
    ):
        return []
    total = s.domain.constraints[0]["max"]
    lo, hi = s.small_bounds(n)
    l, r = s.small_bounds(a + "[$i]")
    size = s.fields[n]["max"]
    if not (1 <= lo <= 2 and 4 <= hi <= 10 and l == 0 and 3 <= total <= r and total < p and size <= 64):
        return []

    def point(vals):
        return {n: len(vals), a: vals}

    # Two positions separate the geometric ratio. On three and more
    # positions the two orientations can have different probabilities.
    u, v = oracle.ask(point([total, 0]))
    if (u + v) % p != 1 or not v:
        return []
    q = u * pow(v, -1, p) % p
    den = 0
    for _ in range(size):
        den = (1 + den * q) % p
        if not den:
            return []
    models = [
        CircularElimination(n, a, p, q, d, e)
        for d in ((1,) if q == 1 else (1, -1))
        for e in range(1, 4)
        if total**e < p
    ]

    def probes():
        for i in range(3, hi + 1):
            for w in (0, 1, total // 3):
                yield point([total - w, w] + [0] * (i - 2))
        rng = Random(seed)
        for i in range(24):
            yield s.draw(rng, i)

    return identify(s, oracle, models, probes(), log)


@dataclass(frozen=True)
class OutsideOption:
    n: str
    field: str
    selected: str
    mod: int
    bias: int
    slope: int
    intercept: int
    loss: int

    def describe(self):
        return {"topology": "optimal stopping", "operator": "exchange by success rate", **asdict(self)}

    def evaluate(self, x):
        values = x[self.field]
        i = x[self.selected] - 1
        h = values[i] + self.bias
        w = [self.slope * v + self.intercept for j, v in enumerate(values) if i != j]
        # Solve the triangular first-step equations one option at a time.
        cost = h + sum(w)
        mass = 0
        for v in sorted(w, reverse=True):
            if v - self.loss <= h:
                break
            cost = (cost + v * cost * pow(v - self.loss + mass, -1, self.mod)) % self.mod
            mass += v
        return cost * pow(h + mass, -1, self.mod) % self.mod

    def plans(self, s):
        n = s.fields[self.n]["max"]
        a = s.fields[self.field]["element"]
        m = a["max"]
        if (
            a["min"] < 0
            or a["min"] + self.bias < 1
            or self.slope <= 0
            or not 0 <= self.loss <= self.slope * a["min"] + self.intercept
            or max(m + self.bias, self.slope * m + self.intercept) * n >= self.mod
        ):
            return
        bucket = m <= 4 * n
        size = m + 1 if bucket else n
        yield Plan(
            "choice-buckets" if bucket else "choice-sort",
            "O(N + max value)" if bucket else "O(N log N)",
            (n + size) * 24 + (0 if bucket else n * n.bit_length()),
            size,
            s.input_bytes() + size * 8 + 65536,
            "modint",
            (
                "switching is optional and future choices have the same weights",
                "success rates and offer weights are affine and nonnegative",
            ),
        )

    def cpp(self, plan):
        if plan.schedule == "choice-buckets":
            prepare = "vector<int> count(*max_element(a.begin(),a.end())+1);"
            add = "++count[a[i]];"
            run = "for(int j=int(count.size())-1;j>=0;--j)if(count[j])take(weight(j),count[j]);"
        else:
            prepare = "vector<long long> offers;"
            add = "offers.push_back(v);"
            run = "sort(offers.rbegin(),offers.rend());for(auto v:offers)take(v,1);"
        return f"""
        #include <atcoder/modint>
        using Mint=atcoder::static_modint<{self.mod}>;
        Answer solve(const Input& x){{
            const auto& a=x.{self.field};
            int chosen=x.{self.selected}-1;
            auto weight=[](long long v){{return {self.slope}LL*v+({self.intercept}LL);}};
            long long rate=a[chosen]+({self.bias}LL),total=rate;
            {prepare}
            for(int i=0;i<int(a.size());++i)if(i!=chosen){{
                long long v=weight(a[i]);
                total+=v;
                {add}
            }}
            // 成功率の高い順に、選び直す場合だけを期待値の式に加える。
            Mint num=total,den=1;
            long long mass=0;
            auto take=[&](long long v,int copies){{
                long long next=v-{self.loss}LL;
                if(next<=rate)return;
                // 同じ成功率の式をまとめ、中間の分母と分子を相殺する。
                den*=next+mass;
                mass+=v*copies;
                num*=next+mass;
            }};
            {run}
            return (num/(den*(rate+mass))).val();
        }}"""


def infer_options(s, oracle, seed, log):
    from linear_fit import solve_mod
    from series_product import prime

    shape = s.integer_sequence(1, constraints=("bound",))
    p = s.output.get("modulus", 0)
    if not shape or len(shape[2]) != 1 or s.missing is not None or not 1000 < p < 1 << 31 or not prime(p):
        return []
    n, f, (k,) = shape
    lo, hi = s.small_bounds(n)
    a, b = s.small_bounds(f + "[$i]")
    if (
        s.domain.constraints != [{"kind": "bound", "left": k, "right": n}]
        or s.fields[k]["min"] != 1
        or not 1 <= lo <= 2
        or not 4 <= hi <= 64
        or a < 0
        or not 6 <= b - a <= 10000
        or s.small_bounds(k)[0] != 1
    ):
        return []

    def ask(x, y):
        return (oracle.ask({n: 2, k: 1, f: [x, y]}) - 1) % p

    # In a two-option experiment E - 1 = w(y) / max(h(x), w(y)-loss).
    # Fit the rank-one part at one corner, then expose the change in
    # optimal policy by reversing the two strengths.
    rows = []
    for x, y in product(range(b - 2, b + 1), range(a, a + 3)):
        z = ask(x, y)
        rows.append([z, -y, -1, -x * z])
    if not (sol := solve_mod(rows, p)):
        return []
    bias, slope, intercept = [(t + p // 2) % p - p // 2 for t in sol]
    if max(map(abs, (bias, slope, intercept))) > 32 or slope <= 0:
        return []
    losses = set()
    for x, y in product(range(a, a + 3), range(b - 2, b + 1)):
        z = ask(x, y)
        w = slope * y + intercept
        if z and (z * (x + bias) - w) % p:
            losses.add((w - w * pow(z, -1, p)) % p)
    if len(losses) != 1:
        return []
    model = OutsideOption(n, f, k, p, bias, slope, intercept, losses.pop())
    if not any(model.plans(s)):
        return []
    rng = Random(seed)

    def probes():
        for i in range(4):
            yield {n: 4, k: 1, f: [a, a + i, b - i, b]}
        for i in range(24):
            yield s.draw(rng, i)

    return identify(s, oracle, [model], probes(), log)
