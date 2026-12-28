"""Bound reachable quotient keys by products of divisors, not by the input value."""

import re
from dataclasses import dataclass
from math import prod

from continuations import NAME, check
from indexed import Plan
from layer_ir import Step, bounds, field_ref, parse_block, tail
from recursive_ir import cpp, number, render


@dataclass(frozen=True)
class Divisions:
    f: object
    body: tuple
    seed: str
    count: int
    divisors: tuple
    work: int

    def plan(self, s):
        return Plan(
            "quotient-memo",
            "O(reachable quotients × calls × log(quotients))",
            self.count * self.work * self.count.bit_length(),
            self.count,
            s.input_bytes() + 128 * self.count + 65536,
            self.f.result,
            ("nonnegative integer division",),
        )

    def describe(self):
        return {
            "topology": "quotient DAG",
            "divisors": self.divisors,
            "states_at_most": self.count,
        }

    def cpp(self):
        t, k = self.f.params[0]
        result = self.f.result
        body = "\n".join(render(self.body, (0,), True))
        return f"""
        Answer solve(const Input& {self.f.input}){{
            // 除算で到達する引数だけを記録する。
            map<{t},{result}> n2_memo;
            auto n2_visit=[&](auto&& n2_self,{t} {k})->{result}{{
                if(auto it=n2_memo.find({k});it!=n2_memo.end())return it->second;
                auto n2_store=[&]({result} v){{n2_memo[{k}]=v;return v;}};
                {body}
            }};
            return n2_visit(n2_visit,{self.seed});
        }}
        """


def division(s, f):
    check(len(f.params) == 1)
    ((t, k),) = f.params
    check(t in ("int", "long long"))
    initial, finish = tail(f)
    seed = initial[0]
    check(finish == "return n2_answer;")
    spec = field_ref(s, f, seed)
    lo, n = bounds(spec)
    check(spec["type"] == ("int" if t == "int" else "int64") and lo >= 0)
    body = f.body
    prefix = f.prefix.removeprefix(f"if ( ! {seed.replace('.', ' . ')} ) return 0 ; ") if lo > 0 else f.prefix
    if prefix:
        decl = re.fullmatch(rf"map < {t} , {f.result} > ({NAME}) ;", prefix)
        check(decl)
        table = decl[1]
        guard = f"if ( {table} . count ( {k} ) ) return {table} [ {k} ] ; "
        store = f"return {table} [ {k} ] = "
        check(guard in body and store in body)
        body = body.replace(guard, "", 1).replace(store, "return ", 1)
        check(not re.search(rf"\b{table}\b", body))
    body = parse_block(body, f)
    check(body and body[0][0] == "if" and len(body[0][2]) == 1 and body[0][2][0][0] == "return")
    cond = body[0][1]
    zero = cond in (("u!", k), ("==", k, "0"))
    one = cond in (("<", k, "2"), ("<=", k, "1"))
    exact = cond == ("==", k, "1") and lo >= 1
    check(zero or one or exact)
    # Expand only constant ranges. Every edge still has to decrease strictly.
    expanded = []
    for stmt in body:
        if stmt[0] == "range":
            _, j, a, b, block = stmt
            check(isinstance(b, tuple) and b[:2] == ("<=", j))
            check(2 <= number(a) <= number(b[2]) <= 32)
            stmt = (
                "each",
                j,
                tuple(map(str, range(number(a), number(b[2]) + 1))),
                block,
            )
        expanded.append(stmt)
    step = Step(s, f, set(), tuple(expanded))
    check(step.edges and not step.reads)
    divisors = set()
    rounded = False
    for edge in step.edges:
        expr = edge.args[0]
        check(isinstance(expr, tuple) and expr[0] == "/")
        d = number(expr[2])
        check(2 <= d <= 2**30)
        if exact:
            check(("==", ("%", k, expr[2]), "0") in edge.guards)
        if expr[1] != k:
            check(one and expr[1] == ("+", k, str(d - 1)) and n + d - 1 < 2 ** (31 if t == "int" else 63))
            rounded = True
        divisors.add(d)

    count = quotient_bound(n, divisors, rounded)
    return Divisions(f, step.body, cpp(seed), count, tuple(sorted(divisors)), step.work)


def quotient_bound(n, divisors, rounded=False):
    def exponent(d):
        power = 1
        e = 1
        while power <= n:
            power *= d
            e += 1
        return e

    # A chain of floors/ceilings lands on one of the two nearest integers
    # to the initial value divided by the product along that path.
    # Factor small composite divisors to avoid counting the same product many times.
    factors = set()
    for d in divisors:
        for p in range(2, 33):
            while d % p == 0:
                factors.add(p)
                d //= p
        if d > 1:
            factors.add(d)
    return 2 + (1 + rounded) * min(prod(exponent(v) for v in basis) for basis in (divisors, factors))


@dataclass(frozen=True)
class DivisionPolicy:
    size: str
    parameter: str
    first: int
    prices: tuple
    laws: tuple

    def describe(self):
        from dataclasses import asdict

        return {"topology": "quotient DAG", "operator": "minimum expected cost", **asdict(self)}

    def evaluate(self, x):
        from functools import cache

        laws = self.laws[x[self.parameter] - self.first if self.parameter else 0]

        @cache
        def visit(n):
            if not n:
                return 0
            return min(
                x[p] * a / b + sum(visit(n // d) * v / w for d, v, w in edges)
                for p, (a, b, edges) in zip(self.prices, laws, strict=True)
            )

        return visit(x[self.size])

    def plans(self, s):
        n = s.fields[self.size]["max"]
        states = work = 0
        for table in self.laws:
            divisors = {d for _, _, edges in table for d, _, _ in edges}
            states = max(states, quotient_bound(n, divisors))
            work = max(work, sum(len(edges) + 1 for _, _, edges in table))
        if s.tolerances[1] < 1e-12 or states >= 1 << 24:
            return
        yield Plan(
            "division-policy",
            "O(R D log R)",
            states * work * (5 + states.bit_length()),
            states,
            s.input_bytes() + states * 128 + 65536,
            "long double",
            ("stationary divisor distribution", "nonnegative costs", "independent choice at each quotient"),
        )

    def cpp(self, plan):
        def expr(p, law):
            a, b, edges = law
            total = f"{a}.0L*x.{p}" + (f"/{b}" if b != 1 else "")
            for d, v, w in edges:
                total += f"+self(self,n/{d})" + (f"*{v}" if v != 1 else "") + (f"/{w}" if w != 1 else "")
            return total

        body = []
        for j, price in enumerate(self.prices):
            laws = [row[j] for row in self.laws]
            label = f"cost{j}"
            if all(row == laws[0] for row in laws):
                body.append(f"long double {label}={expr(price, laws[0])};")
            elif all(row == (1, 1, ((i + self.first, 1, 1),)) for i, row in enumerate(laws)):
                body.append(f"long double {label}=x.{price}+self(self,n/x.{self.parameter});")
            else:
                cases = "".join(
                    f"case {i + self.first}: {label}={expr(price, law)};break;" for i, law in enumerate(laws)
                )
                body.append(f"long double {label}=0;switch(x.{self.parameter}){{{cases}}}")
        names = ", ".join(f"cost{i}" for i in range(len(self.prices)))
        return f"""Answer solve(const Input& x){{
            // 同じ商に到達したときは計算結果を再利用する。
            map<long long,long double> memo;
            auto visit=[&](auto&& self,long long n)->long double{{
                if(!n)return 0;
                if(auto it=memo.find(n);it!=memo.end())return it->second;
                // 同じ状態に戻る分を除いた期待費用を操作ごとに計算する。
                {"".join(body)}
                return memo[n]=min({{{names}}});
            }};
            return visit(visit,x.{self.size});
        }}"""

    def holdouts(self, s, seed):
        from random import Random

        rng = Random(seed)
        for i in range(24):
            scale = min(s.small_bounds(p)[1] for p in self.prices)
            middle = rng.randint(1, scale)
            x = {p: rng.randint(max(1, middle // 2), min(2 * middle, scale)) for p in self.prices}
            if self.parameter:
                x[self.parameter] = self.first + i % len(self.laws)
            x[self.size] = rng.randint(1, s.small_bounds(self.size)[1])
            yield x


def divisor_kernel(sample, high, same):
    """Invert first differences on the divisibility order, stopping at mass one."""
    from fractions import Fraction

    y = [0, sample(1)]
    unit = Fraction(y[1]).limit_denominator(256)
    if unit <= 0 or unit > 256 or not same(float(unit), y[1]):
        return
    weights = {}
    mass = Fraction(0)
    for t in range(2, min(high, 32) + 1):
        y.append(sample(t))
        # Only d|t change floor(t/d). The new d=t term multiplies y[1].
        rest = sum(float(p) * (y[t // d] - y[t // d - 1]) for d, p in weights.items() if not t % d)
        delta = y[t] - y[t - 1] - rest
        probability = Fraction(delta / float(unit)).limit_denominator(256)
        if probability < 0 or not same(y[t], y[t - 1] + rest + float(unit * probability)):
            return
        if probability:
            weights[t] = probability
            mass += probability
        if mass > 1:
            return
        if mass == 1:
            return (
                unit.numerator,
                unit.denominator,
                tuple((d, p.numerator, p.denominator) for d, p in weights.items()),
            )


def infer_laws(s, oracle, seed, log):
    from identify import identify

    if (
        not 2 <= len(s.fields) <= 5
        or s.domain.constraints
        or s.function == "step"
        or any(v["type"] not in ("int", "int64") for v in s.fields.values())
    ):
        return []
    models = []
    for n in sorted(s.fields, key=lambda k: -s.fields[k]["max"]):
        lo, hi = s.small_bounds(n)
        if s.fields[n]["min"] < 0 or lo > 1 or hi < 4:
            continue
        keys = [p for p in s.fields if p != n]
        params = [
            p
            for p in keys
            if s.fields[p]["max"] - s.fields[p]["min"] <= 11
            and s.small_bounds(p) == (s.fields[p]["min"], s.fields[p]["max"])
        ]
        for parameter in ["", *params]:
            prices = tuple(p for p in keys if p != parameter)
            if not prices or any(s.small_bounds(p)[0] != 1 or s.small_bounds(p)[1] < 4 for p in prices):
                continue
            first, last = s.small_bounds(parameter) if parameter else (0, 0)
            tables = []
            for value in range(first, last + 1):
                laws = []
                for p in prices:
                    # Raise all competing costs so one action is exposed.
                    # Check that the recovered actions still predict mixed prices.
                    x = {key: 1 if key == p else s.small_bounds(key)[1] for key in prices}
                    if parameter:
                        x[parameter] = value
                    law = divisor_kernel(lambda m, x=x, n=n: oracle.ask({**x, n: m}), hi, s.same)
                    if not law:
                        break
                    laws.append(law)
                if len(laws) != len(prices):
                    break
                tables.append(tuple(laws))
            if len(tables) == last - first + 1 and (not parameter or len(set(tables)) > 1):
                models.append(DivisionPolicy(n, parameter, first, prices, tuple(tables)))
    if not models:
        return []
    return identify(s, oracle, models, models[0].holdouts(s, seed ^ 0x7338), log)


@dataclass(frozen=True)
class Allocation:
    bins: str
    time: str
    mass: str
    goal: str
    exact: bool
    maximum: bool

    def describe(self):
        return {
            "topology": "controlled distribution",
            "operator": "symmetric allocation",
            "axes": (self.bins, self.time, self.mass, self.goal),
            "exact": self.exact,
            "maximum": self.maximum,
        }

    def evaluate(self, x):
        n, t, m, k = (x[key] for key in (self.bins, self.time, self.mass, self.goal))
        row = [1] + [0] * k
        choose = max if self.maximum else min
        # A deliberately different small interpreter adds one bin at a time.
        for _ in range(t):
            after = []
            for j in range(k + 1):
                w = [row[j - i] if i <= j else (0 if self.exact else row[0]) for i in range(m + 1)]
                best = w
                for _ in range(1, n):
                    best = [choose(best[a - i] + w[i] for i in range(a + 1)) for a in range(m + 1)]
                after.append(best[m] / n)
            row = after
        return row[k]

    def bounded_evaluate(self, x):
        if max(x.values()) <= 10:
            return self.evaluate(x)

    def plans(self, s):
        n, t, m, k = (s.fields[key]["max"] for key in (self.bins, self.time, self.mass, self.goal))
        cells = 5 * (m + k + 2)
        yield Plan(
            "allocation-power",
            "O(T K M^2 log(N+1))",
            t * (k + 1) * (m + 1) ** 2 * n.bit_length() * 3,
            cells,
            cells * 16 + 65536,
            "long double",
        )

    def cpp(self, plan):
        best = "max" if self.maximum else "min"
        empty = "-1e30L" if self.maximum else "1e30L"
        return f"""
        Answer solve(const Input& x){{
            using Row=vector<long double>;
            int n=x.{self.bins},m=x.{self.mass},k=x.{self.goal};
            // 二つのグループに合計 i 個を配るときの最適値を畳み込みで求める。
            auto combine=[&](const Row& a,const Row& b){{
                Row out(m+1,{empty});
                for(int i=0;i<=m;++i)for(int j=0;j<=i;++j)
                    out[i]={best}(out[i],a[j]+b[i-j]);
                return out;
            }};
            Row dp(k+1),after(k+1);
            dp[0]=1;
            for(int t=0;t<x.{self.time};++t){{
                for(int j=0;j<=k;++j){{
                    // 同じ選択肢を持つ n 個の配分先を繰り返し二乗法でまとめ、平均を取る。
                    Row unit(m+1),acc;
                    for(int i=0;i<=m;++i)unit[i]=i<=j?dp[j-i]:{"0" if self.exact else "dp[0]"};
                    for(int r=n;r;r>>=1){{
                        if(r&1)acc=acc.empty()?unit:combine(acc,unit);
                        if(r>1)unit=combine(unit,unit);
                    }}
                    after[j]=acc[m]/n;
                }}
                dp.swap(after);
            }}
            return dp[k];
        }}"""


def infer_allocation(s, oracle, seed, log):
    from itertools import permutations, product
    from random import Random

    from identify import identify

    if s.kind != "real" or len(s.fields) != 4 or s.domain.constraints or s.domain.cases:
        return []
    if any(
        f["type"] not in ("int", "int64")
        or f["min"] < 1
        or f["max"] >= 2**31
        or s.small_bounds(key)[0] != 1
        or not 3 <= s.small_bounds(key)[1] <= 9
        for key, f in s.fields.items()
    ):
        return []
    models = []
    for axes in permutations(s.fields):
        for exact, maximum in product((False, True), repeat=2):
            m = Allocation(*axes, exact, maximum)
            if any(p.operations <= 500000000 for p in m.plans(s)):
                models.append(m)
    rng = Random(seed)
    probes = [dict(zip(s.fields, row)) for row in product((1, 2, 3), repeat=4)]
    rng.shuffle(probes)
    return identify(s, oracle, models, probes, log) if models else []
