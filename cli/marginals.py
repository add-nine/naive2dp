"""Learn an unobserved balance and compress its concave value function."""

from dataclasses import asdict, dataclass
from itertools import product
from math import gcd
from random import Random

from choices import columns, make_rows, ref
from history import matches_observations
from indexed import Column, Plan
from label_inference import challenges
from linear_fit import fit_integer, linear_cpp


@dataclass(frozen=True)
class Marginals:
    length: str
    cols: tuple[Column, ...]
    params: tuple
    take: int
    give: int
    capacity: int
    # Cost and return are identifiable up to a common additive shift.
    cost: tuple
    credit: tuple

    def describe(self):
        return {"topology": "scan", "operator": "concave-balance", **asdict(self)}

    def evaluate(self, x):
        # Explicit max-plus convolution in the inferred balance.
        dp = [0]
        for i in range(x[self.length]):
            row = [c.value(x, i) for c in self.cols]
            cost = sum(a * b for a, b in zip(self.cost, row, strict=True))
            price = sum(
                a * b for a, b in zip(self.credit, (1, *row, *(x[p] for p in self.params)), strict=True)
            )
            size = len(dp) + self.take
            if self.capacity:
                size = min(size, self.capacity + 1)
            dp = [
                max(
                    dp[j] + (j - k) * (price if j >= k else cost)
                    for j in range(max(k - self.take, 0), min(k + self.give + 1, len(dp)))
                )
                for k in range(size)
            ]
        return dp[0]

    def plans(self, schema):
        n = schema.fields[self.length]["max"]
        if n >= 2**29 or max(map(abs, (*self.cost, *self.credit))) >= 2**62:
            return
        limits = [(c.minimum, c.maximum) for c in self.cols]
        limits.extend((schema.fields[k]["min"], schema.fields[k]["max"]) for k in self.params)
        # Concavity of the per-row kernel on every admissible input.
        for x in product(*limits):
            cost = sum(a * b for a, b in zip(self.cost, x[: len(self.cols)], strict=True))
            price = sum(a * b for a, b in zip(self.credit, (1, *x), strict=True))
            if price > cost:
                return
        large = [hi for _, hi in limits]
        size = sum(abs(a) * b for a, b in zip(self.cost, large[: len(self.cols)], strict=True)) + sum(
            abs(a) * b for a, b in zip(self.credit, (1, *large), strict=True)
        )
        if self.give * n * size >= 2 ** (31 if schema.kind == "int" else 63):
            return
        live = self.capacity or n * self.take
        ops = n * (self.take + 2 * self.give + bool(self.capacity) * self.take) * (live.bit_length() + 2)
        yield Plan(
            "balance-slopes",
            "O(N)" if self.capacity else "O(N log N)",
            ops,
            live,
            schema.input_bytes() + 65536 + live * (64 if self.capacity else 16),
            assumptions=("nonincreasing marginal rewards", "zero final balance"),
        )

    def cpp(self, plan):
        terms = ["(long long)" + c.cpp() for c in self.cols]
        cost = linear_cpp(self.cost, terms)
        price = linear_cpp(self.credit, ["1", *terms, *("(long long)x." + k for k in self.params)])
        if self.capacity:
            queue = "multiset<long long> slopes;"
            top, pop, push = "*slopes.begin()", "slopes.erase(slopes.begin())", "slopes.insert"
            trim = f"while(slopes.size()>{self.capacity})slopes.erase(prev(slopes.end()));"
        else:
            queue = "priority_queue<long long,vector<long long>,greater<>> slopes;"
            top, pop, push = "slopes.top()", "slopes.pop()", "slopes.push"
            trim = ""
        give = f"""if(!slopes.empty()&&{top}<credit){{
            ans+=credit-{top};
            {pop};
            {push}(credit);
        }}"""
        take = f"{push}(cost);"
        if self.give > 1:
            give = f"for(int j=0;j<{self.give};++j){{{give}}}"
        if self.take > 1:
            take = f"for(int j=0;j<{self.take};++j){{{take}}}"
        return f"""
        Answer solve(const Input& x){{
            {queue}
            long long ans=0;
            for(int i=0;i<x.{self.length};++i){{
                long long cost={cost},credit={price};
                // 残量が 0 のときの最適値と、残量を 1 増やすときの費用を更新する。
                {give}
                // 新たに増やせる分の費用を加える。
                {take}
                {trim}
            }}
            return ans;
        }}"""


def steps(ask, a, b, env, gain, depth):
    # Rescale the unit so that one profitable pair transfers one unit.
    # Repeat the two sides independently. For a profitable pair the
    # bottleneck is the smaller of supplies, demands and storage.
    observations = {}
    for i, j in product(range(1, depth + 1), repeat=2):
        observations[i, j] = ask([a] * i + [b] * j, env)
    for u, v in product((1, 2), repeat=2):
        if gcd(u, v) > 1:
            continue
        for cap in (0, *range(max(u, v), depth)):
            if all(
                y * min(u, v) == gain * min(i * u, j * v, cap or i * u) for (i, j), y in observations.items()
            ):
                yield u, v, cap


def infer_marginals(schema, oracle, seed, log):
    if schema.kind not in ("int", "int64") or len(schema.lengths) != 1 or schema.domain.constraints:
        return []
    n = next(iter(schema.lengths))
    cols = columns(schema)
    if not 1 <= len(cols) <= 2 or any(c.minimum < 0 or schema.fields[c.array].get("offset") for c in cols):
        return []
    params = tuple(k for k in schema.fields if k != n and k not in {c.array for c in cols})
    lo, hi = schema.small_bounds(n)
    if (
        lo > 1
        or hi < 6
        or len(params) > 1
        or any(
            schema.fields[k]["type"] not in ("int", "int64") or schema.fields[k]["min"] < 0 for k in params
        )
    ):
        return []

    def ask(rows, env):
        return oracle.ask({n: len(rows), **dict(zip(params, env, strict=True)), **make_rows(cols, rows)})

    lower = tuple(schema.small_bounds(ref(c))[0] for c in cols)
    upper = tuple(schema.small_bounds(ref(c))[1] for c in cols)
    if any(h - l < 3 for l, h in zip(lower, upper, strict=True)):
        return []
    rng = Random(seed ^ 0x9F31)
    pool = [lower, upper, tuple((a + b) // 2 for a, b in zip(lower, upper, strict=True))]
    for j in (1, 2, 3):
        pool.append(tuple(l + j for l in lower))
    if len(cols) > 1:
        pool.extend(
            tuple(rng.randint(l, min(l + 9, h)) for l, h in zip(lower, upper, strict=True)) for _ in range(6)
        )
        pool.extend(product(*zip(lower, upper, strict=True)))
    envs = list(product(*(schema.small_bounds(p) for p in params)))
    exact, clipped = [], []
    witness = None
    for env in envs:
        if any(ask([row], env) != 0 or ask([row, row], env) != 0 for row in pool[:3]):
            return []
        for a, b in product(dict.fromkeys(pool), repeat=2):
            if a == b:
                continue
            y = ask([a, b], env)
            if y < 0:
                return []
            features = (1, *a, *b, *env)
            if y:
                exact.append((features, y))
                if witness is None:
                    witness = (a, b, env, y)
            else:
                clipped.append(features)
    coeff = fit_integer(exact, unique=True)
    if (
        witness is None
        or not coeff
        or any(sum(w * t for w, t in zip(coeff, r, strict=True)) > 0 for r in clipped)
    ):
        return []
    cost = tuple(-c for c in coeff[1 : len(cols) + 1])
    credit = (coeff[0], *coeff[1 + len(cols) :])
    live = []
    for u, v, cap in steps(ask, *witness, min(hi // 2, 4)):
        m = Marginals(n, cols, params, u, v, cap, cost, credit)
        if list(m.plans(schema)):
            live.append(m)
    for obj in challenges(schema, n, cols, {}, params, rng):
        if not live:
            return []
        y = oracle.ask(obj)
        live = [m for m in live if m.evaluate(obj) == y]
    live = [m for m in live if matches_observations(schema, m, oracle)]
    if len(live) != 1:
        return []
    m = live[0]
    log("concave-balance", take=m.take, give=m.give, capacity=m.capacity, cost=m.cost, credit=m.credit)
    return live


@dataclass(frozen=True)
class PrefixBudgets:
    length: str
    count: str
    data: tuple
    end: Column
    budget: Column
    rewards: tuple
    sign: int

    def describe(self):
        return {"topology": "prefix budgets", "operator": "exact max-plus convolution", **asdict(self)}

    def evaluate(self, x):
        dp = [[0]]
        for i in range(x[self.length]):
            row = [1, *(c.value(x, i) for c in self.data)]
            gain = [self.sign * sum(u * v for u, v in zip(coeff, row)) for coeff in self.rewards]
            prev = dp[-1]
            dp.append(
                [
                    max(v + prev[j - t] for t, v in enumerate(gain) if 0 <= j - t < len(prev))
                    for j in range(len(prev) + 2)
                ]
            )
        return [self.sign * dp[self.end.value(x, i)][self.budget.value(x, i)] for i in range(x[self.count])]

    def bounded_evaluate(self, x):
        if x[self.length] <= 128:
            return self.evaluate(x)

    def plans(self, s):
        n, q = (s.fields[k]["max"] for k in (self.length, self.count))
        bound = [1, *(max(abs(c.minimum), abs(c.maximum)) for c in self.data)]
        if (
            n >= 1 << 27
            or q >= 1 << 28
            or any(
                (n + 2) * sum(abs(u) * v for u, v in zip(coeff, bound)) >= 1 << 58
                or max(map(abs, coeff)) >= 1 << 60
                for coeff in self.rewards
            )
        ):
            return
        t, u = (
            s.domain.total.get(k, m * (s.domain.cases or {}).get("max", 1))
            for k, m in ((self.length, n), (self.count, q))
        )
        cost = (t * 32 + u * 72) * (n + q).bit_length()
        yield Plan(
            "prefix-budgets",
            "O((N+Q) log(N+Q))",
            cost,
            40 * n + 4 * q,
            s.input_bytes() + n * 424 + q * 48 + 65536,
            assumptions=(
                "each position contributes one independent affine reward at cost 0, 1 or 2",
                "queries specify an exact budget on a prefix",
            ),
        )

    def cpp(self, plan):
        from pathlib import Path

        def expr(j):
            return linear_cpp(
                [self.sign * v for v in self.rewards[j]],
                ["1", *("static_cast<long long>(" + c.cpp() + ")" for c in self.data)],
            )

        return (
            Path(__file__)
            .with_name("prefix_budgets.cpp.in")
            .read_text()
            .replace("@N", self.length)
            .replace("@Q", self.count)
            .replace("@PREFIX", self.end.cpp())
            .replace("@BUDGET", self.budget.cpp())
            .replace("@ZERO", expr(0))
            .replace("@ONE", expr(1))
            .replace("@TWO", expr(2))
            .replace("@SIGN", str(self.sign))
        )


def infer_prefix_budgets(s, oracle, seed, log):
    from identify import identify, valid_probe

    if s.kind != "vector" or len(s.lengths) != 2 or s.output.keys() - {"type", "length", "line"}:
        return []
    q = s.output["length"]
    if q not in s.lengths:
        return []
    (n,) = s.lengths - {q}
    cols = columns(s, n)
    query = columns(s, q)
    if (
        len(query) != 2
        or not 1 <= len(cols) <= 6
        or set(s.fields) != {n, q, *(c.array for c in (*cols, *query))}
    ):
        return []
    if any(s.fields[c.array].keys() - {"type", "length", "element"} for c in (*cols, *query)) or any(
        t["kind"] not in ("sum", "bound") for t in s.domain.constraints
    ):
        return []
    end, budget = sorted(query, key=lambda c: -c.minimum)
    if not (
        end.minimum == 1
        and budget.minimum == 0
        and {"kind": "bound", "left": ref(end).replace("$i", "*"), "right": n} in s.domain.constraints
        and {
            "kind": "bound",
            "left": ref(budget).replace("$i", "*"),
            "right": ref(end).replace("$i", "*"),
            "coeff": [0, 2, 0, 1],
        }
        in s.domain.constraints
    ):
        return []
    a, b = s.small_bounds(n)
    l, r = s.small_bounds(q)
    if a != 1 or l > 3 or not 3 <= r <= 256 or not 3 <= b <= 32:
        return []
    ranges = [s.small_bounds(ref(c)) for c in cols]
    low, high = zip(*ranges)

    def point(values, queries):
        return {
            n: len(values),
            q: len(queries),
            **make_rows(cols, values),
            **make_rows((end, budget), queries),
        }

    # At length one, fixing the budget isolates each term of the kernel.
    rows = [list(low)]
    for i, (x, y) in enumerate(ranges):
        if x == y:
            return []
        v = list(low)
        v[i] += 1
        rows.append(v)
    rows.extend([list(high), [x + (y - x) // 2 for x, y in ranges]])
    systems = [[], [], []]
    for row in rows:
        test = point([row], [(1, 0), (1, 1), (1, 2)])
        if not valid_probe(s, test):
            return []
        for eq, z in zip(systems, oracle.ask(test), strict=True):
            eq.append(((1, *row), z))
    coeff = tuple(fit_integer(eq, unique=True) for eq in systems)
    if not all(coeff):
        return []

    def probes():
        rng = Random(seed)
        for i in range(30):
            size = rng.randint(2, b)
            values = [[rng.randint(x, y) for x, y in ranges] for _ in range(size)]
            queries = []
            for _ in range(r):
                d = rng.randint(1, size)
                queries.append((d, rng.randint(0, 2 * d)))
            test = point(values, queries)
            if valid_probe(s, test):
                yield test

    models = [PrefixBudgets(n, q, cols, end, budget, coeff, k) for k in (1, -1)]
    return identify(s, oracle, models, probes(), log)
