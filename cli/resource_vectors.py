"""Identify nondominated resource vectors by varying the feasible budget box."""

from dataclasses import asdict, dataclass
from itertools import product
from random import Random

from choices import columns, make_rows, ref
from history import matches_observations
from indexed import Column, Plan
from linear_fit import linear_cpp


def value(expr, row):
    return expr[0] + sum(a * b for a, b in zip(expr[1:], row, strict=True))


@dataclass(frozen=True)
class Resources:
    length: str
    cols: tuple[Column, ...]
    budgets: tuple[str, str]
    actions: tuple
    skip: bool
    bonus: int

    def describe(self):
        return {"topology": "scan", "operator": "resource-vectors", **asdict(self)}

    def evaluate(self, x):
        # Full triples, including the coordinate dropped during lowering.
        n = x[self.length]
        limits = [x[b] for b in self.budgets]
        states = {(0, 0, 0)}
        for i in range(n):
            row = tuple(c.value(x, i) for c in self.cols)
            dest = states.copy() if self.skip else set()
            for u, v in self.actions:
                a, b = value(u, row), value(v, row)
                for p, q, k in states:
                    if p + a <= limits[0] and q + b <= limits[1]:
                        dest.add((p + a, q + b, k + 1))
            if not dest:
                break
            states = dest
        return min(n, self.bonus + max(k for _, _, k in states))

    def plans(self, schema):
        n = schema.fields[self.length]["max"]
        hi = [c.maximum for c in self.cols]
        costs = [max(value(a[i], hi) for a in self.actions) for i in range(2)]
        if n >= 2**30 or max(costs) >= 2**61:
            return
        bounds = [min(schema.fields[key]["max"], n * m) for key, m in zip(self.budgets, costs, strict=True)]
        if max(bounds) >= 2**61:
            return
        for hidden in range(3 if self.skip else 2):
            dims = [x + 1 for i, x in enumerate(bounds) if i != hidden]
            if self.skip and hidden != 2:
                dims.append(n + 1)
            if max(dims) >= 2**30:
                continue
            cells = dims[0] * (dims[-1] if len(dims) > 1 else 1)
            if cells >= 2**30:
                continue
            if hidden == 2:
                method, order = "budget-count", "O(N X Y)"
            elif self.skip:
                method, order = "budget-selection", "O(N² B)"
            else:
                method, order = "budget-prefix", "O(N B)"
            yield ResourcePlan(
                method,
                order,
                n * cells * (2 + 3 * len(self.actions)),
                2 * cells,
                schema.input_bytes() + 65536 + cells * 16,
                "int64",
                ("nonnegative independent consumptions", "no lower bounds on final consumption"),
                hidden,
                tuple(bounds),
            )

    def cpp(self, plan):
        # Orient x along one explicit cost. The second coordinate is
        # either a cost or the number chosen. For a prefix, count = layer.
        maximize = plan.hidden == 2
        x, y = (1, 0) if plan.hidden == 0 else (0, 1)
        terms = ["1", *("(long long)" + c.cpp() for c in self.cols)]
        options = ",".join(
            "{" + linear_cpp(a[x], terms) + "," + linear_cpp(a[y], terms) + "}" for a in self.actions
        )
        count = len(self.actions)
        init = f"int n=x.{self.length};"
        for name, i in (("width", x), ("limit", y)):
            init += f"long long {name}=min<long long>(x.{self.budgets[i]},{plan.bounds[i]}LL);"
        if maximize:
            layers = "limit"
            extra = "b"
            update = "to=max(to,from+1); best=max(best,to);"
            guard = "k+b<=limit"
        elif self.skip:
            layers = "n"
            extra = "1"
            update = "if(to<0||from+b<to)to=from+b; best=max(best,k+1);"
            guard = "k<n&&from+b<=limit"
        else:
            layers = "0"
            extra = "0"
            update = "if(to<0||from+b<to)to=from+b; best=i+1;"
            guard = "from+b<=limit"
        comment = (
            "両方の消費量ごとに、選べる最大個数を残す。"
            if maximize
            else "個数と一方の消費量が同じなら、他方の消費が最小のものを残す。"
            if self.skip
            else "先頭から順に処理し、一方の消費量ごとに他方の最小消費量を残す。"
        )
        if self.skip:
            declared = f"long long rows={layers},best=0;"
            size = "(width+1)*(rows+1)"
            outer = "for(long long k=0;k<=rows;++k)"
            source = "k*(width+1)+p"
            dest = f"(k+{extra})*(width+1)+p+a"
        else:
            declared = "long long best=0;"
            size = "width+1"
            outer = ""
            source, dest = "p", "p+a"
        result = f"min<long long>(n,best+{self.bonus})" if self.bonus else "best"
        return f"""
        Answer solve(const Input& x){{
            {init}
            // {comment}
            {declared}
            vector<long long> dp({size},-1),after(dp.size());
            dp[0]=0;
            for(int i=0;i<n;++i){{
                {"after=dp;" if self.skip else "fill(after.begin(),after.end(),-1);"}
                const array<pair<long long,long long>,{count}> actions={{{{{options}}}}};
                {outer}
                    for(long long p=0;p<=width;++p){{
                        auto from=dp[{source}];
                        if(from<0)continue;
                        for(auto [a,b]:actions){{
                            if(p+a<=width&&{guard}){{
                                auto& to=after[{dest}];
                                {update}
                            }}
                        }}
                    }}
                dp.swap(after);
                {"if(best<=i)break;" if not self.skip else ""}
            }}
            return {result};
        }}"""


@dataclass(frozen=True)
class ResourcePlan(Plan):
    hidden: int = 0
    bounds: tuple = ()


def minimal_points(feasible, low, high):
    """Trace the lower staircase in O(width + height) feasibility tests."""
    y = high[1]
    for x in range(low[0], high[0] + 1):
        last = y
        while y >= low[1] and feasible(x, y):
            y -= 1
        if last != y:
            yield (x, y + 1)
        if y < low[1]:
            break


def covers(points, low, high):
    # Each legal action must imply feasibility everywhere. Conversely,
    # every observed minimal point needs a witness among the actions.
    width = 1 + len(points[0][0])
    terms = [e for e in product(range(3), repeat=width) if sum(e) <= 2]
    witnesses = []
    for row, front in points:
        witnesses.extend((row, q) for q in front)
    if not witnesses:
        return
    candidates = {}
    for pair in product(terms, repeat=2):
        mask = 0
        for row, front in points:
            a, b = (value(e, row) for e in pair)
            if a > high[0] or b > high[1]:
                continue
            if not any(u <= max(a, low[0]) and v <= max(b, low[1]) for u, v in front):
                break
        else:
            for i, (row, q) in enumerate(witnesses):
                if tuple(max(value(e, row), l) for e, l in zip(pair, low, strict=True)) == q:
                    mask |= 1 << i
            if mask:
                candidates[pair] = mask
    all_bits = (1 << len(witnesses)) - 1
    seen = set()

    def visit(missing, chosen):
        if not missing:
            # Discard covers with a redundant action, including those
            # arising only from clipping at a positive input minimum.
            for drop in chosen:
                rest = 0
                for other in chosen:
                    if other != drop:
                        rest |= candidates[other]
                if rest == all_bits:
                    return
            actions = tuple(sorted(chosen))
            if actions not in seen:
                seen.add(actions)
                yield actions
            return
        if len(chosen) == 3:
            return
        bit = missing & -missing
        for pair, mask in candidates.items():
            if mask & bit:
                yield from visit(missing & ~mask, (*chosen, pair))

    yield from visit(all_bits, ())


def infer_resources(schema, oracle, seed, log):
    if schema.kind == "bool":
        return infer_tasks(schema, oracle, seed, log)
    if schema.kind == "modular":
        from box_product import infer_box

        return infer_box(schema, oracle, log)

    if schema.kind not in ("int", "int64") or len(schema.lengths) != 1 or schema.domain.constraints:
        return []
    n = next(iter(schema.lengths))
    cols = columns(schema)
    if not 1 <= len(cols) <= 3 or any(c.minimum < 0 or schema.fields[c.array].get("offset") for c in cols):
        return []
    budgets = tuple(k for k in schema.fields if k != n and k not in {c.array for c in cols})
    if len(cols) == 1 and len(budgets) > 2:
        return infer_purchases(schema, oracle, seed, log, n, cols[0], budgets)
    if len(budgets) != 2 or any(schema.fields[k]["type"] not in ("int", "int64") for k in budgets):
        return []
    l, h = schema.small_bounds(n)
    if l > 1 or h < 4:
        return []
    low = tuple(schema.small_bounds(k)[0] for k in budgets)
    high = tuple(min(10, schema.small_bounds(k)[1]) for k in budgets)
    if min(low) < 0 or max(low) > 1 or min(high) < 5:
        return []
    lower = tuple(schema.small_bounds(ref(c))[0] for c in cols)
    upper = tuple(min(7, schema.small_bounds(ref(c))[1]) for c in cols)
    if any(b - a < 3 for a, b in zip(lower, upper, strict=True)):
        return []

    def case(rows, bounds):
        return {n: len(rows), **dict(zip(budgets, bounds, strict=True)), **make_rows(cols, rows)}

    bonus = oracle.ask(case([upper] * 4, low))
    if not 0 <= bonus <= 2 or oracle.ask(case([lower] * (bonus + 1), high)) != bonus + 1:
        return []
    rng = Random(seed ^ 0xC057)
    pool = [lower, upper]
    for j in range(len(cols)):
        for step in (1, 2, 3):
            row = list(lower)
            row[j] += step
            pool.append(tuple(row))
    pool.extend(tuple(rng.randint(a, b) for a, b in zip(lower, upper, strict=True)) for _ in range(5))
    points = []
    for row in dict.fromkeys(pool):

        def works(x, y, row=row):
            return oracle.ask(case([row] * (bonus + 1), (x, y))) == bonus + 1

        points.append((row, tuple(minimal_points(works, low, high))))
    models = []
    for actions in covers(points, low, high):
        for skip in (False, True):
            models.append(Resources(n, cols, budgets, actions, skip, bonus))
        if len(models) > 128:
            return []
    # The lower input bound may hide the difference between zero and
    # unit cost. Repetition makes a unit cost accumulate.
    for i in range(60):
        if not models:
            return []
        size = rng.randint(3, min(8, h))
        rows = [rng.choice(pool) for _ in range(size)]
        env = tuple(rng.randint(a, b) for a, b in zip(low, high, strict=True))
        if i < 6:
            rows = [row for row in ([upper, lower] if i % 2 else [lower, upper]) for _ in range(2)]
            env = (low[0], high[1]) if i % 3 == 0 else (high[0], low[1]) if i % 3 == 1 else low
        elif i < 18:
            rows = [pool[i % len(pool)]] * size
            env = (low[0], high[1]) if i % 2 else (high[0], low[1])
        obj = case(rows, env)
        ans = oracle.ask(obj)
        models = [m for m in models if m.evaluate(obj) == ans]
    models = [m for m in models if matches_observations(schema, m, oracle)]
    if len(models) != 1:
        return []
    m = models[0]
    log("resource-vectors", actions=m.actions, skip=m.skip, bonus=m.bonus)
    return models


@dataclass(frozen=True)
class Purchases:
    """A box of shared supplies and independently covered row demands."""

    length: str
    demand: Column
    supplies: tuple
    failure: int

    def describe(self):
        return {
            "topology": "scan",
            "operator": "resource-vectors",
            "actions": "integer covering",
            **asdict(self),
        }

    def evaluate(self, x):
        # Independent small interpreter: keep every feasible consumption
        # vector, without projecting away a resource as in the submitted code.
        cap = [x[c] for _, _, c in self.supplies]
        sizes = [x[a] for a, _, _ in self.supplies]
        costs = [x[b] for _, b, _ in self.supplies]
        dp = {tuple(0 for _ in cap)}
        for i in range(x[self.length]):
            d = self.demand.value(x, i)
            after = set()
            for used in dp:
                avail = [
                    range(min(c - u, (d + v - 1) // v) + 1) for c, u, v in zip(cap, used, sizes, strict=True)
                ]
                for q in product(*avail):
                    if sum(a * b for a, b in zip(q, sizes, strict=True)) >= d:
                        after.add(tuple(a + b for a, b in zip(q, used, strict=True)))
            dp = after
        return min((sum(a * b for a, b in zip(q, costs, strict=True)) for q in dp), default=self.failure)

    def plans(self, s):
        n = s.fields[self.length]["max"]

        def maximum(k):
            return s.fields[k]["max"]

        bounds = tuple(maximum(c) for _, _, c in self.supplies)
        if (
            n >= 1 << 29
            or max(bounds) >= 1 << 28
            or abs(self.failure) >= 1 << 61
            or self.demand.maximum + sum(maximum(a) * maximum(c) for a, _, c in self.supplies) >= 1 << 60
            or sum(maximum(b) * maximum(c) for _, b, c in self.supplies)
            >= 1 << (30 if s.kind == "int" else 61)
        ):
            return
        for h in range(len(bounds)):
            cells = steps = 1
            for j, c in enumerate(bounds):
                if j != h:
                    cells *= c + 1
                    steps *= (c + 1) * (c + 2) // 2
            if cells < 1 << 28:
                yield ResourcePlan(
                    "budget-cover",
                    "O(N product (B_i+1)(B_i+2)/2)",
                    n * (7 * steps + 16 * cells),
                    2 * cells,
                    65536 + s.input_bytes() + 8 * cells,
                    "int64",
                    ("positive prices and units", "free surplus on each row"),
                    h,
                    bounds,
                )

    def cpp(self, plan):
        a, b, c = self.supplies[plan.hidden]
        axes = [r for i, r in enumerate(self.supplies) if i != plan.hidden]
        init, outer, inner, finish = "", "", "", ""
        src = delta = covered = price = "0LL"
        for j, (unit, cost, limit) in enumerate(axes):
            init += f"int cap{j}=x.{limit}, stride{j}=size; size*=cap{j}+1;"
            outer += f"for(int take{j}=0;take{j}<=cap{j};++take{j})"
            inner += f"for(int used{j}=0;used{j}+take{j}<=cap{j};++used{j})"
            finish += f"for(int used{j}=0;used{j}<=cap{j};++used{j})"
            src += f"+used{j}*stride{j}"
            delta += f"+take{j}*stride{j}"
            covered += f"+1LL*take{j}*x.{unit}"
            price += f"+1LL*used{j}*x.{cost}"
        return f"""Answer solve(const Input& x){{
            int size=1;
            {init}
            int limit=x.{c};
            long long unit=x.{a};
            // 他の資源の使用量を固定し、残る資源の最小使用量だけを持つ。
            vector<int> dp(size,limit+1),next(size);
            dp[0]=0;
            for(int i=0;i<x.{self.length};++i){{
                fill(next.begin(),next.end(),limit+1);
                {outer}{{
                    long long lack=max(0LL,(long long){self.demand.cpp()}-({covered}));
                    long long need=(lack+unit-1)/unit;
                    if(need>limit){"continue;" if axes else f"return {self.failure}LL;"}
                    int add=need,delta={delta};
                    {inner}{{
                        int from={src};
                        next[from+delta]=min(next[from+delta],dp[from]+add);
                    }}
                }}
                dp.swap(next);
            }}
            // 上限内の組み合わせについて、全資源の購入費を合計する。
            long long best=LLONG_MAX;
            {finish}{{
                int count=dp[{src}];
                if(count<=limit)best=min(best,{price}+1LL*count*x.{b});
            }}
            return best==LLONG_MAX?{self.failure}LL:best;
        }}"""

    def holdouts(self, s, seed):
        rng = Random(seed)
        for i in range(12):
            n = rng.randint(2, min(s.small_bounds(self.length)[1], 5))
            row = {}
            total = 0
            for a, b, c in self.supplies:
                for k in (a, b, c):
                    row[k] = rng.randint(1, min(s.small_bounds(k)[1], 6 if k == c else 50))
                total += row[a] * row[c]
            upper = min(s.small_bounds(ref(self.demand))[1], max(1, (1 + i % 3) * total // n))
            demands = [(rng.randint(1, upper),) for _ in range(n)]
            yield {self.length: n, **row, **make_rows((self.demand,), demands)}


def infer_purchases(s, oracle, seed, log, n, demand, fields):
    from math import prod

    from identify import identify

    if not 3 <= len(fields) <= 12 or len(fields) % 3 or demand.minimum != 1 or s.shifted or s.domain.cases:
        return []
    if any(
        s.fields[k]["type"] not in ("int", "int64")
        or s.fields[k]["min"] != 1
        or s.small_bounds(k)[0] != 1
        or s.small_bounds(k)[1] < 3
        for k in fields
    ):
        return []
    d = len(fields) // 3
    if (
        s.small_bounds(n)[0] != 1
        or s.small_bounds(n)[1] < 2
        or s.small_bounds(ref(demand))[0] != 1
        or s.small_bounds(ref(demand))[1] < d + 1
    ):
        return []

    def at(t, params):
        return oracle.ask({n: 1, **make_rows((demand,), [(t,)]), **params})

    # With unit demand the lower envelope of prices identifies every
    # price variable independently of the stock and conversion factors.
    uniform = dict.fromkeys(fields, 3)
    if at(1, uniform) != 3:
        return []
    prices = [k for k in fields if at(1, {**uniform, k: 1}) == 1]
    if len(prices) != d:
        return []
    supplies = []
    available = [k for k in fields if k not in prices]
    for price in prices:
        # At demand two, doubling the yield of the cheap good costs one,
        # doubling its stock costs two. All other changes still need an
        # expensive purchase or leave the instance infeasible.
        single = {k: 3 if k in prices and k != price else 1 for k in fields}
        responses = {k: at(2, {**single, k: 2}) for k in available}
        units = [k for k, v in responses.items() if v == 1]
        stocks = [k for k, v in responses.items() if v == 2]
        if len(units) != 1 or len(stocks) != 1:
            return []
        unit, stock = units[0], stocks[0]
        available.remove(unit)
        available.remove(stock)
        supplies.append((unit, price, stock))
    if prod((s.small_bounds(c)[1] + 1) * (s.small_bounds(c)[1] + 2) // 2 for _, _, c in supplies) > 100000:
        return []
    failure = at(d + 1, dict.fromkeys(fields, 1))
    model = Purchases(n, demand, tuple(supplies), failure)
    return identify(s, oracle, [model], model.holdouts(s, seed ^ 0xAD90), log)


@dataclass(frozen=True)
class TaskClosure:
    n: str
    array: str
    tag: str
    rare: int
    parent: str
    need: str
    gain: str
    initial: int
    guarded: bool
    increment: int
    bias: int
    limit: int

    def describe(self):
        return {"operator": "monotone closure with sparse affine actions", **asdict(self)}

    def evaluate(self, x):
        # Exhaustively consider orderings in the interpreter. In particular,
        # don't use the exchange argument of the generated program here.
        rows = x[self.array]
        power = {0: self.initial}
        for mask in range(1 << len(rows)):
            if mask not in power:
                continue
            a = power[mask]
            for i, r in enumerate(rows):
                if mask >> i & 1:
                    continue
                if self.parent:
                    p = r[self.parent] - 2
                    if p >= len(rows) or p >= 0 and not (mask >> p & 1):
                        continue
                rare = r[self.tag] == self.rare
                if (not rare or self.guarded) and r[self.need] > a:
                    continue
                g = r[self.gain]
                v = a * (g + self.increment) + self.bias if rare else a + g
                dest = mask | 1 << i
                power[dest] = max(power.get(dest, -1), v)
        return (1 << len(rows)) - 1 in power

    def bounded_evaluate(self, x):
        if len(x[self.array]) <= 13:
            return self.evaluate(x)

    def plans(self, s):
        n = s.fields[self.n]["max"]
        k = min(n, self.limit)
        if n >= 1 << 28 or k > 20:
            return
        cells = (n + 24) * (1 << k)
        yield Plan(
            "task-closure",
            "O(2^K K N log N)",
            (1 + (k << k) // 2) * n * (8 + 6 * n.bit_length()),
            cells,
            cells + 128 * n + s.input_bytes() + 65536,
            assumptions=("nonnegative gains", "inflationary affine actions", "one prerequisite per task"),
        )

    def cpp(self, plan):
        par = f"min<long long>(n,a[i].{self.parent}-2)" if self.parent else "-1"
        guard = f"||a[i].{self.need}>dp[mask].value" if self.guarded else ""
        return f"""Answer solve(const Input& x){{
            const auto& a=x.{self.array};
            int n=ssize(a);
            vector<int> special,parent(n);
            vector<vector<int>> children(n);
            long long cap={self.initial};
            for(int i=0;i<n;i++){{
                parent[i]={par};
                if(0<=parent[i]&&parent[i]<n)children[parent[i]].push_back(i);
                if(a[i].{self.tag}=={self.rare})special.push_back(i);
                cap=max<long long>(cap,a[i].{self.need});
            }}
            struct State{{
                long long value=-1;
                vector<char> done;
            }};
            auto available=[&](const State& s,int i){{
                int p=parent[i];
                return p<0||(p<n&&s.done[p]);
            }};
            // 加算を倍率 1 以上の操作より先に行っても、その後の値は減らない。
            auto close=[&](State& s){{
                using Item=pair<long long,int>;
                priority_queue<Item,vector<Item>,greater<Item>> q;
                auto push=[&](int i){{
                    if(!s.done[i]&&a[i].{self.tag}!={self.rare})q.emplace(a[i].{self.need},i);
                }};
                for(int i=0;i<n;i++)if(available(s,i))push(i);
                while(!q.empty()&&q.top().first<=s.value){{
                    int i=q.top().second;
                    q.pop();
                    s.done[i]=true;
                    s.value=min<__int128>(cap,(__int128)s.value+a[i].{self.gain});
                    for(int j:children[i])push(j);
                }}
            }};
            // 特別な操作の集合が同じなら、加算をすべて済ませた後の値が最大の状態を残す。
            int k=ssize(special);
            vector<State> dp(1<<k);
            dp[0]={{{self.initial},vector<char>(n)}};
            close(dp[0]);
            for(int mask=0;mask<(1<<k);mask++){{
                if(dp[mask].value<0)continue;
                for(int j=0;j<k;j++){{
                    int i=special[j];
                    if(mask>>j&1||!available(dp[mask],i){guard})continue;
                    State s=dp[mask];
                    s.done[i]=true;
                    s.value=min<__int128>(cap,(__int128)s.value*((__int128)a[i].{self.gain}+{self.increment})+{self.bias});
                    close(s);
                    auto& next=dp[mask|1<<j];
                    if(next.value<s.value)next=move(s);
                }}
            }}
            return dp.back().value>=0&&ranges::find(dp.back().done,0)==dp.back().done.end();
        }}"""


def infer_tasks(s, oracle, seed, log):
    from itertools import permutations

    from identify import identify

    if s.domain.cases or len(s.fields) != 2 or len(s.domain.constraints) != 1:
        return []
    c = s.domain.constraints[0]
    if c["kind"] != "occurrence_cap" or not c["member"] or not 1 <= c["max"] <= 20:
        return []
    key, tag, rare = c["array"], c["member"], c["value"]
    spec = s.fields[key]
    cols = spec["element"]["fields"]
    n = spec["length"]
    if (
        len(cols) not in (3, 4)
        or spec.get("offset", 0) != 3 - len(cols)
        or any(k in spec for k in ("scale", "power_of_two", "power_base", "add_length"))
        or any(v["type"] not in ("int", "int64") or v["min"] < 0 for v in cols.values())
    ):
        return []
    other = cols[tag]["min"] + cols[tag]["max"] - rare
    bounds = {k: s.small_bounds(f"{key}[$i].{k}") for k in cols}
    offset = int(len(cols) == 4)
    lo, hi = s.small_bounds(n)
    if (
        lo > 1 + offset
        or not 4 <= hi - offset <= 12
        or cols[tag]["max"] - cols[tag]["min"] != 1
        or bounds[tag] != (min(rare, other), max(rare, other))
    ):
        return []

    def obj(rows):
        return {n: len(rows) + offset, key: rows}

    # The feasibility threshold of a single ordinary action reveals
    # the initial resource. Swap the columns and test each candidate.
    base = {k: v[0] for k, v in bounds.items()}
    base[tag] = other
    family = []
    for need, gain, *tail in permutations(k for k in cols if k != tag):
        parent = tail[0] if tail else ""
        if parent and (cols[parent]["min"] != 1 or bounds[parent][0] != 1 or bounds[parent][1] < 3):
            continue
        low, high = bounds[need]
        if high - low < 3 or not oracle.ask(obj([base])) or oracle.ask(obj([{**base, need: high}])):
            continue
        while high - low > 1:
            v = (low + high) // 2
            if oracle.ask(obj([{**base, need: v}])):
                low = v
            else:
                high = v
        for guarded, inc, bias in product((False, True), range(2), range(2)):
            if cols[gain]["min"] + inc >= 1:
                family.append(
                    TaskClosure(n, key, tag, rare, parent, need, gain, low, guarded, inc, bias, c["max"])
                )
    if not family:
        return []
    rng = Random(seed ^ 0xCA5)

    def probes():
        for t in range(96):
            m = rng.choice(family)
            count = rng.randint(2, min(hi - offset, 6))
            chosen = set(rng.sample(range(count), rng.randint(1, min(count, c["max"]))))
            rows = []
            for j in range(count):
                a, b = bounds[m.gain]
                g = rng.randint(a, min(b, a + 4))
                u, v = bounds[m.need]
                r = {
                    tag: rare if j in chosen else other,
                    m.gain: g,
                    m.need: rng.randint(u, min(v, m.initial + 8)),
                }
                if m.parent:
                    r[m.parent] = rng.randint(1, min(j + 1, bounds[m.parent][1]))
                rows.append(r)
            # Read a composed action through the guard of the next action.
            if t % 2 == 0:
                count = 2 + int(t % 4 == 0)
                rows = [{**base, tag: rare if j == count - 2 else other, m.gain: g} for j in range(count)]
                if m.parent:
                    for j, r in enumerate(rows):
                        r[m.parent] = j + 1
                rows[-1][m.need] = min(
                    v, (m.initial + g * (count - 2)) * (g + m.increment) + m.bias + (t // 2) % 2
                )
            yield obj(rows)

    return identify(s, oracle, family, probes(), log)
