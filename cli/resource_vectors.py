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
    if schema.kind not in ("int", "int64") or len(schema.lengths) != 1 or schema.domain.constraints:
        return []
    n = next(iter(schema.lengths))
    cols = columns(schema)
    if not 1 <= len(cols) <= 3 or any(c.minimum < 0 or schema.fields[c.array].get("offset") for c in cols):
        return []
    budgets = tuple(k for k in schema.fields if k != n and k not in {c.array for c in cols})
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
