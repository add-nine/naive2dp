"""Recover endpoint-dependent block costs from censored two-item optima."""

from dataclasses import asdict, dataclass
from itertools import product
from pathlib import Path
from random import Random

from choices import columns, make_rows, ref
from history import matches_observations
from indexed import Column, Plan
from label_inference import challenges
from linear_fit import fit_integer, linear_cpp


def dot(coeff, values):
    return coeff[0] + sum(w * v for w, v in zip(coeff[1:], values, strict=True))


@dataclass(frozen=True)
class BlockCost:
    length: str
    cols: tuple[Column, ...]
    params: tuple
    fee: tuple
    key: int
    order: int  # 0 input, +1 ascending, -1 descending
    rate: tuple

    def describe(self):
        return {"topology": "partition", "operator": "endpoint-cost", **asdict(self)}

    def evaluate(self, x):
        # Direct interval DP, without the prefix decomposition.
        rows = [tuple(c.value(x, i) for c in self.cols) for i in range(x[self.length])]
        if self.order:
            rows.sort(key=lambda row: self.order * row[self.key])
        fee = dot(self.fee, (x[p] for p in self.params))
        dp = [0]
        for r, row in enumerate(rows):
            cost = fee
            best = dp[-1] + fee
            for l in range(r - 1, -1, -1):
                cost += dot(self.rate, rows[l]) * (row[self.key] - rows[l][self.key])
                best = min(best, dp[l] + cost)
            dp.append(best)
        return dp[-1]

    def plans(self, schema):
        n = schema.fields[self.length]["max"]
        if n >= 2**28 or max(map(abs, (*self.fee, *self.rate))) >= 2**62:
            return
        fees = [
            dot(self.fee, v)
            for v in product(*[(schema.fields[k]["min"], schema.fields[k]["max"]) for k in self.params])
        ]
        if min(fees) < 0:
            return
        rates = [dot(self.rate, v) for v in product(*[(c.minimum, c.maximum) for c in self.cols])]
        mass = n * max(map(abs, rates))
        height = self.cols[self.key].maximum
        # Every item is charged once. Singletons bound the optimum from
        # above. Negative contributions can occur for an unsorted input.
        positive = bool(self.order) and all(self.order * w >= 0 for w in rates)
        total = n * max(fees) + mass * height
        terms = sum(abs(w) * v for w, v in zip(self.rate, (1, *(c.maximum for c in self.cols)), strict=True))
        fees_bound = abs(self.fee[0]) + sum(
            abs(w) * schema.fields[p]["max"] for w, p in zip(self.fee[1:], self.params, strict=True)
        )
        if max(total, mass, terms, fees_bound) >= 2**116:
            return
        if max(n * max(fees), 0 if positive else mass * height) >= 2 ** (31 if schema.kind == "int" else 63):
            return
        base = schema.input_bytes() + 65536
        scale = n.bit_length()
        if positive and 8 * mass * total < 2**125:
            yield Plan(
                "block-hull",
                "O(N log N)",
                n * (18 + 4 * scale),
                4 * n,
                base + 64 * n,
                "__int128",
                ("monotone slopes and queries", "bounded cross products"),
            )
        yield Plan("block-lines", "O(N log N)", n * (20 + 12 * scale), 8 * n, base + 184 * n, "__int128")

    def cpp(self, plan):
        key = self.cols[self.key].cpp()
        rate = linear_cpp(self.rate, ["1", *("Wide(" + c.cpp() + ")" for c in self.cols)])
        fee = linear_cpp(self.fee, ["1", *("Wide(x." + p + ")" for p in self.params)])
        sort = ""
        if self.order:
            op = "<" if self.order > 0 else ">"
            sort = f"""
            auto coordinate=[&](int i){{return {key};}};
            stable_sort(order.begin(),order.end(),[&](int l,int r){{return coordinate(l){op}coordinate(r);}});
            """
        if plan.schedule == "block-hull":
            envelope = Path(__file__).with_name("monotone_hull.cpp.in").read_text()
            add, query = "add(", "query(p)"
            sign = "-" if self.order < 0 else ""
        else:
            envelope = f"vector<long long> a; for(int i:order){{a.push_back({key});}}\n"
            envelope += Path(__file__).with_name("line_envelope.cpp.in").read_text()
            add, query = "add(add,1,0,d,", "query(query,1,0,d,p)"
            sign = ""
        insert = f"{add}Line{{-sum,value+moment}});"
        return f"""
        Answer solve(const Input& x){{
            int n=x.{self.length};
            vector<int> order(n);
            iota(order.begin(),order.end(),0);
            {sort}
            {envelope}
            Wide fee={fee},sum=0,moment=0,value=0;
            for(int i:order){{
                // 区切り位置ごとに、右端の座標に対する一次関数を追加する。
                {insert}
                Wide p={sign}Wide({key});
                Wide weight={sign}({rate});
                sum+=weight;
                moment+=weight*p;
                // 右端までの累積和に、最適な区切り位置の寄与を足す。
                value=fee+sum*p-moment+{query};
            }}
            return (long long)value;
        }}"""


def recover(probes, key, order):
    # A split into two singletons caps the observed difference at one
    # opening fee. Capped responses give inequalities, not equations.
    exact, bounds = [], []
    for a, b, delta, fee in probes:
        if order * (a[key] - b[key]) > 0:
            a, b = b, a
        d = b[key] - a[key]
        features = tuple(d * t for t in (1, *a))
        (exact if delta < fee else bounds).append((features, delta))
    rate = fit_integer(exact, unique=True)
    if not rate or not any(rate):
        return
    if all(sum(w * t for w, t in zip(rate, row, strict=True)) >= y for row, y in bounds):
        return rate


def infer_block_cost(schema, oracle, seed, log):
    if schema.kind not in ("int", "int64") or len(schema.lengths) != 1 or schema.domain.constraints:
        return []
    n = next(iter(schema.lengths))
    cols = columns(schema)
    if not 1 <= len(cols) <= 3 or any(c.minimum < 0 or schema.fields[c.array].get("offset") for c in cols):
        return []
    lo, hi = schema.small_bounds(n)
    params = tuple(k for k in schema.fields if k != n and k not in {c.array for c in cols})
    if (
        lo > 1
        or hi < 4
        or len(params) > 2
        or any(
            schema.fields[k]["type"] not in ("int", "int64") or schema.fields[k]["min"] < 0 for k in params
        )
    ):
        return []

    def ask(rows, env):
        x = {n: len(rows), **dict(zip(params, env, strict=True)), **make_rows(cols, rows)}
        return oracle.ask(x)

    low = tuple(schema.small_bounds(ref(c))[0] for c in cols)
    high = tuple(min(v + 4, schema.small_bounds(ref(c))[1]) for v, c in zip(low, cols, strict=True))
    if any(l == h for l, h in zip(low, high, strict=True)):
        return []
    openings = []
    for env in product(*(schema.small_bounds(p) for p in params)):
        fee = ask([low], env)
        if fee < 0 or ask([high], env) != fee:
            return []
        openings.append(((1, *env), fee))
    opening = fit_integer(openings, unique=True)
    if not opening or not any(opening):
        return []
    (_, *env), fee = max(openings, key=lambda pair: pair[1])
    rng = Random(seed ^ 0xB10C)
    pool = [low, high]
    for i in range(len(cols)):
        for step in range(1, high[i] - low[i] + 1):
            row = list(low)
            row[i] += step
            pool.append(tuple(row))
    pool += [tuple(rng.randint(l, h) for l, h in zip(low, high, strict=True)) for _ in range(10)]
    if any(ask([row], env) != fee for row in pool):
        return []
    probes = []
    for a, b in [(low, row) for row in pool[1:]] + [tuple(rng.sample(pool, 2)) for _ in range(36)]:
        for u, v in ((a, b), (b, a)):
            delta = ask([u, v], env) - fee
            if delta > fee:
                return []
            probes.append((u, v, delta, fee))
    live = []
    for key, order in product(range(len(cols)), (0, 1, -1)):
        if rate := recover(probes, key, order):
            live.append(BlockCost(n, cols, params, opening, key, order, rate))
    for x in challenges(schema, n, cols, {}, params, rng):
        if not live:
            return []
        value = oracle.ask(x)
        live = [m for m in live if m.evaluate(x) == value]
    live = [m for m in live if matches_observations(schema, m, oracle)]
    if len(live) != 1:
        return []
    m = live[0]
    log("endpoint-cost", key=m.key, order=m.order, rate=m.rate, fee=m.fee)
    return live
