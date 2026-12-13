"""Refine summaries by distinguishing observations under common continuations."""

from dataclasses import asdict, dataclass
from itertools import combinations, pairwise, permutations, product
from random import Random

from choices import columns, make_rows, ref
from identify import identify
from indexed import Column, Plan
from linear_fit import fit_integer
from recurrence import eliminate


def refine(names, observations):
    """Find a smallest set of features separating unequal response vectors.

    Rows are (feature vector, responses under the same list of contexts).
    Return an actual conflicting pair for every rejected smaller projection.
    """
    rejected = []
    for size in range(len(names) + 1):
        for axes in combinations(range(len(names)), size):
            seen = {}
            for i, (row, answer) in enumerate(observations):
                key = tuple(row[j] for j in axes)
                other = seen.setdefault(key, i)
                if observations[other][1] != answer:
                    rejected.append((tuple(names[j] for j in axes), other, i))
                    break
            else:
                return tuple(names[j] for j in axes), rejected
    return None, rejected


def solve_mod(rows, mod):
    """Only accept a uniquely determined homogeneous feature readout."""
    width = len(rows[0]) - 1
    pivots = eliminate(rows, width, mod)
    if not pivots or len(pivots) != width:
        return None
    solution = [0] * width
    for j, row in reversed(pivots.items()):
        solution[j] = (row[-1] - sum(x * y for x, y in zip(row[:-1], solution, strict=True))) % mod
    return tuple(solution)


def samples(schema, seed, count=32):
    rng = Random(seed)
    for i in range(count):
        yield schema.draw(rng, i, size=1 + i % 9)


@dataclass(frozen=True)
class GroupPath:
    length: str
    key: Column
    value: Column
    # Cost of getting to the first group, moving between groups, finishing, and crossing a group.
    weights: tuple
    maximize: bool
    cross: bool
    summary: dict

    def describe(self):
        return {"topology": "grouped scan", "operator": "endpoint distance", **asdict(self)}

    def evaluate(self, x):
        start, step, finish, span = self.weights
        best = max if self.maximize else min
        groups = {}
        for i in range(x[self.length]):
            groups.setdefault(self.key.value(x, i), []).append(self.value.value(x, i))
        dp = {0: 0}
        for k in sorted(groups):
            lo, hi = min(groups[k]), max(groups[k])
            if len(self.summary["features"]) == 1:
                lo = hi = {"min": lo, "max": hi, "sum": sum(groups[k])}[self.summary["features"][0]]
            nxt = {}
            for a, b in ((lo, hi), (hi, lo)):
                nxt[b if self.cross else a] = span * (hi - lo) + best(
                    v + start * abs(p - a) for p, v in dp.items()
                )
            dp = nxt
            start = step
        return best(v + finish * abs(p) for p, v in dp.items())

    def plans(self, schema):
        n = schema.fields[self.length]["max"]
        bound = max(abs(self.value.maximum), abs(self.value.minimum))
        if n >= 2**31 or 2 * bound * n * sum(map(abs, self.weights)) >= 2 ** (
            31 if schema.kind == "int" else 63
        ):
            return
        yield Plan("group-endpoints", "O(N log(N+1))", n * (16 + n.bit_length()), 2 * n + 8, 16 * n + 64)

    def cpp(self, plan):
        start, step, finish, span = self.weights
        op = "max" if self.maximize else "min"
        reduce = (
            {"min": "b=a;", "max": "a=b;", "sum": "a=0;for(int z=i;z<j;++z)a+=items[z].second;b=a;"}[
                self.summary["features"][0]
            ]
            if len(self.summary["features"]) == 1
            else ""
        )
        return f"""Answer solve(const Input& x){{
            int n=x.{self.length};
            vector<pair<long long,long long>> items;
            items.reserve(n);
            for(int i=0;i<n;++i)items.emplace_back({self.key.cpp()},{self.value.cpp()});
            sort(items.begin(),items.end());
            // 同じキーの値をまとめ、終了位置ごとの最適値を残す。
            long long l=0,r=0,left=0,right=0,rate={start};
            for(int i=0,j;i<n;i=j){{
                for(j=i+1;j<n && items[j].first==items[i].first;++j){{}}
                long long a=items[i].second,b=items[j-1].second;
                {reduce}
                auto visit=[&](long long v){{
                    return {op}(left+rate*abs(v-l),right+rate*abs(v-r))+{span}LL*(b-a);
                }};
                auto u=visit({"b" if self.cross else "a"}),v=visit({"a" if self.cross else "b"});
                l=a;r=b;left=u;right=v;rate={step};
            }}
            return {op}(left+{finish}LL*abs(l),right+{finish}LL*abs(r));
        }}"""


def path_models(schema, oracle, n, key, value):
    lo, hi = schema.small_bounds(ref(value))
    k, last = schema.small_bounds(ref(key))
    if hi - lo < 4 or last - k < 2:
        return
    center = max(lo + 2, min(0, hi - 2))
    a, b = center - 2, center + 2

    def ask(groups, reverse=False):
        rows = [(k + i, v) for i, group in enumerate(groups) for v in group]
        return oracle.ask({n: len(rows), **make_rows((key, value), rows[::-1] if reverse else rows)})

    # Singleton groups isolate distances without needing to know the
    # order of visits inside a group. Reversing the input must not matter.
    equations = []
    for vs in ((a,), (b,), (center,), (a, b), (b, a), (a, center), (center, b), (a, b, a), (b, a, b)):
        groups = [[v] for v in vs]
        y = ask(groups)
        if y != ask(groups, True):
            return
        equations.append(((abs(vs[0]), sum(abs(u - v) for u, v in pairwise(vs)), abs(vs[-1])), y))
    weights = fit_integer(equations)
    if not weights or not weights[1] or max(map(abs, weights)) > 10**6:
        return
    blocks = [
        (a,),
        (center,),
        (b,),
        (a, b),
        (a, center),
        (center, b),
        (a, center, b),
        (b, a),
        (a, a, b),
        (a, b, b),
    ]

    # Include both boundaries. For example, a higher final movement
    # cost may make an interior point a better last stop.
    def side(v):
        return [[v]] if v is not None else []

    contexts = tuple(product((None, a, b), repeat=2))
    obs = []
    for block in blocks:
        replies = tuple(ask(side(left) + [block] + side(right)) for left, right in contexts)
        obs.append(((min(block), max(block), len(block), sum(block)), replies))
    axes, rejected = refine(("min", "max", "count", "sum"), obs)
    if axes not in (("min", "max"), ("min",), ("max",), ("sum",)):
        return
    evidence = {
        "features": axes,
        "blocks": blocks,
        "contexts": contexts,
        "responses": [y for _, y in obs],
        "rejected": rejected,
    }
    if len(axes) == 1:
        yield GroupPath(n, key, value, (*weights, 0), False, False, evidence)
        return
    for maximize, cross in product((False, True), repeat=2):
        base = GroupPath(n, key, value, (*weights, 0), maximize, cross, evidence)
        x = {n: 2, **make_rows((key, value), [(k, a), (k, b)])}
        price, rem = divmod(ask([(a, b)]) - base.evaluate(x), b - a)
        if not rem and abs(price) <= 10**6:
            yield GroupPath(n, key, value, (*weights, price), maximize, cross, evidence)


def infer_paths(schema, oracle, seed, log):
    if schema.kind not in ("int", "int64") or schema.domain.constraints or len(schema.lengths) != 1:
        return []
    (n,) = schema.lengths
    cols = columns(schema)
    if len(cols) != 2 or set(schema.fields) != {n, *(c.array for c in cols)}:
        return []
    low, hi = schema.small_bounds(n)
    if low > 1 or not 5 <= hi <= 16 or schema.fields[n]["min"] < 1:
        return []
    models = (m for k, v in permutations(cols) for m in path_models(schema, oracle, n, k, v))
    return identify(schema, oracle, models, samples(schema, seed), log)
