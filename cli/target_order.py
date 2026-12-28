"""Recover additive scores of extreme-rank insertions from scored permutations."""

from dataclasses import asdict, dataclass
from random import Random

from identify import observations, valid_probe
from indexed import Plan
from linear_fit import fit_integer, linear_cpp
from tree_series import Rooted


def tree_order(tree, x):
    g = tree.children(x)
    order = [0]
    depths = [0] * len(g)
    sizes = [1] * len(g)
    for v in order:
        for u in g[v]:
            depths[u] = depths[v] + 1
            order.append(u)
    for v in reversed(order):
        sizes[v] += sum(sizes[u] for u in g[v])
    return order, {"subtree": sizes, "depth": depths, "unit": [1] * len(g)}


def ranks(order, pick, reverse):
    n = len(order)
    out = [0] * n
    lo = hi = n - len(pick)
    for v in order:
        if v in pick:
            hi += 1
            out[v] = hi
        else:
            out[v] = lo
            lo -= 1
    return [n + 1 - t for t in out] if reverse else out


@dataclass(frozen=True)
class ExtremeRanks:
    tree: Rooted
    target: str
    reverse: bool
    weight: str
    base: tuple
    scale: int

    def describe(self):
        return dict(topology="target score", operator="independent extreme ranks", **asdict(self))

    def initial(self, n):
        return self.base[0] + n * self.base[1]

    def evaluate(self, x):
        order, features = tree_order(self.tree, x)
        weight = features[self.weight]
        rem = x[self.target] - self.initial(len(order))
        if rem < 0 or rem % self.scale:
            return []
        rem //= self.scale
        pick = set()
        for v in sorted(order[1:], key=lambda v: -weight[v]):
            if weight[v] <= rem:
                pick.add(v)
                rem -= weight[v]
        return ranks(order, pick, self.reverse) if not rem else []

    def plans(self, s):
        n = s.fields[self.tree.size]["max"]
        if n >= 1 << 27 or max(abs(self.scale), *map(abs, self.base)) >= 1 << 62:
            return
        total = s.domain.total.get(self.tree.size, n * (s.domain.cases or {}).get("max", 1))
        yield Plan(
            "extreme-ranks",
            "O(N log N)",
            total * (n.bit_length() * 2 + 19),
            12 * n,
            180 * n + s.input_bytes() + 65536,
            assumptions=(
                "score is additive for extreme-rank insertions",
                "feasible scores form the entire inferred arithmetic progression",
            ),
        )

    def cpp(self, plan):
        init = linear_cpp(self.base, ("1", "(__int128)n"))
        weight = {
            "unit": "vector<int> weight(n,1);",
            "subtree": """vector<int> weight(n,1);
            for(int i=n-1;i>0;--i)weight[parent[order[i]]]+=weight[order[i]];""",
            "depth": """vector<int> weight(n);
            for(int i=1;i<n;++i)weight[order[i]]=weight[parent[order[i]]]+1;""",
        }[self.weight]
        return f"""
        Answer solve(const Input& x){{
            {self.tree.traversal()}
            // 各頂点で大きい順位を選んだときの得点の増分を求める。
            {weight}
            __int128 need=(__int128)x.{self.target}-({init});
            if(need<0 || need%{self.scale}LL)return {{}};
            need/={self.scale}LL;
            // 小さい重みだけで直前の値まで作れるので、大きい順に選べる。
            vector<int> ids(order.begin()+1,order.end());
            stable_sort(ids.begin(),ids.end(),[&](int a,int b){{return weight[a]>weight[b];}});
            vector<bool> pick(n);
            int lo=n;
            for(int v:ids)if(weight[v]<=need){{
                need-=weight[v];
                pick[v]=true;
                --lo;
            }}
            if(need)return {{}};
            // 親から順に、これまでの最小値か最大値の外側へ順位を置く。
            Answer ans(n);
            int hi=lo;
            for(int v:order){{
                ans[v]=pick[v]?++hi:lo--;
                {"ans[v]=n+1-ans[v];" if self.reverse else ""}
            }}
            return ans;
        }}"""


def extreme_ranks(s, oracle, tree, seed):
    n = tree.size
    lo, hi = s.small_bounds(n)
    a, b = s.small_bounds(s.target)
    if lo > 4 or not 5 <= hi <= 14:
        return []
    rng = Random(seed)
    data = []
    # One batch per tree covers both orientations, every singleton
    # change, and subsets to test for interactions between changes.
    for size, parents in (
        (4, [0, 0, 0]),
        (4, [0, 1, 2]),
        (5, [0, 1, 1, 2]),
        (hi, [rng.randrange(i) for i in range(1, hi)]),
    ):
        x = tree.plant(parents) | {s.target: rng.randint(a, b)}
        if not valid_probe(s, x):
            return []
        # Exclude score probes from the independent holdout pool.
        oracle.ask(x)
        order, features = tree_order(tree, x)
        sets = [set(), *({v} for v in order[1:]), set(order[1:])]
        sets.extend({v for v in order[1:] if rng.randrange(2)} for _ in range(5))
        answers = [ranks(order, q, d) for d in (False, True) for q in sets]
        values = oracle.judge.scores(x, answers)
        data.append((size, features, sets, values))
    candidates = []
    for rev in (False, True):
        for key in ("subtree", "unit", "depth"):
            rows = []
            for size, features, sets, values in data:
                for j, pick in enumerate(sets):
                    rows.append(((1, size, sum(features[key][v] for v in pick)), values[j + rev * len(sets)]))
            coef = fit_integer(rows, unique=True)
            if coef and coef[-1] > 0:
                candidates.append(ExtremeRanks(tree, s.target, rev, key, coef[:2], coef[-1]))
    return candidates


def infer_targets(s, oracle, seed, log):
    n = s.output["length"]
    if len(s.fields) == 2:
        return infer_inflations(s, oracle, log)
    tree = None
    if len(s.fields) == 3:
        for e, f in s.graphs.items():
            if f["type"] == "tree" and f["vertices"] == n and "factor" not in f:
                tree = Rooted(n, e, f.get("base", 1), False)
        for r in s.domain.constraints:
            if r["kind"] == "parents" and s.fields[r["array"]]["length"] == n:
                tree = Rooted(n, r["array"], r["base"], True)
    if not tree:
        return []
    live = extreme_ranks(s, oracle, tree, seed)
    if not live:
        return []
    rng = Random(seed)

    def probes():
        yield from observations(s, oracle)
        lo, hi = s.small_bounds(n)
        for i in range(22):
            x = s.draw(rng, i, size=lo + i % (hi - lo + 1))
            if i % 3:
                m = live[0]
                order, features = tree_order(tree, x)
                total = sum(features[m.weight][v] for v in order[1:])
                q = (-1, 0, 1, total - 1, total, total + 1, rng.randint(0, total))[i % 7]
                alt = x | {s.target: m.initial(len(order)) + q * m.scale}
                if valid_probe(s, alt):
                    x = alt
            yield x, oracle.ask(x)

    signs = set()
    for x, y in probes():
        ans = [m.evaluate(x) for m in live]
        flags = oracle.judge.matches(x, y, ans)
        signs.add(bool(y))
        live = [m for m, ok in zip(live, flags, strict=True) if ok]
        if not live:
            return []
    if True not in signs:
        return []
    log("target", candidates=len(live), comparisons=oracle.judge.calls)
    return live


def inflate(p, a, u, b=0, v=0):
    """Replace up to two ranks by disjoint intervals. The sign specifies their order."""
    out = []
    for t in p:
        start = t + u * (t > abs(a)) + v * (t > abs(b) and b != 0)
        length = 1 + (u if t == abs(a) else v if t == abs(b) else 0)
        block = range(start, start + length)
        out.extend(reversed(block) if t in (-a, -b) else block)
    return out


@dataclass(frozen=True)
class Expansion:
    seed: tuple
    score: int
    a: int
    b: int
    da: int
    db: int

    def split(self, size, goal):
        # Solve u+v=size-len(seed), da*u+db*v=goal-score.
        extra = size - len(self.seed)
        delta = goal - self.score - self.da * extra
        if extra < 0 or (not self.b and delta):
            return None
        v, r = divmod(delta, self.db - self.da) if self.b else (0, 0)
        if r or not 0 <= v <= extra:
            return None
        return extra - v, v


@dataclass(frozen=True)
class Inflations:
    length: str
    target: str
    rules: tuple

    def describe(self):
        return dict(topology="target score", operator="monotone inflation", **asdict(self))

    def evaluate(self, x):
        for r in self.rules:
            parts = r.split(x[self.length], x[self.target])
            if parts is not None:
                u, v = parts
                return inflate(r.seed, r.a, u, r.b, v)
        return []

    def plans(self, s):
        n = s.fields[self.length]["max"]
        if n >= 1 << 27:
            return
        cases = (s.domain.cases or {}).get("max", 1)
        total = s.domain.total.get(self.length, n * cases)
        yield Plan(
            "rank-inflation",
            "O(N)",
            18 * total + len(self.rules) * cases * 24,
            n,
            s.input_bytes() + n * 24 + 65536,
            assumptions=(
                "scores remain affine in the lengths of the inflated ranks",
                "the recovered families cover every feasible size and score",
            ),
        )

    def cpp(self, plan):
        rows = []
        for r in self.rules:
            seed = ", ".join(map(str, r.seed))
            rows.append(f"{{{{{seed}}}, {r.score}LL, {r.a}, {r.b}, {r.da}LL, {r.db}LL}}")
        entries = ",\n".join(rows)
        return f"""
        Answer solve(const Input& x){{
            struct Rule {{
                vector<int> seed;
                long long score;
                int a,b;
                long long da,db;
            }};
            static const Rule rules[]={{{entries}}};
            int n=x.{self.length};
            for(const auto& r:rules){{
                int extra=n-int(r.seed.size());
                if(extra<0)continue;
                // 二つの区間に長さを振り分けて、指定された得点に合わせる。
                __int128 diff=(__int128)x.{self.target}-r.score-(__int128)r.da*extra;
                long long step=r.db-r.da;
                if(!r.b && diff!=0)continue;
                if(r.b && diff%step)continue;
                __int128 v=r.b?diff/step:0;
                if(v<0 || v>extra)continue;
                int u=extra-int(v);
                // 元の大小関係を保ち、各区間の中を昇順または降順に並べる。
                Answer ans;
                ans.reserve(n);
                for(int t:r.seed){{
                    int start=t+(t>abs(r.a)?u:0)+(t>abs(r.b)?int(v):0);
                    int len=1+(t==abs(r.a)?u:t==abs(r.b)?int(v):0);
                    for(int i=0;i<len;++i)
                        ans.push_back(start+(t==-r.a || t==-r.b?len-i-1:i));
                }}
                return ans;
            }}
            return {{}};
        }}"""


def expansion_rules(s, oracle, p, score, rows, end):
    # Measure axis directions first. Mixed increments then test separability.
    depth = end - len(p)
    if depth < 2:
        return
    axes = [d * i for i in p for d in (1, -1)]
    slopes = {}
    for extra in range(1, depth + 1):
        x = rows[len(p) + extra]
        answers = [inflate(p, a, extra) for a in axes]
        values = oracle.judge.scores(x, answers)
        if extra == 1:
            slopes = {a: v - score for a, v in zip(axes, values)}
        axes = [
            a for a, v in zip(axes, values) if score + extra * slopes[a] == v and abs(slopes[a]) < 1 << 61
        ]
        if not axes:
            return
    for a in axes:
        yield Expansion(p, score, a, 0, slopes[a], 0)
    pairs = [
        (a, b)
        for i, a in enumerate(axes)
        for b in axes[i + 1 :]
        if abs(a) != abs(b) and slopes[a] != slopes[b]
    ]
    for extra in range(2, depth + 1):
        if not pairs:
            return
        x = rows[len(p) + extra]
        probes = [(a, b, u, extra - u) for a, b in pairs for u in range(1, extra)]
        values = oracle.judge.scores(x, [inflate(p, a, u, b, v) for a, b, u, v in probes])
        bad = {
            (a, b) for (a, b, u, v), y in zip(probes, values) if y != score + u * slopes[a] + v * slopes[b]
        }
        pairs = [pair for pair in pairs if pair not in bad]
    for a, b in pairs:
        yield Expansion(p, score, a, b, slopes[a], slopes[b])


def infer_inflations(s, oracle, log):
    n = s.output["length"]
    lo, hi = s.small_bounds(n)
    a, b = s.small_bounds(s.target)
    if hi > 16 or hi - lo < 4 or b - a > 64 or (b - a + 1) * (hi - lo + 1) > 256:
        return []
    grid = {}
    rows = {}
    for size in range(lo, hi + 1):
        for k in range(a, b + 1):
            x = {n: size, s.target: k}
            if valid_probe(s, x):
                rows.setdefault(size, x)
                # Keep the two longest rows for independent feasibility tests.
                # Each row contributes one observed input for measuring slopes.
                if size <= hi - 2 or rows[size] == x:
                    y = oracle.ask(x)
                    if size <= hi - 2:
                        grid[size, k] = y
    if len(rows) != hi - lo + 1:
        return []
    todo = {q for q, p in grid.items() if p}
    rules = []
    while todo:
        if len(rules) == 8:
            return []
        q = min(todo)
        p = tuple(grid[q])
        if abs(q[1]) >= 1 << 61:
            return []
        best = None
        covered = set()
        for r in expansion_rules(s, oracle, p, q[1], rows, hi):
            reach = {key for key in grid if r.split(*key) is not None}
            gained = reach & todo
            if len(gained) > len(covered) and all(grid[z] for z in reach):
                best, covered = r, gained
        if not best:
            return []
        rules.append(best)
        todo -= covered
    if not rules:
        return []
    model = Inflations(n, s.target, tuple(rules))
    for x, y in observations(s, oracle):
        if not oracle.judge.same(x, y, model.evaluate(x)):
            return []
    log("target", families=len(rules), comparisons=oracle.judge.calls)
    return [model]
