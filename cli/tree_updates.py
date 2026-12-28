"""Interpolate a rooted fold from grafts and maintain it under point updates."""

from dataclasses import asdict, dataclass
from itertools import combinations_with_replacement, pairwise, product
from pathlib import Path
from string import Template

from identify import identify, valid_probe
from indexed import Plan
from linear_fit import solve_mod
from series_product import prime
from state_summary import samples
from tree_series import Rooted


def chain_layout():
    """Index every heavy chain in top-down order for associative path products."""
    return Path(__file__).with_name("chain_layout.cpp.in").read_text()


@dataclass(frozen=True)
class UpdatingFold:
    tree: Rooted
    mod: int
    weights: str
    queries: str
    index: str
    value: str
    add: bool
    leaf: tuple
    offset: tuple
    scale: tuple
    join: tuple
    unit: int

    def describe(self):
        return dict(topology="rooted tree", law="affine action on a commutative monoid", **asdict(self))

    def evaluate(self, x):
        g = self.tree.children(x)
        a = x[self.weights].copy()
        c, d, e = self.join
        order = [0]
        for v in order:
            order.extend(g[v])
        y = [0] * len(g)
        result = []
        for row in x[self.queries]:
            v = row[self.index] - self.tree.base
            a[v] = (a[v] if self.add else 0) + row[self.value]
            for u in reversed(order):
                w = a[u]
                if not g[u]:
                    y[u] = (self.leaf[0] + w * self.leaf[1]) % self.mod
                    continue
                t = self.unit
                for h in g[u]:
                    t = (c + d * (t + y[h]) + e * t * y[h]) % self.mod
                y[u] = (
                    self.offset[0] + w * self.offset[1] + t * (self.scale[0] + w * self.scale[1])
                ) % self.mod
            result.append(y[0])
        return result

    def bounded_evaluate(self, x):
        if len(x[self.weights]) * len(x[self.queries]) <= 100000:
            return self.evaluate(x)

    def plans(self, s):
        n = s.fields[self.tree.size]["max"]
        q = s.fields[s.output["length"]]["max"]
        h = n.bit_length()
        if max(n, q) < 1 << 27:
            yield Plan(
                "dynamic-tree",
                "O(N + Q log²(N+1))",
                36 * n + 6 * q * h * h,
                48 * n + q,
                208 * n + 8 * q + s.input_bytes() + 65536,
                "modint",
            )

    def cpp(self, plan):
        def expr(pair):
            b, a = pair
            return {0: str(b), 1: "w" if not b else f"{b} + w"}.get(a, f"{b} + {a} * w")

        c, d, e = self.join
        return Template(Path(__file__).with_name("tree_updates.cpp.in").read_text()).substitute(
            layout=chain_layout(),
            traversal=self.tree.traversal(),
            mod=self.mod,
            weights=self.weights,
            queries=self.queries,
            base=self.tree.base,
            index=self.index,
            value=self.value,
            update="+=" if self.add else "=",
            leaf=expr(self.leaf),
            offset=expr(self.offset),
            scale=expr(self.scale),
            c=c,
            d=d,
            e=e,
            unit=self.unit,
        )


def fit_fold(s, oracle, tree, mod, weights, queries, index, value):
    # Start the root at zero. Assignment and addition now have the same
    # effect. A two-node subtree can be observed even if N=1 is illegal.
    def measure(w, *children):
        parents = []
        labels = [0]
        for child in children:
            parents.append(0)
            if len(child) == 2:
                parents.append(len(labels))
            labels.extend(child)
        x = tree.plant(parents) | {
            weights: labels,
            s.output["length"]: 1,
            queries: [{index: tree.base, value: w}],
        }
        if valid_probe(s, x):
            return oracle.ask(x)[0]

    basis = {}
    for w, z in product(range(2), repeat=2):
        y = measure(w, (z,))
        if y is None:
            return []
        basis[y] = (w, z)
        if len(basis) == 2:
            break
    else:
        return []

    def affine(v):
        return v[0], (v[1] - v[0]) % mod

    # For a single child the node is a linear map in the child's answer.
    offset, scale = [], []
    for w in range(2):
        rows = [[1, y, measure(w, child)] for y, child in basis.items()]
        if any(row[-1] is None for row in rows) or not (ab := solve_mod(rows, mod)):
            return []
        offset.append(ab[0])
        scale.append(ab[1])
    if not any(scale):
        return []
    w = 0 if scale[0] else 1
    inv = pow(scale[w], -1, mod)

    def decode(y):
        return (y - offset[w]) * inv % mod

    starts = [measure(w, (z,)) for z in range(2)]
    if None in starts:
        return []
    leaf = affine([decode(y) for y in starts])
    rows = []
    for (y, left), (z, right) in combinations_with_replacement(basis.items(), 2):
        answer = measure(w, left, right)
        if answer is None:
            return []
        rows.append([1, (y + z) % mod, y * z % mod, decode(answer)])
    join = solve_mod(rows, mod)
    if not join:
        return []
    c, d, e = join
    # Enforce associativity and the existence of a neutral element.
    if (d * d - d - c * e) % mod or (not e and d != 1):
        return []
    unit = (1 - d) * pow(e, -1, mod) % mod if e else -c % mod
    return [
        UpdatingFold(
            tree,
            mod,
            weights,
            queries,
            index,
            value,
            add,
            leaf,
            affine(offset),
            affine(scale),
            tuple(join),
            unit,
        )
        for add in (False, True)
    ]


def infer_tree_updates(s, oracle, seed, log):
    mod = s.output.get("modulus", 0)
    m = s.output.get("length")
    if (
        m not in s.lengths
        or len(s.fields) != 5
        or s.output.get("offset")
        or not 2 <= mod < 1 << 31
        or not prime(mod)
    ):
        return []
    (n,) = s.lengths - {m}
    if s.fields[n]["min"] < 1 or s.small_bounds(n)[0] > 2 or s.small_bounds(n)[1] < 5:
        return []
    if s.small_bounds(m)[0] != 1:
        return []
    tree = None
    for k, f in s.fields.items():
        if f["type"] == "tree" and f["vertices"] == n:
            tree = Rooted(n, k, f.get("base", 1), False)
    for rule in s.domain.constraints:
        if rule["kind"] == "parents" and s.fields[rule["array"]]["length"] == n:
            tree = Rooted(n, rule["array"], rule["base"], True)
    if not tree:
        return []
    arrays = {
        k: f for k, f in s.fields.items() if f["type"] == "array" and k != tree.field and not f.get("offset")
    }
    if len(arrays) != 2 or {f["length"] for f in arrays.values()} != {n, m}:
        return []
    a, q = sorted(arrays, key=lambda k: arrays[k]["length"] == m)
    fields = arrays[q]["element"].get("fields", {})
    if len(fields) != 2:
        return []
    for index, value in (tuple(fields), tuple(reversed(fields))):
        if fields[index].get("min") != tree.base or fields[index]["type"] not in ("int", "int64"):
            continue
        bound = {"kind": "bound", "left": f"{q}[*].{index}", "right": n}
        if tree.base == 0:
            bound["coeff"] = [0, 1, -1, 1]
        if bound not in s.domain.constraints:
            continue
        if any(
            f["type"] not in ("int", "int64") or f["min"] > 0 or f["max"] < 1
            for f in (arrays[a]["element"], fields[value])
        ):
            continue
        models = fit_fold(s, oracle, tree, mod, a, q, index, value)
        if models and (live := identify(s, oracle, models, samples(s, seed), log)):
            return live
    return []


@dataclass(frozen=True)
class LevelFold:
    """Homogeneous sums over sets of children at the same height."""

    tree: Rooted
    mod: int
    unit: int
    terms: tuple

    def describe(self):
        return dict(topology="rooted tree prefixes", operator="elementary symmetric fold", **asdict(self))

    def evaluate(self, x):
        from itertools import combinations
        from math import prod

        children = self.tree.children(x)
        out = []
        for size in range(1, len(children) + 1):
            level = [1] * size
            total = 1
            while any(level):
                nxt = []
                for v in range(size):
                    values = [level[u] for u in children[v] if u < size and level[u]]
                    nxt.append(
                        sum(c * prod(part) for k, c in self.terms for part in combinations(values, k))
                        % self.mod
                    )
                level = nxt
                total += level[0]
            out.append(total * self.unit % self.mod)
        return out

    def bounded_evaluate(self, x):
        if x[self.tree.size] <= 32:
            return self.evaluate(x)

    def levels(self, n):
        width = self.terms[0][0]
        h = 0
        while n:
            h += 1
            n = (n - 1) // width
        return h

    def plans(self, s):
        n = s.fields[self.tree.size]["max"]
        h = self.levels(n)
        d = self.terms[-1][0]
        cells = n * h * d
        if cells < 1 << 28:
            yield Plan(
                "level-fold",
                "O(N D log N)",
                6 * cells,
                cells + n,
                4 * cells + 8 * n + s.input_bytes() + 65536,
                "modint",
                ("each level combines at least two distinct children of equal height",),
            )

    def cpp(self, plan):
        n = self.tree.size
        d = self.terms[-1][0]
        expr = " + ".join(f"{c} * f[{k - 1}]" for k, c in self.terms)
        return f"""#include <atcoder/modint>
        Answer solve(const Input& x){{
            using Mint=atcoder::static_modint<{self.mod}>;
            constexpr int D={d};
            int n=x.{n},h=0;
            // 高さを一つ増すごとに、必要な部分木の個数は少なくとも {self.terms[0][0]} 倍になる。
            for(int m=n;m;m=(m-1)/{self.terms[0][0]})++h;
            vector<array<Mint,D>> dp(size_t(n)*h);
            auto value=[](const array<Mint,D>& f)->Mint{{return {expr};}};
            Answer ans;
            Mint total=1;
            for(int i=0;i<n;++i){{
                // 頂点の追加は、高さが一つずつ大きくなる祖先にだけ伝わる。
                Mint old=0,now=1;
                int v=i;
                for(int k=1;k<h && v && old!=now;++k){{
                    v=x.{self.tree.field}[v-1]-{self.tree.base};
                    auto& f=dp[size_t(v)*h+k];
                    Mint prev=value(f),other=1;
                    // 変更された子の因子を除き、新しい因子との差分を加える。
                    for(int j=0;j<D;++j){{
                        Mint next=f[j]-old*other;
                        f[j]+=(now-old)*other;
                        other=next;
                    }}
                    old=prev;
                    now=value(f);
                    if(v==0)total+=now-old;
                }}
                ans.push_back((total*{self.unit}).val());
            }}
            return ans;
        }}"""


def infer_level_fold(s, oracle, tree, seed, log):
    if (
        not tree.parents
        or s.output["modulus"] >= 1 << 31
        or s.output.get("offset")
        or not any(r["kind"] == "parents" and r["array"] == tree.field for r in s.domain.constraints)
    ):
        return []
    mod = s.output["modulus"]
    high = min(16, s.small_bounds(tree.size)[1])
    star = tree.plant([0] * (high - 1))
    if not valid_probe(s, star):
        return []
    row = list(oracle.ask(star))
    if not row[0] or row[0] != row[1]:
        return []
    # Star prefixes evaluate a Newton series in the number of children.
    # Its nonzero forward differences give the admissible degrees.
    unit = row[0]
    inv = pow(unit, -1, mod)
    terms = []
    for k in range(1, high):
        row = [(b - a) % mod for a, b in pairwise(row)]
        if row[0]:
            terms.append((k, row[0] * inv % mod))
    if not terms or terms[-1][0] > min(5, high - 3):
        return []
    width = terms[0][0]
    size = 1 + width + width * width
    if size > high:
        return []
    model = LevelFold(tree, mod, unit, tuple(terms))
    complete = tree.plant([i // width for i in range(size - 1)])
    if not valid_probe(s, complete):
        return []
    if not s.same(model.evaluate(complete), oracle.ask(complete)):
        return []
    return identify(s, oracle, [model], samples(s, seed), log)


@dataclass(frozen=True)
class PathMessages:
    tree: Rooted
    weights: str
    colors: str
    first: int
    queries: str
    vertex: str
    tag: str
    amount: str
    ask: int
    set_weight: int
    add: bool
    passes: tuple
    change: tuple

    def describe(self):
        return dict(topology="tree", operator="directed reachability", **asdict(self))

    def evaluate(self, x):
        colors = [v - self.first for v in x[self.colors]]
        weight = x[self.weights][:]
        children = self.tree.children(x)
        graph = [[] for _ in weight]
        for v, row in enumerate(children):
            for u in row:
                graph[v].append(u)
                graph[u].append(v)
        ans = []
        for q in x[self.queries]:
            v = q[self.vertex] - 1
            if q[self.tag] == self.ask:
                stack = [(v, -1)]
                total = 0
                for j, prev in stack:
                    total += weight[j]
                    stack.extend((u, j) for u in graph[j] if u != prev and self.passes[colors[j]][colors[u]])
                ans.append(total)
            elif q[self.tag] == self.set_weight:
                weight[v] = (weight[v] if self.add else 0) + q[self.amount]
            else:
                colors[v] = self.change[colors[v]]
        return ans

    def bounded_evaluate(self, x):
        if len(x[self.weights]) * len(x[self.queries]) <= 200000:
            return self.evaluate(x)

    def plans(self, s):
        n = s.fields[self.tree.size]["max"]
        q = s.fields[s.output["length"]]["max"]

        def bound(spec):
            return max(abs(spec[t]) for t in ("min", "max"))

        w = bound(s.fields[self.weights]["element"])
        d = bound(s.fields[self.queries]["element"]["fields"][self.amount])
        mass = n * w + q * d if self.add else n * max(w, d)
        # A product spanning several chains can count the same vertex
        # once per light ancestor. Only same-chain products are queried.
        if max(n, q) >= 1 << 26 or mass * (n.bit_length() + 2) >= 1 << 62:
            return
        yield Plan(
            "path-messages",
            "O(N + Q log²(N+1))",
            60 * n + 6 * q * n.bit_length() ** 2,
            50 * n + q,
            400 * n + 40 * q + s.input_bytes() + 65536,
            assumptions=(
                "reachability depends on the ordered pair of endpoint labels",
                "the answer is the sum of the reachable vertex weights",
            ),
        )

    def cpp(self, plan):
        def entries(values):
            return ", ".join(map(str, values))

        return Template(Path(__file__).with_name("path_messages.cpp.in").read_text()).substitute(
            traversal=self.tree.traversal(),
            layout=chain_layout(),
            types=len(self.change),
            change=entries(self.change),
            passes=", ".join("{" + entries(row) + "}" for row in self.passes),
            first=self.first,
            weights=self.weights,
            colors=self.colors,
            queries=self.queries,
            vertex=self.vertex,
            base=1,
            tag=self.tag,
            ask=self.ask,
            set_weight=self.set_weight,
            amount=self.amount,
            update="+=" if self.add else "=",
        )


def infer_messages(s, oracle, seed, log):
    from random import Random

    if (
        not s.filtered
        or len(s.graphs) != 1
        or len(s.conditional) != 1
        or len(s.fields) != 6
        or s.domain.cases
        or s.output.get("modulus")
    ):
        return []
    key, g = next(iter(s.graphs.items()))
    if g["type"] != "tree" or "factor" in g:
        return []
    n = g["vertices"]
    tree = Rooted(n, key, g.get("base", 1), False)
    ref, (ops, tag, update) = next(iter(s.conditional.items()))
    amount = ref.partition("].")[2]
    ask = s.filtered["value"]
    if s.filtered["array"] != ops or s.filtered["field"] != tag or ask == update:
        return []
    size = s.fields[ops]["length"]
    row = s.fields[ops]["element"]["fields"]
    arrays = [
        a
        for a, f in s.fields.items()
        if f.get("length") == n and f.get("element", {}).get("type") in ("int", "int64")
    ]
    if len(row) != 3 or len(arrays) != 2 or size == n:
        return []
    vertex = next(iter(row.keys() - {tag, amount}))
    if (
        row[vertex].get("min") != 1
        or {"kind": "bound", "left": ops + "[*]." + vertex, "right": n} not in s.domain.constraints
        or row[tag]["max"] - row[tag]["min"] != 2
        or not s.small_bounds(n)[0] <= 2 <= s.small_bounds(n)[1]
        or not s.small_bounds(size)[0] <= 4 <= s.small_bounds(size)[1]
    ):
        return []
    toggle = next(t for t in range(row[tag]["min"], row[tag]["max"] + 1) if t not in (ask, update))
    low, high = s.small_bounds(ops + "[$i]." + amount)
    delta = low if low else high
    if not delta:
        return []

    def action(t, i):
        return {tag: t, vertex: i, amount: delta if t == update else 0}

    def fit(c, w):
        elem = s.fields[c]["element"]
        start, end = elem["min"], elem["max"]
        d = end - start + 1
        if not (start in (0, 1) and 2 <= d <= 5 and s.small_bounds(c + "[$i]") == (start, end)):
            return []
        a, b = s.small_bounds(w + "[$i]")
        weight = max(a, 1) if b > 0 else min(b, -1)
        if not a <= weight <= b:
            return []

        def query(i, j, op):
            x = tree.plant([0]) | {
                c: [start + i, start + j],
                w: [weight] * 2,
                size: 4,
                ops: [action(ask, 1), action(op, 1), action(ask, 1), action(ask, 2)],
            }
            if not valid_probe(s, x):
                return None
            return oracle.ask(x)

        # The two endpoints reveal both directed edge responses, even
        # when the update acts on only one of them.
        data = {}
        passes = [[0] * d for _ in range(d)]
        for i, j in product(range(d), repeat=2):
            y = query(i, j, toggle)
            if not y or y[0] not in (weight, 2 * weight):
                return []
            passes[i][j] = int(y[0] == 2 * weight)
            data[i, j] = y[1:]
        change = []
        for i in range(d):
            choices = [
                t
                for t in range(d)
                if all(
                    data[i, j] == [weight * (1 + passes[t][j]), weight * (1 + passes[j][t])] for j in range(d)
                )
            ]
            if len(choices) != 1:
                return []
            change.append(choices[0])
        check = query(0, 0, update)
        if not check or check[1] - check[0] not in (delta, delta - weight):
            return []
        return [
            PathMessages(
                tree,
                w,
                c,
                start,
                ops,
                vertex,
                tag,
                amount,
                ask,
                update,
                check[1] - check[0] == delta,
                tuple(map(tuple, passes)),
                tuple(change),
            )
        ]

    models = fit(*arrays) or fit(*arrays[::-1])
    rng = Random(seed)

    def probes():
        for i in range(32):
            x = s.draw(rng, i + 3)
            x[ops][-1] = action(ask, rng.randint(1, x[n]))
            if valid_probe(s, x):
                yield x

    return identify(s, oracle, models, probes(), log)
