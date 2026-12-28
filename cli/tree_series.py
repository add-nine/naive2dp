"""Recover a polynomial message from the effect of grafting a new root."""

from dataclasses import asdict, dataclass
from itertools import chain, pairwise
from typing import TYPE_CHECKING

from identify import identify
from indexed import Plan
from linear_fit import solve_mod
from series_product import convolution_plan, prime, weighted_fold
from state_summary import samples
from tree_factors import TreeFactors

if TYPE_CHECKING:
    from scalar_sequence import ShiftProduct


@dataclass(frozen=True)
class Rooted:
    size: str
    field: str
    base: int
    parents: bool

    def plant(self, args):
        n = len(args) + 1
        values = [p + self.base for p in args]
        return {
            self.size: n,
            self.field: values if self.parents else list(zip(values, range(self.base + 1, self.base + n))),
        }

    def children(self, x):
        sons = [[] for _ in range(x[self.size])]
        if self.parents:
            for j, p in enumerate(x[self.field]):
                sons[min(j, p - self.base)].append(j + 1)
        else:
            adj = [[] for _ in sons]
            for u, v in x[self.field]:
                adj[u - self.base].append(v - self.base)
                adj[v - self.base].append(u - self.base)
            q = [(-1, 0)]
            for p, v in q:
                sons[v] = [u for u in adj[v] if u != p]
                q.extend((v, u) for u in sons[v])
        return sons

    def traversal(self):
        if not self.parents:
            return TreeFactors(self.field, self.size, self.base, "", "").traversal()
        return f"""
        int n=x.{self.size};
        vector<vector<int>> g(n);
        vector<int> order(n),parent(n,-1);
        iota(order.begin(),order.end(),0);
        for(int i=1;i<n;++i){{
            parent[i]=min<long long>(i-1,x.{self.field}[i-1]-{self.base});
            g[parent[i]].push_back(i);
        }}
        """


@dataclass(frozen=True)
class TreeSeries:
    tree: Rooted
    mod: int
    hidden: int | None
    a: tuple
    b: tuple

    def describe(self):
        return dict(topology="rooted tree", law="A+B*product(children)", **asdict(self))

    def evaluate(self, x):
        sons = self.tree.children(x)

        def visit(v):
            y = list(self.b)
            for u in sons[v]:
                z = visit(u)
                product = [0] * (len(y) + len(z) - 1)
                for i, t in enumerate(y):
                    for j, w in enumerate(z):
                        product[i + j] = (product[i + j] + t * w) % self.mod
                y = product
            for i, t in enumerate(self.a):
                y[i] = (y[i] + t) % self.mod
            return y

        return visit(0)[int(self.hidden is not None) :]

    def plans(self, schema):
        n = schema.fields[self.tree.size]["max"]
        # Light edges halve the subtree size. Weighted products telescope
        # across heavy paths, so each vertex has O(log n) product ancestors.
        if n < 1 << 28:
            yield from convolution_plan(
                "tree-series", self.mod, n, n, n, 10 * n, 192 * n + schema.input_bytes()
            )

    def cpp(self, plan):
        def poly(values):
            return "Poly{" + ", ".join(map(str, values if values[-1] else values[:1])) + "}"

        return f"""#include <atcoder/convolution>
        Answer solve(const Input& x){{
            using Mint=atcoder::static_modint<{self.mod}>;
            using Poly=vector<Mint>;
            using Affine=pair<Poly,Poly>;
            {self.tree.traversal()}
            // 最大の部分木へ伸びる辺を選び、鎖に分ける。
            vector<int> size(n,1),heavy(n,-1);
            for(int i=n-1;i>0;--i){{
                int v=order[i],p=parent[v];
                size[p]+=size[v];
                if(heavy[p]<0 || size[heavy[p]]<size[v])heavy[p]=v;
            }}
            auto add=[](Poly a,Poly b){{
                if(a.size()<b.size())a.swap(b);
                for(int i=0;i<ssize(b);++i)a[i]+=b[i];
                return a;
            }};
            auto mul=[](Poly a,Poly b){{return atcoder::convolution(move(a),move(b));}};
            // 頂点数がおよそ半分ずつになる位置で分割する。
            {weighted_fold()}
            auto solve_path=[&](auto&& self,int root)->Poly{{
                vector<int> path;
                for(int v=root;v>=0;v=heavy[v])path.push_back(v);
                auto weight=[&](int v){{return size[v]-(heavy[v]<0?0:size[heavy[v]]);}};
                // 鎖の外の子の積をまとめ、鎖上の子に作用する一次式を作る。
                auto local=[&](int v)->Affine{{
                    vector<int> light;
                    for(int u:g[v])if(u!=parent[v] && u!=heavy[v])light.push_back(u);
                    Poly b={poly(self.b)};
                    if(!light.empty()){{
                        auto value=[&](int u){{return self(self,u);}};
                        b=mul(move(b),fold(light,[&](int u){{return size[u];}},value,mul));
                    }}
                    return {{{poly(self.a)},move(b)}};
                }};
                // 上側の式に下側の式を代入する。末端では空積 1 を代入する。
                auto compose=[&](Affine f,Affine h)->Affine{{
                    return {{add(move(f.first),mul(f.second,move(h.first))),mul(move(f.second),move(h.second))}};
                }};
                auto [a,b]=fold(path,weight,local,compose);
                return add(move(a),move(b));
            }};
            auto f=solve_path(solve_path,0);
            f.resize(n+1);
            Answer ans;
            for(int i={int(self.hidden is not None)};i<=n;++i)ans.push_back(f[i].val());
            return ans;
        }}"""


def recover(schema, oracle, tree, mod, low):
    # F(new root -> T) = A + B F(T). Each observable coefficient
    # gives one row, even when a singleton cannot be sent to the oracle.
    rows = []
    for n in range(low, low + 3):
        x = tree.plant(list(range(n - 1)))
        if not schema.within_small(x) or not schema.domain.legal(x):
            return
        rows.append(list(oracle.ask(x)))
    for hidden in (None,) if schema.output.get("offset") else (0, 1):
        polys = [([hidden] if hidden is not None else []) + y for y in rows]
        equations = []
        for child, root in pairwise(polys):
            for i, v in enumerate(root):
                equations.append(
                    [int(i == 0), int(i == 1), child[i] if i < len(child) else 0, child[i - 1] if i else 0, v]
                )
        w = solve_mod(equations, mod)
        if w and any(w[2:]) and any(w[1::2]):
            # A hidden constant must be invariant for the empty product
            # (a leaf), a single child and arbitrary branching.
            if hidden is not None and (
                (w[0] + w[2]) % mod != hidden or (w[0] + w[2] * hidden) % mod != hidden
            ):
                continue
            yield TreeSeries(tree, mod, hidden, w[:2], w[2:])


def infer_tree_series(schema, oracle, seed, log):
    from transfer_series import infer_transfers

    if (
        schema.kind == "modular"
        and len(schema.fields) == 3
        and (models := infer_chain_marks(schema, oracle, seed, log))
    ):
        return models
    if models := infer_transfers(schema, oracle, seed, log):
        return models
    if model := infer_factorial_fold(schema, oracle, seed, log):
        return model
    if candidate := infer_scaled_moments(schema, oracle, seed, log):
        return candidate
    if schema.kind in ("int64", "modular"):
        from parent_maps import infer_labels, infer_potential

        for k, a in schema.fields.items():
            if (
                a["type"] != "array"
                or a["element"].get("min") not in (0, 1)
                or a["element"]["type"] not in ("int", "int64")
            ):
                continue
            n = a["length"]
            if {"kind": "bound", "left": k + "[*]", "right": n} not in schema.domain.constraints:
                continue
            if a.get("offset") == -1:
                if models := infer_potential(
                    schema, Rooted(n, k, a["element"]["min"], True), oracle, seed, log
                ):
                    return models
            elif (
                not a.get("offset")
                and not schema.shifted
                and (models := infer_labels(schema, n, k, oracle, seed, log))
            ):
                return models
    if (
        schema.kind == "int64"
        and len(schema.graphs) == 1
        and len(schema.fields) == 3
        and not schema.domain.constraints
        and not schema.domain.cases
    ):
        key, spec = next(iter(schema.graphs.items()))
        if spec["type"] == "tree":
            from path_extrema import infer_payoff

            tree = Rooted(spec["vertices"], key, spec.get("base", 1), False)
            col = next(iter(set(schema.fields) - {key, tree.size}))
            return infer_payoff(schema, tree, col, oracle, seed, log)
    if (
        schema.kind != "vector"
        or len(schema.fields) != 2
        or schema.domain.cases
        or schema.output.get("offset", 0) not in (0, 1)
    ):
        return []
    n = schema.output["length"]
    mod = schema.output.get("modulus")
    if (
        n not in schema.fields
        or not mod
        or not prime(mod)
        or schema.fields[n]["type"] != "int"
        or schema.fields[n]["min"] < 1
    ):
        return []
    low, high = schema.small_bounds(n)
    if low > 4 or not max(low + 2, 6) <= high <= 48:
        return []
    (key,) = set(schema.fields) - {n}
    spec = schema.fields[key]
    if spec["type"] == "tree" and spec["vertices"] == n:
        tree = Rooted(n, key, spec.get("base", 1), False)
    elif (
        spec["type"] == "array"
        and spec.get("offset") == -1
        and spec["length"] == n
        and spec["element"]["type"] in ("int", "int64")
    ):
        base = spec["element"]["min"]
        if base not in (0, 1) or spec["element"]["max"] < base + low:
            return []
        tree = Rooted(n, key, base, True)
    else:
        return []

    if tree.parents:
        from tree_updates import infer_level_fold

        if models := infer_level_fold(schema, oracle, tree, seed, log):
            return models

    def branch():
        for i in range(low, min(high, 9) + 1):
            for parents in (
                [0] * (i - 1),
                [j // 2 for j in range(i - 1)],
                [0] + list(range(i - 2)) if i > 1 else [],
            ):
                obj = tree.plant(parents)
                if schema.within_small(obj) and schema.domain.legal(obj):
                    yield obj

    probes = chain(branch(), samples(schema, seed))
    return identify(schema, oracle, recover(schema, oracle, tree, mod, low), probes, log)


def edge_moments(tree, x):
    # A symmetric polynomial of the two component sizes is a
    # polynomial in their sum n and product r(n-r).
    n = x[tree.size]
    sons = tree.children(x)
    order = [0]
    for v in order:
        order.extend(sons[v])
    size = [1] * n
    for v in reversed(order):
        size[v] += sum(size[j] for j in sons[v])
    return [r * (n - r) for r in size[1:]]


@dataclass(frozen=True)
class ScaledMoments:
    tree: Rooted
    index: str
    product: "ShiftProduct"
    weights: tuple
    mod: int

    def describe(self):
        return dict(topology="tree", operator="scaled edge moments", **asdict(self))

    def evaluate(self, x):
        n = x[self.tree.size]
        value = sum(w * z**i for z in edge_moments(self.tree, x) for i, w in enumerate(self.weights))
        return value * self.product.factor(n, x[self.index], self.mod) % self.mod

    def bounded_evaluate(self, x):
        if x[self.tree.size] <= 5000:
            return self.evaluate(x)

    def plans(self, s):
        from indexed import Plan

        n = s.fields[self.tree.size]["max"]
        t = (s.domain.cases or {}).get("max", 1)
        total = s.domain.total.get(self.tree.size, t * n)
        if n < 1 << 30:
            yield Plan(
                "scaled-moments",
                "O(N + D)",
                total * (14 + 2 * len(self.weights)) + t * (70 + 2 * abs(self.product.shift)),
                6 * n,
                s.input_bytes() + 96 * n + 65536,
                "modint",
                (
                    "one common ratio for all trees of the same size",
                    "denominator checked over the declared range",
                ),
            )

    def cpp(self, plan):
        from recurrence import weighted_sum

        value = weighted_sum(
            [(w, ["Mint(1)", "z", "z*z", "z*z*z"][j]) for j, w in enumerate(self.weights) if w], self.mod
        )
        return f"""#include <atcoder/modint>
        Answer solve(const Input& x){{
            using Mint=atcoder::static_modint<{self.mod}>;
            {self.tree.traversal()}
            // 辺を取り除いたときに、両側から一つずつ頂点を選ぶ組数を使う。
            vector<int> size(n,1);
            Mint sum=0;
            for(int i=n-1;i>0;--i){{
                int v=order[i],r=size[v];
                Mint z=Mint(r)*(n-r);
                sum+={value};
                size[parent[v]]+=r;
            }}
            long long k=x.{self.index};
            {self.product.cpp()}
            return (sum*scale).val();
        }}"""


def infer_scaled_moments(s, oracle, seed, log):
    from random import Random

    from scalar_sequence import infer_shift_product

    if (
        s.kind != "modular"
        or len(s.graphs) != 1
        or len(s.fields) != 3
        or s.missing is not None
        or any(t["kind"] != "sum" for t in s.domain.constraints)
    ):
        return []
    key, spec = next(iter(s.graphs.items()))
    if spec["type"] != "tree" or spec["vertices"] not in s.fields:
        return []
    n = spec["vertices"]
    tree = Rooted(n, key, spec.get("base", 1), False)
    (k,) = s.fields.keys() - {key, n}
    mod = s.output["modulus"]
    if s.fields[k]["type"] not in ("int", "int64") or not prime(mod) or mod <= 32 or s.fields[k]["min"] < 0:
        return []
    lo, hi = s.small_bounds(n)
    a, b = s.small_bounds(k)
    lo = max(2, lo)
    if not (lo + 3 <= hi <= 40 and 0 <= a <= b - 2 and b <= 64):
        return []
    data = []
    for m in range(lo, lo + 4):
        point = tree.plant(range(m - 1))
        y = [oracle.ask({**point, k: t}) for t in range(a, a + 3)]
        data.extend((m, t, u, v) for t, (u, v) in enumerate(pairwise(y), a))
    product = infer_shift_product(data, mod, s.fields[n]["min"], s.fields[n]["max"], s.fields[k]["max"])
    if not product:
        return []
    rows = []
    for m in range(lo, min(hi, lo + 4) + 1):
        for shape in (range(m - 1), [0] * (m - 1)):
            point = {**tree.plant(shape), k: a}
            cuts = edge_moments(tree, point)
            scale = product.factor(m, a, mod)
            rows.append(([sum(z**i for z in cuts) * scale % mod for i in range(4)], oracle.ask(point)))
    rng = Random(seed)
    for d in range(1, 5):
        if not (w := solve_mod([[*v[:d], y] for v, y in rows], mod)):
            continue
        model = ScaledMoments(tree, k, product, w, mod)
        probes = (
            {**tree.plant([rng.randrange(j) for j in range(1, rng.randint(lo, hi))]), k: rng.randint(a, b)}
            for _ in range(16)
        )
        return identify(s, oracle, [model], probes, log)
    return []


def branch_basis(size, used):
    return size, used, size * (size - 1) // 2, size * used, used * (used - 1) // 2


@dataclass(frozen=True)
class FactorialFold:
    tree: Rooted
    mod: int
    weights: tuple

    def describe(self):
        return dict(topology="rooted tree", operator="factorial readout", **asdict(self))

    def evaluate(self, x):
        sons = self.tree.children(x)

        def visit(v):
            cells = [1]
            for u in sons[v]:
                row = visit(u)
                new = [0] * (len(cells) + len(row) - 1)
                for i, c in enumerate(cells):
                    for j, w in enumerate(row):
                        new[i + j] = (new[i + j] + c * w) % self.mod
                cells = new
            if v == 0:
                return cells
            out = cells + [0]
            for j, c in enumerate(cells):
                w = sum(a * b for a, b in zip(self.weights, branch_basis(len(cells) - 1, j)))
                out[j + 1] = (out[j + 1] + w * c) % self.mod
            return out

        fact = 1
        y = 0
        for i, c in enumerate(reversed(visit(0))):
            y = (y + c * fact) % self.mod
            fact = fact * (i + 1) % self.mod
        return y

    def bounded_evaluate(self, x):
        if x[self.tree.size] <= 160:
            return self.evaluate(x)

    def plans(self, s):
        n = s.fields[self.tree.size]["max"]
        yield Plan(
            "factorial-fold",
            "O(N²)",
            n * n * (5 + 2 * len(self.weights)),
            8 * n,
            s.input_bytes() + 192 * n + 65536,
            "modint",
            (
                "independent children use disjoint pools",
                "at most one additional choice per vertex",
                "unassigned slots have a factorial number of completions",
            ),
        )

    def cpp(self, plan):
        terms = ("m", "j", "(m*(m-1)/2)", "(m*j)", "(j*(j-1)/2)")
        pieces = []
        for a, t in zip(self.weights, terms):
            v = a if a <= self.mod // 2 else a - self.mod
            if v:
                pieces.append(f"Mint({v})*{t}")
        expr = "+".join(pieces)
        return f"""
        #include <atcoder/modint>
        using Mint=atcoder::static_modint<{self.mod}>;
        Answer solve(const Input& x){{
            {self.tree.traversal()}
            vector<vector<Mint>> ways(n);
            for(int i=n-1;i>=0;--i){{
                int v=order[i];
                vector<Mint> p{{1}};
                // 選んだ個数を次数とし、子の部分木の多項式を掛け合わせる。
                for(int u:g[v])if(u!=parent[v]){{
                    auto q=move(ways[u]);
                    vector<Mint> next(p.size()+q.size()-1);
                    for(int a=0;a<int(p.size());++a)for(int b=0;b<int(q.size());++b)
                        next[a+b]+=p[a]*q[b];
                    p.swap(next);
                }}
                if(v!=0){{
                    // 子孫 m 個のうち j 個を使用済みとして、ここで一つ選ぶ項を加える。
                    int m=int(p.size())-1;
                    p.push_back(0);
                    for(int j=m;j>=0;--j)p[j+1]+=p[j]*({expr});
                }}
                ways[v]=move(p);
            }}
            // 未使用の個数の階乗で重み付けする。
            Mint fact=1,ans=0;
            for(int i=0;i<n;++i){{
                ans+=ways[0][n-1-i]*fact;
                fact*=i+1;
            }}
            return ans.val();
        }}
        """


def infer_factorial_fold(s, oracle, seed, log):
    from math import comb, factorial
    from random import Random

    from identify import valid_probe

    if s.kind != "modular" or s.domain.cases or len(s.fields) != 2:
        return []
    if len(s.domain.constraints) == 1 and s.domain.constraints[0]["kind"] == "parents":
        rule = s.domain.constraints[0]
        key = rule["array"]
        tree = Rooted(s.fields[key]["length"], key, rule["base"], True)
    elif len(s.graphs) == 1:
        key, rule = next(iter(s.graphs.items()))
        if rule["type"] != "tree" or rule.get("factor"):
            return []
        tree = Rooted(rule["vertices"], key, rule.get("base", 1), False)
    else:
        return []
    lo, hi = s.small_bounds(tree.size)
    mod = s.output["modulus"]
    if lo > 2 or not 6 <= hi <= 48 or not 8 < mod < 1 << 31 or not prime(mod):
        return []

    def ask(parents):
        x = tree.plant(parents)
        if not valid_probe(s, x):
            return None
        return oracle.ask(x)

    for n in (2, 3, 4):
        if ask([0] * (n - 1)) != factorial(n - 1) % mod:
            return []
    # Each disjoint two-vertex branch has series 1+c*z. Using j such
    # branches gives a triangular system with diagonal c**j * (m-j)!.
    v = ask([0, 1])
    if v is None or v == 2:
        return []
    c = (v - 2) % mod
    rows = []
    for m in range(1, min(hi - 2, 5) + 1):
        known = []
        for j in range(m // 2 + 1):
            parents = [0]
            for _ in range(j):
                parents.extend((1, len(parents) + 1))
            parents.extend([1] * (m - 2 * j))
            y = ask(parents)
            if y is None:
                return []
            y -= sum(comb(j, t) * c**t * z for t, z in enumerate(known))
            value = y * pow(c, -j, mod) % mod
            known.append(value)
            gain = (value - factorial(m + 1 - j)) * pow(factorial(m - j), -1, mod) % mod
            rows.append((branch_basis(m, j), gain))
    for width in (2, 5):
        weights = solve_mod([(*a[:width], y) for a, y in rows], mod)
        if weights:
            break
    if not weights:
        return []
    model = FactorialFold(tree, mod, tuple(weights))

    def probes():
        rng = Random(seed)
        for n in range(hi, hi - 3, -1):
            for d in (1, 2, 3, 4):
                yield tree.plant([i // d for i in range(n - 1)])
        for j in range(20):
            yield s.draw(rng, j + 2)

    return identify(s, oracle, [model], probes(), log)


@dataclass(frozen=True)
class ChainMarks:
    tree: Rooted
    point: str
    slope: int
    offset: int
    factor: int
    reverse: bool
    mod: int

    def describe(self):
        return {"topology": "marked chains of ancestors", **asdict(self)}

    def evaluate(self, x):
        from itertools import permutations

        t = self.tree
        anc = [set()]
        for a in x[t.field]:
            u = a - t.base
            anc.append(anc[u] | {u})
        n = x[t.size]
        z = x[self.point]
        w = [pow(z, n - 1 - j if self.reverse else j, self.mod) for j in range(n)]
        result = 0
        for order in permutations(range(n)):
            cnt = sum(b in anc[a] for a, b in pairwise(order))
            result += sum(
                (self.slope * (u + 1) + self.offset) * v for u, v in zip(order, w, strict=True)
            ) * pow(self.factor, cnt, self.mod)
        return result % self.mod

    def bounded_evaluate(self, x):
        if x[self.tree.size] <= 7:
            return self.evaluate(x)

    def plans(self, s):
        n = s.fields[self.tree.size]["max"]
        if n > 200:
            return
        cells = 8 * (n + 1) ** 2
        yield Plan(
            "chain-marks",
            "O(N⁴)",
            3 * n**4 + 18 * n**3,
            cells,
            8 * cells + s.input_bytes() + 65536,
            "modint",
            (
                "one shared multiplier for adjacent comparable pairs in the inferred direction",
                "affine vertex labels and geometric position weights",
            ),
        )

    def cpp(self, plan):
        from pathlib import Path
        from string import Template

        return Template(Path(__file__).with_name("chain_marks.cpp.in").read_text()).substitute(
            traversal=self.tree.traversal(),
            point=self.point,
            mod=self.mod,
            factor=self.factor,
            left="1" if self.reverse else "z",
            right="z" if self.reverse else "1",
            slope=self.slope,
            offset=self.offset,
        )


def infer_chain_marks(s, oracle, seed, log):
    from itertools import permutations
    from random import Random

    if (
        s.domain.cases
        or s.missing is not None
        or len(s.domain.constraints) != 1
        or s.domain.constraints[0]["kind"] != "parents"
    ):
        return []
    rule = s.domain.constraints[0]
    key = rule["array"]
    n = s.fields[key]["length"]
    point = next(k for k in s.fields if k not in (n, key))
    if s.fields[point]["type"] not in ("int", "int64"):
        return []
    lo, hi = s.small_bounds(n)
    a, b = s.small_bounds(point)
    p = s.output["modulus"]
    if lo > 3 or not 5 <= hi <= 7 or a > 1 or b < 3 or p <= 7 or not prime(p) or "arity" in rule:
        return []
    tree = Rooted(n, key, rule["base"], True)

    # Subtract the position average to cancel the unknown label intercept.
    # The remaining coefficients sum to zero at unit interaction. With
    # three vertices this leaves just slope*(t-1) and slope*(t²-1).
    systems = [[], []]
    for last in (0, 1):
        base = tree.plant([0, last])
        if not s.domain.legal(base | {point: 1}):
            return []
        y = oracle.ask(base | {point: 1})
        if not last:
            star = y
        ancestors = [set(), {0}, {0, last}]
        for z in (2, 3):
            rhs = (3 * oracle.ask(base | {point: z}) - (1 + z + z * z) * y) % p
            for rev in (0, 1):
                row = [0] * 3
                for word in permutations(range(3)):
                    count = sum(v in ancestors[u] for u, v in pairwise(word))
                    row[count] += sum(3 * (u - 1) * z ** (2 - j if rev else j) for j, u in enumerate(word))
                systems[rev].append([row[1], row[2], rhs])
    candidates = []
    for rev, rows in enumerate(systems):
        diff = solve_mod(rows, p)
        if not diff or not diff[0]:
            continue
        t = (diff[1] * pow(diff[0], -1, p) - 1) % p
        # For the star, two permutations have no contact and four have one.
        if t == 1 or (2 + 4 * t) % p == 0:
            continue
        slope = diff[0] * pow(t - 1, -1, p) % p
        intercept = (star * pow(3 * (2 + 4 * t), -1, p) - 2 * slope) % p
        candidates.append(ChainMarks(tree, point, slope, intercept, t, bool(rev), p))
    rng = Random(seed ^ 0x61D4)
    return identify(s, oracle, candidates, (s.draw(rng, i) for i in range(35)), log)
