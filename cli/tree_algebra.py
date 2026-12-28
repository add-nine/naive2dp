"""Recover the bilinear action of grafting a child from edge-cut Hankel entries."""

from dataclasses import asdict, dataclass
from itertools import product

from identify import identify
from indexed import Plan
from linear_fit import solve_mod
from series_product import prime
from tree_factors import TreeFactors
from weighted_history import multiply


def paired_stars(a, b, middle=False):
    # Join the centers by an edge or by two edges through a new root.
    links = [(0, 2), (1, 2)] if middle else [(0, 1)]
    for i, r in enumerate((a, b)):
        for _ in range(r):
            links.append((i, len(links) + 1))
    return links


@dataclass(frozen=True)
class EdgeAlgebra:
    tree: object
    mod: int
    unit_value: int
    pairing: tuple
    actions: tuple
    contexts: tuple = ()
    inferred_entries: int = 0

    def describe(self):
        return dict(
            topology="unrooted tree", operator="edge pairing", dimension=len(self.actions), **asdict(self)
        )

    def evaluate(self, x):
        # Close the tree at a leaf. The generated program may close it at
        # any edge, so consistency of rotations matters independently.
        graph = self.tree.graph(x)
        if len(graph) == 1:
            return self.unit_value
        r = next(i for i, g in enumerate(graph) if len(g) == 1)
        d = len(self.actions)

        def visit(v, parent):
            row = [1] + [0] * (d - 1)
            for u in graph[v]:
                if u == parent:
                    continue
                col = visit(u, v)
                pieces = [multiply(row, m, self.mod) for m in self.actions]
                row = [sum(t * y for t, y in zip(coord, col)) % self.mod for coord in zip(*pieces)]
            return row

        return sum(t * y for t, y in zip(self.pairing[0], visit(graph[r][0], r))) % self.mod

    def bounded_evaluate(self, x):
        if x[self.tree.n] <= 128:
            return self.evaluate(x)

    def plans(self, s):
        d = len(self.actions)
        n = s.fields[self.tree.n]["max"]
        nnz = sum(bool(v) for matrix in self.actions for row in matrix for v in row)
        yield Plan(
            "edge-algebra",
            "O(N D³)",
            n * (3 * nnz + d * d + 12),
            n * d,
            s.input_bytes() + n * (4 * d + 112) + 65536,
            "modint",
            (
                "isomorphism invariance on unrooted trees",
                "the selected contexts span all rooted trees under edge pairing",
                "the inferred bilinear action commutes across siblings and respects edge rotations",
            ),
        )

    def cpp(self, plan):
        from recurrence import weighted_sum

        t = self.tree
        traversal = TreeFactors(t.edges, t.n, t.base, "", "").traversal()
        dim = len(self.actions)

        def form(coeff):
            return weighted_sum([(c, f"a[{i}]*b[{j}]") for i, j, c in coeff if c], self.mod)

        pairs = list(product(range(dim), repeat=2))
        rows = [form((i, j, self.actions[j][i][k]) for i, j in pairs) for k in range(dim)]
        final = form((i, j, self.pairing[i][j]) for i, j in pairs)
        return f"""#include <atcoder/modint>
        Answer solve(const Input& x){{
            using Mint=atcoder::static_modint<{self.mod}>;
            using Row=array<Mint,{dim}>;
            {traversal}
            if(n==1)return {self.unit_value};
            // 小さな木を基底として、一頂点から子の部分木を一つずつつなぐ。
            vector<Row> dp(n,Row{{1}});
            for(int i=n-1;i>1;--i){{
                int u=order[i],v=parent[u];
                const auto& a=dp[v];
                const auto& b=dp[u];
                dp[v]={{{", ".join(rows)}}};
            }}
            // 最後の辺で両側の部分木をつないだ値を求める。
            const auto& a=dp[0];
            const auto& b=dp[order[1]];
            return ({final}).val();
        }}"""


def cyclic_actions(gram, planted, extended, p):
    # For B_i the star with i leaves, write R_j for adding B_j as
    # a child. Since B_i = B_0 R_0^i and siblings commute,
    # B_i R_j = (B_0 R_j) R_0^i. Only d planted rows are needed.
    d = len(gram)

    def coordinates(values):
        return solve_mod([[*row, y] for row, y in zip(gram, values)], p)

    last = coordinates(extended)
    if last is None:
        return None
    shift = [tuple(int(k == i + 1) for k in range(d)) for i in range(d - 1)] + [last]
    actions = []
    for values in planted:
        row = coordinates(values)
        rows = [row]
        for _ in range(1, d):
            row = multiply(row, shift, p)
            rows.append(row)
        actions.append(tuple(rows))
    # Swapping the final edge with another edge at the same endpoint
    # must preserve the scalar on every triple of basis vectors.
    forms = [[multiply(row, gram, p) for row in action] for action in actions]
    if any(forms[j][i][k] != forms[k][i][j] for i, j, k in product(range(d), repeat=3)):
        return None
    return tuple(actions)


def rooted_pool(bound):
    # Non-isomorphic rooted trees in order of size, represented by
    # sorted multisets of children. A proper subtree always comes first.
    shapes = [((), 1)]
    for n in range(2, bound + 1):
        level = set()
        for a, x in shapes:
            for b, y in shapes:
                if x + y == n:
                    level.add(tuple(sorted((*a, b))))
        shapes.extend((t, n) for t in sorted(level))
    return shapes


def as_links(tree):
    edges = []

    def visit(t, i):
        for child in t:
            j = len(edges) + 1
            edges.append((i, j))
            visit(child, j)

    visit(tree, 0)
    return edges


def complete(gram, observed, p):
    # Y(i,j,k)=<i graft j,k> is symmetric in j and k. Some triples
    # exceed the oracle limit. Whenever both partial grafts are known,
    # interchange the two children to get a linear constraint on Y.
    from linear_fit import ObservedSystem, back_substitute

    d = len(gram)
    coords = range(d)

    def key(i, j, k):
        return i, min(j, k), max(j, k)

    unknown = {}
    for i, j, k in product(coords, repeat=3):
        pos = key(i, j, k)
        if pos not in observed:
            unknown.setdefault(pos, len(unknown))
    if len(unknown) > 160:
        return None
    system = ObservedSystem(len(unknown), p)

    def graft(i, j):
        values = [observed.get(key(i, j, k)) for k in coords]
        if None not in values:
            return solve_mod([[*row, v] for row, v in zip(gram, values)], p)

    def commute(actions, learn):
        for i, j, k in product(coords, repeat=3):
            a, b = actions[j][i], actions[k][i]
            if j >= k or a is None or b is None:
                continue
            for l in coords:
                row = [0] * len(unknown)
                total = 0
                for t in coords:
                    for pos, w in ((key(t, k, l), a[t]), (key(t, j, l), -b[t])):
                        if pos in observed:
                            total += w * observed[pos]
                        else:
                            row[unknown[pos]] += w
                if learn:
                    system.add(row, -total, (i, j, k, l))
                    if system.failure:
                        return False
                elif total % p:
                    return False
        return True

    def table():
        return tuple(tuple(graft(i, j) for i in coords) for j in coords)

    if unknown:
        if not commute(table(), True) or len(system.pivots) != len(unknown):
            return None
        solution = back_substitute(system.pivots, p)
        observed.update((k, solution[i]) for k, i in unknown.items())
    actions = table()
    if all(all(row is not None for row in mat) for mat in actions) and commute(actions, False):
        return actions
    return None


def mixed_basis(tree, oracle, p, hi, single):
    from linear_fit import modular_basis

    # Factor a symmetric minor. An independent row set spans the
    # quotient by the radical, so its principal minor is nonsingular.
    def ask(root):
        return oracle.ask(tree.make(as_links(root)))

    pool = rooted_pool(min(4, hi // 2))
    gram = [[0] * len(pool) for _ in pool]
    for i, (a, _) in enumerate(pool):
        for j in range(i + 1):
            b = pool[j][0]
            gram[i][j] = gram[j][i] = ask((*a, b))
    result = modular_basis(gram, p, limit=7)
    if not result or not result[0] or result[0][0] != 0:
        return None
    ids = result[0]
    basis = [pool[i] for i in ids]
    gram = tuple(tuple(gram[i][j] for j in ids) for i in ids)
    triples = {}
    for i, j, k in product(range(len(ids)), repeat=3):
        if j <= k and sum(basis[v][1] for v in (i, j, k)) <= hi:
            a, b, c = (basis[v][0] for v in (i, j, k))
            triples[i, j, k] = ask((*a, b, c))
    count = len(ids) ** 2 * (len(ids) + 1) // 2
    if actions := complete(gram, triples.copy(), p):
        return EdgeAlgebra(tree, p, single, gram, actions, tuple(t for t, _ in basis), count - len(triples))
    return None


def infer_algebra(s, oracle, log):
    from branch_series import probes
    from reroot import Tree

    if s.kind != "modular" or len(s.graphs) != 1 or len(s.fields) != 2 or s.missing is not None:
        return []
    key, field = next(iter(s.graphs.items()))
    if field["type"] != "tree" or any(t["kind"] != "sum" for t in s.domain.constraints):
        return []
    t = Tree(field["vertices"], key, field.get("base", 1))
    lo, hi = s.small_bounds(t.n)
    p = s.output["modulus"]
    if lo > 2 or s.fields[t.n]["min"] < lo or not 5 <= hi <= 32 or not prime(p):
        return []
    singleton = oracle.ask(t.make([])) if lo == 1 else 0

    def ask(i, j, middle=False):
        return oracle.ask(t.make(paired_stars(min(i, j), max(i, j), middle)))

    for d in range(1, min(6, (hi - 1) // 2) + 1):
        gram = tuple(tuple(ask(i, j) for j in range(d)) for i in range(d))
        extended = [ask(d, j) for j in range(d)]
        planted = [[ask(i, j, True) for j in range(d)] for i in range(d)]
        if actions := cyclic_actions(gram, planted, extended, p):
            model = EdgeAlgebra(t, p, singleton, gram, actions)
            if found := identify(s, oracle, [model], probes(t, lo, hi), log):
                return found
    if model := mixed_basis(t, oracle, p, hi, singleton):
        return identify(s, oracle, [model], probes(t, lo, hi), log)
    return []
