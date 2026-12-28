"""Recover a two-state interaction from pinned star moments and transpose its product tree."""

from dataclasses import asdict, dataclass
from pathlib import Path
from string import Template

from history import matches_observations
from indexed import Plan
from linear_fit import solve_mod
from series_product import inverse_series, prime, product_tree, weighted_fold
from tree_series import Rooted


@dataclass(frozen=True)
class TreePoints:
    tree: Rooted
    count: str
    queries: str
    index: str
    point: str
    mod: int
    weight: tuple
    edge: tuple

    def describe(self):
        return {"topology": "tree", "operator": "pinned partition polynomial", **asdict(self)}

    def evaluate(self, x):
        t = self.tree
        g = [[] for _ in range(x[t.size])]
        for a, b in x[t.field]:
            g[a - t.base].append(b - t.base)
            g[b - t.base].append(a - t.base)
        p = self.mod
        result = []
        for q in x[self.queries]:
            v = q[self.index] - t.base
            z = q[self.point]
            w = [(a + b * z) % p for a, b in self.weight]
            order = [(-1, v)]
            for parent, i in order:
                order.extend((i, j) for j in g[i] if j != parent)
            f = [w.copy() for _ in g]
            for parent, i in reversed(order[1:]):
                for j, row in enumerate(self.edge):
                    f[parent][j] = f[parent][j] * (row[0] * f[i][0] + row[1] * f[i][1]) % p
            result.append(f[v][0])
        return result

    def bounded_evaluate(self, x):
        if x[self.tree.size] * x[self.count] <= 10000:
            return self.evaluate(x)

    def plans(self, s):
        n = s.fields[self.tree.size]["max"]
        q = s.fields[self.count]["max"]
        d = n + q
        h = (d - 1).bit_length()
        if h > 21 or (self.mod - 1) % (2 << h):
            return
        # Balanced path estimate: 12 forward and 12 transposed scalar
        # transforms per product of 2x2 matrices, sharing child spectra.
        # Branches and matrix-vector products have fewer channels.
        # Count ACL radix-four blocks (a final radix-two stage for odd
        # heights), pointwise products and the extra scalar product tree.
        blocks = sum(k // 2 + 2 * (k % 2) for k in range(1, h + 1))
        cost = d * (6 * blocks + 24 * h + 2 * h * h + 32)
        cells = (7 * h + 180) * d
        yield Plan(
            "tree-points",
            "O((N+Q) log²(N+Q))",
            cost,
            cells,
            4 * cells + s.input_bytes() + 65536,
            "modint",
            (
                "symmetric binary interaction and affine vertex weights",
                "a query pins one common state at its vertex",
                "balanced path estimate in ACL butterfly blocks and pointwise products",
            ),
        )

    def cpp(self, plan):
        def literal(rows):
            return ", ".join("{" + ", ".join(map(str, row)) + "}" for row in rows)

        return Template(Path(__file__).with_name("tree_points.cpp.in").read_text()).substitute(
            mod=self.mod,
            traversal=self.tree.traversal(),
            queries=self.queries,
            base=self.tree.base,
            index=self.index,
            point=self.point,
            weights=literal(self.weight),
            edge=literal(self.edge),
            fold=weighted_fold(),
            reciprocal=inverse_series(),
            denominator=product_tree(f"vector<Mint> f{{1,-Mint(x.{self.queries}[l].{self.point})}};"),
        )


def recover_stars(observations, p):
    # A = contribution of a single branch seen from state 0.
    # F_k pins a leaf, leaving k other branches incident to its neighbor.
    # F_k/w = E00*w*A^k + E01*u*B^k, where w,u are vertex weights.
    samples = []
    for z, edge, center, leaf, fork in observations:
        if not edge or not center:
            continue
        w = edge * edge * pow(center, -1, p) % p
        a = center * pow(edge, -1, p) % p
        diff = (leaf - a * edge) % p
        if not diff:
            continue
        b = (fork - a * leaf) * pow(diff, -1, p) % p
        if a == b:
            continue
        left = (leaf - b * edge) * pow(w * (a - b), -1, p) % p
        samples.append((z, w, left, (a - left) % p, b))
    if len(samples) < 3:
        return
    weight = solve_mod([[1, z, w] for z, w, _, _, _ in samples], p)
    first = solve_mod([[w, t] for _, w, t, _, _ in samples], p)
    second = solve_mod([[w, y, b] for _, w, _, y, b in samples], p)
    if not weight or not first or not second or not second[0]:
        return
    cross, d = second
    other = solve_mod([[1, z, y * pow(cross, -1, p) % p] for z, _, _, y, _ in samples], p)
    if other:
        return (weight, other), ((first[0], cross), (cross, cross * d % p))


def infer_tree_points(s, oracle, log):
    p = s.output.get("modulus")
    if not p or p >= 1 << 30 or not prime(p) or s.shifted or s.domain.cases:
        return []
    edges = [k for k, f in s.fields.items() if f["type"] == "tree"]
    if len(edges) != 1:
        return []
    e = edges[0]
    n = s.fields[e]["vertices"]
    t = Rooted(n, e, s.fields[e]["base"], False)
    q = s.output["length"]
    arrays = [k for k, f in s.fields.items() if f["type"] == "array" and f.get("length") == q]
    if len(arrays) != 1 or n == q or q not in s.fields:
        return []
    key = arrays[0]
    cols = s.fields[key]["element"].get("fields", {})
    if len(cols) != 2 or any(v["type"] != "int" for v in cols.values()):
        return []
    indices = [
        k for k in cols if s.domain.constraints == [{"kind": "bound", "left": key + "[*]." + k, "right": n}]
    ]
    if len(indices) != 1 or t.base != 1:
        return []
    index = indices[0]
    point = next(k for k in cols if k != index)
    a, b = s.small_bounds(key + "[$i]." + point)
    lo, hi = s.small_bounds(n)
    if (
        s.small_bounds(q)[0] != 1
        or lo > 2
        or hi < 4
        or b - a < 5
        or s.small_bounds(key + "[$i]." + index)[0] != 1
        or s.small_bounds(key + "[$i]." + index)[1] < 2
    ):
        return []

    def ask(size, vertex, z):
        x = t.plant([0] * (size - 1))
        x.update({q: 1, key: [{index: vertex, point: z}]})
        return oracle.ask(x)[0]

    moments = [
        (z, ask(2, 1, z), ask(3, 1, z), ask(3, 2, z), ask(4, 2, z)) for z in range(a, min(b + 1, a + 10))
    ]
    params = recover_stars(moments, p)
    if params:
        model = TreePoints(t, q, key, index, point, p, *params)
        if matches_observations(s, model, oracle):
            log("tree-points", weight=model.weight, edge=model.edge)
            return [model]
    return []
